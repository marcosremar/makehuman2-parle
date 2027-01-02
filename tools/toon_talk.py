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
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_alive as alive  # noqa: E402
import toon_grip as grip  # noqa: E402
from toon_moves import FPS, FRONT, SIDES, UP, Hand, about, evened, frame, gripped, solve, track, unit  # noqa: E402
from toon_outing import felt  # noqa: E402
from toon_shop import hand_at, soft  # noqa: E402

CHEST = "Spine2"
OPEN = ((.05, .16, .09), (.14, .15, .09), (.20, .20, .12), (.10, .26, .15), (.72, .62, .12), (.05, .10), .35)  # an open hand nobody holds stiff
EASY = ((.05, .22, .12), (.22, .24, .14), (.32, .28, .16), (.16, .40, .24), (.60, .70, .20), (.06, .12), .7)  # open, and nothing held
WAVING = ((.03, .12, .07), (.09, .11, .06), (.13, .16, .09), (.06, .17, .10), (.80, .58, .16), (.08, .14), .05)  # open to be seen, and each finger its own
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
    chain: float = .100  # from the first finger that opens or closes to the last one (seconds)
    does: object = None  # t -> what the fingers do besides (frames, 27), also while the hand lies
    own: float = .022  # how far (radians) each person does it another way than told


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
    """The body doing what the arms do. `weight`: [(second, -1 on the right leg .. 1 on the left)]; `lifted`: {side: [(second, radians)]}, the collar bone raised, the arm going up with it; the rest as in `toon_moves.solve`.
    The upper arm leads, the forearm comes after it (`FORE`), the hand and its fingers after that; nothing that is held is held quite still; and each person does it a little their own way, every `b.take` another (`toon_alive`)."""
    n = int(round(end * FPS)) + 1; t = np.arange(n) / FPS; rest = hung(b); c = None; w = track(list(weight), t, .16, loop)[:, 0]; h = track(list(hips), t, .10, loop); lean = track(list(more.pop("tilt", [(0, 0)])), t, .10, loop)[:, 0]; ends = "wrap" if loop else "nearest"
    line = lambda v: list(zip(t, v)); own = {s: alive.someone(b, seed, s) for s in SIDES}; stir = {s: min(1, a.own / .022) for s, a in arms.items()}; drift = {s: stir.get(s, 1) * alive.slow(own[s], t, .30, 6, loop) for s in SIDES}; gift = {s: [own[s].normal(0, a.own * (.3 if a.lies else 1), (2, 3)) for _ in a.keys] for s, a in arms.items()}; free_ = {s: np.zeros(n) for s in SIDES}; waits = {s: alive.delays(own[s], a.chain) for s, a in arms.items()}; idle = {s: alive.restless(own[s], t, np.ones(n), loop) for s in SIDES}
    give = {s: np.zeros(n) for s in SIDES}; best, pace, near = None, 1.0, 0; laid = {s: a.lies for s, a in arms.items() if isinstance(a.lies, Lies)} if getattr(b, "worn", None) else {}; passes = {s: np.zeros((n, 3)) for s in arms}
    for turn in range(rounds + 11):
        if near:  # the clothes give way otherwise than the bone they go with: what lies on them is brought to where they are, picture by picture
            far = {s: x.stands_off(b, c, s, t) for s, x in laid.items()}; clear_ = {s: beside_cloth(b, c, s, t, a.lies) for s, a in arms.items()}; most = max([float(abs(d).max()) for d in far.values()] + [float(np.linalg.norm(d, axis=1).max()) for d in clear_.values()])
            if best is None or most < best[0]:
                best = most, c
            if most < .0015 or near > 3:
                c = best[1]; break
            for s, x in laid.items():
                x.nearer = x.nearer + far[s]
            passes = {s: d + clear_[s] for s, d in passes.items()}
            near += 1
        elif turn >= rounds:  # an arm that does nothing hangs as far off, and one that does something has its elbow as far out, as the trunk asks for that comes to it
            meets = [a.lies for a in arms.values() if isinstance(a.lies, Claps)][:1]; [m.now(b, c, "Right") for m in meets]; deep = {s: sunk(b, c, s, bool(meets), loop) for s in SIDES} if getattr(b, "worn", None) else {}
            for m in meets:  # where the hands meet the arms go as it was found best for both: only the way there and back is seen to
                away = lambda x: 1 - soft((x - m.a + .16) / .10) * (1 - soft((x - m.z - .05) / .10)); deep = {s: (d[0], d[1] * away(d[0]), .5 * float((d[1] * away(d[0])).max()), 0.0) for s, d in deep.items()}
            cost = max([3 * d[2] + d[3] for d in deep.values()] or [0]) + max([2 * m.off for m in meets if deep] or [0])
            if best is None or cost < best[0]:
                best = cost, c, give, deep
            else:
                pace *= .5  # it went too far, or the wrong way: from the best there was, by less
            if cost < .0024 or turn == rounds + 7:
                c, give = best[1:3]; best, near = None, 1
                if not getattr(b, "worn", None):
                    break
                continue
            give = {s: np.minimum(best[2][s] + pace * (2.0 / (.75 * b.arm[s][0]) if s in arms else 2.4) * np.interp(t, d[0], d[1] + .001 * np.minimum(1, d[1] / .0008)), .30 if s in arms and arms[s].lies else .8) for s, d in best[3].items()}
            if not loop:  # as one stood at first one stands again
                edge = 1 - soft(t / .45) * soft((end - t) / .45); give = {s: g + (min(g[0], g[-1]) - g) * edge for s, g in give.items()}
        chest = np.eye(3)[None].repeat(n, 0) if c is None else c["world"][CHEST] @ b.world[b.of[CHEST]].T; told = {}
        for s, a in arms.items():
            k = SIDES[s]; m = np.array([k, 1, 1]); S = b.at(s + "Arm")[None].repeat(n, 0) if c is None else c["places"][s + "Arm"]; long = b.arm[s]; lies = a.lies and a.lies.now(b, c, s, turn <= rounds)
            rows = [(x[0], *(rest[s] if isinstance(x[1], str) else x[1:]), x[1] is not HANGS) for x in a.keys]
            if lies:  # the ways the arm has with the hand where it lies
                rows = [(x[0], *lies.key(b, c, s, *x[1:]), True) if x[1] == "lies" else r for x, r in zip(a.keys, rows)]
            rows = [(x[0], unit(np.asarray(x[1], float) + .6 * g[0]), unit(np.asarray(x[2], float) + g[1]), *x[3:]) if not isinstance(y[1], str) else x for x, y, g in zip(rows, a.keys, gift[s])]; calm = gaussian_filter1d(np.interp(t, [y[0] for y in a.keys], [0.0 if isinstance(y[1], str) else 1.0 for y in a.keys]), 3, mode=ends)
            if loop:
                calm[-1] = calm[0]
            of = lambda i, late=0.0, soft_=.055: run([(x[0], x[i]) for x in rows], t, late, soft_, end if loop else None); free = of(5, 0, .08); turned = lambda v: unit(v * m * (1 - free) + np.einsum("tij,tj->ti", chest, v * m) * free)
            fore = 0.0 if a.lies else FORE; u, f = turned(unit(unit(of(1)) + .014 * calm[:, None] * drift[s][:, :3])), turned(unit(unit(of(2, fore)) + .030 * calm[:, None] * drift[s][:, 3:])); hand_f = f if a.lies else unit(f + calm[:, None] * (turned(unit(of(2, fore + DRAG))) - turned(unit(of(2, fore)))))  # the hand hangs behind, as what has weight does
            u = np.einsum("tij,tj->ti", turns(chest[:, :, 2], k * give[s]), u)
            if a.sway:
                swing, after = a.sway(t); ahead = chest[:, :, 2]; f = np.einsum("tij,tj->ti", turns(ahead, -k * swing), f); hand_f = np.einsum("tij,tj->ti", turns(ahead, -k * after), f)
            F = handed(hand_f, turned(unit(of(3, fore + a.late))), of(4, fore + a.late) + .035 * calm[:, None] * drift[s][:, 1:3], k); p = S + u * long[0] + f * long[1]
            if lies:
                p, F = lies.kept(b, p, F, t, s)
            p = p + passes[s]; up = free[:, 0]; free_[s] = up * (1 - lies.stays(t)) if lies else up; bent_ = of(4, fore + a.late)[:, 0]
            told[s] = Hand([(t[i], p[i], F[i][:, 0], F[i][:, 1], np.zeros(3)) for i in range(n)], [(x[0] + 1.6 * a.late * (0 < x[0] < end), lies.shape if isinstance(x[1], str) and x[1] == "lies" else x[1]) for x in a.shape], elbow=u * m, bulge=0, lift=gaussian_filter1d(up, 2, mode=ends), down=np.ones(n), sure=isinstance(lies, Claps), chain=None if isinstance(lies, Claps) else waits[s], play=None if isinstance(lies, Claps) else (idle[s] * (stir[s] > .5) + tenon(bent_ - bent_[0])) * calm[:, None] + (trailing(after) if a.sway else 0) + (a.does(t) if a.does else 0))  # the elbow is where it is told
        told.update({s: Hand([(0, None)], [(0, "loose")], aside=give[s]) for s in SIDES if s not in arms}); c = solve(b, end, told, look=look, hips=[(x, (q[0] + aside * v, q[1] - .006 * v * v, q[2])) for x, q, v in zip(t, h, w)], tilt=line(lean + tip * w), seed=seed, loop=loop, after=0, **more)
        raised(b, c, {s: (track(lifted[s], t, .06, loop)[:, 0] if lifted and s in lifted else 0) + (collar(b, c, s, loop) * free_[s] if s in arms else 0) for s in SIDES if s in arms or lifted and s in lifted})
        for s, x in laid.items():  # the shoulder goes up, the hand stays where it lies
            x.up = c["lifted"].get(s, 0.0)
    if not loop and not any(isinstance(a.lies, Claps) for a in arms.values()):
        c = alive.at_times(c, t, alive.other_time(alive.someone(b, seed, "time"), t))
    c["seed"] = seed; c["body"] = b; c["at"] = {s: hand_at(b, c, s) for s in arms}; c["props"], c["met"], c["missed"] = {}, {}, {}; return helped(b, c)


FORE, DRAG = .045, .060  # so many seconds the forearm comes after the upper arm, and the hand after the forearm


def tenon(bent):
    """What the wrist does to the fingers: bent to the palm it straightens them a little, bent back it lets them curl, by the length of their tendons (T, 27)."""
    out = np.zeros((len(bent), 27)); out[:, :12] = -np.clip(bent, -.5, .5)[:, None] * np.tile([.28, .34, .18], 4); return out


def trailing(after):
    """What the fingers of a hand that swings from side to side do: they come after it, the little one first and most, and give a little where it turns round (T, 27)."""
    i = np.arange(len(after)); at = lambda x: np.interp(i - x * FPS, i, after); far = np.stack([(at(x) - at(x + .065)) * m for x, m in zip((.075, .05, .025, 0), (.8, .9, 1, 1.15))], 1); out = np.zeros((len(after), 27)); out[:, 22:26] = np.clip(1.1 * far, -.22, .22)
    for g in range(4):
        out[:, 3 * g:3 * g + 3] = np.clip(.55 * np.abs(far[:, g:g + 1]) + .45 * far[:, g:g + 1], -.08, .22) * [1, .7, .35]
    return out


def collar(b, c, s, loop=False):
    """How far the collar bone goes along with an arm that rises (radians): a little before it, and more for the forearm of a hand that is held up."""
    chest = c["world"][CHEST] @ b.world[b.of[CHEST]].T; way = lambda a, z: np.einsum("tji,tj->ti", chest, unit(c["places"][s + z] - c["places"][s + a])); u, f = way("Arm", "ForeArm"), way("ForeArm", "Hand"); off = np.arccos(np.clip(-u[:, 1], -1, 1)); high = np.radians(6) * np.clip((off - off[0]) / np.radians(75), 0, 1) + np.radians(2.6) * np.clip((f[:, 1] - f[0, 1]) / 1.6, 0, 1); return np.concatenate([high[1:], high[1:2] if loop else high[-1:]])


def beside_cloth(b, c, s, t, lies=None):
    """How far a hand on its way, and not where it lies, has to go out from the trunk so that it passes beside the clothes, over time (metres, three ways)."""
    c["bones"] = bones(b, c); n = len(t); r = np.flatnonzero(np.char.startswith(b.strong.astype(str), s + "Hand") & (b.part == "skin")); out, deep = np.zeros((n, 3)), np.zeros(n)
    for i in range(0, n, 2):
        if lies is None or not lies.a - .05 < t[i] < lies.z + .05:
            q = as_posed(b, c, i, r)[0]; d = float(shell_far(b, c, i, s)(q).min()); deep[i:i + 2] = max(0, .002 - d) if d < -.0015 else 0; out[i:i + 2] = unit((q.mean(0) - c["bones"][0][i, b.of["Spine"]]) * [1, 0, 1])
    if not deep.any():
        return out * 0
    edge = soft(t / .25) * soft((t[-1] - t) / .25); return out * (gaussian_filter1d(maximum_filter1d(deep, 7, mode="nearest"), 2.5, mode="nearest") * edge)[:, None]


def run(keys, t, late=0.0, even_=.055, round_=None):
    """A value through its keys, so many seconds late; `round_`: how long a round takes of what goes round."""
    at, v = np.array([k for k, _ in keys], float), np.array([np.atleast_1d(np.asarray(x, float)) for _, x in keys]); d = t[1] - t[0]
    if round_:
        at, v = np.concatenate([at[:-1] - round_, at[:-1], at + round_]), np.concatenate([v[:-1], v[:-1], v]); out = PchipInterpolator(at, v, axis=0)(t[:-1] - late); out = gaussian_filter1d(out, even_ / d, axis=0, mode="wrap"); return np.concatenate([out, out[:1]])
    return gaussian_filter1d(PchipInterpolator(at, v, axis=0)(np.clip(t - late, at[0], at[-1])), even_ / d, axis=0, mode="nearest")


class Lies:
    """A hand laid on the body from `a` to `z` (seconds). `bone`: what it goes with; `spot`: b -> (place on it as the body stands, the way out of it there); `way`: where the fingers point, [outwards, up, ahead]; `press`: how the hand is
    before its fingers close on what is there; `along`: which spot of the hand comes there (shares of the way to the knuckles, across towards the thumb, out of the palm); `pole`: where the elbow is; `facing`: the way of the palm, when it is not laid flat; `into`: the way it comes on to it then; `thumb`: ways of a thumb to be tried, the first that lies on it best is taken; `tip`: how far the straight index may be bent at its root: its very end comes to the spot then, `slant` degrees off the way straight in, as near as wrist and root let it."""

    def __init__(self, a, z, bone, spot, way, pole, press=SOFT, along=(.95, 0), facing=None, closes=True, tilts=(0, .12, .25, .40), rolls=(-.5, -.25, 0, .25, .5), wide=.055, into=None, thumb=None, tip=(), slant=0):
        self.a, self.z, self.bone, self.spot, self.way, self.pole, self.press, self.along, self.facing, self.closes, self.tilts, self.rolls, self.wide = a, z, bone, spot, unit(way), np.array(pole, float), press, along, facing, closes, tilts, rolls, wide; self.into, self.thumb, self.tip, self.slant = into, thumb, tip, slant; self.p, self.taps, self.off, self.nearer, self.up = None, [], .055, 0.0, 0.0

    def ridden(self, b, c, i):
        """Where the bone is that it goes with, and how far it is turned from how it stands."""
        return c["bones"][0][i, b.of[self.bone]], c["bones"][1][i, b.of[self.bone]] @ b.world[b.of[self.bone]].T

    def now(self, b, c, s, again=True):
        """Fits the hand to what is there in the middle of its stay."""
        c = c or solve(b, .2, {}); self.c = c = {**c, "bones": bones(b, c)}
        if not again:
            return self
        n = len(c["times"]); i = min(n - 1, int((self.a + self.z) / 2 * FPS)); O, R = self.ridden(b, c, i); k = SIDES[s]; m = np.array([k, 1, 1]); base = b.at(self.bone); points, ways = dressed(b, c, i); far = skin_far(points, ways); sk = grip.skin(b, s); S = c["places"][s + "Arm"][i]; best = None; a = b.knuckle; chest = c["world"][CHEST][i] @ b.world[b.of[CHEST]].T; pole = unit(chest @ (self.pole * m)); aside = unit(chest @ m * [1, 0, 1]); along, thick = forearm(b, s); shown = []
        for x in self.tip or (None,):  # where the end of the index is in the hand, which way it points, and the rest of the hand
            w = grip.flat(self.press).copy(); w[0] = w[0] if x is None else x; q = sk.posed(w); one, end = sk.of("Index"), sk.of("Index3"); d = np.array([np.cos(w[:3].sum()), np.sin(w[:3].sum()), 0]); shown.append((w, q[end][np.argsort(-(q[end] @ d))[:6]].mean(0), d, q[~one & ~sk.of("Index2")][::7]) if self.tip else (w,))
        for number, (spot, out) in enumerate(self.spot(b)):  # the first is the one that is meant, the others are for an arm that does not come there well
            place = O + R @ (spot - base); near = np.linalg.norm(points - place, axis=1); j = np.argsort(near)[:400]; j = j[(near[j] < self.wide) & (ways[j] @ (R @ out) > .3)]; N0 = unit(ways[j].mean(0)) if len(j) > 5 and self.facing is None else unit(R @ (out if self.facing is None else -np.asarray(self.facing) * m)); near = j[:16]; place = place + N0 * (float(np.median((points[near] - place) @ N0)) if self.closes and len(near) > 5 else 0)  # where the clothes are now that the trunk is bent
            for roll in self.rolls:
                f0 = R @ (self.way * m); f0 = unit(f0 - (f0 @ N0) * N0); f0 = turns(N0[None], [roll * k])[0] @ f0
                for tilt in self.tilts:
                    for w, *way in shown:
                        G = frame(f0, -N0); G = turns(np.cross(G[:, 0], G[:, 1])[None], [tilt])[0] @ G; q = place - G @ way[0] if way else place - G @ np.array([a * self.along[0], a * sum(self.along[2:]), -k * a * self.along[1]]) + N0 * (.012 + b.palm(s))  # the fingers lie on it, the heel of the hand stands off
                        askew = (abs(np.degrees(np.arccos(np.clip(-N0 @ G @ way[1], -1, 1))) - self.slant), max(0, .012 - float(far(way[2] @ G.T + q).min()))) if way else (0, 0); uneven = float(np.ptp(far(q + a * np.array([.45, .95, 1.4])[:, None] * G[:, 0]))) if self.closes else 0  # the palm lies there from heel to finger ends
                        for x in (0, .5, 1.0, 1.7, 3.0):  # the elbow farther out where the forearm would lie in the clothes
                            to = unit(pole + x * aside); e = elbow(b, s, S, q, to); fore = unit(q - e); bend = np.degrees(bends(G, fore, k)); heel = 0 if self.into is None or way else max(0, .058 - float(far((q - N0 * (.012 + b.palm(s)))[None])[0])); deep = max(0, float((thick + .005 - far(e + (q - e) * along[:, None])).max())); cost = max(0, np.hypot(bend[0] / 34, bend[1] / 19) - (1.08 if way else .55)) ** 2 * (60 if way else 30) + (roll / .7) ** 2 + (0 if way else ((tilt - (0 if self.into is None else np.mean(self.tilts))) / .5) ** 2) + .25 * x + (deep / .006) ** 2 + .12 * number + (heel / .010) ** 2 + (max(0, (.55 if way else .74) - (S[1] - e[1]) / b.arm[s][0]) / .10) ** 2 + (uneven / .013) ** 2 + (askew[0] / 11) ** 2 + (askew[1] / .003) ** 2  # an upper arm no farther from the trunk than 42 degrees, or 57 for a finger that comes from ahead
                            if best is None or cost < best[0]:
                                best = cost, G, q, tilt, chest.T @ to * m, N0 if self.into is None else unit(R @ (-np.asarray(self.into, float) * m)); bent = w; self.way_of = dict(bend=bend.round(1).tolist(), roll=roll, tilt=tilt, out=x, deep=round(1000 * deep, 1), spot=number, cost=round(cost, 2), askew=round(float(askew[0]), 1), flex=round(float(w[0]), 2))
        _, F, p, tilt, self.at_elbow, N = best; v = bent.copy(); seen = lambda w, h: far((sk.posed(w) + [0, 0, 0]) @ F.T + p + N * h); lay = sk.of("") | sk.of("1")

        def down(w, rows):  # how far it goes along the way in till it lies on it
            lo, hi = -.09, .06
            for _ in range(16):
                q = (lo + hi) / 2; lo, hi = (lo, q) if seen(w, q)[rows].min() > .0007 else (q, hi)
            return hi
        if self.closes:
            v[:12] = np.minimum(v[:12], .05); v[[0, 3, 6, 9]] = -tilt; h = down(v, lay | sk.of("Index2") | sk.of("Middle2") | sk.of("Ring2")); at = p + N * h; world = lambda q: far(q @ F.T + at); v = grip.close(sk, v, world, start=-tilt - .12, most=(.9, .8, .5), pace=(1, .7, .5)); v = thumbed(sk, v, world)
        else:
            at = p + N * down(v, ~sk.of("Thumb") if self.thumb else np.ones(len(sk.points), bool)); world = lambda q: far(q @ F.T + at)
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
                to = unit(pole + x * aside); e = elbow(b, s, S, at, to); fore = unit(at - e); bend = np.degrees(bends(F, fore, k)); deep = max(0, .001 - float(sheer(mine @ (frame(fore, F[:, 1]) @ frame(b1 - b0, b.hand[s][:, 1]).T).T + e).min())); cost = deep / .003 + .6 * x + 20 * max(0, np.hypot(bend[0] / 34, bend[1] / 19) - .95)
                if found is None or cost < found[0]:
                    found = cost, chest.T @ to * m; self.way_of.update(out=x, deep=round(1000 * deep, 1), bend=bend.round(1).tolist())
            self.at_elbow = found[1]
        self.shape = v; d = world(sk.posed(v)); self.told = {f or "palm": round(1000 * float(d[sk.of(f)].min()), 1) for f in ("", *grip.FINGERS, "Thumb")}; self.p, self.F, self.N = R.T @ (at - O), R.T @ F, R.T @ N; return self

    def stays(self, t):
        """How much (0 to 1) the hand is there or about to be."""
        return soft((t - self.a + .45) / .2) * (1 - soft((t - self.z - .2) / .2))

    def there(self, b, c, i, off=0.0):
        O, R = self.ridden(b, c, i); return O + R @ (self.p + self.N * off), R @ self.F

    def key(self, b, c, s, word, off=0.0, second=None, aside=(0, 0, 0)):
        """The arm with the hand where it lies, or so far off it, in the words of a key."""
        c = self.c; k = SIDES[s]; m = np.array([k, 1, 1]); i = min(len(c["times"]) - 1, int((self.a + self.z) / 2 * FPS)); p, F = self.there(b, c, i, off); chest = c["world"][CHEST][i] @ b.world[b.of[CHEST]].T; p = p + chest @ (np.array(aside) * m); S = c["places"][s + "Arm"][i]; e = elbow(b, s, S, p, chest @ (self.at_elbow * m)); f = unit(p - e); own = lambda v: chest.T @ v * m
        return own(unit(e - S)), own(f), own(F[:, 1]), bends(F, f, k)

    def tapped(self, t):
        """How far off it is meant to be as it taps."""
        return sum(h * soft((t - x) / ((y - x) / 2)) * soft((y - t) / ((y - x) / 2)) for x, y, h in self.taps)

    def stands_off(self, b, c, s, t):
        """How much farther from the clothes than meant the hand is, over time, as the whole body ends up."""
        c["bones"] = bones(b, c); r = np.flatnonzero(np.char.startswith(b.strong.astype(str), s + "Hand") & (b.part == "skin")); at = np.arange(int(np.ceil((self.a + .03) * FPS)), int((self.z - .03) * FPS) + 1, 2); d = [float(shell_far(b, c, i, s)(as_posed(b, c, i, r)[0]).min()) - .0008 - self.tapped(t[i]) for i in at]
        return gaussian_filter1d(np.interp(np.arange(len(t)), at, d), 1.5, mode="nearest")

    def kept(self, b, p, F, t, s):
        """The way of the hand with it exactly there while it lies, going with what it lies on."""
        n = len(t); c = self.c; w = soft((t - self.a + .32) / .14) * (1 - soft((t - self.z - .18) / .14)); off = self.off * (1 - soft((t - self.a + .23) / .23) + soft((t - self.z) / .23)); on = np.flatnonzero(w > 0)  # the last of the way straight on to it, and straight off
        for i in on if len(c["times"]) == n else ():
            q, G = self.there(b, c, i, off[i] + self.tapped(t[i]) - (self.nearer + np.zeros(n))[i]); q = q - (self.up + np.zeros((n, 3)))[i]; p[i] = p[i] * (1 - w[i]) + q * w[i]; r = Rotation.from_matrix(F[i]); F[i] = (Rotation.from_rotvec((Rotation.from_matrix(G) * r.inv()).as_rotvec() * w[i]) * r).as_matrix()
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


def sunk(b, c, side, meets=False, loop=False):
    """How deep (metres) an arm is in what is worn, over time: (seconds, depth evened out, the deepest, and how far the upper arm presses on the clothes more than when it hangs). `meets`: the hands are meant to be on each other, which is seen to elsewhere, and with both arms before the chest the pressing counts for no more than 2 cm: a wide shirt never lets go of them."""
    import toon_clear as clear
    P, W = c["bones"] = bones(b, c); at = list(range(0, len(P), 2)); hit = clear.looked(b.worn, P, W, side, at); d = np.array([max([float(r[2].max()) for r in hit.get(i, []) if not (meets and r[0] == "other arm")] or [0.0]) for i in at]); press = np.interp(at, at[::3], [min(pressed(b, c, i, side), .02 if meets else 1) for i in at[::3]])
    return np.array(at) / FPS, evened(maximum_filter1d(np.maximum(d, press), 9, mode="wrap" if loop else "nearest"), 3, loop), float(d.max()), float(press.max())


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
        covers(b); trunk = np.array([n in ("Hips", "Spine", "Spine1", "Spine2") for n in b.sharers]); r = b.covers[(b.shares[b.covers] * trunk[b.shared[b.covers]]).sum(1) > .6 * b.shares[b.covers].sum(1)]; out = unit((b.points[r] - b.at("Spine")) * [1, 0, 1]); r = r[(b.normals[r] * out).sum(1) > .3]; top = r[b.part[r] == "top"]; b.sides = top if len(top) else r  # what is outermost there, and looks out: the fold where a wide sleeve begins looks in and down, and an arm well off it would count as in it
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
        c.setdefault("lifted", {})[s] = go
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


def close_by(b, across, up, off, pole=(.38, -.72, -.55), fingers=(.10, 0)):
    """The arm with the wrist close to the body, in the words of a key: so far to its own side, so high (a share from the hips to the shoulders), so far off the clothes; the elbow out, low and behind. So a hand goes up along the body, led by the elbow, and not out to whoever stands there."""
    low = b.at("Hips")[1]; p = np.array([-across, low + up * (b.high - low), 0]); z = np.arange(b.at("RightArm")[2] + .02, .60, .01); free = -b.inside(np.stack([np.full(len(z), p[0]), np.full(len(z), p[1]), z], 1)) > off; p[2] = z[free.argmax()] if free.any() else .3
    S = b.at("RightArm"); m = np.array([-1, 1, 1]); e = elbow(b, "Right", S, p, np.array(pole) * m); f = unit(p - e) if np.linalg.norm(p - S) < .99 * b.reach else unit(p - S); return (unit(e - S) * m).tolist(), (f * m).tolist(), [-.75, -.15, -.60], fingers


def beside_it(b):
    """The first of the way up and the last of the way down: the wrist beside the hip, the elbow going back."""
    return close_by(b, 1.05 * b.side(b.high - .30, b.high - .15) + .04, .36, .055)


def let_fall():
    """The last of the way down: outside of the hip, the forearm going first and the hand hanging from it. Straight down before the body it went through a wide shirt on slim people."""
    return [.44, -.89, .10], [.42, -.42, .80], [-.66, -.55, .20], (.10, .05)


def go_up():
    """The first of the way up, as `let_fall` is the last of the way down: the hand still hangs from the wrist."""
    return *let_fall()[:3], (.30, .05)


def before_it(b, across=1.0, up=.66):
    """The wrist close before the lower chest."""
    return close_by(b, across * abs(b.at("RightArm")[0]) + .02, up, .055 + .3 * b.belly())


def living(b, s, end, keys):
    """An arm that does nothing, and lives: keys (second, ahead, folded), radians or near them, from how it hangs."""
    u, f, palm, bent = hung(b)[s]; return Arm([(0, HANGS)] + [(t, unit(u + [0, .4 * abs(a), a]).tolist(), unit(f + [-.35 * x, .5 * x, a + x]).tolist(), palm.tolist(), bent.tolist()) for t, a, x in keys] + [(end, HANGS)], [(0, "loose"), (end, "loose")], late=.09, own=.006)


def feel(c, said=None, aside=(), speaks=(), **keys):
    """What the face does (`toon_outing.felt`), with the keys it does not do on both sides by itself, as a face does it (`toon_alive.lively`)."""
    twice = lambda n: n.startswith(("browDown", "mouthFrown", "mouthStretch")) and not n.endswith(tuple(SIDES)); c["face"] = felt(c["times"][-1], **{n + s: v for n, v in keys.items() for s in (SIDES if twice(n) else ("",))}); c["face"] = alive.lively(c, c["body"], c["face"], c["seed"], said, aside, speaks); return c


def fingers(b, many, side="Right", over=True):
    """A hand that shows so many fingers, from the index on, the thumb last: the others lie rolled side by side on the ball of the hand, as in a thumbs-up, their tips on it and not through it, and the thumb lies over them."""
    key = (many, side, over)
    if key not in b.__dict__.setdefault("shows", {}):
        s = grip.skin(b, side); v = gripped(b, "thumb", side).shape.copy(); v[18:27] = v[18:27] * [*[0 if j < many else 1 for j in range(4)], 0, 0, 0, 0, 0]; v[17] = .55 if 2 < many else .9
        for j in range(min(many, 4)):
            v[3 * j:3 * j + 3] = UPRIGHT
        if many == 5:
            v[12:17] = 1.0, .30, -.05, .0, .02
        else:
            v = laid_over(s, v, many) if over else np.concatenate([v[:12], [.75, .70, .25, .10, .15], v[17:]])
        b.shows[key] = v
    return b.shows[key]


def laid_over(s, v, many):
    """The thumb with the pad of its last bone on the folded fingers nearest to the index, or, with none of them folded, on the root of the little one: on the skin and not in it."""
    p, n = s.posed(v, True); up = p[:, 2] * s.sign; palm = s.strong == 0; rest = ~s.of("Thumb") & ~(palm & (up > .45 * up[palm].max())); q, m = p[rest], n[rest]; tree = cKDTree(q); end, first = s.of("Thumb3"), s.of("Thumb2")
    if many < 4:
        on = [f for f in grip.FINGERS[many:many + 2]]; j = np.isin(np.arange(len(p)), np.flatnonzero(np.any([s.of(f + "2") for f in on], 0))) & (n[:, 1] > .55); j &= p[:, 0] > (np.quantile(p[j, 0], .6) if j.any() else 0); goal = p[j].mean(0) if j.any() else p[s.of(on[0] + "2")].mean(0)
    else:
        goal = s.body.knuckle * np.array([.84, 0, -.3 * s.sign]); j = np.linalg.norm((p - goal)[:, [0, 2]], axis=1) < .012; j &= s.strong == 0; goal = p[j][np.argsort(-p[j][:, 1])[:8]].mean(0) if j.any() else goal

    def far(r):
        d, i = tree.query(r, k=5); return np.where(d[:, 0] < .02, np.median(((r[:, None] - q[i]) * m[i]).sum(-1), 1), d[:, 0])

    def cost(x):
        w = v.copy(); w[12:17] = x; r = s.posed(w); a, z = far(r[end]), far(r[first])
        return 6 * np.linalg.norm(r[end].mean(0) - goal) + 60 * max(0, .0004 - a.min()) + 6 * abs(a.min() - .0005) + 40 * max(0, .0004 - z.min()) + .05 * (max(0, -x[3]) + max(0, -x[4]) + max(0, x[3] - .7) + max(0, x[4] - .9)) + .01 * (np.linalg.norm(x[:3]) - 1) ** 2
    best = min((minimize(cost, x, method="Powell", bounds=[(-1.0, .9), (.05, 1.0), (.15, 1.2), (-.05, .8), (-.05, 1.0)], options={"maxiter": 4, "xtol": 4e-3, "ftol": 1e-5}) for x in ((-.3, .7, .7, .3, .4), (.2, .7, .8, .4, .6))), key=lambda r: r.fun); v = v.copy(); v[12:17] = best.x; return v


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


V, MEET = .0, {"Right": .84, "Left": .72}  # the heels of two clapping hands stay a little apart (radians, each); what meets is the one hand, from its knuckles on, and the palm of the other (shares of the way to the knuckles), the fingers laid back so far
BACK = .08


def laid_back(v, much):
    v = v.copy(); v[[0, 3, 6, 9]] -= much; return v


def thumb_back(b, side, v):
    """The thumb of an open hand laid beside it, where it stands out no farther than the palm."""
    sk = grip.skin(b, side); palm = sk.posed(v)[sk.of("")][:, 1].max(); rows = sk.of("Thumb"); ways = [np.concatenate([v[:12], [v[12] + x, v[13] + y, v[14] + z], v[15:]]) for x in (0, .2, .4) for y in (-.3, -.15, 0) for z in (-.4, -.2, 0, .2)]
    return min(ways, key=lambda w: max(0, sk.posed(w)[rows][:, 1].max() - palm + .004) / .002 + np.abs(w[12:15] - v[12:15]).sum())


class Claps:
    """Two hands that meet palm to palm before the chest: `gap`: t -> how far apart (metres) their skins are; from `a` to `z` they go so; at the last of the `beats` they `stay` together so long."""

    def __init__(self, b, middle, axis, ways, gap, a, z, shape, poles, beats, stay=0.0):
        self.stay, self.off = stay, 0.0; self.beats, self.more, self.trim = beats, np.zeros(len(beats)), np.zeros(len(beats))
        self.middle, self.ways, self.gap, self.a, self.z, self.shape, self.poles, self.c = np.asarray(middle, float), ways, gap, a, z, {h: thumb_back(b, h, laid_back(flattened(b, h, shape), BACK)) for h in SIDES}, poles, None; s, l = grip.skin(b, "Right"), grip.skin(b, "Left"); self.hold = {}
        for side, k in SIDES.items():
            F = frame(*ways[side]); self.hold[side] = F, -F @ np.array([b.knuckle * MEET[side], 0, 0])
        (p, n), (q, _) = ((y[0] @ self.hold[h][0].T + self.hold[h][1], y[1] @ self.hold[h][0].T) for x, h in ((s, "Right"), (l, "Left")) for y in [x.posed(self.shape[h], True)]); self.axis = unit(axis); self.away = unit(self.axis * [1, .3, 1]); far = skin_far(p, n); apart = lambda m: far(q + self.axis * m).min(); m = .12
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

    def stays(self, t):
        return soft((t - self.a + .45) / .2) * (1 - soft((t - self.z - .2) / .2))

    def put(self, b, s, t, chest, O):
        F, at = self.hold[s]; k = SIDES[s]; g = np.asarray(self.gap(t), float); g = g + (g - gaussian_filter1d(g, .05 * FPS, mode="nearest")) * (1 - soft((t - self.beats[-1] - .03) / .07)) if len(g) > 1 else g; more = sum(m * np.exp(-.5 * ((t - np.clip(t, x - .06, x + stay + .06)) / .07) ** 2) for x, m, stay in zip(self.beats, self.more, (*[0] * (len(self.beats) - 1), self.stay))); p = self.middle - b.at(CHEST) + at + k * .5 * ((self.touch - more)[:, None] * self.axis + g[:, None] * self.away)  # apart from each other they go to the sides, whichever way the palms look; what `solve` evens out is put on before
        return O + np.einsum("tij,tj->ti", chest, p), chest @ F

    def key(self, b, c, s, word, when):
        chest, O = (np.eye(3)[None], b.at(CHEST)[None]) if c is None else (c["world"][CHEST][:1] @ b.world[b.of[CHEST]].T, c["places"][CHEST][:1]); p, F = self.put(b, s, np.array([when]), np.eye(3)[None], b.at(CHEST)[None]); k = SIDES[s]; m = np.array([k, 1, 1]); S = b.at(s + "Arm"); e = elbow(b, s, S, p[0], np.array(self.poles[s]) * m); f = unit(p[0] - e); return unit(e - S) * m, f * m, F[0][:, 1] * m, bends(F[0], f, k)

    def kept(self, b, p, F, t, s):
        c = self.c
        if c is None:
            return p, F
        w = soft((t - self.a + .16) / .16) * (1 - soft((t - self.z) / .16)); q, G = self.put(b, s, t, c["world"][CHEST] @ b.world[b.of[CHEST]].T, c["places"][CHEST]); r = Rotation.from_matrix(F); go = (Rotation.from_matrix(G) * r.inv()).as_rotvec(); return p + (q - p) * w[:, None], (Rotation.from_rotvec(go * w[:, None]) * r).as_matrix()


# ---- the movements
def wave(b, brief=False, near=False, lean=.06):
    """Hello, or goodbye: sees who it is, smiles, the hand comes up along the body and out beside the head, the elbow low, its palm to the other, the forearm swings wide a few times with the hand trailing after it, less and less, head, shoulders and the other arm with it, and falls. `brief`: a greeting of 3 seconds with half the swings, for who has work to do at once: the hand is down again before it is wanted elsewhere. `near` (and who is brief): for a picture that ends at the shoulders, the elbow by the body and the hand by the head, which swings inwards first and is up sooner."""
    near = near or brief
    less = .9 if brief else 0; end = 3.9 - less; now = lambda keys: [(x if x < 1.45 else x - less, *v) for x, *v in keys if not (brief and 1.45 <= x < 2.34)]; who = asker(b); up = ([.545, -.82, .16], [.26, .95, .14], [.0, .06, 1.0], (-.10, -.04)); aside = ([.52, -.85, .12], [.52, .22, .82], [-.45, .1, .88], (.12, 0))

    if near:  # who greets is seen from near: the elbow stays by the body and the hand by the head
        up = ([.20, -.90, .40], [-lean, .98, .16], [.0, .06, 1.0], (-.06, -.02)); aside = ([.24, -.90, .36], [.16, .50, .84], [-.30, .25, .92], (.10, 0))

    def sway(t):
        a = soft((t - .72) / .25) * (1 - (.68 if brief else .36) * soft((t - 1.15) / 1.3)) * (1 - soft((t - 2.35 + less) / .5)); beat = lambda t: np.sin(2 * np.pi * (1.85 * (t - .76) - .13 * (t - .76) ** 2)); return (-.22 if near else .43) * a * beat(t), (-.42 if near else .50) * a * beat(t - .12)  # less and less, and slower
    drooping = ([.30, -.93, .20], [.22, -.42, .88], [-.66, -.55, .20], (.34, .05)) if near else ([.44, -.89, .10], [.42, -.42, .80], [-.66, -.55, .20], (.34, .05))  # led by the forearm, the hand hanging from it
    arm = Arm(now([(0, HANGS), (.06 if near else .12, HANGS), (.34 if near else .40, *drooping), (.54 if near else .62, *aside), (.80 if near else .90, *up), (1.35, [.18, -.90, .42] if near else [.50, -.84, .22], *up[1:]), (1.85, up[0] if near else [.55, -.82, .14], *up[1:]), (2.50 if brief else 2.55, *up), (2.83 if brief else 2.86, *aside[:3], (.20, 0)), (3.10, *drooping[:3], (.10, 0)), (3.55, HANGS), (3.9, HANGS)]), now([(0, "loose"), (.40, SOFT), (.86, WAVING), (1.3, WAVING), (1.9, EASY), (2.5, WAVING), (3.0, SOFT), (3.6, "loose"), (3.9, "loose")]), sway); beats = [.90 + .294 * j for j in range(3 if brief else 6)]
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, now([(.35, 0, 0), (.95, -.10, .06), (1.6, .07, .12), (2.34, -.03, .08), (3.1, .04, .02)]))}, now([(0, (0, 0, 0)), (.30, ("at", who, 0)), (.75, ("at", who, -.10)), (1.05, (.05, -.10, -.04)), (1.40, ("at", who, .10)), (1.95, (.05, .05, .13)), (2.4, ("at", who, .02)), (3.2, (0, .02, 0)), (3.9, (0, 0, 0))]), weight=now([(0, 0), (.12, 0), (.85, .75), (1.5, .35), (2.2, .8), (3.3, 0), (3.9, 0)]), tilt=[(0, 0), (.6, 0)] + [(x, .030 * (-1) ** j * (1 - .1 * j)) for j, x in enumerate(beats)] + [(3.0 - less, 0), (end, 0)], bend=now([(0, 0), (.3, .01), (.85, -.045), (1.7, .03), (2.4, .01), (3.3, 0), (3.9, 0)]), twist=now([(0, 0), (.2, 0), (.8, .09), (1.5, .03), (2.3, .08), (3.4, 0), (3.9, 0)]), lifted={"Right": [(0, 0), (.4, 0), (.85, .05)] + [(x, .025 + .035 * (-1) ** j) for j, x in enumerate(beats[1:])] + [(3.0 - less, 0), (end, 0)]}, seed=203)
    if near and lean == .06:  # broad clothes hold the elbow off the body, and the hand with it: the forearm leans in as much
        times = np.array(c["times"]); off = (c["places"]["Head"][:, 0] - c["places"]["RightHand"][:, 0])[(times > .8) & (times < 1.6)].max() - .235
        if off > .005:
            return wave(b, brief, near, .06 + min(.40, off / (.9 * np.linalg.norm(b.at("RightHand") - b.at("RightForeArm")))))
    return feel(c, mouthSmile=now([(0, 0), (.25, .05), (.80, 1), (1.5, .92), (2.6, .90), (3.5, .8), (3.9, 0)]), jawOpen=now([(0, 0), (.45, 0), (.95, .24), (1.7, .16), (2.5, .10), (3.2, 0), (3.9, 0)]), browInnerUp=now([(0, 0), (.15, .05), (.38, .7), (.75, .55), (1.4, .2), (2.4, .25), (3.1, 0), (3.9, 0)]), browOuterUp=now([(0, 0), (.15, 0), (.38, 1), (.75, .7), (1.4, .2), (2.4, .3), (3.1, 0), (3.9, 0)]))


def shrug(b):
    """«Tanto faz»: the shoulders go up, the forearms open with the palms to the sky, one after the other, the head goes to the side; a moment of it, a hand turning, and all of it falls."""
    end = 3.0; who = asker(b); top = ([.48, -.87, .02], [.62, .12, .76], [.10, .95, .15], (-.18, -.05)); arms = {}
    for s, late, big in (("Right", 0, 1.0), ("Left", .04, .80)):
        go = lambda x, late=late: x + late * (0 < x < end); arms[s] = Arm([(0, HANGS), (go(.18), HANGS), (go(.72), top[0], [.62, .12 * big, .76], *top[2:]), (go(.95), [.49, -.86, .03], [.68, .20 * big, .72], *top[2:]), (go(1.40), top[0], [.56, .02 + .08 * big, .78], *top[2:]), (go(1.62), top[0], [.60, .07 * big, .76], *top[2:]), (go(2.35), HANGS), (end, HANGS)], [(0, "loose"), (go(.35), "loose"), (go(.80), EASY), (go(1.2), OPEN), (go(1.6), EASY), (go(2.1), "loose"), (end, "loose")], late=.08)
    up = lambda d: [(0, 0), (.16 + d, -.02), (.30 + d, 0), (.76 + d, .56), (1.10 + d, .48), (1.35 + d, .52), (1.90 + d, -.03), (2.2 + d, 0), (end, 0)]
    c = act(b, end, arms, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.75, ("at", who, .22)), (1.10, (.02, -.02, .20)), (1.45, (-.06, .03, .22)), (2.2, (0, .02, .02)), (end, (0, 0, 0))], weight=[(0, 0), (.2, 0), (.9, .35), (1.5, .55), (2.5, 0), (end, 0)], bend=[(0, 0), (.2, .01), (.8, -.035), (1.4, -.015), (2.1, .012), (2.6, 0), (end, 0)], twist=[(0, 0), (.8, -.03), (1.5, .05), (2.4, 0), (end, 0)], lifted={"Right": up(0), "Left": up(.02)}, seed=205)
    return feel(c, browInnerUp=[(0, 0), (.3, 0), (.75, .7), (1.5, .6), (2.2, 0), (end, 0)], browOuterUp=[(0, 0), (.3, 0), (.75, .6), (1.5, .5), (2.2, 0), (end, 0)], mouthFrown=[(0, 0), (.4, 0), (.85, .45), (1.5, .40), (2.1, 0), (end, 0)])


def yes(b):
    """Yes: the chin comes up a little and goes well down, neck, chest and shoulders with it, up again beyond where it was, a smaller nod after it, and a last hint of one."""
    end = 2.7; who = asker(b)
    c = act(b, end, {s: living(b, s, end, [(.25, -.03, .02), (.62, .11, .10 + d), (1.05, -.02, .04), (1.45, .08, .08 + d), (1.9, 0, .02)]) for s, d in (("Right", .03), ("Left", 0))}, [(0, (0, 0, 0)), (.20, (.02, -.12, 0)), (.53, (.02, .42, .04)), (.92, (.02, -.13, .05)), (1.26, (.02, .34, .04)), (1.62, (.01, -.06, .02)), (1.92, (.01, .16, .01)), (2.3, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.22, -.035), (.60, .11), (.98, -.02), (1.34, .08), (1.70, -.005), (2.0, .025), (2.4, 0), (end, 0)], lifted={s: [(0, 0), (.22, .05), (.60, -.04), (1.0, .04), (1.36, -.03), (1.8, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (.6, .4), (1.5, .15), (2.4, 0), (end, 0)], seed=207)
    return feel(c, mouthSmile=[(0, 0), (.15, 0), (.6, .50), (1.7, .55), (2.3, .2), (end, 0)], cheekSquint=[(0, 0), (.4, 0), (.9, .25), (1.7, .25), (2.3, 0), (end, 0)], browInnerUp=[(0, 0), (.1, 0), (.35, .6), (1.6, .5), (2.3, 0), (end, 0)], browOuterUp=[(0, 0), (.1, 0), (.35, .45), (1.6, .35), (2.3, 0), (end, 0)])


def no(b):
    """No: the head well to one side, the other, and again, the chin a little down, chest and shoulders against it, the arms swinging a little after, the weight off the other."""
    end = 3.1; d = .06
    c = act(b, end, {s: living(b, s, end, [(.42, k * .06, .06), (.90, -k * .08, .10), (1.36, k * .08, .10), (1.80, -k * .06, .08), (2.25, k * .02, .03)]) for s, k in SIDES.items()}, [(0, (0, 0, 0)), (.12, (0, .02, 0)), (.42, (.60, d, .05)), (.86, (-.62, d, -.05)), (1.30, (.60, d, .04)), (1.74, (-.52, d, -.03)), (2.14, (.24, .05, .01)), (2.48, (-.05, .02, 0)), (2.8, (0, 0, 0)), (end, (0, 0, 0))], twist=[(0, 0), (.14, 0), (.48, -.12), (.92, .13), (1.36, -.12), (1.80, .10), (2.18, -.05), (2.6, 0), (end, 0)], lifted={s: [(0, 0), (.5, .10), (1.7, .08), (2.4, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (.6, -.45), (1.8, -.35), (2.7, 0), (end, 0)], bend=[(0, 0), (.4, -.03), (1.6, -.025), (2.6, 0), (end, 0)], seed=209)
    return feel(c, mouthPress=[(0, 0), (.4, .5), (1.8, .45), (2.6, 0), (end, 0)], mouthFrown=[(0, 0), (.4, .55), (1.8, .55), (2.6, 0), (end, 0)], browDown=[(0, 0), (.4, .45), (1.8, .40), (2.6, 0), (end, 0)], browInnerUp=[(0, 0), (.4, .20), (1.8, .20), (2.6, 0), (end, 0)])


def angry(b):
    """Enough: both hands come up before the body and close, the fists beat down twice and the whole trunk with them, the head thrust at the other, and they are flung down and stay closed until it has passed."""
    end = 3.4; who = asker(b); fist = ((1.3, 1.5, .8),) * 4 + ((.3, .8, .75), (.3, .4), .6); up = ([.46, -.86, .10], [.06, .52, .85], [-.95, .10, .20], (0, .05)); down = ([.50, -.84, .16], [.10, -.20, .97], [-.95, -.10, .10], (.04, -.18)); flung = ([.40, -.90, -.14], [.30, -.94, .10], [-.90, .0, -.30], (.05, 0)); arms = {}
    for s, late, big in (("Right", 0, 1.0), ("Left", .03, .8)):
        high = (up[0], unit(np.array(up[1]) * [1, big, 1]), *up[2:]); go = lambda x, late=late: x + late
        arms[s] = Arm([(0, HANGS), (go(.15), HANGS), (go(.40), *beside_it(b)), (go(.68), *high), (go(.86), *down), (go(1.16), *high), (go(1.34), *down), (go(1.60), *down), (go(1.95), *flung), (go(2.40), *flung), (go(2.95), HANGS), (end, HANGS)], [(0, "loose"), (go(.25), "loose"), (go(.62), fist), (go(2.35), fist), (go(2.90), "loose"), (end, "loose")], late=.03)
    beat = [(0, 0), (.25, 0), (.66, .34), (.88, -.02), (1.14, .30), (1.36, -.03), (1.95, .06), (2.6, 0), (end, 0)]
    c = act(b, end, arms, [(0, (0, 0, 0)), (.20, ("at", who, 0)), (.66, ("at", who, .03)), (.90, (.02, .22, .03)), (1.14, ("at", who, -.02)), (1.38, (-.02, .24, -.03)), (1.70, ("at", who, 0)), (2.05, (.16, .05, .0)), (2.30, (-.14, .05, .0)), (2.60, ("at", who, 0)), (3.1, (0, .02, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.25, 0), (.66, -.03), (.90, .11), (1.14, .03), (1.38, .13), (1.75, .07), (2.3, .05), (2.9, 0), (end, 0)], twist=[(0, 0), (.66, .04), (.90, -.03), (1.14, .03), (1.38, -.04), (2.3, 0), (end, 0)], lifted={s: beat for s in SIDES}, weight=[(0, 0), (.6, .3), (1.3, .5), (2.2, .2), (2.9, 0), (end, 0)], seed=235)
    hold = lambda much: [(0, 0), (.20, 0), (.60, much), (2.30, much), (3.0, .2 * much), (end, 0)]
    return feel(c, browDown=hold(.85), noseSneer=hold(.40), eyeSquint=hold(.35), mouthFrown=[(0, 0), (.08, 0), (.42, .62), (2.30, .62), (3.0, .12), (end, 0)], mouthPress=[(0, 0), (.25, 0), (.6, .5), (1.6, .2), (2.0, .6), (2.5, .5), (3.1, 0), (end, 0)], jawOpen=[(0, 0), (.70, .02), (.90, .28), (1.10, .05), (1.36, .30), (1.65, .05), (1.9, 0), (end, 0)])


def breastbone(b):
    """How high the flat of the chest is over the bust, if there is one: as high as the armpits, and where the clothes lean back already."""
    size = b.reach / .46; x = .55 * abs(b.at("RightArm")[0]); y = np.arange(b.high - .20, b.high + .002, .006); deep = gaussian_filter1d(np.mean([[spot_on(b, k * x, h)[0][2] for h in y] for k in (-1, 1)], 0), 1); top = y[np.flatnonzero(deep > deep[y > b.high - .11].max() - .004)[-1]] if deep[y > b.high - .11].max() > deep[y > b.high - .16].min() + .008 else 0; return float(np.clip(max(b.high - .085 * size, top + .02), None, b.high - .01))


def thanks(b):
    """Thanks: the hand comes up along the body to the heart and stays there while the head bows, presses a little, the eyes come back up, the hand goes."""
    end = 3.9; who = asker(b); y = breastbone(b); flat_ = (*OPEN[:6], .95)
    heart = Lies(.95, 2.75, CHEST, lambda b: [spot_on(b, x, h) for h in (y, y + .02, y - .02) for x in (.045, .025, .0)], [-.84, .50, .1], [.30, -.94, .05], press=flat_, rolls=(-.25, 0, .25, .5, .75))
    heart.taps = [(1.0, 1.95, .002)]  # the cloth swells under the hand in the bow
    arm = Arm([(0, HANGS), (.12, HANGS), (.40, *go_up()), (.60, *before_it(b, 1.35, .68)), (.77, "lies", .05), (.95, "lies"), (2.75, "lies"), (2.97, "lies", .045), (3.18, *before_it(b, 1.25, .66)), (3.38, *let_fall()), (3.72, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (.70, EASY), (.88, "lies"), (2.75, "lies"), (3.0, EASY), (3.45, "loose"), (end, "loose")], lies=heart)
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (.95, -.05, .05), (1.55, .12, .10), (2.4, .02, .08), (3.1, -.02, .02)])}, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.90, ("at", who, .05)), (1.45, (.02, .36, .08)), (1.75, (.02, .34, .09)), (2.30, ("at", who, .10)), (2.75, ("at", who, .03)), (3.2, (0, .02, .01)), (end, (0, 0, 0))], bend=[(0, 0), (.6, -.02), (1.45, .16), (1.75, .15), (2.4, .00), (3.2, 0), (end, 0)], twist=[(0, 0), (.9, .05), (2.2, .02), (3.2, 0), (end, 0)], weight=[(0, 0), (1.0, .5), (2.5, .2), (3.4, 0), (end, 0)], lifted={"Right": [(0, 0), (.9, 0), (1.45, .07), (2.1, .0), (end, 0)], "Left": [(0, 0), (.9, 0), (1.45, .07), (2.1, .0), (end, 0)]}, seed=211); c["lies"] = heart.told
    return feel(c, mouthSmile=[(0, 0), (.4, .05), (.95, .50), (1.7, .40), (2.3, .65), (3.1, .3), (end, 0)], cheekSquint=[(0, 0), (.6, 0), (1.2, .35), (2.6, .35), (3.2, 0), (end, 0)], browInnerUp=[(0, 0), (.3, 0), (.85, .65), (2.6, .55), (3.3, 0), (end, 0)], eyeBlink=[(0, 0), (1.10, 0), (1.45, .75), (1.70, .75), (2.0, 0), (end, 0)])


UPRIGHT = (.03, .06, .03)


def count(b):
    """One to five on the fingers of one hand, held beside the face for the other to see, each with a beat of the hand, the head and the chest, the hand going a little further along with every number."""
    first, each = .85, .80; end = first + 5 * each + 1.75; who = asker(b); shown = lambda n: fingers(b, n); at = lambda j, dip=0.0: ([.34 + .05 * j, -.84 - .02 * dip, .40 - .03 * j], [.06 + .07 * j, .93 - .16 * dip, .30 + .30 * dip], [.10 - .05 * j, -.05, 1.0], (-.12 + .24 * dip, 0))
    keys, shapes = [(0, HANGS), (.12, HANGS), (.38, *beside_it(b)), (.60, *before_it(b, .9, .72)), (.84, *at(0))], [(0, "loose"), (.22, "loose"), (.58, shown(0))]; look = [(0, (0, 0, 0)), (.30, ("at", who, 0)), (.74, (.0, .02, .03))]; bow, turn_ = [(0, 0), (.74, -.01)], [(0, 0), (.8, .07)]
    for j in range(5):
        t = first + j * each; k = (-1) ** j; shapes += [(t - .04, shown(j)), (t + .18, shown(j + 1))]; look += [(t + .06, ("at", who, .03 * k)), (t + .24, (.03 * k, .15, .07 * k)), (t + .56, ("at", who, .03 * k))]; bow += [(t + .04, -.02), (t + .26, .045), (t + .60, .0)]; turn_ += [(t + .30, .07 - .035 * j)]
        keys += [(t + .02, *at(j, -.25)), (t + .22, *at(j + .5, 1)), (t + .50, *at(j + 1))]
    z = first + 5 * each + .30; keys += [(z + .12, *at(5)), (z + .40, *before_it(b, 1.0, .70)), (z + .62, *beside_it(b)), (z + 1.05, HANGS), (end, HANGS)]; shapes += [(z + .10, shown(5)), (z + .50, SOFT), (z + 1.0, "loose"), (end, "loose")]
    c = act(b, end, {"Right": Arm(keys, shapes, late=.02), "Left": living(b, "Left", end, [(.8, -.04, .05)] + [(first + j * each + .3, .05 * (-1) ** j, .08 + .02 * j) for j in range(5)] + [(z + .5, 0, .02)])}, look + [(z + .7, (0, .03, 0)), (end, (0, 0, 0))], weight=[(0, 0), (.9, .6), (first + 2 * each, .1), (z - .5, -.6), (z + .9, 0), (end, 0)], twist=turn_ + [(z + .9, 0), (end, 0)], bend=bow + [(z + .9, 0), (end, 0)], seed=213)
    return feel(c, jawOpen=[(0, 0)] + [(first + j * each + d, h) for j in range(5) for d, h in ((.02, .02), (.20, .30), (.42, .04))] + [(z, 0), (end, 0)], browInnerUp=[(0, 0), (.4, .3), (z, .35), (z + .7, 0), (end, 0)], mouthSmile=[(0, 0), (.5, .1), (z - .4, .25), (z, .5), (z + 1.0, 0), (end, 0)])


def chin(b):
    """The front of the chin: the farthest skin below the lips."""
    p = b.points[(b.part == "skin") & (b.strong == "Head") & (abs(b.points[:, 0]) < .012) & (b.points[:, 1] < b.mouth[1] - .018) & (b.points[:, 1] > b.mouth[1] - .07)]
    return p[p[:, 2].argmax()] if len(p) else b.mouth - [0, .035, .01]


def think(b):
    """Let me think: the chin goes into the hand, on the bent index, the thumb beside it; the weight to one leg, the eyes up and aside, then to the other side, the brows up, the index taps; then the eyes come back with the answer, and the hand goes."""
    end = 5.0; who = asker(b); at = chin(b); fist = grip.flat(fingers(b, 0)); hold = grip.flat(((.85, .95, .45), (0, 0, 0), (0, 0, 0), (0, 0, 0), (.45, .80, .30), (.10, .20), .8)).copy(); hold[3:12] = fist[3:12] * .93; hold[19:22] = fist[19:22]
    touch = Lies(1.30, 3.15, "Head", lambda b: [(at + [0, -.007, 0], np.array([0, -.15, 1.0]))], [-.45, .85, .15], [.30, -.95, .25], press=hold, along=(1.20, .30, .35), facing=[-.60, -.30, -.75], into=[-.10, .12, -1.0], closes=False, tilts=(-.3, -.1, .1, .3), rolls=(-.6, -.3, 0, .3), thumb=[(x, y, z) for x in (.2, .6) for y in (.5, .8) for z in (.2, .5)])
    arm = Arm([(0, HANGS), (.15, HANGS), (.52, *go_up()), (.82, *before_it(b, .75, .80)), (1.06, "lies", .045), (1.30, "lies"), (3.15, "lies"), (3.36, "lies", .04), (3.60, *before_it(b, .75, .78)), (3.86, *let_fall()), (4.40, HANGS), (end, HANGS)], [(0, "loose"), (.52, SOFT), (1.0, "lies"), (3.3, "lies"), (3.75, SOFT), (4.3, "loose"), (end, "loose")], lies=touch, sway=None)
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (1.15, -.09, .12), (1.9, .02, .22), (2.6, -.05, .16), (3.3, .04, .10), (4.0, .02, .02)])}, [(0, (0, 0, 0)), (.30, (.03, .04, 0)), (1.02, (.24, -.08, .08)), (1.55, (.38, -.17, .12)), (2.05, (.20, -.12, .05)), (2.55, (.02, -.17, -.06)), (3.05, (.06, -.09, -.07)), (3.50, ("at", who, -.02)), (3.80, (0, .14, -.02)), (4.10, ("at", who, 0)), (4.5, (0, 0, 0)), (end, (0, 0, 0))], weight=[(0, 0), (.25, 0), (1.15, 1.0), (1.9, .75), (2.7, .2), (3.4, .3), (4.3, 0), (end, 0)], bend=[(0, 0), (1.05, .04), (1.7, .0), (2.6, .05), (3.3, .03), (4.1, 0), (end, 0)], twist=[(0, 0), (1.05, .06), (1.7, .10), (2.6, -.06), (3.3, 0), (4.1, 0), (end, 0)], seed=215); c["lies"] = touch.told
    return feel(c, browInnerUp=[(0, 0), (.5, .1), (1.1, .65), (1.9, .60), (2.5, .75), (3.1, .55), (3.5, .7), (4.1, .3), (4.6, 0), (end, 0)], browOuterUp=[(0, 0), (.5, 0), (1.1, .45), (1.9, .30), (2.5, .50), (3.1, .30), (3.5, .6), (4.1, .2), (4.6, 0), (end, 0)], eyeSquint=[(0, 0), (.8, 0), (1.4, .2), (2.9, .2), (3.3, 0), (end, 0)], mouthPucker=[(0, 0), (1.2, 0), (1.7, .30), (2.2, .10), (2.7, .30), (3.1, 0), (end, 0)], mouthSmile=[(0, 0), (3.2, 0), (3.6, .55), (4.3, .3), (end, 0)])


def think_led(b):
    """Let me think, for a game that turns the head itself: the clip hardly does, and the hand is under the chin of a head held upright. Otherwise as `think`, with an idea at the end that gets a finger: the chin goes into the hand, on the bent index, the thumb beside it; the weight to one leg, the eyes up and aside, then to the other side, the brows together, the index taps; then the eyes come back with the answer, and the hand goes."""
    end = 6.0; who = asker(b); at = chin(b) - [0, .035, .004]; idea = [.36, -.88, .30], [.20, .80, .56], [-.45, .05, .90], (.02, 0); one = fingers(b, 1); fist = grip.flat(fingers(b, 0)); hold = grip.flat(((.85, .95, .45), (0, 0, 0), (0, 0, 0), (0, 0, 0), (.45, .80, .30), (.10, .20), .8)).copy(); hold[3:12] = fist[3:12] * .93; hold[19:22] = fist[19:22]

    def tapping(t):  # the index leaves the chin and comes back to it, twice and once more; the others take hold anew
        out = np.zeros((len(t), 27)); lift = sum(h * np.exp(-.5 * ((t - x) / .070) ** 2) for x, h in ((1.84, 1), (2.16, .8), (2.84, .9))); out[:, :3] = lift[:, None] * [.34, .24, .08]; grasp = soft((t - 2.35) / .15) * (1 - soft((t - 2.95) / .25))
        for g, x in ((1, .12), (2, .20), (3, .28)):
            out[:, 3 * g:3 * g + 2] = -x * grasp[:, None] * [1, .8]
        return out
    touch = Lies(1.30, 3.15, "Head", lambda b: [(at + [0, -.007, 0], np.array([0, -.15, 1.0]))], [-.45, .85, .15], [.30, -.95, .25], press=hold, along=(1.20, .30, .35), facing=[-.60, -.30, -.75], into=[-.10, .12, -1.0], closes=False, tilts=(-.3, -.1, .1, .3), rolls=(-.6, -.3, 0, .3), thumb=[(x, y, z) for x in (.2, .6) for y in (.5, .8) for z in (.2, .5)])
    arm = Arm([(0, HANGS), (.15, HANGS), (.52, *go_up()), (.82, *before_it(b, .95, .78)), (1.06, "lies", .045), (1.30, "lies"), (3.15, "lies"), (3.34, "lies", .04), (3.62, *idea), (3.78, idea[0], [.24, .70, .66], idea[2], (.16, 0)), (3.98, *idea), (4.38, idea[0], [.26, .74, .60], idea[2], (.06, 0)), (4.68, [.50, -.84, .18], [.40, .10, .90], [-.70, -.05, .55], (.18, 0)), (4.96, *let_fall()), (5.50, HANGS), (end, HANGS)], [(0, "loose"), (.52, SOFT), (1.0, "lies"), (3.22, "lies"), (3.46, one), (4.34, one), (4.68, SOFT), (5.3, "loose"), (end, "loose")], lies=touch, sway=None, does=tapping)
    look = [(0, (0, 0, 0)), (.30, (.03, .04, 0)), (1.02, (.24, -.10, .07)), (1.38, (.30, -.05, .11)), (1.70, (.38, -.15, .12)), (2.05, (.20, -.12, .05)), (2.55, (.02, -.17, -.06)), (3.05, (.06, -.09, -.07)), (3.42, (.02, -.13, -.02)), (3.78, (0, .15, -.02)), (4.15, ("at", who, .07)), (4.7, ("at", who, .05)), (5.4, (0, 0, .01)), (end, (0, 0, 0))]
    look = [(t, ("at", who, 0) if v[0] == "at" else tuple(.25 * x for x in v)) for t, v in look]
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (1.15, -.09, .12), (1.9, .02, .22), (2.6, -.05, .16), (3.3, .04, .10), (4.0, .02, .02)])}, look, weight=[(0, 0), (.25, 0), (1.15, 1.0), (1.9, .75), (2.7, .2), (3.4, .3), (4.8, 0), (end, 0)], bend=[(0, 0), (1.05, .04), (1.7, .0), (2.6, .05), (3.3, .03), (4.1, 0), (end, 0)], twist=[(0, 0), (1.05, .06), (1.7, .10), (2.6, -.06), (3.3, 0), (4.1, 0), (end, 0)], seed=215); c["lies"] = touch.told
    return feel(c, aside=[(.50, 1.95, (.46, .34)), (2.02, 3.15, (-.34, .36))], browDown=[(0, 0), (.5, 0), (1.1, .35), (2.4, .45), (3.1, .15), (3.5, 0), (end, 0)], browInnerUp=[(0, 0), (3.12, 0), (3.34, .8), (3.9, .5), (4.9, 0), (end, 0)], browOuterUp=[(0, 0), (3.12, 0), (3.34, 1), (3.9, .6), (4.9, 0), (end, 0)], jawOpen=[(0, 0), (3.2, 0), (3.5, .24), (4.0, .18), (4.7, 0), (end, 0)], eyeSquint=[(0, 0), (.8, 0), (1.4, .4), (2.9, .35), (3.3, 0), (end, 0)], mouthPucker=[(0, 0), (1.2, 0), (1.7, .30), (2.2, .10), (2.7, .30), (3.1, 0), (end, 0)], mouthSmile=[(0, 0), (3.25, 0), (3.85, .95), (4.7, .8), (5.2, .5), (end, 0)])


def girth(b):
    """How far the clothes of the trunk reach from the line up through it, all the way round and at every height: (heights, metres (height, angle from ahead by 6 degrees)); a loose shirt told by its outside, whatever lies under it."""
    if "girth" not in b.__dict__:
        r = covers(b); p = b.points[r][b.strong[r] != "Head"]; y = np.arange(b.at("Hips")[1] - .06, b.high + .05, .012); angle, far = np.degrees(np.arctan2(p[:, 0], p[:, 2])) % 360, np.hypot(p[:, 0], p[:, 2]); out = np.zeros((len(y), 60))
        for i, h in enumerate(y):
            near = abs(p[:, 1] - h) < .014; np.maximum.at(out[i], (np.round(angle[near] / 6).astype(int)) % 60, far[near])
        out = maximum_filter1d(np.maximum(out, out[:, ::-1][:, np.arange(-1, 59)]), 3, axis=1, mode="wrap"); b.girth = y, gaussian_filter1d(gaussian_filter1d(maximum_filter1d(out, 3, axis=0), 1, axis=1, mode="wrap"), 1, axis=0)
    return b.girth


def in_girth(b, q):
    """How deep places are within that (metres, below nought: outside)."""
    y, out = girth(b); i = np.clip((q[..., 1] - y[0]) / (y[1] - y[0]), 0, len(y) - 1.001); a = (np.degrees(np.arctan2(q[..., 0], q[..., 2])) / 6) % 60; i0, a0 = i.astype(int), a.astype(int); u, v = i - i0, a - a0; at = lambda m, n: out[m, n % 60]
    return (1 - u) * ((1 - v) * at(i0, a0) + v * at(i0, a0 + 1)) + u * ((1 - v) * at(i0 + 1, a0) + v * at(i0 + 1, a0 + 1)) - np.hypot(q[..., 0], q[..., 2])


BENT, SIDEWAYS, OPENS = 38, 14.0, 40.0  # how far the wrists of two clapping hands bend back and sideways, and from where on the game presses two lifted upper arms down again (degrees)


def palms_met(b):
    """Where two palms meet best before the chest of this body, and how: (the middle between them, the way from the right hand to the left, {side: ways of fingers and palm}, {side: way of the elbow}). Weighed: wrists bent no more than wrists like, elbows low and out of the clothes, the palms upright rather than
    one over the other, all of it near the middle. Short arms that go round a broad chest come in from the sides: there the one hand turns a little down and the other up, and their fingers cross."""
    S2 = b.at("RightArm")[2]; best = None; lift = np.radians(np.arange(-40, 81, 5)); out = np.radians(np.arange(-20, 91, 5)); up_, low_ = np.array([.5, .75, 1]), np.array([.2, .4, .6, .8, 1]); size = b.reach / .46

    def one(s, middle, axis):
        k = SIDES[s]; S = b.at(s + "Arm"); up, fore = b.arm[s]; u = unit(UP - axis[1] * axis); v = np.cross(u, axis); v = v * np.sign(v[2]); d0 = np.sin(lift)[:, None] * u + np.cos(lift)[:, None] * v; d, P = np.cos(V) * d0 - k * np.sin(V) * axis, -k * np.cos(V) * axis - np.sin(V) * d0; w = middle - d * b.knuckle * MEET[s] + k * .012 * axis; D = w - S; far = np.linalg.norm(D, axis=1); D = unit(D); x = (up ** 2 + far ** 2 - fore ** 2) / (2 * up * far); ok = (far < .97 * b.reach) & (abs(x) < 1); x = np.clip(x, -1, 1)
        low = unit([0, -1.0, 0] + D[:, 1:2] * D); side = np.cross(low, D); side = side * np.where(side[:, :1] * k < 0, -1, 1); pole = np.cos(out)[:, None, None] * low + np.sin(out)[:, None, None] * side; e = S + D * (up * x)[:, None] + pole * (up * np.sqrt(1 - x ** 2))[:, None]; f, a = unit(w - e), unit(e - S)
        bent, aside = np.degrees(np.arctan2(-(f * P).sum(-1), (f * d).sum(-1))), np.degrees(np.arctan2((f * np.cross(d, P)).sum(-1), (f * d).sum(-1))); open_ = np.degrees(np.arccos(np.clip(-a[..., 1], -1, 1))); at, thick = forearm(b, s); hangs = S + unit(hung(b)[s][0] * [k, 1, 1]) * up * up_[:, None]
        deep = np.concatenate([in_girth(b, np.stack([S + (e - S) * q for q in up_], -2)) - np.maximum(-.026, in_girth(b, hangs)), in_girth(b, np.stack([e + (w - e) * q for q in low_], -2)) + np.interp(low_, at, thick) * .9], -1); deep = np.maximum(0, deep).max(-1)  # an arm lies on a loose shirt, and presses it a little
        cost = (np.maximum(0, np.hypot(bent / BENT, aside / SIDEWAYS) - .9) / .07) ** 2 + (np.maximum(0, open_ - OPENS) / 6) ** 2 + (np.maximum(0, deep - .008) / .006) ** 2 + ((d[:, 1] - .35) / .30) ** 2 + (np.minimum(0, f[..., 1] + .05) / .15) ** 2 + np.where(ok, 0, 1e6); i = np.unravel_index(cost.argmin(), cost.shape); return cost[i], d[i[1]], P[i[1]], pole[i], open_[i], np.degrees(lift[i[1]]), bent[i], aside[i], deep[i]
    for x in (0, .035):
        for y in (.0, -.03, -.06, -.09, -.12, -.15, -.18, -.21):
            for z in (.42, .50, .58, .66, .74, .82, .90, .98):
                m = np.array([x, y + 0, 0]) * size + [0, b.high, S2 + z * b.reach]; near = (max(0, b.front(m[1]) + .035 - m[2]) / .01) ** 2 + (x / .06) ** 2 + ((y + .07) / .06) ** 2
                for tip in np.radians([0, 15, 30, 40, 50, 60]) if near < 9 else ():
                    for yaw in np.radians([-15, 0, 15]):
                        axis = np.array([np.cos(tip) * np.cos(yaw), -np.sin(tip), np.cos(tip) * np.sin(yaw)]); right, left = one("Right", m, axis), one("Left", m, axis); cost = near + right[0] + left[0] + (np.degrees(tip) / 13) ** 2 + (np.degrees(yaw) / 15) ** 2 + (max(0, abs(right[5] - left[5]) - 20) / 20) ** 2
                        if best is None or cost < best[0]:
                            best = cost, m, axis, {"Right": (right[1], right[2]), "Left": (left[1], left[2])}, {"Right": right[3] * [-1, 1, 1], "Left": left[3]}; b.met = [round(float(q), 3) for x_ in (right, left) for q in x_[4:]] + [round(float(np.degrees(tip))), round(float(np.degrees(yaw)))], round(float(cost), 1)
    return best[1:]


def clap(b):
    """Applause: the hands come up before the chest, a pair, clap six times, palm on palm, both going and coming, head and chest with the beat, and part well between; the last time they stay together a moment, and go down."""
    flat_ = ((.06, .10, .06), (.06, .10, .06), (.07, .11, .07), (.09, .13, .08), (.75, .62, -.22), (.0, .02), .95); beat, first, many = 14 / FPS, 29 / FPS, 6; last = first + (many - 1) * beat; end = last + 2.0; who = asker(b); middle, axis, ways, poles = palms_met(b); size = b.reach / .46

    def gap(t):
        u = (np.asarray(t, float) - first) / beat; r = np.abs(u - np.clip(np.round(u), 0, many - 1)) * 2; r = np.where(u > many - 1, np.maximum(0, r - 1.1), r); wide = size * np.interp(u, [-1, 0, many - 2.5, many - 1, many], [.24, .22, .20, .16, .15]); r = np.clip((r - .34) / .66, 0, 1); return wide * (1 - (1 - r) ** 2) ** .9
    off = last + .50; meet = Claps(b, middle, axis, ways, gap, first - .17, off, flat_, poles, [first + beat * j for j in range(many)], .22); arms = {}
    for s in ("Right", "Left"):
        arms[s] = Arm([(0, HANGS), (.12, HANGS), (.40, *beside_it(b)), (first - .17, "lies", first - .17), (off, "lies", off), (off + .30, *before_it(b, 1.1, .60)), (off + .54, *beside_it(b)), (off + 1.12, HANGS), (end, HANGS)], [(0, "loose"), (.30, SOFT), (first - .20, meet.shape[s]), (off, meet.shape[s]), (off + .4, SOFT), (off + .95, "loose"), (end, "loose")], lies=meet, late=0.0)
    on = [first + beat * j for j in range(many)]; nods = [(x + d, (.05 * (-1) ** (j // 2), .03 + .085 * h, .07 * (-1) ** (j // 2))) for j, x in enumerate(on) for d, h in ((.02, 1), (.21, -.7))]
    c = act(b, end, arms, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.70, ("at", who, .03)), *nods, (last + .6, ("at", who, .05)), (last + 1.2, (0, .02, 0)), (end, (0, 0, 0))], weight=[(0, 0), (first, .7), (first + 2 * beat, .2), (last - .4, -.6), (last + .9, 0), (end, 0)], bend=[(0, 0), (.6, -.03)] + [(x + d, h) for x in on for d, h in ((-.02, .085), (.21, -.035 if x < last else .05))] + [(last + .9, 0), (end, 0)], twist=[(0, 0), (first, .04), (first + 2.5 * beat, -.04), (last, .04), (last + .9, 0), (end, 0)], rounds=12, seed=217)
    return feel(c, mouthSmile=[(0, 0), (.3, .1), (.9, .75), (last + .4, .75), (last + 1.3, .3), (end, 0)], cheekSquint=[(0, 0), (.5, 0), (1.0, .45), (last + .3, .45), (last + 1.1, 0), (end, 0)], browInnerUp=[(0, 0), (.3, .2), (.9, .55), (last + .4, .45), (last + 1.2, 0), (end, 0)], browOuterUp=[(0, 0), (.3, 0), (.9, .45), (last + .4, .35), (last + 1.2, 0), (end, 0)], jawOpen=[(0, 0), (.8, .04), (1.6, .14), (last, .10), (last + .8, 0), (end, 0)])


def hold_belly(b):
    """The stomach aches: both hands go to the belly, one after the other, the trunk bends well over them, a cramp, it lets go a little, another to the other side, a look up for help, and lets go."""
    end = 5.2; who = asker(b); low, high = b.at("Hips")[1], b.high; y = lambda x: low + x * (high - low); round_ = np.arange(.18, .31, .02); belly = float(round_[np.argmax([spot_on(b, .045, y(h))[0][2] + spot_on(b, -.045, y(h))[0][2] for h in round_])]); close_ = (*SOFT[:6], .95)
    one = Lies(1.00, 3.85, "Spine", lambda b: [spot_on(b, x, y(h)) for h in (belly + .03, belly + .06, belly) for x in (-.053, -.068)], [-.82, -.50, .1], [.25, -.80, -.55], press=close_, rolls=(-.25, 0, .25, .5, .75)); two = Lies(1.16, 3.72, "Spine", lambda b: [spot_on(b, x, y(h)) for h in (belly - .05, belly - .02, belly - .08) for x in (.053, .068)], [-.82, -.50, .1], [.25, -.80, -.55], press=close_, rolls=(-.25, 0, .25, .5, .75)); arms = {}
    for s, lies in (("Right", one), ("Left", two)):
        a, z = lies.a, lies.z; arms[s] = Arm([(0, HANGS), (a - .88, HANGS), (a - .48, *go_up()), (a - .20, "lies", .04), (a, "lies"), (z, "lies"), (z + .24, "lies", .08), (z + .42, "lies", .12, None, (.05, 0, .01)), (z + .68, *let_fall()), (z + 1.12, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (a - .05, "lies"), (z, "lies"), (z + .4, SOFT), (z + .9, "loose"), (end, "loose")], lies=lies)
    cramp = [(0, 0), (1.0, 0), (1.35, .22), (1.75, .06), (2.15, .25), (2.7, .08), (3.6, .02), (4.3, 0), (end, 0)]
    c = act(b, end, arms, [(0, (0, 0, 0)), (.35, (.0, .20, 0)), (1.0, (.03, .30, .05)), (1.40, (.05, .50, .10)), (1.80, (.0, .36, .02)), (2.20, (-.08, .50, -.10)), (2.75, ("at", who, .06)), (3.25, ("at", who, .14)), (3.8, (.02, .20, .03)), (4.6, (0, .02, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.4, .02), (1.05, .17), (1.40, .26), (1.80, .20), (2.20, .26), (2.85, .16), (3.35, .18), (3.8, .12), (4.6, 0), (end, 0)], twist=[(0, 0), (1.4, .06), (2.2, -.07), (3.2, .03), (4.4, 0), (end, 0)], lifted={s: cramp for s in SIDES}, weight=[(0, 0), (1.3, -.5), (2.3, .5), (3.6, -.1), (4.6, 0), (end, 0)], seed=219); c["lies"] = [one.told, two.told]; return ache(c, 1.35, 2.2, 3.2, end)


def ache(c, *when):
    """The face of a pain that comes twice, and of who asks for help."""
    one, two, help_, end = when; two_ = lambda much, rest: [(0, 0), (.3, 0), (one, much), ((one + two) / 2, rest), (two, much), (help_, .5 * rest), (help_ + .9, 0), (end, 0)]
    return feel(c, browDown=two_(.55, .3), browInnerUp=[(0, 0), (.3, 0), (one, .45), (two, .45), (help_, .85), (help_ + .9, 0), (end, 0)], eyeSquint=two_(.7, .4), eyeBlink=two_(.78, .12), mouthFrown=two_(.55, .45), mouthStretch=two_(.40, .15), cheekSquint=two_(.5, .2))


def hold_head(b):
    """The head aches: the hand comes up along the body to the brow, the head goes into it and rocks from one side to the other, the shoulders drawn up; a look out from under it, and the hand goes."""
    end = 4.8; who = asker(b); y = b.mouth[1] + .134; brow = lambda b: [head_on(b, a, h) for h in (y + .022, y + .036, y + .010) for a in (.70, .55, .85)]
    pain = Lies(1.05, 3.50, "Head", brow, [-.76, .64, .05], [.60, -.80, .10], press=(*OPEN[:6], .9), along=(1.05, 0), tilts=(0, .12, .25), rolls=(-.5, -.25, 0, .25, .5), wide=.045); arm = Arm([(0, HANGS), (.12, HANGS), (.40, *go_up()), (.66, *before_it(b, .9, .80)), (.86, "lies", .035), (1.05, "lies"), (3.50, "lies"), (3.72, "lies", .035), (3.94, *before_it(b, .9, .78)), (4.16, *let_fall()), (4.58, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (1.0, "lies"), (3.50, "lies"), (3.85, SOFT), (4.4, "loose"), (end, "loose")], lies=pain)
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (1.1, .06, .10), (1.8, -.04, .22), (2.5, .08, .14), (3.4, .02, .10), (4.1, -.02, .02)])}, [(0, (0, 0, 0)), (.35, (-.02, .08, -.02)), (1.05, (-.06, .34, -.20)), (1.55, (.02, .37, -.13)), (2.10, (-.11, .33, -.26)), (2.60, (.0, .37, -.15)), (3.10, (-.03, .26, -.20)), (3.5, (-.03, .26, -.17)), (4.1, (0, .03, 0)), (end, (0, 0, 0))], bend=[(0, 0), (1.05, .14), (1.55, .19), (2.10, .14), (2.60, .20), (3.2, .10), (4.2, 0), (end, 0)], lifted={"Left": [(0, 0), (.8, 0), (1.5, .16), (2.1, .06), (2.6, .17), (3.4, 0), (end, 0)]}, weight=[(0, 0), (1.2, -.6), (2.2, -.1), (3.0, -.5), (4.2, 0), (end, 0)], seed=221); c["lies"] = pain.told; return ache(c, 1.5, 2.6, 3.2, end)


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
    """«Eu?»: the hand comes up along the body, the index, straight, to the own breastbone and taps it twice, the chin goes up a little to the other, the brows with it."""
    end = 3.2; who = asker(b); y = breastbone(b); aim = fingers(b, 1).copy(); aim[:3] = .30, .05, .02; aim[17] = .8
    me = Lies(.85, 1.95, CHEST, lambda b: [spot_on(b, x, h) for h in (y, y + .02, y - .02) for x in (-.005, -.020, -.035)], [-.90, .43, .0], [.25, -.96, .05], press=aim, into=[0, 0, -1.0], closes=False, tip=(.5, .7, .9), slant=50, tilts=(-.4, -.2, 0, .2), rolls=(-.3, 0, .3, .6))
    arm = Arm([(0, HANGS), (.08, HANGS), (.34, *go_up()), (.54, *before_it(b, 1.0, .64)), (.68, "lies", .04), (.85, "lies"), (1.04, "lies"), (1.23, "lies", .016), (1.42, "lies"), (1.95, "lies"), (2.16, "lies", .045), (2.35, *before_it(b, 1.25, .64)), (2.54, *let_fall()), (2.92, HANGS), (end, HANGS)], [(0, "loose"), (.20, "loose"), (.52, aim), (.74, "lies"), (2.05, "lies"), (2.45, SOFT), (2.85, "loose"), (end, "loose")], lies=me); me.taps = [(1.04, 1.42, .016)]
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (.85, -.08, .06), (1.4, .08, .14), (2.0, .0, .08), (2.6, .02, .02)])}, [(0, (0, 0, 0)), (.20, ("at", who, 0)), (.80, ("at", who, -.12)), (1.2, (.04, -.10, -.14)), (1.45, (-.05, .05, -.10)), (2.0, ("at", who, -.10)), (2.6, (0, .02, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.7, -.03), (1.45, .04), (2.0, .0), (2.5, 0), (end, 0)], twist=[(0, 0), (.8, .06), (1.5, .0), (2.5, 0), (end, 0)], weight=[(0, 0), (.9, .6), (1.9, .25), (2.7, 0), (end, 0)], seed=223); c["lies"] = me.told
    return feel(c, browInnerUp=[(0, 0), (.25, .05), (.75, .75), (1.9, .55), (2.6, 0), (end, 0)], browOuterUp=[(0, 0), (.25, 0), (.75, .75), (1.9, .5), (2.6, 0), (end, 0)], mouthSmile=[(0, 0), (1.0, .1), (1.6, .45), (2.2, .35), (end, 0)])


def come_here(b):
    """Come: the arm goes out with the palm up, the hand opens and all its fingers close together, three times, drawing the other near, forearm, head and chest with them, a smile."""
    end = 4.2; who = asker(b); far, near = ([.30, -.78, .55], [.16, .16, .97], [-.22, .90, -.30], (-.16, 0)), ([.32, -.92, .22], [.04, .84, .54], [-.15, .55, -.80], (.26, 0)); on_its_way = [.34, -.86, .38], [.16, -.05, .98], [-.95, .15, -.10], (.05, 0); bent = ((1.02, 1.18, .66), (1.07, 1.22, .68), (1.11, 1.24, .70), (1.15, 1.22, .70), (.85, .62, .15), (.08, .15), .9); open_ = ((.0, .04, .02), (.0, .05, .03), (.02, .08, .04), (.05, .11, .06), (.72, .62, .12), (.05, .10), .55); keys, shapes, look, bow = [(0, HANGS), (.12, HANGS), (.36, *beside_it(b)), (.58, *on_its_way), (.84, *far)], [(0, "loose"), (.40, SOFT), (.75, open_)], [(0, (0, 0, 0)), (.22, ("at", who, 0)), (.8, ("at", who, .08))], [(0, 0), (.8, .07)]
    for j in range(3):
        t = .92 + .66 * j; keys += [(t, *far), (t + .30, *near), (t + .60, *far)]; shapes += [(t + .02, open_), (t + .26, bent), (t + .40, bent), (t + .62, open_)]; look += [(t + .32, (.04, -.13, .12)), (t + .60, (.02, .08, .06))]; bow += [(t + .30, -.045), (t + .60, .06)]
    c = act(b, end, {"Right": Arm(keys + [(3.04, *on_its_way), (3.30, *beside_it(b)), (3.80, HANGS), (end, HANGS)], shapes + [(3.30, SOFT), (3.75, "loose"), (end, "loose")], late=.045), "Left": living(b, "Left", end, [(.4, 0, 0), (.85, -.10, .08), (1.5, .08, .14), (2.1, -.05, .10), (2.7, .07, .10), (3.4, 0, .02)])}, look + [(3.5, (0, .02, 0)), (end, (0, 0, 0))], bend=bow + [(3.6, 0), (end, 0)], twist=[(0, 0), (.8, .12), (2.8, .06), (3.6, 0), (end, 0)], weight=[(0, 0), (.9, .7), (1.9, .3), (2.8, .6), (3.7, 0), (end, 0)], seed=227)
    return feel(c, mouthSmile=[(0, 0), (.3, .1), (.9, .60), (2.9, .60), (3.7, .1), (end, 0)], cheekSquint=[(0, 0), (.5, 0), (1.1, .3), (2.9, .3), (3.5, 0), (end, 0)], browInnerUp=[(0, 0), (.3, .1), (.7, .65), (2.8, .5), (3.6, 0), (end, 0)], browOuterUp=[(0, 0), (.3, .1), (.7, .60), (2.8, .4), (3.6, 0), (end, 0)])


def call_waiter(b):
    """At the bar: a hand goes up over the head with one finger, the eyes look for the waiter from one side to the other, find them, the hand beats twice, and comes down."""
    end = 4.6; up = ([.55, .56, .62], [.16, .985, .06], [.12, -.05, 1.0], (-.06, 0)); on_its_way = [.62, -.50, .60], [.20, .72, .66], [-.10, -.45, .88], (.05, 0); one = fingers(b, 1)

    def sway(t):
        a = soft((t - 2.25) / .15) * (1 - soft((t - 3.15) / .25)); f = lambda t: np.sin(2 * np.pi * 1.7 * (t - 2.25)); return .20 * a * f(t), .24 * a * f(t - .07)
    arm = Arm([(0, HANGS), (.22, HANGS), (.50, *beside_it(b)), (.80, *on_its_way), (1.18, *up), (1.7, [.58, .48, .66], *up[1:]), (2.2, [.55, .58, .60], *up[1:]), (3.2, *up), (3.54, *on_its_way), (3.80, *let_fall()), (4.25, HANGS), (end, HANGS)], [(0, "loose"), (.18, "loose"), (.56, one), (3.62, one), (3.95, SOFT), (4.1, "loose"), (end, "loose")], sway)
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (1.1, -.12, .08), (1.8, .08, .14), (2.6, -.02, .08), (3.3, .04, .06), (3.9, 0, 0)])}, [(0, (0, 0, 0)), (.40, (.42, -.05, 0)), (1.05, (.50, -.09, .04)), (1.75, (-.40, -.09, -.02)), (2.15, (-.34, -.05, -.04)), (2.55, (-.34, .07, -.07)), (2.9, (-.34, -.05, -.05)), (3.5, (-.10, .02, 0)), (4.1, (0, 0, 0)), (end, (0, 0, 0))], twist=[(0, 0), (1.05, .14), (1.8, -.08), (3.0, -.06), (3.9, 0), (end, 0)], bend=[(0, 0), (1.1, -.05), (2.0, -.02), (2.5, .03), (3.0, -.02), (3.9, 0), (end, 0)], tilt=[(0, 0), (1.1, .05), (3.1, .04), (3.9, 0), (end, 0)], weight=[(0, 0), (1.1, .9), (1.9, .3), (3.0, .5), (4.0, 0), (end, 0)], seed=229)
    return feel(c, aside=[(.30, 1.25, (.75, .05)), (1.28, 3.3, (-.45, .04))], browInnerUp=[(0, 0), (.3, .1), (.9, .55), (2.2, .75), (3.2, .4), (4.0, 0), (end, 0)], browOuterUp=[(0, 0), (.3, .1), (.9, .55), (2.2, .75), (3.2, .4), (4.0, 0), (end, 0)], mouthSmile=[(0, 0), (2.0, .05), (2.5, .55), (3.3, .45), (4.1, .05), (end, 0)], jawOpen=[(0, 0), (2.3, 0), (2.55, .22), (2.9, .06), (3.1, 0), (end, 0)])


RESTS = ((.08, .28, .16), (.28, .40, .22), (.40, .42, .24), (.26, .56, .32), (.52, .72, .30), (.14, .24), .7)  # and let go again, no finger as its neighbour
BEAT = ((.14, .28, .15), (.28, .34, .19), (.38, .36, .21), (.28, .48, .28), (.45, .78, .42), (.14, .22), .6)  # gathered, before it opens
POINTS = ((.50, .52, .22), (.52, .62, .30), (.50, .62, .32), (.52, .62, .32), (.25, .80, .58), (.10, .16), .5)  # thumb and index near each other: this, exactly
GIVES = ((-.08, .06, .03), (.12, .08, .04), (.24, .14, .08), (.04, .26, .14), (.92, .46, .08), (.02, .06), .0)  # opened to show what is in it
SAYS = (("Então, olha só:", 1.50), ("eu moro aqui pertinho, sabe?", 3.35), ("Você vai adorar!", 5.35))  # and when the word that counts is said


def talk(b):
    """Quiet talk with both hands, a sentence in three parts. In each a hand gathers itself and goes up (the preparation), opens with a beat on the word that counts (the stroke), springs back a little, stays as long as it takes, and lets go: the right one shows something, then both open, then the left
    one offers it while the right falls. Brows, head and chest go with the beats. Goes round from standing to standing."""
    from core.toon.speech import Speech
    end = 7.8; who = asker(b); speeches = [(beat - alive.loud(s)[0], s) for words, beat in SAYS for s in [Speech(words, pace=.92)]]; b1, b2, b3 = (beat for _, beat in SAYS)
    # (`ready`: the elbow at a right angle, the hand before the lower ribs: not up beside the sleeve)
    way = lambda u, f, palm, bent: (u, unit(f), palm, bent); inward, up = [-.80, .30, -.10], [-.38, .72, .52]
    ready = lambda out, high, u=.36: way([u, -.90, .06], [out, high, .96], inward, (0.66, 0.08)); stroke = lambda out, high, u=.42, ahead=.34: way([u, -.86, ahead], [out, high, .86], up, (-0.64, -0.12)); held = lambda out, high, u=.40, ahead=.30: way([u, -.88, ahead], [out, high, .86], up, (-0.34, 0.05))
    right = [(0, HANGS), (.48, HANGS), (.84, *past(b, -.10)), (b1 - .26, *ready(.10, .04)), (b1, *stroke(.20, .02)), (b1 + .20, *held(.19, .15)), (b1 + .46, *stroke(.27, .03)), (b1 + .72, *held(.25, .08, .36, .22)), (b1 + .92, *held(.34, -.06, .42, .22)), (2.60, *held(.16, -.16, .36, .16)),
             (b2 - .32, *ready(.02, .10, .40)), (b2, *stroke(.62, .10, .58)), (b2 + .24, *held(.52, .28, .52)), (b2 + .52, *stroke(.66, .06, .56)), (b2 + .95, *held(.38, .06, .42, .22)), (4.40, *held(.28, -.10, .38, .20)), (4.85, *past(b, -.50)), (5.55, HANGS), (end, HANGS)]
    left = [(0, HANGS), (2.32, HANGS), (2.66, *past(b, -.15)), (b2 - .12, *ready(.02, -.06, .34)), (b2 + .20, *stroke(.28, -.03, .40)), (b2 + .44, *held(.24, .10)), (4.35, *held(.20, -.06, .34, .18)), (b3 - .32, *ready(.10, .10, .38)), (b3, *stroke(.46, .00, .50, .42)), (b3 + .22, *held(.42, .10, .46, .36)), (b3 + .50, *stroke(.54, -.04, .50, .40)), (b3 + .78, *held(.44, -.06, .44, .30)), (6.25, *past(b, -.28)), (6.95, HANGS), (end, HANGS)]
    shape_r = [(0, "loose"), (.55, "loose"), (b1 - .28, BEAT), (b1 - .02, POINTS), (b1 + .24, POINTS), (b1 + .48, GIVES), (b1 + .78, EASY), (b1 + .96, GIVES), (2.60, EASY), (b2 - .28, BEAT), (b2 + .04, GIVES), (b2 + .28, EASY), (b2 + .54, GIVES), (b2 + 1.0, RESTS), (5.4, RESTS), (6.1, "loose"), (end, "loose")]
    shape_l = [(0, "loose"), (2.35, "loose"), (b2 - .08, BEAT), (b2 + .24, GIVES), (b2 + .65, RESTS), (4.40, RESTS), (b3 - .30, BEAT), (b3 + .04, GIVES), (b3 + .32, EASY), (b3 + .54, GIVES), (b3 + .95, EASY), (6.70, SOFT), (7.30, "loose"), (end, "loose")]
    nod = lambda x, yaw, lean, deep=.17: [(x - .24, (yaw, -.07, lean)), (x + .04, (yaw, deep, lean)), (x + .36, (yaw * .8, .01, lean))]
    c = act(b, end, {"Right": Arm(right, shape_r, chain=0.25, own=0.045), "Left": Arm(left, shape_l, chain=0.25, own=0.045)}, [(0, (0, 0, 0)), (.5, ("at", who, 0)), *nod(b1, .03, .08), (2.35, (-.10, .03, .03)), *nod(b2, .0, -.07, .15), (4.15, (.09, .04, -.03)), (4.60, (.06, -.02, .03)), *nod(b3, .07, .10, .19), (6.3, ("at", who, .05)), (7.1, (0, .02, 0)), (end, (0, 0, 0))],
            twist=[(0, 0), (.6, 0), (b1 - .26, -.03), (b1, .13), (2.5, .05), (b2, .09), (4.3, .02), (b3 - .3, .03), (b3, -.15), (6.2, -.06), (7.1, 0), (end, 0)], bend=[(0, 0), (b1 - .25, -.035), (b1 + .05, .065), (2.4, .02), (b2 - .28, -.045), (b2 + .06, .08), (4.3, .02), (b3 - .28, -.035), (b3 + .05, .09), (6.3, .02), (7.1, 0), (end, 0)], weight=[(0, 0), (.25, 0), (1.15, 1.0), (2.3, .85), (3.6, .6), (4.9, -1.0), (6.1, -.8), (7.2, 0), (end, 0)], aside=.062, tip=.105,
            lifted={"Right": [(0, 0), (.9, 0), (b1 - .2, .10), (b1 + .1, .01), (b2 - .25, .12), (b2 + .1, .03), (b2 + 1, .05), (5, 0), (end, 0)], "Left": [(0, 0), (2.5, 0), (b2 - .1, .08), (b2 + .2, .01), (b3 - .25, .13), (b3 + .1, .03), (b3 + .8, .05), (6.5, 0), (end, 0)]}, loop=True, seed=231)
    return feel(c, said="talk", speaks=speeches, mouthSmile=[(0, 0), (.6, .10), (2.1, .25), (2.6, .15), (4.2, .45), (4.8, .25), (5.9, .85), (6.5, .65), (7.2, .1), (end, 0)], browInnerUp=[(0, 0), (.5, 0), (.9, .30), (2.3, .1), (2.9, .35), (4.3, .05), (4.9, .3), (6.0, .35), (7.0, 0), (end, 0)], browOuterUp=[(0, 0), (.5, 0), (.9, .2), (2.3, 0), (2.9, .25), (4.3, 0), (4.9, .25), (6.0, .25), (7.0, 0), (end, 0)])


def listen(b, led=False):
    """Listens: leans in to the other with the head well aside, an ear to them, the brows up, nods twice, smiles, the weight and the head over to the other side, a slow deep nod more, back. Goes round. `led`: for a game that turns the head itself: the trunk leans half as far, the weight goes over less and the head is left to the game, so that it goes no faster than 7 cm a second."""
    end = 8.0; look = [(0, (0, 0, 0)), (.4, (.04, .01, .06)), (1.05, (.13, -.04, .22)), (1.35, (.13, -.08, .22)), (1.82, (.13, .38, .20)), (2.22, (.13, -.04, .19)), (2.56, (.12, .22, .18)), (2.88, (.11, .02, .16)), (3.14, (.10, .12, .15)), (3.5, (.07, .02, .12)), (4.5, (-.05, .05, -.05)), (4.95, (-.10, -.08, -.10)), (5.48, (-.09, .30, -.10)), (5.90, (-.07, .0, -.08)), (6.20, (-.06, .13, -.07)), (6.8, (-.02, .02, -.02)), (7.5, (0, 0, 0)), (end, (0, 0, 0))]
    if led:
        look = [(t, tuple(.25 * x for x in v)) for t, v in look]
    c = act(b, end, {s: living(b, s, end, [(.6, 0, 0), (1.5, .05, .04), (2.6, .03, .06), (3.6, .01, .02), (4.6, .05, .05), (5.6, .03, .03), (6.8, 0, 0)]) for s in SIDES}, look, weight=[(x, v * (.7 if led else 1)) for x, v in [(0, 0), (.3, 0), (1.4, 1.0), (2.9, .8), (4.5, -1.0), (6.0, -.8), (7.5, 0), (end, 0)]], lifted={"Left": [(0, 0), (.5, 0), (1.4, -.07), (3.0, -.05), (3.7, .07), (4.6, .09), (6.1, .03), (7.4, 0), (end, 0)], "Right": [(0, 0), (.5, 0), (1.3, .10), (3.1, .06), (3.7, .04), (4.5, -.07), (6.0, -.03), (7.4, 0), (end, 0)]}, twist=[(0, 0), (1.4, .06), (3.0, .04), (4.5, -.06), (6.0, -.04), (7.5, 0), (end, 0)], bend=[(x, v * (.5 if led else 1)) for x, v in [(0, 0), (1.2, .24), (1.85, .30), (2.3, .25), (2.75, .29), (3.2, .22), (3.8, .15), (4.7, .24), (5.5, .31), (6.4, .16), (7.5, 0), (end, 0)]], aside=.012, tip=.0, loop=True, seed=233)  # the trunk goes to the other and not to the sides, so that both arms hang
    return feel(c, said="listen", browInnerUp=[(0, 0), (.4, .1), (1.1, .65), (1.8, .35), (2.8, .5), (3.6, .1), (4.5, .55), (5.4, .3), (6.2, .4), (7.2, 0), (end, 0)], browOuterUp=[(0, 0), (.4, .1), (1.1, .65), (1.8, .3), (2.8, .4), (3.6, 0), (4.5, .5), (5.4, .2), (6.2, .3), (7.2, 0), (end, 0)], mouthSmile=[(0, 0), (1.4, .05), (2.15, .70), (3.1, .60), (4.1, .38), (4.9, .30), (5.75, .85), (6.7, .6), (7.5, .1), (end, 0)], jawOpen=[(0, 0), (5.5, 0), (5.9, .14), (6.6, .08), (7.1, 0), (end, 0)])


TALK = {"parleWave": wave, "parleShrug": shrug, "parleYes": yes, "parleNo": no, "parleThanks": thanks, "parleCount": count, "parleThink": think, "parleClap": clap, "parleHoldBelly": hold_belly, "parleHoldHead": hold_head, "parlePointSelf": point_self, "parleComeHere": come_here, "parleCallWaiter": call_waiter,
        "parleTalk": talk, "parleListen": listen, "parleAngry": angry}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], TALK)
