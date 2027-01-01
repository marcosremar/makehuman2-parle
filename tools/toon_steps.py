"""Feet that stand where they stand: soles on the floor, no sliding, legs beside each other, and a clip that goes round without a jump.

    from toon_clear import Worn
    from toon_steps import repaired
    clip, told = repaired(Worn.read("somebody.glb"), clip, name)

or  python tools/toon_steps.py BODY.glb CLIPS.json OUT.json [names]

A clip is the dict of `toon_clear`: {"times", "turns": {bone: [[x, y, z, w]]}, "hips"}, in the axes of the GLB (y up, the face to +z, the left at +x). It comes out at `RATE` keys a second, or as the very same
object when there was nothing to put right (sitting with the feet in the air, lying, standing well).

What is wrong in clips laid on another body, and what is done about it:
- The lowest point of the whole clip was put on the floor, mostly the toes of one push-off; all the steps hang some centimetres above it. Here every stance is found (`stances`) and planned anew: the sole
  rolls over the floor from the heel over the ball to the toes, as the foot itself turns, and the place that carries stays (`rolled`).
- Of walks "on the spot" somebody took the way of the hips away, their swing from one leg to the other as well, so that the feet slid instead. The way of the hips is worked out from the standing feet
  (`way`), the even part of it is told as the speed of the floor, the rest (the weight over the standing leg) is given back to the hips.
- A half turn whose turn was taken away has it again (told as "turn", degrees to the left, and "goes", metres): a foot cannot stand while the person turns above it.
- The legs of somebody broad go into each other: the feet stand apart by the least that is enough, and the knees look a little outwards (`apart`).
- Hips, knees and ankles follow by bones of constant length; the knee stays in the plane it had, seen from thigh and foot.

The clip of who walks has "speed" too, for whoever moves the person, and that it may come here once more.

told: {"speed": [x, y, z] metres a second the game must move the person, seen from the person (only of who walks; y is there on stairs), "turn", "goes", "stances", "slid": [was, is] cm/s, "sole": [was, is] mm off the
floor while standing, "wide": mm each foot stands farther out, "knees": degrees they look farther out, "legs": [was, is] mm one is in the other, "round": cm the end was off the beginning}.

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_limits  # noqa: E402
import toon_smooth  # noqa: E402
from toon_clear import SIDES, Worn, least, walk  # noqa: E402

RATE = 30
UP = np.array((0.0, 1.0, 0.0))
# A foot is taken as flat when heel and ball are as high as each other (metres), as standing when it is no higher over the level of the flat ones, and no faster against the floor (metres a second).
FLAT, OVER, FAST = 0.014, 0.024, 0.55
# Of who runs on the spot no foot may be seen to lie flat and go evenly: then so near (metres) to its lowest a foot stands, while it goes with the floor by at least this share of its speed, and from this speed (metres a second) on it is a run.
NEAR, UNEVEN, RUNS = 0.03, 0.5, 1.0
# A pitch of a standing sole so small (degrees) is none, and the toes stay on the floor until the foot has risen so far.
EVEN, TOES = 6.0, 42.0
# A standing foot that turns by more than this (degrees) means to; then it stays behind the turn by so much at the most.
PIVOT = 14.0
# Hips that move less than this (metres) had their way taken away.
STILL = 0.001
# Seconds: how soft the turn of a foot is made, and how soft the way of the hips is.
SOFT = 0.028
# What the legs may lie in each other (metres), and what is tried: how much farther out each foot stands, how far the knees look outwards.
TOUCH, WIDE, KNEES = 0.003, np.arange(0, 0.061, 0.010), np.arange(0, 16.1, 4.0)
# The foot of a walker looks so far outwards (degrees) at least and at most.
OUTWARDS = (3.0, 22.0)
# The knee is never quite straight: this share of the whole leg is the most it reaches. The foot of a whole step passes so high over the floor (metres), that of a small one less; a dancer's may skim it. How much slower the foot of who turns goes across at the end of a step (share).
REACH, CLEARS, EARLY = 0.997, 0.036, 0.8
# So quickly (metres a second) at least a foot leaves the floor and comes down on it, up to that height: slower it scrapes along the floor.
LIFTS = 0.35
# Who walks lets the foot behind hang from the ankle, and does not kick it up: its heel goes this high over how it stands as it likes, and there that ends (in lengths of the leg); and the sole is so steep (degrees, toes down) in the air
# as it likes, and there it ends: a sole that stands on its toes in the air must go up by its whole length to clear the floor. It passes over that so high (metres). Over so long (seconds) after a stance and before the next it goes from the one to the other. Faster than the last (metres a second) somebody runs.
HEEL, STEEP, SWISHES, LOOSENS, RUNNING = (0.10, 0.15), (34.0, 50.0), 0.028, 0.12, 2.0
# How stiff the way of a foot is that the floor lifts.
LIFTED = 1.0
# So much (metres) higher than it must a foot may go for that.
ROOM = 0.01
# So long (seconds) beside a stance the foot is as much higher or lower than recorded as it is there.
FADES = 0.1
# A foot this near the floor (metres) that goes up or down no quicker than that (metres a second) for a sixth of a second is seen to stand; then it may go so quickly over the floor (metres a second) before it is seen to slide.
SEEN, SCRAPES = (0.03, 0.15), 0.08
# How stiff the way of an ankle is where the foot comes down or leaves, and for how many pictures about beside that.
EASE, LANDS = 10.0, 2.0
# What may be tried when a knee snaps straight and back: by which share of its length a leg stays shorter than it could be.
SOFTER, LOWER, CALMER = (0.01, 0.02, 0.03, 0.045), (0.0, 0.5, 1.0), (0.0, 0.4, 0.7)
# What each of these costs, in parts of what `toon_smooth` lets through: an even thigh, a foot that may skim the floor, the whole of the length, hips that do not go up and down at all, a picture less of each stance. And so long (pictures) at least is a stance that can spare them: that of who runs is not.
SHORT = 12
PRICES = (0.02, 0.05, 10.0, 1.5, 0.03)
# Off by less than this the clip is left alone: sole off the floor (metres), sliding (metres a second), legs in each other, end off the beginning.
FINE = (0.005, 0.05, 0.005, 0.004)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame(first, second):
    """Turns whose first axis is `first` and whose third stands on both."""
    a = unit(first); c = unit(np.cross(a, second)); return np.stack([a, np.cross(c, a), c], -1)


def turns(vectors):
    return Rotation.from_rotvec(np.asarray(vectors, float).reshape(-1, 3)).as_matrix()


def vectors(matrices):
    return Rotation.from_matrix(np.asarray(matrices).reshape(-1, 3, 3)).as_rotvec()


class Leg:
    """A leg as the person rests: where its joints are, how the bones lie there, and the points of the sole with their share of the toes."""

    def __init__(self, worn, side):
        body, self.side = worn.body, side; self.bones = [body.of[side + n] for n in ("UpLeg", "Leg", "Foot", "ToeBase")]; self.places = body.place[self.bones]; self.rest = body.world[self.bones]
        hip, knee, ankle, toe = self.places; self.long = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
        foot, toes = ([body.of.get(side + n, -1)] for n in ("Foot", "ToeBase")); share = lambda w: (np.isin(worn.order, w) * worn.weights).sum(1); f, t = share(foot), share(toes); at = np.flatnonzero(f + t > .9)
        at = at[worn.points[at, 1] < worn.points[at, 1].min() + .03]; _, one = np.unique(np.round(worn.points[at] / .006).astype(int), axis=0, return_index=True); at = at[one]
        self.sole, self.toes = worn.points[at], (t / np.maximum(f + t, 1e-9))[at]; low = self.sole[self.sole[:, 1] < self.sole[:, 1].min() + .012]; order = np.argsort(low[:, 2]); some = max(len(low) // 12, 3)
        self.heel, self.ball = low[order[:some]].mean(0), low[order[-some:]].mean(0); self.floor = self.sole[:, 1].min(); way = self.ball - self.heel; self.ahead = unit(way * (1, 0, 1)); self.out = 1 if side == "Left" else -1
        self.turns_on = .02 + np.exp(-.5 * (np.linalg.norm((self.sole - toe)[:, [0, 2]], axis=1) / .03) ** 2)  # (a flat foot that turns does it on the ball)
        self.lying = [frame(b - a, -np.cross(b - a, np.cross(b - a, self.ahead))) for a, b in ((hip, knee), (knee, ankle))]

    def points(self, foot, toe):
        """The points of the sole seen from the ankle, for turns of foot and toes against how they rest: (frames, points, 3)."""
        ankle, ball = self.places[2:]; stiff = np.einsum("tij,vj->tvi", foot, self.sole - ankle); joint = foot @ (ball - ankle)
        return stiff * (1 - self.toes)[:, None] + (joint[:, None] + np.einsum("tij,vj->tvi", toe, self.sole - ball)) * self.toes[:, None]

    def end(self, P, W, which):
        """The track of heel or ball in a movement (the ball hangs on the toes)."""
        at, k = (self.heel, 2) if which == "heel" else (self.ball, 3); b = self.bones[k]; return P[:, b] + np.einsum("tij,j->ti", W[:, b] @ self.rest[k].T, at - self.places[k])


# ---- the clip as rows at an even rate
def same_way(q):
    """Quaternions of one row on one half of the sphere, each beside the one before."""
    q = np.array(q, float).reshape(-1, 4); return q * np.concatenate([[1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))])[:, None]


def rows(body, clip, round_):
    """(times, own turn of every bone, hips) at an even rate, on curves with no corners. The clip becomes as long as whole pictures
    are, by the hundredth part of a second. Of a clip that goes round the end is the beginning: what was missing is given to all of it, a little each picture."""
    t = np.array(clip["times"], float); length = t[-1] - t[0]; n = max(int(round(length * RATE)), 2); new = np.linspace(t[0], t[-1], n + 1); own = np.repeat(body.turn[None], n + 1, 0); kind = "periodic" if round_ else "natural"; share = (t - t[0]) / length - .5
    for name, q in clip["turns"].items():
        if name not in body.of:
            continue
        q = same_way(q)
        if len(q) != len(t) or np.abs(q - q[0]).max() < 1e-7:
            own[:, body.of[name]] = Rotation.from_quat(q[0]).as_matrix(); continue
        if round_:
            r = Rotation.from_quat(q); q = same_way((r * Rotation.from_rotvec(share[:, None] * (r[-1].inv() * r[0]).as_rotvec())).as_quat())
            if q[0] @ q[-1] < 0:  # once round, and the same turn has the other sign: the curve closes after two rounds
                q = np.concatenate([q[:-1], -q[:-1], q[:1]]); own[:, body.of[name]] = Rotation.from_quat(CubicSpline(np.concatenate([t[:-1], t + length]), q, bc_type="periodic")(new)).as_matrix(); continue
            q[-1] = q[0]
        own[:, body.of[name]] = Rotation.from_quat(CubicSpline(t, q, bc_type=kind)(new)).as_matrix()
    h = np.array(clip["hips"], float)
    if round_:
        h = h + share[:, None] * (h[0] - h[-1]); h[-1] = h[0]
    return np.arange(n + 1) / RATE, own, CubicSpline(t, h, bc_type=kind)(new)


def gap(body, clip):
    """How far (metres) the farthest joint is from its beginning when the clip ends."""
    own = np.repeat(body.turn[None], 2, 0)
    for name, q in clip["turns"].items():
        if name in body.of:
            own[:, body.of[name]] = Rotation.from_quat(np.array([q[0], q[-1]], float)).as_matrix()
    P, _ = walk(body, own, np.array([clip["hips"][0], clip["hips"][-1]], float)); return float(np.linalg.norm(P[0] - P[1], axis=1).max())


# ---- what stands, and how the person goes over it
def runs(on, round_):
    """Where a row of yes and no says yes: [(first, last + 1)]; of one that goes round a run may go on over the end."""
    n = len(on)
    if on.all():
        return [(0, n)]
    start = int(np.argmin(on)) if round_ else 0; row = np.roll(on, -start); edge = np.flatnonzero(np.diff(np.concatenate([[False], row, [False]]).astype(int))); return [(int(a) + start, int(b) + start) for a, b in zip(edge[::2], edge[1::2])]


def closed(on, most, round_, least=3):
    """Holes no longer than `most` filled, and runs shorter than `least` pictures left out."""
    if round_:
        on = closed_round(on[:-1], most, True, least); return np.concatenate([on, on[:1]])
    return closed_round(on, most, False, least)


def closed_round(on, most, round_, least):
    on = on.copy(); n = len(on)
    for a, b in runs(~on, round_):
        if b - a <= most and (round_ or a > 0 and b < n) and b - a < n:
            on[np.arange(a, b) % n] = True
    for a, b in runs(on, round_):
        if b - a < least and b - a < n:
            on[np.arange(a, b) % n] = False
    return on


def speeds(x, dt, round_):
    if not round_:
        return np.gradient(x, dt, axis=0)
    y = x[:-1]; v = (np.roll(y, -1, 0) - np.roll(y, 1, 0)) / (2 * dt); return np.concatenate([v, v[:1]])  # (its last picture is the first once more)


class Found:
    """What a clip does with its feet: `on` {side: yes or no a picture}, `floor` (pictures, 3) how fast the floor goes under the hips, `spin` how fast it turns (radians a second), `climbs`, `level` {side: how high heel and ball lie when flat}."""


def stances(legs, P, W, dt, round_, taken):
    """Which foot stands when. The floor is what the flat feet stand on: where the way of the hips was taken away (`taken`) it goes, else it lies still."""
    ends = {s: np.stack([leg.end(P, W, e) for e in ("heel", "ball")]) for s, leg in legs.items()}; fast = {s: np.stack([speeds(x, dt, round_) for x in e]) for s, e in ends.items()}; n = P.shape[0]; out = Found(); out.climbs = False
    even = {s: abs(e[0, :, 1] - e[1, :, 1]) < FLAT for s, e in ends.items()}; flat = {}; out.level = {}
    if taken:  # stairs: the flat foot goes down as evenly as it goes back
        v = np.concatenate([fast[s].mean(0)[even[s]] for s in legs]) if any(e.any() for e in even.values()) else np.zeros((0, 3))
        if len(v) > 5:
            near = np.exp(-.5 * (np.linalg.norm(v[:, None, 1:] - v[None, :, 1:], axis=2) / .12) ** 2); k = near.sum(1).argmax(); u = (v * near[k][:, None]).sum(0) / near[k].sum()
            if u[1] < -.10 and near[k].sum() > .25 * n:
                out.climbs = True; out.floor = np.tile(u * (0, 1, 1), (n, 1)); out.spin = np.zeros(n)
                out.on = {s: closed((np.linalg.norm(fast[s][:, :, 1:] - u[1:], axis=2) < .22).any(0) & (np.linalg.norm(fast[s].mean(0)[:, 1:] - u[1:], axis=1) < .6), 2, round_) for s in legs}; return out
    low = min(float(e[..., 1].min()) for e in ends.values()); slow = {s: abs(fast[s][..., 1]).max(0) < .30 for s in legs}; most = lambda h: h[np.exp(-.5 * ((h[:, None] - h[None]) / .006) ** 2).sum(1).argmax()]
    heights = np.concatenate([ends[s][:, even[s] & slow[s], 1].mean(0) for s in legs]); heights = heights[heights < low + .12]; out.level = None
    if len(heights) > .08 * n:
        out.level = most(heights)
    tips = np.concatenate([ends[s][1, (np.linalg.norm(fast[s][1], axis=1) < .20) & (ends[s][0, :, 1] > ends[s][1, :, 1] + FLAT), 1] for s in legs]); tips = tips[tips < low + .12]; tip = out.level  # who dances on the balls of the feet has no flat sole
    if len(tips) > 2 * len(heights):
        tip = most(tips)
    if tip is None:
        return None
    level = out.level if out.level is not None else tip - 1.0; tip = tip if out.level is None else max(tip, level); go, spin, weight = np.zeros((n, 3)), np.zeros(n), np.zeros(n)
    if taken:
        for s in legs:  # how a flat foot goes and turns under the hips
            flat[s] = even[s] & slow[s] & (abs(ends[s][..., 1].mean(0) - level) < .012); d = ends[s][1] - ends[s][0]; dv = fast[s][1] - fast[s][0]; w = (d[:, 2] * dv[:, 0] - d[:, 0] * dv[:, 2]) / np.maximum(d[:, 0] ** 2 + d[:, 2] ** 2, 1e-9)
            mid, v = ends[s].mean(0), fast[s].mean(0); there = v - w[:, None] * np.stack([mid[:, 2], 0 * w, -mid[:, 0]], 1); f = flat[s].astype(float); go += f[:, None] * there; spin += f * w; weight += f
        some = np.flatnonzero(weight)
        if len(some) < 3:
            return None
        fill = lambda x: np.interp(np.arange(n), some, x[some] / weight[some], period=n if round_ else None); go = np.stack([fill(go[:, 0]), 0 * weight, fill(go[:, 2])], 1); spin = fill(spin)
        if abs(spin.sum() * dt) < np.radians(60):  # who does not turn goes at one speed
            spin[:] = 0; mids = np.concatenate([fast[s].mean(0)[flat[s]] for s in legs]); go = np.tile(np.median(mids, 0) * (0, 0, 1), (n, 1)); go = go if abs(go[0, 2]) > .12 else 0 * go
    out.floor, out.spin = go, spin; out.on = {}
    for s in legs:
        x = ends[s]; under = go + spin[:, None] * np.stack([x[..., 2], 0 * x[..., 0], -x[..., 0]], -1); against = np.linalg.norm((fast[s] - under)[..., [0, 2]], axis=-1); quick = FAST if taken else .30
        out.on[s] = closed(((x[..., 1] < np.array((level, tip))[:, None] + OVER) & (against < quick) & (abs(fast[s][..., 1]) < .5) | (x[..., 1] < np.array((level, tip))[:, None] + 2 * OVER) & (np.linalg.norm(fast[s] - under, axis=-1) < .12)).any(0), 2, round_, 3 if taken else 5)
        if not taken:  # a foot that is lifted for a moment and is back where it was stood all the time
            for a, b in runs(~out.on[s][:n - round_], round_):
                x_ = x.mean(0)[:, [0, 2]]; p = n - round_
                if b - a < 7 and (round_ or a > 0 and b < p) and np.linalg.norm(x_[(a - 1) % p] - x_[b % p]) < .03 and x[..., 1].min(0)[np.arange(a, b) % p].max() < tip + .06:
                    out.on[s][np.arange(a, b) % p] = True
            out.on[s][-1] = out.on[s][0] if round_ else out.on[s][-1]
    return out


def running(legs, P, W, dt, round_):
    """Which foot stands when, of who runs on the spot so fast that no sole is seen flat on the floor (made even, a stance of five pictures is no longer one; and flat is the foot in the air, too): the foot that is lowest goes with the floor. None when nobody runs."""
    ends = {s: np.stack([leg.end(P, W, e) for e in ("heel", "ball")]) for s, leg in legs.items()}; deep = {s: e[..., 1].min(0) for s, e in ends.items()}; fast = {s: speeds(e.mean(0), dt, round_)[:, 2] for s, e in ends.items()}
    low = {s: d < d.min() + NEAR for s, d in deep.items()}; go = float(np.median(np.concatenate([fast[s][low[s]] for s in legs])))
    if abs(go) < RUNS:
        return None
    out = Found(); out.climbs, out.level, out.spin, out.floor = False, None, np.zeros(P.shape[0]), np.tile((0.0, 0.0, go), (P.shape[0], 1)); out.on = {s: closed(low[s] & (fast[s] * np.sign(go) > UNEVEN * abs(go)), 1, round_) for s in legs}; return out


def solved(unknown, parts, right):
    """Least squares of a few rows [(numbers of unknowns, factors)] with right sides."""
    A = np.zeros((len(parts), unknown))
    for k, (at, much) in enumerate(parts):
        np.add.at(A[k], np.asarray(at, int), much)
    return np.linalg.lstsq(A, np.asarray(right, float), rcond=None)[0]


def way(seen, n, dt, round_, soft, even=True):
    """The way of the hips over the floor, from feet that stand: `seen` = [(pictures counted on over the end, what foot minus roll is seen from the hips there (k, d))], one a stance.
    Gives (way as it swings about its even part (n, d), speed (d), place of each stance (stances, d)). `even`: there is an even part (who walks on the spot)."""
    period = n - 1 if round_ else n; d = seen[0][1].shape[1]; many = period + 1 + len(seen); rows_, right = [], []
    for k, (at, r) in enumerate(seen):
        edge = np.minimum(np.arange(len(at)) + 1, len(at) - np.arange(len(at))); w = np.clip(edge / 3, .3, 1)
        for i, x, q in zip(at, w, r):
            rows_.append(([i % period, period, period + 1 + k], [x, x * i * dt * even, -x])); right.append(-x * q)
    stiff = (soft / dt) ** 2
    for i in range(period if round_ else period - 2):
        rows_.append(([i, (i + 1) % period, (i + 2) % period], [stiff, -2 * stiff, stiff])); right.append(np.zeros(d))
    for i in range(period):
        rows_.append(([i], [.02])); right.append(np.zeros(d))
    if not even:
        rows_.append(([period], [1.0])); right.append(np.zeros(d))
    x = solved(many, rows_, right); go = x[:period]; go = np.concatenate([go, go[:1]]) if round_ else go; return go, x[period], x[period + 1:]


# ---- a sole that rolls
def rolled(leg, foot, toe):
    """The ankle of a standing foot that turns so: (frames, 3), beginning at 0 across the floor and with its height over it. What carries at a moment does not move."""
    q = leg.points(foot, toe); y = q[..., 1]; low = y.min(1); w = np.exp(-(y - low[:, None]) / .0015) * leg.turns_on; w /= w.sum(1, keepdims=True); both = (w[1:] + w[:-1]) / 2; step = -np.einsum("tv,tvi->ti", both, np.diff(q, axis=0))
    out = np.concatenate([np.zeros((1, 3)), np.cumsum(step, 0)]); out[:, 1] = -low; return out


def angles(leg, turn):
    """How a foot looks (against its rest): degrees from straight ahead to the left, and with the toes up."""
    a = turn @ leg.ahead; return np.degrees(np.arctan2(a[..., 0], a[..., 2])), np.degrees(np.arcsin(np.clip(a[..., 1], -1, 1)))


def standing(leg, yaw, pitch):
    """The turn of a sole (against its rest) that looks so and does not tip over to a side; degrees."""
    own = np.degrees(np.arctan2(leg.ahead[0], leg.ahead[2])); yaw = np.radians(np.broadcast_to(yaw, pitch.shape)); side = np.cross(UP, leg.ahead)
    return turns((yaw - np.radians(own))[:, None] * UP) @ turns(-np.radians(pitch)[:, None] * side)


def lazily(x, play, most):
    """A row that stays within `play` of another and moves no more than that needs; one that need not move at all is as near to `most` as may be."""
    low, high = np.maximum.accumulate(x - play), np.minimum.accumulate(x + play); out = np.empty(len(x)); k = int(np.argmax(low > high)) if (low > high).any() else -1
    now = float(np.clip(most, low[-1], high[-1])) if k < 0 else float(high[k - 1] if x[k] - play > high[k - 1] else low[k - 1])
    for i, v in enumerate(x):
        now = min(max(now, v - play), v + play); out[i] = now
    return out


def softly(x, even):
    """Nothing near nought, the thing itself from twice `even` on, and no corner between."""
    k = np.clip((abs(x) - .3 * even) / (1.7 * even), 0, 1); return x * k * k * (3 - 2 * k)


def smooth(x, soft, dt, round_):
    """Softened in time; a row that goes round has its first picture again at the end."""
    if soft / dt < .2:
        return x
    if round_:
        y = gaussian_filter1d(x[:-1], soft / dt, axis=0, mode="wrap"); return np.concatenate([y, y[:1]])
    return gaussian_filter1d(x, soft / dt, axis=0, mode="nearest")


def smooth_turns(R, soft, dt, round_):
    q = same_way(Rotation.from_matrix(R).as_quat())
    if round_ and q[0] @ q[-1] < 0:  # (once round: see `rows`)
        return Rotation.from_quat(smooth(np.concatenate([q[:-1], -q[:-1], q[:1]]), soft, dt, True)[:len(q)]).as_matrix()
    return Rotation.from_quat(smooth(q, soft, dt, round_)).as_matrix()


def carried_over(n, fixed, round_):
    """Rows that are known where a foot stands ([(pictures counted on over the end, values)]) taken over the time between, with neither jump nor corner (n, d)."""
    out = np.zeros((n, fixed[0][1].shape[1])); period = n - 1 if round_ else n
    slope = lambda v, end: (v[1] - v[0] if end == 0 else v[-1] - v[-2]) if len(v) > 1 else 0 * v[0]
    for at, v in fixed:
        out[at % period if round_ else at] = v
    order = sorted(fixed, key=lambda one: one[0][0]); pairs = list(zip(order, order[1:]))
    if round_:
        pairs.append((order[-1], (order[0][0] + period, order[0][1])))
    else:
        first, last = order[0], order[-1]; out[:first[0][0]] = first[1][0]; out[last[0][-1]:] = last[1][-1]
    for (a, v), (b, w) in pairs:
        i, j = a[-1], b[0]; much = j - i
        if much > 1:
            s = np.arange(1, much)[:, None] / much; m0, m1 = slope(v, 1) * min(much, 6), slope(w, 0) * min(much, 6)
            at = np.arange(i + 1, j); out[at % period if round_ else at] = (2 * s ** 3 - 3 * s ** 2 + 1) * v[-1] + (s ** 3 - 2 * s ** 2 + s) * m0 + (3 * s ** 2 - 2 * s ** 3) * w[0] + (s ** 3 - s ** 2) * m1
    if round_:
        out[-1] = out[0]
    return out


def landed(x, stands, round_):
    """The way of an ankle (n, 3) with no corner where a foot comes down or leaves: where it `stands` it stays to the hair, and just beside that it goes over from how it swings to how it stands with a pull that changes as little as can be."""
    n = len(x) - 1 if round_ else len(x); x_, on = x[:n], stands[:n]; edge = np.zeros(n); at = np.flatnonzero(on[:-1] != on[1:]); edge[at] = edge[at + 1] = 1
    if round_ and on[0] != on[-1]:
        edge[[0, -1]] = 1
    if n < 8 or not edge.any():
        return x
    near = np.minimum(gaussian_filter1d(edge, LANDS, mode="wrap" if round_ else "constant") * 2 * LANDS, 1) * EASE; near[near < .02 * EASE] = 0; A, right = np.diag(np.where(on, 1e6, 1.0)), x_ * np.where(on, 1e6, 1.0)[:, None]; pull = np.array([-1.0, 3.0, -3.0, 1.0])
    for i in range(n if round_ else n - 3):
        k = np.arange(i, i + 4) % n; A[np.ix_(k, k)] += near[k[1:3]].mean() * np.outer(pull, pull)
    out = np.linalg.solve(A, right); out[on] = x_[on]; return np.concatenate([out, out[:1]]) if round_ else out


def raised(high, need, at, period):
    """How much higher (metres) an ankle goes in the pictures `at` of a step, at least `need`: as little as can be, so that its whole way up and down (`high` without that) has no hook. What the floor asks just when the foot leaves is no reason to throw it up in the middle of the step."""
    if need.max() <= 0:
        return need
    m = len(at); beside = np.concatenate([at[0] - np.arange(2, 0, -1), at, at[-1] + np.arange(1, 3)]); inside = np.ones(len(beside), bool) if period else (beside >= 0) & (beside < len(high)); beside = beside[inside]; way_ = high[beside % period if period else beside].copy(); free = np.isin(beside, at); way_[free] += need
    pull = np.diff(np.eye(len(beside)), 3, axis=0) * np.sqrt(LIFTED); A = np.concatenate([np.eye(m), pull[:, free]]); return need + nnls(A, -np.concatenate([need, pull @ way_]), maxiter=30 * m)[0]


# ---- hips, knees and ankles
def softened(far, whole, soft):
    """How far an ankle is from its hip (a row of metres) in a leg `whole` metres long that is not quite stretched: the last bit of the way takes longer and longer, and ends `soft` (a share) before the leg is as long as it may be."""
    most, over = (REACH - soft) * whole, 1.5 * soft * whole; past = far > most - over; return np.where(past, most - over * np.exp(-(np.maximum(far - most + over, 0)) / max(over, 1e-9)), far)


def ending(x, first, most):
    """The same up to `first`, then slower and slower up to `most`."""
    return np.where(x > first, first + (most - first) * np.tanh((x - first) / (most - first)), x)


def seen_from(u):
    """From 0 at nought evenly to 1 at one and beyond."""
    u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def bent(leg, hip, ankle, ahead):
    """Turns of thigh and shank that bring the ankle there, the knee towards `ahead`: (frames, 3, 3) each, of the bones themselves."""
    a, b = leg.long; line = ankle - hip; far = np.clip(np.linalg.norm(line, axis=1), abs(a - b) + 1e-4, (a + b) * .9995); n = unit(line); f = unit(ahead - (ahead * n).sum(1, keepdims=True) * n)
    along = (a * a - b * b + far * far) / (2 * far); off = np.sqrt(np.maximum(a * a - along * along, 0)); knee = hip + along[:, None] * n + off[:, None] * f; foot = hip + far[:, None] * n
    side = np.cross(n, f); thigh, shank = (frame(v, np.cross(side, v)) for v in (knee - hip, foot - knee)); return thigh @ leg.lying[0].T @ leg.rest[0], shank @ leg.lying[1].T @ leg.rest[1]


def swung(v, axis, degrees):
    """Ways turned about axes, a row each."""
    return np.einsum("tij,tj->ti", turns(np.radians(degrees)[:, None] * axis), v)


class Plan:
    """The feet of a clip, planned once; `legs(wide, knees)` lays the legs after them, with the feet so much farther out (metres) and the knees looking so far outwards (degrees)."""

    def __init__(self, worn, clip, name=""):
        self.worn, self.body = worn, worn.body; body = self.body; self.off = gap(body, clip); self.round = self.off < .08 and clip["times"][-1] > .4; self.t, self.own, self.hips = rows(body, clip, self.round); self.dt = self.t[1] - self.t[0]; self.even, self.skims, self.soft, self.calm, self.cut = False, 0.0, 0.0, 0.0, 0; self.clear = {}
        self.before = self.own, self.hips.copy()
        if "speed" in clip:  # it was here before: the way of the hips is found anew
            self.hips[:, [0, 2]] = self.hips[:, [0, 2]].mean(0)
        self.P, self.W = walk(body, self.own, self.hips); self.sides = {s: Leg(worn, s) for s in SIDES}; self.n = len(self.t); self.taken = bool(np.ptp(self.hips[:, [0, 2]], axis=0).max() < STILL and self.t[-1] > .4)
        steps = lambda found: [] if found is None else [len(runs(on[:len(on) - self.round], self.round)) if on.any() else 0 for on in found.on.values()]; fair = lambda many: bool(many) and min(many) > 0 and (max(many) == min(many) or not self.round)
        self.found = stances(self.sides, self.P, self.W, self.dt, self.round, self.taken)
        if self.taken and not fair(steps(self.found)) and not (self.found is not None and (self.found.spin.any() or self.found.climbs)):  # (who walks round and round takes as many steps with one foot as with the other)
            ran = running(self.sides, self.P, self.W, self.dt, self.round); self.found = ran if fair(steps(ran)) else self.found
        self.good = any(steps(self.found))
        if self.good:
            self.plan()

    def plan(self):
        n, dt, round_, body, found = self.n, self.dt, self.round, self.body, self.found; period = n - 1 if round_ else n; walks = np.abs(found.floor).max() > 0; self.walks = walks and not found.spin.any(); soft = lambda R: smooth_turns(R, SOFT, dt, round_)
        foot = {s: soft(self.W[:, leg.bones[2]] @ leg.rest[2].T) for s, leg in self.sides.items()}; self.at = {}
        for s in self.sides:  # pictures of each stance, counted on over the end
            on = found.on[s][:period] if round_ else found.on[s]; self.at[s] = [np.arange(a, b + (1 if round_ and b - a == period else 0)) for a, b in runs(on, round_)] if on.any() else []
        # The turn of the person over the floor, where it was taken away.
        self.yaw = np.zeros(n); looks = {s: np.unwrap(angles(self.sides[s], foot[s])[0], period=360) for s in foot}
        if found.spin.any():  # (its end is not its beginning: it is one way, from the first picture to the last)
            self.round = round_ = False; period = n
            for s in self.sides:
                self.at[s] = [np.arange(a, b) for a, b in runs(found.on[s], False)]
            seen = [(at, looks[s][at][:, None]) for s in foot for at in self.at[s]]; about, _, _ = way(seen, n, dt, False, .20, False); about = about[:, 0] - about[0, 0]; whole = 90 * round(about[-1] / 90)
            self.yaw = about * (whole / about[-1] if whole and abs(about[-1] / whole - 1) < .25 else 1)
            Y = turns(np.radians(self.yaw)[:, None] * UP); foot = {s: Y @ r for s, r in foot.items()}; looks = {s: v + self.yaw for s, v in looks.items()}
        Y = turns(np.radians(self.yaw)[:, None] * UP); self.Y = Y; wrap = (lambda at: at % period) if round_ else (lambda at: at)
        # How each sole turns while it stands, and the rest of the time.
        self.foot, self.toe, self.roll = {}, {}, {}
        for s, leg in self.sides.items():
            if not self.at[s]:
                self.foot[s] = foot[s]; self.toe[s] = soft(Y @ self.W[:, leg.bones[3]] @ leg.rest[3].T); continue
            planned = []
            for at in self.at[s]:
                yaw, pitch = np.unwrap(looks[s][wrap(at)], period=360), angles(leg, foot[s][wrap(at)])[1]; heavy = np.exp(-.5 * (pitch / 8) ** 2) + 1e-3; look = float((yaw * heavy).sum() / heavy.sum())
                if self.walks:
                    look = leg.out * float(np.clip(leg.out * look, *OUTWARDS))
                elif not self.taken and np.ptp(yaw) > PIVOT:  # who turns on the ball of the foot means it
                    look = smooth(lazily(yaw, PIVOT, look), .06, dt, False)
                pitch = softly(pitch, EVEN); pitch = smooth(pitch, SOFT, dt, len(at) > period and round_); turn = standing(leg, look, pitch); planned.append((at, vectors(turn @ np.swapaxes(foot[s][wrap(at)], 1, 2))))
            self.foot[s] = smooth_turns(turns(carried_over(n, planned, round_)) @ foot[s], .012, dt, round_)
        if self.strolls():
            self.foot = {s: self.unpitched(s, R) @ R if self.at[s] else R for s, R in self.foot.items()}
        self.placed()

    def strolls(self):
        """Whether somebody walks, and does not run."""
        return bool(self.walks and not self.found.climbs and np.linalg.norm(self.found.floor[0]) < RUNNING)

    def unpitched(self, s, foot):
        """What lays the sole of a walker flatter in the air, where it would stand on its toes: turns of the foot (against the rest)."""
        leg = self.sides[s]; down = np.maximum(-angles(leg, foot)[1], 0); less = smooth(((down - ending(down, *STEEP)) * seen_from(self.apart_from(s) / LOOSENS))[:, None], SOFT, self.dt, self.round)
        return turns(-np.radians(less) * unit(np.einsum("tij,j->ti", foot, np.cross(UP, leg.ahead)) * (1, 0, 1)))

    def placed(self):
        """With the turns of the feet as they are: the toes, how each sole rolls, the way of the hips, and the place of each stance."""
        n, dt, round_, found, Y = self.n, self.dt, self.round, self.found, self.Y; period = n - 1 if round_ else n; wrap = (lambda at: at % period) if round_ else (lambda at: at)
        for s, leg in self.sides.items():
            if self.at[s]:
                bends = [(at, np.minimum(np.maximum(-softly(angles(leg, self.foot[s][wrap(at)])[1], EVEN), 0), TOES)[:, None]) for at in self.at[s]]; bend = smooth(self.eased_toes(bends, round_, period), 1.2 * SOFT, dt, round_)[:, 0]
                self.toe[s] = self.foot[s] @ turns(-np.radians(bend)[:, None] * np.cross(UP, leg.ahead)); self.roll[s] = [rolled(leg, self.foot[s][wrap(at)], self.toe[s][wrap(at)]) for at in self.at[s]]
        place = lambda s: self.hips * (1, 0, 1) * 0 + np.einsum("tij,tj->ti", Y, self.P[:, self.sides[s].bones[2]] - self.hips)
        self.ankle = {s: place(s) for s in self.sides}; seen, who = [], []
        for s in self.sides:
            for k, at in enumerate(self.at[s]):
                seen.append((at, (self.ankle[s][wrap(at)] - self.roll[s][k])[:, [0, 2]])); who.append((s, k))
        speed = np.zeros(3); flat = np.zeros((n, 3))
        if self.taken and seen:
            even = self.walks; go, v, spots = way(seen, n, dt, round_, .06, even); flat[:, [0, 2]] = go - go.mean(0) * round_
            if not even and not found.spin.any() and np.ptp(go, axis=0).max() < .01:
                flat[:] = 0
            if found.spin.any():
                flat -= flat[0]
            speed[2] = v[1] if even else 0
        self.speed = speed
        # Up and down: the floor under all, or one step after the other.
        up = {}
        if found.climbs:
            rate = found.floor[0, 1]; speed[1] = -rate; order = sorted(((at.mean(), s, k) for s in self.sides for k, at in enumerate(self.at[s]))); high = [np.median(self.ankle[s][wrap(self.at[s][k]), 1] + self.hips[wrap(self.at[s][k]), 1] - self.roll[s][k][:, 1] - rate * self.at[s][k] * dt) for _, s, k in order]
            rise = -rate * period * dt / len(order); base = np.mean([h - rise * i for i, h in enumerate(high)]); up = {(s, k): base + rise * i for i, (_, s, k) in enumerate(order)}
        lift = []
        for s, k in who:
            at = self.at[s][k]; pitch = angles(self.sides[s], self.foot[s][wrap(at)])[1]; there = self.roll[s][k][:, 1] + up.get((s, k), 0) - speed[1] * at * dt; lift.append((there - self.ankle[s][wrap(at), 1] - self.hips[wrap(at), 1])[abs(pitch) < 4])
        lift = np.concatenate(lift) if lift else np.zeros(0); self.lift = float(np.median(lift)) if len(lift) else 0.0
        self.body_at = self.hips + flat + (0, self.lift, 0); self.goes = flat
        # Where the ankles are: on their stance, and between two of them on the way they had.
        self.fixed = {}
        for s, leg in self.sides.items():
            old = self.ankle[s] + self.body_at
            if not self.at[s]:
                self.fixed[s] = None; self.ankle[s] = old; continue
            fixed = []
            for k, at in enumerate(self.at[s]):
                roll = self.roll[s][k]; over = flat[wrap(at)] + speed * (at * dt)[:, None] if self.taken else 0 * roll
                mean = (self.hips[wrap(at)] + self.ankle[s][wrap(at)] + over - roll); heavy = np.exp(-.5 * (angles(leg, self.foot[s][wrap(at)])[1] / 10) ** 2) + .02; spot = (mean * heavy[:, None]).sum(0) / heavy.sum()
                target = roll + spot * (1, 0, 1) + (0, up.get((s, k), 0), 0) - (speed * (at * dt)[:, None] if self.taken else 0); fixed.append((at, target))
            self.fixed[s] = fixed; self.ankle[s] = old

    def eased(self, own):
        """Where an ankle would have to turn farther than anybody's does, the sole gives way: it lies on its edge, or the heel comes up, or the foot goes along with the knee. Tells whether there was such a place."""
        body, any_ = self.body, False
        for s, leg in self.sides.items():
            joint = toon_limits.joints_of(body)[s + "Foot"]; a, b, c, _ = leg.bones; above, mine = body.world[b], body.world[c]; D = above @ own[:, c] @ mine.T; past = joint.beyond(D)
            if past.max() < .5:
                continue
            any_ = True; much = maximum_filter1d((past > 0).astype(float), 2 * int(.12 / self.dt) + 1, mode="wrap" if self.round else "nearest"); new = joint.limited(D, again=True)[0]
            shank = self.foot[s] @ np.swapaxes(D, 1, 2); v = vectors(shank @ new @ np.swapaxes(self.foot[s], 1, 2)) * much[:, None]; self.foot[s] = turns(smooth(v, .05, self.dt, self.round)) @ self.foot[s]
        if any_:
            self.placed()
        return any_

    def eased_toes(self, bends, round_, period):
        """The bend of the toes over the whole clip: on the floor as each stance has it; from the push-off they come back, and to the next stance they go, within a sixth of a second."""
        out = np.zeros((self.n, 1)); stands = np.zeros(self.n, bool); on = lambda at: at % period if round_ else at[(at >= 0) & (at < self.n)]
        for at, b in bends:
            out[on(at)] = np.maximum(out[on(at)], b); stands[on(at)] = True
        for at, b in bends:
            for first, way_, much in ((at[-1], 1, b[-1]), (at[0], -1, b[0])):
                for k in range(1, int(.20 / self.dt) + 1):
                    j = first + way_ * k; j = j % period if round_ else j
                    if 0 <= j < self.n and not stands[j]:
                        out[j] = np.maximum(out[j], much * np.exp(-.5 * (k * self.dt / .075) ** 2))
        if round_:
            out[-1] = out[0]
        return out

    def stands(self, s):
        """In which pictures a foot has its place on the floor."""
        out = np.zeros(self.n, bool); period = self.n - 1 if self.round else self.n
        for at in self.at[s]:
            out[at % period if self.round else at] = True
        if self.round:
            out[-1] = out[0]
        return out

    def apart_from(self, s):
        """How long before or after the nearest stance each picture of a foot is (seconds)."""
        on = np.flatnonzero(self.stands(s)); i = np.arange(self.n); far = abs(i[:, None] - on); far = np.minimum(far, self.n - 1 - far) if self.round else far; return far.min(1) * self.dt

    def over(self, s, low, ankle, period, round_):
        """How much higher the foot goes from one stance to the next, that the sole (its lowest point is at `low`) clears the floor, the longer the step the higher: as much as the floor asks in each picture (`raised`), not the whole step as much as the worst of them."""
        clear = self.clear[s] = np.zeros(self.n); out, spans = np.zeros(self.n), sorted((at[0], at[-1]) for at, _ in self.fixed[s]); ends = [(a[1], b[0]) for a, b in zip(spans, spans[1:])] + ([(spans[-1][1], spans[0][0] + period)] if round_ else [(-9, spans[0][0]), (spans[-1][1], self.n + 9)])
        for a, b in ends:
            at = np.arange(a + 1, b); at = at if round_ else at[(at >= 0) & (at < self.n)]
            if len(at):
                k = at % period if round_ else at; far = np.linalg.norm(np.ptp((ankle[k] + (self.speed * (at * self.dt)[:, None]))[:, [0, 2]], axis=0)); bell = np.sin(np.pi * (at - a) / (b - a)) ** 2; high = (SWISHES if self.strolls() else CLEARS) * min(far / .30, 1); full = bell > .4; clear[k] = np.minimum(np.minimum(at - a, b - at) * self.dt * LIFTS, high)
                need = np.maximum(np.maximum(high * bell, clear[k]) - low[k], 0); most = max((high - low[k] / np.maximum(bell, .4))[full].max(initial=0), 0); more = raised(ankle[:, 1], need, at, period if round_ else 0)
                room = (ankle[k, 1] + more).max() + ROOM - ankle[k, 1]; even = np.clip((room / np.maximum(bell, 1e-3)).min(), 0, most) * bell  # (one even rise and fall leaves the floor soonest; as much of it as does not take the foot higher than it must go)
                out[k] = raised(ankle[:, 1], np.maximum(need, even), at, period if round_ else 0)
        if round_:
            out[-1], clear[-1] = out[0], clear[0]
        return out

    def set_down(self, s, ankle):
        """Who turns with steps comes down onto the place, not along the floor: the way across is done a little before the sole is there."""
        spans = sorted((at[0], at[-1]) for at, _ in self.fixed[s])
        for (_, a), (b, _) in zip(spans, spans[1:]):
            if b - a > 6:
                at = np.arange(a, b + 1); u = (at - a) / (b - a); then = a + (b - a) * (u + EARLY * u * u * (1 - u)); ankle[a:b + 1, 0], ankle[a:b + 1, 2] = (np.interp(then, at, ankle[a:b + 1, i].copy()) for i in (0, 2))

    def lifted(self, s, ankle, stands, foot=None, toe=None, clear=0.0):
        """The way of an ankle with what is left of a sole in the floor by a hair, in the air, taken out of it; or as far over it as is `clear`."""
        if not self.found.climbs:
            ankle[:, 1] += np.where(stands, 0, np.maximum(clear - (self.sides[s].points(self.foot[s] if foot is None else foot, self.toe[s] if toe is None else toe)[..., 1].min(1) + ankle[:, 1]), 0))
        return ankle

    def legs(self, wide=0.0, knees=0.0):
        """(own turns, hips) of the whole clip with the legs laid anew."""
        n, body = self.n, self.body; round_ = self.round; period = n - 1 if round_ else n; hips = self.body_at.copy(); hips[:, 1] += self.calm * (hips[:, 1].mean() - hips[:, 1]); wide, knees = (np.broadcast_to(np.asarray(x, float), (n,)) for x in (wide, knees)); W0 = np.einsum("tij,tbjk->tbik", self.Y, self.W); ankles = {}
        for s, leg in self.sides.items():
            old, out = self.ankle[s], np.einsum("tij,j->ti", W0[:, 0] @ body.world[0].T, np.array((leg.out, 0, 0.0))); out = unit(smooth(out * (1, 0, 1), .1, self.dt, round_))
            if self.fixed[s] is None:
                ankles[s] = old + wide[:, None] * out; continue
            wrap = (lambda at: at % period) if round_ else (lambda at: at); fixed, far = [], []
            for at, target in self.fixed[s]:
                aside = out[wrap(at)].mean(0); far.append((at, np.full((len(at), 1), wide[wrap(at)].max()))); fixed.append((at, target + far[-1][1] * unit(aside * (1, 0, 1)) - old[wrap(at)]))
            now = old + carried_over(n, fixed, round_); now += np.maximum(wide[:, None] - carried_over(n, far, round_), 0) * out; on = self.found.on[s]
            if self.cut and not self.found.climbs:
                now[:, 1] = old[:, 1] + (now[:, 1] - old[:, 1]) * np.exp(-.5 * (self.apart_from(s) / FADES) ** 2)  # (how a sole rolls says how high the ankle stands, not how high it is to swing)
            if self.strolls():  # and nobody who walks kicks
                stood = float(leg.places[2][1]); high = now[:, 1] - stood; most = sum(leg.long); now[:, 1] -= (high - ending(high, *(share * most for share in HEEL))) * seen_from(self.apart_from(s) / LOOSENS)
            if not self.found.climbs:  # who swings passes over the floor, not through it
                now[:, 1] += self.over(s, leg.points(self.foot[s], self.toe[s])[..., 1].min(1) + now[:, 1], now, period, round_)
            if self.taken and not self.walks:
                self.set_down(s, now)
            stands = self.stands(s); now = landed(now, stands, round_)
            ankles[s] = self.lifted(s, now, stands)
        # The hips come down where a leg would not reach.
        joint = {s: np.einsum("tij,j->ti", W0[:, 0] @ body.world[0].T, leg.places[0] - body.place[0]) for s, leg in self.sides.items()}; short = np.zeros(n)
        for s, leg in self.sides.items():
            hip = hips + joint[s]; most = (REACH - np.where(self.stands(s), self.soft, 0)) * sum(leg.long); flat = np.linalg.norm((ankles[s] - hip)[:, [0, 2]], axis=1); high = ankles[s][:, 1] + np.sqrt(np.maximum(most ** 2 - flat ** 2, .01)); short = np.maximum(short, hip[:, 1] - high)
        if short.max() > 0:
            wide_ = max(int(.07 / self.dt), 1); hips[:, 1] -= smooth(maximum_filter1d(short, 2 * wide_ + 1, mode="wrap" if round_ else "nearest"), .05, self.dt, round_)
        if self.soft:  # a foot in the air need not be where only a straight leg gets it
            for s, leg in self.sides.items():
                stands = self.stands(s); line = ankles[s] - hips - joint[s]; far = np.linalg.norm(line, axis=1); near = ankles[s] + (np.where(stands, 1, softened(far, sum(leg.long), self.soft) / far) - 1)[:, None] * line; ankles[s] = self.lifted(s, landed(near, stands, round_), stands)
        own = self.own.copy(); own[:, 0] = W0[:, 0]
        for s, leg in self.sides.items():
            a, b, c, d = leg.bones; ahead = np.einsum("tij,j->ti", W0[:, a] @ leg.rest[0].T, leg.ahead); hip = hips + joint[s]; line = unit(ankles[s] - hip); ahead = swung(ahead, line, np.full(n, -leg.out * (knees + self.knee_out(s, line, ahead))))
            thigh, shank = bent(leg, hip, ankles[s], ahead); foot, toe = self.foot[s] @ leg.rest[2], self.toe[s] @ leg.rest[3]; above = W0[:, body.parent[a]]; T = lambda m: np.swapaxes(m, 1, 2)
            own[:, a], own[:, b] = T(above) @ thigh, T(thigh) @ shank; stands = self.stands(s)
            if self.even and not stands.all():  # in the air thigh and ankle go evenly from one stance to the next, and the shank points to where the foot was to be; only the floor may lift that
                own[:, a] = Rotation.from_quat(toon_smooth.between(same_way(Rotation.from_matrix(own[:, a]).as_quat()), stands, round_)).as_matrix(); P, W = walk(body, own, hips)
                shank = np.where(stands[:, None, None], shank, least(P[:, c] - P[:, b], ankles[s] - P[:, b]) @ W[:, b]); thigh = W[:, a]; own[:, b] = T(thigh) @ shank; P, W = walk(body, own, hips)
                turned = shank @ Rotation.from_quat(toon_smooth.between(same_way(Rotation.from_matrix(T(shank) @ foot).as_quat()), stands, round_)).as_matrix() @ T(foot); foot, toe = turned @ foot, turned @ toe
                if self.strolls():
                    turned = self.unpitched(s, foot @ leg.rest[2].T); foot, toe = turned @ foot, turned @ toe
                up = self.lifted(s, P[:, c].copy(), stands, foot @ leg.rest[2].T, toe @ leg.rest[3].T, (1 - self.skims) * self.clear[s] if s in self.clear else 0); more = up[:, 1] > P[:, c, 1] + 1e-5
                if more.any():
                    one, two = bent(leg, P[:, a], up, P[:, b] - P[:, a]); thigh, shank = np.where(more[:, None, None], one, thigh), np.where(more[:, None, None], two, shank); own[:, a], own[:, b] = T(above) @ thigh, T(thigh) @ shank
            own[:, c], own[:, d] = T(shank) @ foot, T(foot) @ toe
        return own, hips

    def jerks(self, own):
        """How far the worst picture of a hip, a knee or an ankle is over what `toon_smooth` lets through (1: just as much as that)."""
        return max(float(toon_smooth.faults(same_way(Rotation.from_matrix(own[:, b]).as_quat()), self.round)[0].max()) for leg in self.sides.values() for b in leg.bones[:3])

    def scrapes(self, own, hips):
        """How quickly (metres a second) the worst foot goes over the floor while it seems to stand: before it is really down, or when it has left already."""
        P, W = walk(self.body, own, hips); worst = 0.0
        for leg in self.sides.values():
            for end in ("heel", "ball"):
                x = leg.end(P, W, end); v = np.diff(x, axis=0) / self.dt + self.speed; high = x[1:, 1] - max(np.percentile(x[:, 1], 8), 0)
                for more in (1.0, 1.25):  # (one that is just not seen so is on the edge of it)
                    for a, b in runs((high < more * SEEN[0]) & (abs(v[:, 1]) < more * SEEN[1]), self.round):
                        if b - a >= 5:
                            worst = max(worst, float(np.linalg.norm(v[np.arange(a + 1, b - 1) % len(v)][:, [0, 2]].mean(0))))
        return worst

    def loosened(self):
        """A foot that goes evenly does not make an even leg: near the end of its length a finger's breadth of way is thirty degrees of the knee, and the thigh nods. The least that keeps a leg from that is found: first thigh and ankle go
        evenly while the foot is in the air (`even`), and if it must the foot rises less quickly for that (`skims`); then the foot leaves a picture sooner, and comes down one later (`cut`, pictures: held on the toes until the hips have left, the knee stops half way and goes on); then the leg does not get so straight (`soft`): who lands bends the knee a little more, the hips a little lower, and the foot in the air does not reach out so far. Last the hips go up and
        down less (`calm`, a share). (Only of who walks: how low somebody else goes they mean.) Each has its price (`PRICES`), and so has a foot that scrapes, so that a jerk no leg can be rid of does not cost the walk its looks."""
        if not any(self.at.values()):
            return
        found, all_, foot = [], self.at, self.foot

        def tried(ways):
            """Whether this will do; and it is written down."""
            self.even, self.skims, self.soft, self.calm, cut = ways
            if cut != self.cut:
                self.cut, self.foot, self.at = cut, foot, {s: [at[cut // 2:len(at) - (cut + 1) // 2] for at in all_[s]] for s in all_}; self.placed(); self.at_ease()
            own, hips = self.legs(); over, scrapes = self.jerks(own), 11 * max(self.scrapes(own, hips) - SCRAPES, 0) if self.walks else 0; found.append((max(over, 1) + scrapes + float(np.dot(PRICES, ways)), ways)); return over <= 1 and not scrapes
        if not any(tried((even, skims, 0.0, 0.0, cut)) for cut in (range(3) if self.walks and all(len(at) >= SHORT for ats in all_.values() for at in ats) else (0,)) for even, skims in ((False, 0.0), *((True, x) for x in LOWER))) and self.walks:
            cut = min(found)[1][-1]; any(tried((True, skims, soft, calm, cut)) for calm in CALMER for skims in LOWER for soft in SOFTER)
        tried(min(found)[1])

    def at_ease(self):
        """Gives way to the ankles until none is past what it can."""
        for _ in range(3):
            if not self.eased(self.legs()[0]):
                break

    def knee_out(self, s, line, ahead):
        """How far (degrees) the knee must look outwards to look where the standing foot does; one for the whole clip."""
        if not self.walks or not self.at[s]:
            return 0.0
        leg = self.sides[s]; period = self.n - 1 if self.round else self.n; at = np.unique(np.concatenate([a % period if self.round else a for a in self.at[s]])); toes = (self.foot[s] @ leg.ahead)[at]; a = ahead[at] * (1, 0, 1); off = np.degrees(np.arctan2(np.cross(a, toes * (1, 0, 1))[:, 1], (a * toes).sum(1)))
        off = leg.out * float(np.median(off)); return float(np.sign(off) * max(abs(off) - 4, 0))

    def clip(self, own, hips, like):
        turns_ = {n: np.round(same_way(Rotation.from_matrix(own[:, self.body.of[n]]).as_quat()), 6).tolist() for n in like["turns"] if n in self.body.of}
        return {**like, "times": np.round(self.t, 5).tolist(), "turns": {**{n: v for n, v in like["turns"].items() if n not in turns_}, **turns_}, "hips": np.round(hips, 5).tolist()}


class Both:
    """How deep one leg is in the other: the points of thighs (from a hand below the crotch on) and shanks with what is worn on them."""

    def __init__(self, worn):
        body = worn.body; self.worn = worn; self.of, self.few = {}, {}
        for s in SIDES:
            hip, ankle = body.at(s + "UpLeg"), body.at(s + "Foot"); at = np.flatnonzero(np.isin(worn.strong, (s + "UpLeg", s + "Leg", s + "Foot")) & (body.points[:, 1] < hip[1] - .22 * (hip[1] - ankle[1]))); knee = body.at(s + "Leg")
            up = worn.points[at, 1] > knee[1]; axis = np.where(up[:, None], hip + (knee - hip) * ((hip[1] - worn.points[at, 1]) / (hip[1] - knee[1]))[:, None], knee + (ankle - knee) * np.clip((knee[1] - worn.points[at, 1]) / (knee[1] - ankle[1]), 0, 1)[:, None])
            away = worn.points[at] - axis; ok = (away * body.normals[at]).sum(1) > -.2 * np.linalg.norm(away, axis=1); at = at[ok]; at = self.of[s] = at[::max(len(at) // 2500, 1)]; self.few[s] = max(int((worn.strong[at] != s + "Foot").sum()) // 60, 3)  # (many points of a sandal do not make a thigh touch less)

    def deep(self, own, hips):
        return float(self.each(own, hips)[1].max())

    def each(self, own, hips):
        """(pictures, how deep in each, metres): ten a second, and thirty at least."""
        w = self.worn; P, W = walk(w.body, own, hips); at_ = np.unique(np.linspace(0, len(own) - 1, max(30, len(own) // 3)).round().astype(int)); out = np.zeros(len(at_))
        for k, i in enumerate(at_):
            put = {}
            for s in SIDES:
                at = self.of[s]; T = np.einsum("bij,bkj->bik", W[i], w.body.world)[w.order[at]]; put[s] = w.posed(P, W, i, at), unit(np.einsum("vk,vkij,vj->vi", w.weights[at], T, w.body.normals[at]))
            (p, a), (q, b) = put["Left"], put["Right"]
            for wall, ways, part, few in ((p, a, q, self.few["Right"]), (q, b, p, self.few["Left"])):
                far, near = cKDTree(wall).query(part, distance_upper_bound=.10); ok = np.isfinite(far)
                if ok.any():
                    along = ((wall[near[ok]] - part[ok]) * ways[near[ok]]).sum(1); d = np.sort(np.where(along > .6 * far[ok], along, 0)); out[k] = max(out[k], float(d[-few:].mean()))
        return at_, out


def apart(plan, both):
    """The legs with the least that keeps one out of the other: (own, hips, wide, knees, deep). Of who walks one width for all the steps; else only where and while it is needed."""
    if not plan.walks:
        n = plan.n; wide = np.zeros(n); own, hips = plan.legs(); at, deep = both.each(own, hips); best = own, hips, wide, 0 * wide, float(deep.max())
        for _ in range(7):
            if deep.max() < 2 * TOUCH:
                break
            need = np.zeros(n); np.maximum.at(need, at, np.where(deep > 2 * TOUCH, .7 * (deep - 2 * TOUCH) + .003, 0)); near = max(int(.12 / plan.dt), 1); need = smooth(maximum_filter1d(need, 2 * near + 1, mode="wrap" if plan.round else "nearest"), .07, plan.dt, plan.round)
            wide = np.minimum(wide + need, WIDE[-1]); knees = np.minimum(250 * wide, KNEES[-1]); own, hips = plan.legs(wide, knees); at, deep = both.each(own, hips)
            if deep.max() < best[4] - .0005:
                best = own, hips, wide, knees, float(deep.max())
        return best
    best = None; costs = sorted((1000 * w + 1.2 * k, w, k) for w in WIDE for k in KNEES if k <= 4 + 200 * w)
    own, hips = plan.legs(); deep = both.deep(own, hips); best = (max(deep - TOUCH, 0) * 10000, own, hips, 0.0, 0.0, deep)
    for cost, w, k in costs[1:]:
        if best[0] <= cost:
            break
        own, hips = plan.legs(w, k); deep = both.deep(own, hips); whole = cost + max(deep - TOUCH, 0) * 10000
        if whole < best[0]:
            best = whole, own, hips, w, k, deep
    return best[1:]


def judged(plan, own, hips):
    """[how fast standing feet slide (metres a second), how far their soles are off the floor (metres)] of a movement with the stances of a plan."""
    P, W = walk(plan.body, own, hips); slid, off = [0.0], [0.0]; period = plan.n - 1 if plan.round else plan.n
    for s, leg in plan.sides.items():
        b, c, k = leg.bones[2], leg.bones[3], leg; q = k.points(W[:, b] @ k.rest[2].T, W[:, c] @ k.rest[3].T) + P[:, b, None]
        for at in plan.at[s]:
            on = at % period if plan.round else at; x = q[on] + (plan.speed * (at * plan.dt)[:, None])[:, None]; low = x[..., 1].min(1)
            if len(at) > 3:
                w = np.exp(-(x[..., 1] - low[:, None]) / .003); w = (w[1:] + w[:-1]) / 2; w /= w.sum(1, keepdims=True); v = np.einsum("tv,tvi->ti", w, np.diff(x, axis=0))[:, [0, 2]] / plan.dt; slid.append(float(np.linalg.norm(v[1:-1].mean(0)) + np.linalg.norm(v[1:-1], axis=1).mean()) / 2)
                if not plan.found.climbs:
                    off.append(float(np.median(abs(low))))
    return max(slid), max(off)


def repaired(worn, clip, name=""):
    """The clip with feet that stand and legs beside each other, and what was done (see above)."""
    clip_, plan = clip, Plan(worn, clip, name)
    if not plan.good:
        return clip_, {}
    both = worn.__dict__.setdefault("_both_legs", None) or Both(worn); worn._both_legs = both
    if "speed" in clip:  # good as it is?
        plan.speed, speed = np.array(clip["speed"], float), plan.speed; slid, off = judged(plan, *plan.before); plan.speed = speed
        if off < 2 * FINE[0] and slid < FINE[1] and plan.off < FINE[3] and both.deep(*plan.before) < 3 * TOUCH:
            return clip_, {}
    slid, off = judged(plan, plan.own, plan.hips); deep = both.deep(plan.own, plan.hips)
    sunk = -min(float((leg.points(plan.W[:, leg.bones[2]] @ leg.rest[2].T, plan.W[:, leg.bones[3]] @ leg.rest[3].T)[..., 1].min(1) + plan.P[:, leg.bones[2], 1]).min()) for leg in plan.sides.values()) if plan.walks and not plan.found.climbs else 0  # (a stance of three pictures says nothing of its sole)
    if max(off, sunk) < FINE[0] and slid < FINE[1] and deep < FINE[2] and not (plan.round and plan.off > FINE[3]) and not plan.found.spin.any():
        return clip_, {}
    plan.at_ease(); plan.loosened(); own, hips, wide, knees, now = apart(plan, both)
    for _ in range(3):
        if not plan.eased(own):
            break
        own, hips = plan.legs(wide, knees); now = both.deep(own, hips)
    slid_, off_ = judged(plan, own, hips); wide, knees = np.max(wide), np.max(knees)
    told = dict(stances=sum(len(a) for a in plan.at.values()), slid=[round(100 * slid, 1), round(100 * slid_, 1)], sole=[round(1000 * off, 1), round(1000 * off_, 1)], legs=[round(1000 * deep, 1), round(1000 * now, 1)], wide=round(1000 * wide), knees=round(float(knees)), **{k: getattr(plan, k) for k in ("skims", "soft", "calm", "cut") if getattr(plan, k)})
    if plan.walks:
        told["speed"] = [round(float(v), 3) + 0.0 for v in plan.speed]
    if plan.found.spin.any():
        told["turn"] = round(float(plan.yaw[-1]), 1); told["goes"] = np.round(plan.goes[-1], 3).tolist()
    if plan.off > FINE[3] and plan.off < .08:
        told["round"] = round(100 * plan.off, 1)
    done = plan.clip(own, hips, clip)
    if plan.walks:
        done["speed"] = told["speed"]
    return done, told


def main(argv):
    body, clips, out, *names = argv; worn = Worn.read(body); all_ = json.loads(Path(clips).read_text())["clips"]; done = {}
    for name in names or all_:
        done[name], told = repaired(worn, all_[name], name); print(f"  {name:22s}", " ".join(f"{k} {v}" for k, v in told.items()) or "as it was", flush=True)
    Path(out).write_text(json.dumps({"clips": done}))


if __name__ == "__main__":
    main(sys.argv[1:])
