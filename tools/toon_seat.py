"""
Who sits, sits: on one seat of one height, thighs level, feet flat on the floor and still, down and up again in one way. And hands that rest on the thighs lie on them.

    from toon_seat import repaired, seat_of
    clip, told = repaired(worn, clip, name)     # worn = toon_clear.Worn; the very same clip when nobody sits in it
    seat_of(worn)                               # the height (m) of the seat this body sits on with level thighs, for the game to know before any clip

or  python tools/toon_seat.py BODY.glb CLIPS.json OUT.json [NAME ...]

The game's clips were made on a slim body and a chair nobody told the height of: ours sank 2 to 4 cm deep or hovered over it, a foot or both off the floor, and the way from standing to the seat had been taken out of
the hips, so that the feet slid 40 cm over the floor instead of the seat coming nearer. Here that way is given back: who sits is where they were, and stands so far before the seat as `told["travel"]` says.

Who sits is known by the balance: the thighs are level and the weight of the body is behind both heels, so that they would fall if nothing were under them. Somebody who squats has it over the feet.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, gaussian_filter1d, label, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
from toon_moves import frame, unit  # noqa: E402

RATE, SIDES = clear.RATE, clear.SIDES
UP = np.array([0.0, 1.0, 0.0])
# What the parts of a person weigh, as shares, and between which joints each of them lies (its middle of mass a little nearer to the first).
WEIGHTS = (("Hips", "Neck", .50, .45), ("Neck", "HeadTop_End", .08, .5)) + tuple((s + a, s + b, w, at) for s in SIDES for a, b, w, at in (("Arm", "ForeArm", .028, .44), ("ForeArm", "Hand", .022, .5), ("UpLeg", "Leg", .100, .43), ("Leg", "Foot", .046, .43), ("Foot", "ToeBase", .014, .5)))
LEVEL, BEHIND = 24.0, .045  # degrees a thigh may slope and still be that of somebody who sits; metres the weight is behind the heels then, and at most before them for a while
LOW, SLOW, RISE = .025, .15, .15  # an end of a foot carries that is no higher than this over the lowest one, and hardly moves (m/s) along the floor and up


ASIDE, THICK = 16.0, .010  # degrees a leg may go aside to lie over the other one, and how deep (m) the two may stay in each other then: thicker ones are not crossed but stand side by side


# ---- where a body sits
def middle(P, of):
    """The place between the two hips."""
    return (P[:, of["LeftUpLeg"]] + P[:, of["RightUpLeg"]]) / 2


def weight(P, of):
    """Where the weight of a person is, frame by frame."""
    have = [(a, b, w, at) for a, b, w, at in WEIGHTS if a in of and b in of]
    return sum(w * (P[:, of[a]] * (1 - at) + P[:, of[b]] * at) for a, b, w, at in have) / sum(w for *_, w, _ in have)


def ahead(W, body):
    """Which way the hips look, along the floor."""
    v = W[:, body.of["Hips"]] @ (body.world[body.of["Hips"]].T @ np.array([0, 0, 1.0])); v[:, 1] = 0; return unit(v)


def sits(worn, P, W, ends=None):
    """On which frames somebody sits."""
    body, of = worn.body, worn.body.of; way = ahead(W, body); ends = ends or feet(worn, P, W); along = lambda p: (p * way).sum(1); slope = lambda s: np.degrees(np.arcsin(np.clip(unit(P[:, of[s + "Leg"]] - P[:, of[s + "UpLeg"]])[:, 1], -1, 1)))
    heel = np.mean([np.min([along(e) for e in ends[s]], axis=0) for s in SIDES], axis=0); off = heel - along(weight(P, of)); level = np.all([abs(slope(s)) < LEVEL for s in SIDES], axis=0); m = len(level)
    if m < 10:
        return level & (off > BEHIND)
    wide = np.ones(9, bool); level = binary_opening(binary_closing(np.pad(level & (off > -BEHIND), 9, mode="edge"), wide), wide)[9:-9]; on = np.zeros(m, bool); high = middle(P, of)[:, 1]
    for a, z in runs(level):  # (Who sits and bends forward to laugh has the weight over the feet for a moment.)
        i = np.arange(a, z + 1); near = abs(high[i] - np.median(high[i])) < .03; first, last = np.flatnonzero(near)[[0, -1]]; on[a + first:a + last + 1] = (off[i] > .6 * BEHIND).mean() > .25
    return on


def level_of(body):
    """How high the hips are when the thighs are level and the shins upright over flat feet."""
    return float(np.mean([body.at(s + "Leg")[1] for s in SIDES])) - body.floor


def under(worn, P, W, i):
    """How high the lowest of seat and thighs is on a frame: that is what they sit on."""
    rows = worn.__dict__.setdefault("_under", None)
    if rows is None:
        body = worn.body; leg = {s: (body.at(s + "UpLeg"), body.at(s + "Leg")) for s in SIDES}; rows = []
        for s, (a, b) in leg.items():
            q = np.flatnonzero(worn.strong == s + "UpLeg"); u = (worn.points[q] - a) @ (b - a) / ((b - a) @ (b - a)); rows.append(q[(u < .75) & np.isin(worn.body.part[q], ("skin", "bottom"))])
        rows = worn._under = np.concatenate(rows)
    return float(np.percentile(worn.posed(P, W, i, rows)[:, 1], 2))


def sat(worn, level):
    """How high the seat is under this body when its hips are so high over the floor (m), shins upright and feet flat."""
    body = worn.body; own = body.turn[None].copy(); P, W = clear.walk(body, own, body.place[None, 0] * [1, 0, 1] + [0, level + body.floor + body.place[0, 1] - body.at("LeftUpLeg")[1], 0])
    for s in SIDES:
        a, b = body.at(s + "UpLeg"), body.at(s + "Leg"); fall = min(level - level_of(body), .8 * np.linalg.norm(b - a)); to = P[:, body.of[s + "UpLeg"]] + [[0, body.at(s + "Foot")[1] - b[1] - fall, np.sqrt(((b - a) ** 2).sum() - fall ** 2)]]; legged(body, P, W, s, to, W[:, body.of[s + "Foot"]])
    return under(worn, P, W, 0)


def seat_of(worn):
    """The height of the seat this body sits on with level thighs and flat feet."""
    return round(sat(worn, level_of(worn.body)), 3)


def level_for(worn, height):
    """How high the hips are of this body on a seat of that height."""
    low = level_of(worn.body); low, high = low - .12, low + .25
    for _ in range(12):
        mid = (low + high) / 2; low, high = (mid, high) if sat(worn, mid) < height else (low, mid)
    return mid


# ---- legs
def bent(body, P, W, joints, goal, axis, front):
    """Puts the end of a limb at `goal` (frames, 3): its two bones keep their length, the joint between them stays a hinge and goes on pointing where it pointed. `joints`: hip, knee and ankle, or shoulder, elbow and wrist;
    `axis`: that hinge as the body rests, `front`: which way it points then. P and W are changed."""
    up, low, end = joints; a, b = (float(np.linalg.norm(body.place[j] - body.place[i])) for i, j in ((up, low), (low, end))); first, mid, last = P[:, up].copy(), P[:, low].copy(), P[:, end].copy(); u, l = unit(mid - first), unit(last - mid); of_rest = lambda v: W[:, up] @ (body.world[up].T @ np.asarray(v, float))
    # The hinge: square to both bones where it is bent, and what its bone says where the limb is straight.
    said = of_rest(axis); it = np.cross(l, u); size = np.linalg.norm(it, axis=1, keepdims=True); it = np.where((it * said).sum(1, keepdims=True) < 0, -it, it); k = np.clip((size - .10) / .20, 0, 1); hinge = unit((1 - k) * said + k * it / np.maximum(size, 1e-9))
    far = goal - first; d = np.clip(np.linalg.norm(far, axis=1), abs(a - b) + 1e-4, (a + b) * .9995); far = unit(far); swing = clear.least(unit(last - first), far); new = np.einsum("tij,tj->ti", swing, hinge); new = unit(new - (new * far).sum(1, keepdims=True) * far)
    out = np.cross(new, -far); out = np.where((out * np.einsum("tij,tj->ti", swing, of_rest(front))).sum(1, keepdims=True) < 0, -out, out); c = np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1)
    mid_ = first + far * (a * c)[:, None] + out * (a * np.sqrt(1 - c * c))[:, None]; last_ = first + far * d[:, None]
    for i, old, now in ((up, u, unit(mid_ - first)), (low, l, unit(last_ - mid_))):
        W[:, i] = frame(now, new) @ np.swapaxes(frame(old, hinge), 1, 2) @ W[:, i]
    P[:, low], P[:, end] = mid_, last_


def legged(body, P, W, side, goal, turn, toe=None):
    """Puts the ankle of a leg at `goal` (frames, 3), the foot turned as `turn`: hip and knee give way. P and W are changed."""
    foot, tip = (body.of[side + n] for n in ("Foot", "ToeBase")); bent(body, P, W, [body.of[side + n] for n in ("UpLeg", "Leg", "Foot")], goal, (1, 0, 0), (0, 0, 1)); W[:, foot] = turn; P[:, tip] = P[:, foot] + turn @ body.local[tip]; W[:, tip] = turn @ (body.turn[tip] if toe is None else toe)
    for i in range(len(body.names)):
        if body.parent[i] == tip:
            P[:, i] = P[:, tip] + W[:, tip] @ body.local[i]; W[:, i] = W[:, tip] @ body.turn[i]


def soles(worn):
    """{side: (heel, ball)}: a place under each end of a foot, each on its bone."""
    if not hasattr(worn, "_soles"):
        out = {}
        for s in SIDES:
            q = np.flatnonzero(np.isin(worn.strong, [s + "Foot", s + "ToeBase"])); p = worn.points[q]; low = q[p[:, 1] < p[:, 1].min() + .015]; o = np.argsort(worn.points[low][:, 2]); n = min(12, len(low) // 2 or 1); out[s] = []
            for some in (low[o[:n]], low[o[-n:]]):
                names, many = np.unique(worn.strong[some].astype(str), return_counts=True); out[s].append((worn.body.of[names[many.argmax()]], worn.points[some].mean(0)))
        worn._soles = out
    return worn._soles


def on_bone(body, P, W, bone, place):
    return P[:, bone] + W[:, bone] @ (body.world[bone].T @ (place - body.place[bone]))


def feet(worn, P, W):
    """{side: (heel, ball)}: where the ends of the feet are, frame by frame."""
    return {s: [on_bone(worn.body, P, W, b, p) for b, p in both] for s, both in soles(worn).items()}


def speed(x):
    """Metres a second, frame by frame."""
    return np.gradient(gaussian_filter1d(x, 1, axis=0, mode="nearest"), axis=0) * RATE if len(x) > 2 else np.zeros_like(x)


def carried(ends, low):
    """How far each end of each foot carries (sides, ends, frames), 0 to 1. `low`: how high the lowest is."""
    h = np.array([[e[:, 1] for e in ends[s]] for s in SIDES]) - low; up = np.array([[abs(speed(e[:, 1])) for e in ends[s]] for s in SIDES]); return np.clip(1.6 - h / LOW, 0, 1) * np.clip(2 - up / RISE, 0, 1)


def floor_speed(ends, low, on):
    """How fast the floor goes past under the feet that carry, frame by frame: nought where they sit (`on`). That is the way that was taken out of the hips."""
    c = carried(ends, low) ** 2; v = np.array([[speed(e)[:, [0, 2]] for e in ends[s]] for s in SIDES]); some = c.sum((0, 1)); v = (v * c[..., None]).sum((0, 1)) / np.maximum(some, 1e-6)[:, None]; v = np.where((some > .2)[:, None], v, np.nan)
    if np.isnan(v).all():
        return np.zeros((len(low), 2))
    at = np.arange(len(v)); good = ~np.isnan(v[:, 0]); v = np.stack([np.interp(at, at[good], v[good, k]) for k in range(2)], 1); return v * (1 - on)[:, None]


def runs(on, least=1):
    """[(first, last)] of the stretches in which something is so."""
    n, many = label(on); return [(int(a[0]), int(a[-1])) for k in range(many) for a in [np.flatnonzero(n == k + 1)] if len(a) >= least]


def eased(u):
    u = np.clip(u, 0, 1); return u * u * u * (10 - 15 * u + 6 * u * u)


def turn_about_up(W, body, foot):
    """Which way a foot points along the floor (radians from the way it lies at rest)."""
    r = W[:, foot] @ body.world[foot].T; v = r @ np.array([0, 0, 1.0]); u = r @ UP; v = np.where(abs(v[:, 1:2]) > .9, -u * np.sign(v[:, 1:2]), v); return np.unwrap(np.arctan2(v[:, 0], v[:, 2]))


def planted(worn, P, W, on):
    """Goals for both feet: one that carries stands still on the floor, and flat as long as heel and ball are both down; between two such places it goes over from one to the other as it did, a little higher when it dragged.
    {side: (ankle, turn of the foot, turn of the toes)}, frame by frame. `on`: where they sit (there a foot that is hardly off the floor stands on it)."""
    body, of = worn.body, worn.body.of; ends = feet(worn, P, W); m = len(P); out = {}; high = np.array([[e[:, 1] for e in ends[s]] for s in SIDES]); low = high.min((0, 1)); c = carried(ends, low); own = high.min(1) - low
    for k, s in enumerate(SIDES):
        f, tip = of[s + "Foot"], of[s + "ToeBase"]; yaw = turn_about_up(W, body, f); slip = np.min([np.linalg.norm(speed(e)[:, [0, 2]], axis=1) + 9 * (c[k, j] < .4) for j, e in enumerate(ends[s])], axis=0); spin = abs(np.degrees(speed(yaw[:, None])[:, 0])) if m > 2 else np.zeros(m)
        stands = (slip < SLOW) & (spin < 50) | on & (own[k] < .05) & (np.linalg.norm(speed(ends[s][1])[:, [0, 2]], axis=1) < SLOW); stands = binary_closing(np.pad(stands, 3, mode="edge"), np.ones(4, bool))[3:-3] if m > 6 else stands; legs = runs(stands, min(m, 5)); toes = np.swapaxes(W[:, f], 1, 2) @ W[:, tip]
        ankle, turn = P[:, f].copy(), W[:, f].copy()
        if not legs:
            out[s] = ankle, turn, toes; continue
        flat = eased(1.5 - abs(ends[s][0][:, 1] - ends[s][1][:, 1]) / .02); flat = np.maximum(flat, eased(gaussian_filter1d(on.astype(float), 3, mode="nearest") * 1.5) * (own[k] < .06)); flat = gaussian_filter1d(flat, 2, mode="nearest") if m > 6 else flat
        change, spun, held = np.zeros((m, 3)), np.zeros(m), np.zeros(m, bool); go = {}
        for a, z in legs:
            i = np.arange(a, z + 1); w = np.maximum(flat[i], .05); y = float((yaw[i] * w).sum() / w.sum()); level = Rotation.from_rotvec([0, y, 0]).as_matrix(); ball = np.average(ends[s][1][i], 0, w); heel = np.average(ends[s][0][i], 0, w); b0, p0 = soles(worn)[s][1]; b1, p1 = soles(worn)[s][0]
            # Where the foot lies flat: its middle where the middle of the ends was.
            place = (ball + heel) / 2; rest = (p0 + p1) / 2; stand = place - level @ (rest - body.place[f]); stand[1] = body.place[f][1] - body.floor; fixed = [stand + level @ (p - body.place[f]) for p in (p1, p0)]
            R = Rotation.from_rotvec(Rotation.from_matrix(Rotation.from_rotvec(np.outer(y - yaw[i], UP)).as_matrix() @ W[i][:, f]).as_rotvec()).as_matrix(); flat_ = np.repeat((level @ body.world[f])[None], len(i), 0); R = part(R, flat_, flat[i]); T = part(toes[i], np.repeat(body.turn[tip][None], len(i), 0), flat[i]); G = np.stack([P[i, f]] * 2)
            for j, (bone, p) in enumerate(((b1, p1), (b0, p0))):  # the ankle, for that end to be where it stands
                where = R @ (body.world[f].T @ (p - body.place[f])) if bone == f else R @ body.local[tip] + R @ T @ (body.world[tip].T @ (p - body.place[tip])); G[j] = fixed[j] - where
            share_ = c[k][:, i]; u = np.clip(share_[1] / np.maximum(share_.sum(0), 1e-6), 0, 1); u = np.where(share_.sum(0) < .2, .5, u); u = u * (1 - flat[i]) + .5 * flat[i]; u = gaussian_filter1d(u, 2, mode="nearest") if len(i) > 4 else u
            ankle[i] = G[0] * (1 - u)[:, None] + G[1] * u[:, None]; turn[i] = R; toes[i] = T; held[i] = True; go[a, z] = y
        for (a, z), (a1, z1) in zip(legs[:-1], legs[1:]):  # on the way from one place to the next
            i = np.arange(z + 1, a1)
            if not len(i):
                continue
            u = eased((i - z) / (a1 - z)); d0, d1 = ankle[z] - P[z, f], ankle[a1] - P[a1, f]; t0, t1 = (turn[q] @ W[q, f].T for q in (z, a1)); far = np.linalg.norm((ankle[a1] - ankle[z])[[0, 2]]); clear_ = min(.045, .25 * far) * np.sin(np.pi * u) ** 2
            ankle[i] = P[i, f] + d0 * (1 - u)[:, None] + d1 * u[:, None]; mix = part(np.repeat(t0[None], len(i), 0), np.repeat(t1[None], len(i), 0), u); turn[i] = mix @ W[i, f]; q0, q1 = ((toes_ @ (np.swapaxes(W[q, f], -1, -2) @ W[q, tip]).T) for toes_, q in ((toes[z], z), (toes[a1], a1))); toes[i] = part(np.repeat(q0[None], len(i), 0), np.repeat(q1[None], len(i), 0), u) @ toes[i]
            ankle[i, 1] = np.maximum(ankle[i, 1], body.place[f][1] - body.floor + clear_) if own[k][i].max() < .10 else ankle[i, 1] + 0
        for (a, z), i in ((legs[0], np.arange(0, legs[0][0])), (legs[-1], np.arange(legs[-1][1] + 1, m))):  # before the first and after the last it keeps the change of that
            if len(i):
                q = a if i[0] == 0 else z; r = turn[q] @ W[q, f].T; ankle[i] = P[i, f] + ankle[q] - P[q, f]; turn[i] = r @ W[i, f]
        out[s] = ankle, turn, toes
    return out


def part(A, B, u):
    """So far (0 to 1) from the turns A to the turns B."""
    return Rotation.from_rotvec(Rotation.from_matrix(B @ np.swapaxes(A, 1, 2)).as_rotvec() * np.asarray(u)[:, None]).as_matrix() @ A


def within_reach(body, P, goals, most=.998):
    """How much lower the hips must be on each frame for both feet to get where they stand, slowly down and up."""
    of = body.of; need = np.zeros(len(P))
    for s, (ankle, *_) in goals.items():
        long_ = most * (body.long(s + "UpLeg", s + "Leg") + body.long(s + "Leg", s + "Foot")); d = ankle - P[:, of[s + "UpLeg"]]; side = np.linalg.norm(d[:, [0, 2]], axis=1); need = np.maximum(need, -d[:, 1] - np.sqrt(np.maximum(long_ ** 2 - side ** 2, 1e-6)))
    return gaussian_filter1d(maximum_filter1d(need, 9, mode="nearest"), 3, mode="nearest") if len(P) > 9 else need


def shifted(P, by):
    P += by[:, None]; return P


def own_of(body, W):
    """The turn of every bone against the one it hangs on."""
    own = W.copy()
    for i, j in enumerate(body.parent):
        if j >= 0:
            own[:, i] = np.swapaxes(W[:, j], 1, 2) @ W[:, i]
    return own


def seated(worn, P, W, on, height):
    """Lays the hips on the seat and puts the feet on the floor: P and W are changed. `on`: where they sit; `height`: how high the hips are then. Gives (the way the hips went that had been taken out, how the hips were lifted)."""
    body, of = worn.body, worn.body.of; m = len(P); ends = feet(worn, P, W); low = np.array([[e[:, 1] for e in ends[s]] for s in SIDES]).min((0, 1)); soft = gaussian_filter1d(on.astype(float), 2, mode="nearest") if m > 6 else on.astype(float)
    # Along the floor: what carries stands still, and who sits does.
    go = np.zeros((m, 2))
    if not on.all():
        # (On the last bit down the hips still go back.)
        deep = binary_erosion(np.pad(on, 8, mode="edge"), np.ones(17, bool))[8:-8]; v = floor_speed(ends, low, gaussian_filter1d((deep if deep.any() else on).astype(float), 2, mode="nearest")); go[1:] = -np.cumsum((v[1:] + v[:-1]) / 2, axis=0) / RATE; go = gaussian_filter1d(go, 2, axis=0, mode="nearest"); go -= np.median(go[on], axis=0)
    # Up: as high over the floor as the feet say while they stand, and of who sits one height; in between the way down is stretched to end there.
    mid = middle(P, of)[:, 1]; was = float(np.median(mid[on])); stand = float(np.percentile((mid - low)[~on], 95)) if (~on).any() else was + .4; over = np.clip((mid - was) / max(stand - was, .1), 0, 1); y = mid - low * over; h = (y - was) * (stand - height) / max(stand - was, .1); e = .012; h = np.where(h > e, h, np.where(h < -e, 0, (h + e) ** 2 / (4 * e)))
    h = h * (1 - eased(soft * 1.6 - .3)) + np.minimum(h, .002) * eased(soft * 1.6 - .3) if m > 6 else np.zeros(m); lift = height + h - mid; lift = gaussian_filter1d(lift, 1.5, mode="nearest") if m > 6 else lift
    # What lies on the seat stays there and the hips rock over it: with the place between the hips held fast the seat slid to and fro under who laughs.
    down = W[:, of["Hips"]] @ (body.world[of["Hips"]].T @ (-UP * .10)); at = middle(P, of) + down; at[:, [0, 2]] += go; rock = np.median(at[on], axis=0) - at; rock[:, 1] = 0; k = eased(gaussian_filter1d(maximum_filter1d(on.astype(float), 7, mode="nearest"), 4, mode="nearest"))[:, None] if m > 9 else 1.0
    by = rock * k; by[:, [0, 2]] += go; by[:, 1] = lift; shifted(P, by); return go, lift


# ---- one leg over the other
class Leg:
    """The outside of a leg with what is worn on it: places to look at, and surfaces to be out of."""

    def __init__(self, worn, side):
        names = [side + n for n in ("UpLeg", "Leg", "Foot", "ToeBase")]; mine = np.isin(worn.strong, names); self.body = worn.body; self.sheets = []; self.worn = worn; part_ = worn.body.part
        for ps in (("skin",), ("bottom",), ("shoes",)):
            tri = np.concatenate([x.triangles for x in worn.shells["Left"].values()]); tri = tri[(tri < len(worn.points)).all(1)]; tri = tri[(mine & np.isin(part_, ps))[tri].all(1)]
            for one in clear.pieces(tri, worn.points)[:2]:
                faces, new = clear.lids(one, worn.points, len(worn.points)); rows, one_ = np.unique(np.concatenate([one, faces]), return_inverse=True); old = rows[rows < len(worn.points)]; added = [new[k - len(worn.points)] for k in rows[rows >= len(worn.points)]]; rest = np.concatenate([worn.points[old]] + [(w @ worn.points[r])[None] for r, w in added])
                self.sheets.append((old, added, clear.Shell(one_.reshape(-1, 3), rest, np.arange(len(one) + len(faces)) >= len(one))))
        a, b = worn.body.at(side + "UpLeg"), worn.body.at(side + "Foot"); q = np.flatnonzero(mine & np.isin(part_, ("skin", "bottom", "shoes"))); u = (worn.points[q] - a) @ (b - a) / ((b - a) @ (b - a)); q = q[u > .18]; _, one = np.unique(np.round(worn.points[q] / .012).astype(int), axis=0, return_index=True); self.rows = q[one]

    def places(self, P, W, i):
        return self.worn.posed(P, W, i, self.rows)

    def deep(self, P, W, i, q):
        """How deep places are in this leg."""
        out = np.zeros(len(q))
        for old, added, shell in self.sheets:
            p = self.worn.posed(P, W, i, old)
            if added:
                every = {r for rows, _ in added for r in rows.tolist()}; every = np.array(sorted(every)); there = self.worn.posed(P, W, i, every); p = np.concatenate([p, np.stack([w @ there[np.searchsorted(every, r)] for r, w in added])])
            out = np.maximum(out, shell.deep(p, q)[0])
        return out


def both_down(worn, P, W, where):
    """Puts both feet of who sits side by side, as far apart as they stand and under their knees."""
    body, of = worn.body, worn.body.of; way = ahead(W, body); turn = np.stack([np.cross(UP, way), np.repeat(UP[None], len(P), 0), way], axis=2); k = eased(gaussian_filter1d(maximum_filter1d(where.astype(float), 7, mode="nearest"), 4, mode="nearest")) if len(P) > 9 and not where.all() else np.ones(len(P)); at = np.flatnonzero(where)
    for s in SIDES:
        up, low, foot, tip = (of[s + n] for n in ("UpLeg", "Leg", "Foot", "ToeBase")); p, w = P.copy(), W.copy(); far = np.array([body.at(s + "Foot")[0] - body.at(s + "UpLeg")[0], 0, body.long(s + "UpLeg", s + "Leg") * .97]); goal = np.median(np.einsum("tij,j->ti", turn, far)[at] + P[at, up], axis=0); goal[1] = body.at(s + "Foot")[1] - body.floor; flat = np.median(turn[at], axis=0) @ Rotation.from_rotvec([0, .6 * np.arctan2(far[0], far[2]), 0]).as_matrix() @ body.world[foot]
        out = turn @ Rotation.from_rotvec([0, np.arctan2(far[0], far[2]), 0]).as_matrix()  # (the knee over the foot, not inside of it)
        for i in (up, low, foot, tip):  # from the leg as it hangs at rest
            w[:, i] = out @ body.world[i]; p[:, i] = P[:, up] + np.einsum("tij,j->ti", out, body.place[i] - body.place[up])
        goal = P[:, foot] + (goal - P[:, foot]) * k[:, None]; stand = part(W[:, foot], np.repeat(flat[None], len(P), 0), k); toes = np.repeat(body.turn[tip][None], len(P), 0)
        legged(body, p, w, s, goal, stand, toes)
        for i in range(len(body.names)):
            if i in (up, low, foot, tip) or body.parent[i] == tip:
                W[:, i] = part(W[:, i], w[:, i], k)
        for i in range(len(body.names)):
            if body.names[i].startswith(s) and i > up and any(n in body.names[i] for n in ("Leg", "Foot", "Toe")):
                P[:, i] = P[:, body.parent[i]] + W[:, body.parent[i]] @ body.local[i]


def crossed(worn, P, W, on, most=.004):
    """The leg that lies over the other one lies on it and not in it: its thigh goes up (and a little aside) by as much as the two are too thick for, the shin hangs as it hung. P and W are changed; legs too thick for that are put side by side. Gives (how deep they were, are, in metres; how far up, out and forwards it went, degrees), or None when both feet stand."""
    body, of = worn.body, worn.body.of; ends = feet(worn, P, W); up = {s: np.min([e[:, 1] for e in ends[s]], axis=0) for s in SIDES}; free = {s: on & (up[s] > .06) for s in SIDES}; s = max(SIDES, key=lambda x: free[x].sum()); o = SIDES[1 - SIDES.index(s)]
    if free[s].sum() < 9:
        return None
    if not hasattr(worn, "_legs"):
        worn._legs = {x: Leg(worn, x) for x in SIDES}
    at = np.flatnonzero(free[s]); few = at[np.unique(np.linspace(0, len(at) - 1, 7).astype(int))]; mine, other = worn._legs[s], worn._legs[o]; hip, knee, foot = (of[s + n] for n in ("UpLeg", "Leg", "Foot")); below = [i for i in range(len(body.names)) if body.names[i].startswith(s) and i >= hip and any(n in body.names[i] for n in ("Leg", "Foot", "Toe"))]

    def moved(frames, lift, out, swing):
        """These frames with the thigh so far up and out, and the shin so far forwards (degrees)."""
        p, w = P[frames].copy(), W[frames].copy(); thigh = unit(p[:, knee] - p[:, hip]); hinge = unit(np.cross(UP, thigh)); lift, out, swing = (np.broadcast_to(np.radians(v), len(frames)) for v in (lift, out, swing)); side = 1 if s == "Left" else -1
        A = Rotation.from_rotvec(UP * (side * out)[:, None]).as_matrix() @ Rotation.from_rotvec(-hinge * lift[:, None]).as_matrix(); B = Rotation.from_rotvec(UP * (side * out)[:, None]).as_matrix() @ Rotation.from_rotvec(-hinge * swing[:, None]).as_matrix(); k0 = p[:, knee].copy()
        for i in below:
            r = A if i == hip else B
            if i != hip:
                p[:, i] = np.einsum("tij,tj->ti", B, p[:, i] - k0) + p[:, hip] + np.einsum("tij,tj->ti", A, k0 - p[:, hip])
            w[:, i] = r @ w[:, i]
        return p, w

    def deep(lift, out, swing, frames=few):
        p, w = moved(frames, lift, out, swing); return np.array([max(other.deep(p, w, i, mine.places(p, w, i)).max(), mine.deep(p, w, i, other.places(p, w, i)).max()) for i in range(len(frames))])
    was = float(deep(0, 0, 0).max())
    if was <= most:
        return was, was
    seen, most_, few_ = {}, np.array([[0, -ASIDE, -10], [30, ASIDE, 40.0]]), few[:: max(1, len(few) // 3)]

    def cost(x):
        key = tuple(np.round(x, 1))
        if key not in seen:
            seen[key] = 1000 * max(0.0, float(deep(*x, few_).max()) - .6 * most) + .25 * np.hypot(np.hypot(x[0], 1.6 * x[1]), 1.2 * x[2])
        return seen[key]
    best, least = np.zeros(3), np.inf  # (Thick legs have more than one way out of each other: over, beside, and with the shin farther forwards.)
    for begin in ((0, 0, 0), (24, 0, 0), (24, 8, 16), (24, -8, 16), (12, 8, 24), (12, -8, 24)):
        x = np.array(begin, float); c = cost(x)
        for step in (8.0, 4.0, 2.0, 1.0):
            better = True
            while better:
                better = False
                for d in ((1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1), (1, -1, 0), (1, 1, 0), (1, 0, 1)):
                    y = np.clip(x + step * np.array(d, float), *most_); v = cost(y)
                    if v < c - 1e-6:
                        x, c, better = y, v, True
            if c > least + 25:
                break
        if c < least:
            best, least = x, c
    left = float(deep(*best).max())
    if left > THICK:
        both_down(worn, P, W, free[s]); return was, 0.0
    k = eased(gaussian_filter1d(maximum_filter1d(free[s].astype(float), 7, mode="nearest"), 4, mode="nearest")) if not free[s].all() else np.ones(len(P)); every = np.arange(len(P)); P[:], W[:] = moved(every, best[0] * k, best[1] * k, best[2] * k); return was, float(deep(0, 0, 0).max()), *best


# ---- who bends down
STOOP = 66.0  # degrees between hips and chest, up to which a trunk bends by itself: further down people go in the hips


def stooped(worn, P, W):
    """Who bends down farther than a back can does the rest in the hips: they lean over with the trunk and go back a little, so that chest, hands and feet stay where they were. P and W are changed; gives (how many degrees the back bent at most, bends), or None."""
    body, of, m = worn.body, worn.body.of, len(P); low, top = of["Hips"], of["Spine2"]; D = (W[:, top] @ body.world[top].T) @ np.swapaxes(W[:, low] @ body.world[low].T, 1, 2); v = Rotation.from_matrix(D).as_rotvec(); size = np.degrees(np.linalg.norm(v, axis=1))
    if size.max() <= STOOP + 7:
        return None
    way = v / np.maximum(np.radians(size), 1e-9)[:, None]; more = np.log1p(np.exp((size - STOOP) / 3)) * 3 * (size > STOOP - 20); more = gaussian_filter1d(more, 2, mode="nearest") if m > 6 else more; own = own_of(body, W); feet_ = {s: (P[:, of[s + "Foot"]].copy(), W[:, of[s + "Foot"]].copy(), own[:, of[s + "ToeBase"]].copy()) for s in SIDES}; chest = P[:, top].copy(); chain, i = [], top
    while i != low:
        chain.append(i); i = body.parent[i]
    turn = lambda part_: Rotation.from_rotvec(way * np.radians(more * part_)[:, None]).as_matrix(); new = W.copy(); new[:, low] = turn(1) @ W[:, low]
    for k, i in enumerate(chain[::-1][:-1]):
        new[:, i] = turn(1 - (k + 1) / len(chain)) @ W[:, i]
    for i in [low, *chain]:
        own[:, i] = new[:, i] if i == low else np.swapaxes(new[:, body.parent[i]], 1, 2) @ new[:, i]
    P1, W1 = clear.walk(body, own, P[:, 0]); P1 += (chest - P1[:, top])[:, None]; shifted(P1, np.outer(-within_reach(body, P1, feet_), UP))
    for s, (ankle, turn_, toes) in feet_.items():
        legged(body, P1, W1, s, ankle, turn_, toes)
    P[:], W[:] = P1, W1; return float(size.max()), float((size - more).max())


# ---- hands that rest on the thighs
class Thigh:
    """How thick a thigh is, with what is worn on it, all round and along: a table of distances from the bone."""

    def __init__(self, worn, side):
        body = worn.body; self.bone = body.of[side + "UpLeg"]; self.body = body; self.start, end = body.at(side + "UpLeg"), body.at(side + "Leg"); self.long = float(np.linalg.norm(end - self.start)); self.axes = frame(end - self.start, [0, 0, 1.0])  # along, to the front, across
        q = np.flatnonzero(np.isin(worn.strong, (side + "UpLeg", side + "Leg")) & np.isin(body.part, ("skin", "bottom"))); p = (worn.points[q] - self.start) @ self.axes; u, r, a = p[:, 0] / self.long, np.hypot(p[:, 1], p[:, 2]), np.arctan2(p[:, 2], p[:, 1]); self.u = np.linspace(0, 1.1, 23); self.a = np.linspace(-np.pi, np.pi, 33); t = np.full((23, 32), np.nan)
        for i, j, v in zip(np.round(u / .05).astype(int), np.floor((a + np.pi) / (2 * np.pi) * 32).astype(int) % 32, r):
            if 0 <= i < 23:
                t[i, j] = np.nanmax([t[i, j], v])
        near = np.where(np.isnan(t), 0, t), (~np.isnan(t)).astype(float); near = [gaussian_filter1d(gaussian_filter1d(x, .8, axis=0, mode="nearest"), .8, axis=1, mode="wrap") for x in near]; t = near[0] / np.maximum(near[1], 1e-3); self.thick = np.concatenate([t, t[:, :1]], 1)

    def seen(self, P, W, q):
        """Places (frames, n, 3) as (share of the way from hip to knee, angle from the front of the thigh, how far off its skin, the way out)."""
        T = W[:, self.bone] @ (self.body.world[self.bone].T @ self.axes); p = np.einsum("tji,tnj->tni", T, q - P[:, None, self.bone]); u, r, a = p[..., 0] / self.long, np.hypot(p[..., 1], p[..., 2]), np.arctan2(p[..., 2], p[..., 1]); off = r - self.at(u, a); e = .05
        slope = (self.at(u + e, a) - self.at(u - e, a)) / (2 * e * self.long); n = np.stack([-slope, np.cos(a), np.sin(a)], -1); return u, a, off, unit(np.einsum("tij,tnj->tni", T, n))

    def at(self, u, a):
        i = np.clip(u / .05, 0, 21.999); j = np.clip((a + np.pi) / (2 * np.pi) * 32 - .5, 0, 31.999); i0, j0 = i.astype(int), j.astype(int); f, g = i - i0, j - j0; t = self.thick; return (t[i0, j0] * (1 - f) + t[i0 + 1, j0] * f) * (1 - g) + (t[i0, j0 + 1] * (1 - f) + t[i0 + 1, j0 + 1] * f) * g


RESTS, DEEP, QUIET = .07, .11, .14  # so near a thigh (m) the palm of who rests it there is, or so deep in it when the clip was made on thinner ones, and so slow (m/s) on it


SLIDES, ASIDES, SWINGS = np.arange(0, .21, .04), np.arange(0, .21, .05), np.radians(np.arange(-20, 101, 15))  # how far (m) towards the knee and to its own side a resting hand may go, and how far its elbow out, for the arm to have room beside a belly


class Room:
    """What an arm that rests on a thigh may not be in: trunk and thighs with what is worn on them. And the arm itself, from the middle of the upper arm to the wrist."""

    def __init__(self, worn):
        body, many, points = worn.body, len(worn.points), worn.points; ways, cloth = np.zeros_like(points), np.zeros(many, bool); trunk = np.isin(worn.strong, ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg"))
        bone = np.array([body.of.get(n, 0) for n in worn.strong]); away = points - body.place[bone]
        for name, shell in worn.shells["Left"].items():  # which way is out: that to which most triangles of a piece look
            f = shell.triangles[(shell.triangles < many).all(1)]; f = f[trunk[f].all(1)]; n = np.cross(points[f[:, 1]] - points[f[:, 0]], points[f[:, 2]] - points[f[:, 0]]); n *= np.sign((n * away[f].sum(1)).sum() + 1e-12)
            for k in range(3):
                np.add.at(ways, f[:, k], n)
            cloth[f] |= not name.startswith("skin")
        ways = unit(ways); at = np.flatnonzero(np.linalg.norm(ways, axis=1) > .5); c = at[cloth[at]]
        if len(c):  # skin under cloth is not what an arm meets
            far, near = cKDTree(points[c]).query(points[at]); at = at[cloth[at] | (far > .03) | ((ways[c[near]] * ways[at]).sum(1) < .3)]
        self.rows = at[:: max(1, len(at) // 4000)]; self.bone, self.ways, self.arms = bone[self.rows], ways[self.rows], {}
        for s in SIDES:
            a, e, h = (body.at(s + n) for n in ("Arm", "ForeArm", "Hand")); q = np.flatnonzero(np.isin(worn.strong, (s + "ForeArm", s + "ElbowHelper", s + "Arm", s + "WristHelper"))); p = worn.points[q]; up = (p - a) @ (e - a) / ((e - a) @ (e - a)); low = (p - e) @ (h - e) / ((h - e) @ (h - e)); fore = low > 0; keep = fore & (low < 1) | ~fore & (up > .5)
            self.arms[s] = [p[keep & k][:: max(1, (keep & k).sum() // 90)] - e for k in (~fore, fore)]

    def at(self, worn, P, W, i):
        """Trunk and thighs on one frame, to be asked."""
        body = worn.body; p = worn.posed(P, W, i, self.rows); return cKDTree(p), p, np.einsum("nij,nj->ni", W[i, self.bone] @ np.swapaxes(body.world[self.bone], 1, 2), self.ways)

    def deep(self, body, s, there, elbow, upper, fore):
        """How deep an arm is in them on the mean of its places (m), with a centimetre of room."""
        tree, p, n = there; q = np.concatenate([elbow + self.arms[s][k] @ (turn @ body.world[body.of[s + bone]].T).T for k, (bone, turn) in enumerate((("Arm", upper), ("ForeArm", fore)))]); far, i = tree.query(q, distance_upper_bound=.14); ok = np.isfinite(far); i = np.where(ok, i, 0)
        return float(np.maximum(np.where(ok, ((p[i] - q) * n[i]).sum(1), -1) + .010, 0).mean())


def rested(worn, P, W, on, before=None):
    """Lays the hands of who sits, where they rest on a thigh, on it: as near to where they were as that allows, the palm on the cloth. P and W are changed; gives {side: how many frames}. `before`: P and W as they were when the
    hands lay where they lie, where the legs have been put another way since."""
    body, of, m = worn.body, worn.body.of, len(P); out = {}
    if m < 12:
        return out
    if not hasattr(worn, "_thighs"):
        worn._thighs = {s: Thigh(worn, s) for s in SIDES}
    where = {}; P0, W0 = before or (P, W)
    for s in SIDES:
        hand, mid = of[s + "Hand"], of[s + "HandMiddle1"]; H = np.einsum("tij,jk->tik", W[:, hand] @ body.world[hand].T, body.hand[s]); palm = P[:, hand] + .8 * (P[:, mid] - P[:, hand]) + H[:, :, 1] * .5 * body.palm(s); best = None
        for o in SIDES:
            u, a, off, way = (x[:, 0] for x in worn._thighs[o].seen(P0, W0, palm[:, None])); there = on & (off > -DEEP) & (u > .12) & (u < 1.05) & (way[:, 1] > .35) & (-(H[:, :, 1] * way).sum(1) > .25); near = there & (off < RESTS); best = (near, o, there & (off < 2 * RESTS)) if best is None or near.sum() > best[0].sum() else best
        near, o, over = best; bone = of[o + "UpLeg"]; at = np.einsum("tji,tj->ti", W0[:, bone], palm - P0[:, bone]); quiet = np.linalg.norm(speed(at), axis=1) < QUIET; where[s] = H, palm, o, near & quiet, over & quiet
    together = np.linalg.norm(where["Left"][1] - where["Right"][1], axis=1) < .14; rests = {s: where[s][3] | where[o][3] & where[s][4] & together for s, o in zip(SIDES, SIDES[::-1])}  # (a hand on the hand that rests, rests)
    for s in SIDES:
        hand = of[s + "Hand"]; H, palm, o, *_ = where[s]; thigh = worn._thighs[o]; bone = of[o + "UpLeg"]; near = binary_opening(binary_closing(np.pad(rests[s], 9, mode="edge"), np.ones(7, bool)), np.ones(12, bool))[9:-9]; spans = runs(near)
        if not spans:
            continue
        # The hand turns so that its palm looks at the thigh, as far as a wrist lets it, and lies on it with whatever comes nearest first.
        way = thigh.seen(P0, W0, palm[:, None])[3][:, 0]; v = Rotation.from_matrix(clear.least(H[:, :, 1], -way)).as_rotvec(); size = np.linalg.norm(v, axis=1, keepdims=True); v = v / np.maximum(size, 1e-9) * np.minimum(size, np.radians(50)) * .9
        rows = np.flatnonzero(np.char.startswith(worn.strong.astype(str), s + "Hand")); rows = rows[::max(1, len(rows) // 160)]; go = np.zeros((m, 3)); R = Rotation.from_rotvec(v).as_matrix(); i = np.flatnonzero(near); q = np.stack([worn.posed(P, W, k, rows) for k in i]); q = np.einsum("tij,tnj->tni", R[i], q - palm[i, None]) + palm[i, None]
        axis = unit(P[:, of[o + "Leg"]] - P[:, bone]); beside = unit((P[:, of[s + "UpLeg"]] - P[:, of[SIDES[s == "Left"] + "UpLeg"]]) * [1, 0, 1])

        def laid(some, slide, aside):
            """How the hand has to go on some of the frames to lie on the thighs, so much nearer to the knee and to its own side."""
            j = i[some]; go_ = axis[j] * slide + beside[j] * aside; q_ = q[some] + go_[:, None]
            for _ in range(5):
                least = np.full(len(j), 9.0)
                for leg in worn._thighs.values():
                    u, a, off, w = leg.seen(P[j], W[j], q_); least = np.minimum(least, np.percentile(np.where((u > 0) & (u < 1.1) & (w[..., 1] > .1), off, 9.0), 3, axis=1))
                step = -(np.minimum(least, RESTS) - .001)[:, None] * (way[j] if not aside and before is None else UP); go_ += step; q_ = q_ + step[:, None]
            return go_, float(np.abs(step).max())
        room = worn.__dict__.setdefault("_room", None) or Room(worn); worn._room = room; swing = np.zeros(m); a0, b0, c0 = (body.at(s + n) for n in ("Arm", "ForeArm", "Hand")); joints = [of[s + n] for n in ("Arm", "ForeArm", "Hand")]; point = b0 - a0 - (c0 - a0) * ((b0 - a0) @ (c0 - a0)) / ((c0 - a0) @ (c0 - a0)); hinge = unit(np.cross(c0 - b0, b0 - a0))
        for a_, z in spans:  # one place for the hand and one way for the elbow a rest: where the arm has room beside the belly, as near to where they were as that is
            some = np.flatnonzero((i >= a_) & (i <= z)); few = some[np.unique(np.linspace(0, len(some) - 1, 6).round().astype(int))]; j = i[few]; there = [room.at(worn, P, W, k) for k in j]; share_ = float(np.median(thigh.seen(P[j], W[j], palm[j, None])[0])); cost = {}
            for slide, aside in ((x, y) for x in SLIDES for y in ASIDES if not x or share_ + x / thigh.long < .92):
                P1, W1 = P[j].copy(), W[j].copy(); way_, open_ = laid(few, slide, aside); goal = palm[j] + way_ + np.einsum("tij,tj->ti", R[j], P[j, hand] - palm[j]); bent(body, P1, W1, joints, goal, hinge, unit(point)); line = unit(P1[:, hand] - P1[:, joints[0]]); over = np.linalg.norm(P1[:, hand] - goal, axis=1).mean()
                for turn in SWINGS:
                    S = Rotation.from_rotvec(line * (turn * (-1 if s == "Left" else 1))).as_matrix(); E = P1[:, joints[0]] + np.einsum("tij,tj->ti", S, P1[:, joints[1]] - P1[:, joints[0]]); fore = unit(P1[:, hand] - E); wrist = np.degrees(np.arccos(np.clip((fore * np.einsum("tij,j->ti", R[j] @ W[j, hand] @ body.world[hand].T, body.hand[s][:, 0])).sum(1), -1, 1))).max()
                    cost[slide, aside, turn] = np.mean([room.deep(body, s, there[n], E[n], S[n] @ W1[n, joints[0]], S[n] @ W1[n, joints[1]]) for n in range(len(j))]) / .001 + 3 * over / .01 + 2 * open_ / .01 + .5 * (slide / .10) ** 2 + .5 * (aside / .10) ** 2 + .25 * (turn / .8) ** 2 + (max(wrist - 45, 0) / 10) ** 2
            slide, aside, turn = min(cost, key=cost.get); go[i[some]] = laid(some, slide, aside)[0]; swing[a_:z + 1] = turn
        k = np.zeros(m); change = np.concatenate([go, v, swing[:, None]], 1); held = np.zeros((m, 7))  # between two rests, and before and after them, the change comes and goes slowly
        for a_, z in spans:
            some = np.arange(a_, z + 1); held[some] = gaussian_filter1d(change[some], 3, axis=0, mode="nearest"); reach = 12; wide = np.arange(max(0, a_ - reach), min(m, z + reach + 1)); d = np.maximum(np.maximum(a_ - wide, wide - z), 0); w = eased(1 - d / (reach + 1)); take = w > k[wide]; edge = np.clip(wide, a_, z); held[wide[take]] = held[edge[take]]; k[wide[take]] = w[take]
        k = gaussian_filter1d(k, 2, mode="nearest"); held = gaussian_filter1d(held, 2, axis=0, mode="nearest") * k[:, None]; own = own_of(body, W); R = Rotation.from_rotvec(held[:, 3:6]).as_matrix(); goal = palm + held[:, :3] + np.einsum("tij,tj->ti", R, P[:, hand] - palm)
        P1, W1 = P.copy(), W.copy(); bent(body, P1, W1, joints, goal, hinge, unit(point)); S = Rotation.from_rotvec(unit(P1[:, hand] - P1[:, joints[0]]) * (held[:, 6:] * (-1 if s == "Left" else 1))).as_matrix(); W1[:, joints[0]], W1[:, joints[1]] = S @ W1[:, joints[0]], S @ W1[:, joints[1]]; W1[:, hand] = R @ W[:, hand]
        for i in joints:
            own[:, i] = np.swapaxes(W1[:, body.parent[i]], 1, 2) @ W1[:, i]
        P[:], W[:] = clear.walk(body, own, P[:, 0]); out[s] = int(near.sum())
    return out


def repaired(worn, clip, name="", height=None):
    """The movement of somebody who sits on one seat, and what is told of it. The very same clip when nobody sits. `height`: of the seat, where the game has one (else that on which the thighs lie level).

    told: "seat" the height of what they sit on (m), "sits" [[from, to]] in seconds, "place" where on the floor that is, "travel" [x, z] where they stand at the beginning and the end, seen from it."""
    from toon_windows import written
    body, of = worn.body, worn.body.of; t, own, hips = clear.laid_out(body, clip); P, W = clear.walk(body, own, hips); on = sits(worn, P, W)
    if not on.any():
        bends = stooped(worn, P, W)
        if bends is None:
            return clip, {}
        turns = own_of(body, W); names = {n for n in clip["turns"] if n in of} | {n for n in ("Hips", "Spine", "Spine1", "Spine2") if n in of} | {s + n for s in SIDES for n in ("UpLeg", "Leg", "Foot", "ToeBase")}
        return {**clip, "times": np.round(t, 4).tolist(), "hips": np.round(P[:, 0], 5).tolist(), "turns": {**clip["turns"], **{n: written(turns[:, of[n]]) for n in names}}}, {"back": [round(v, 1) for v in bends]}
    m = len(t); level = level_of(body) if height is None else level_for(worn, height); go, _ = seated(worn, P, W, on, level); goals = planted(worn, P, W, on); shifted(P, np.outer(-within_reach(body, P, goals), UP))
    for s, (ankle, turn, toes) in goals.items():
        legged(body, P, W, s, ankle, turn, toes)
    before = P.copy(), W.copy(); legs = crossed(worn, P, W, on); hands = rested(worn, P, W, on, before if legs and len(legs) < 3 else None); new = own_of(body, W); names = {n for n in clip["turns"] if n in of} | {s + n for s in SIDES for n in ("UpLeg", "Leg", "Foot", "ToeBase", "Arm", "ForeArm", "Hand")}; down = on & (abs(middle(P, of)[:, 1] - level) < .006); down = down if down.any() else on; i = int(np.flatnonzero(down)[down.sum() // 2]); heights = [under(worn, P, W, int(k)) for k in np.flatnonzero(down)[::max(1, down.sum() // 9)]]
    told = {"seat": round(float(np.median(heights)), 3), "level_mm": round(1000 * float(np.ptp(heights)), 1), "sits": [[round(float(t[a]), 2), round(float(t[z]), 2)] for a, z in runs(down)], "place": [round(float(v), 3) for v in middle(P, of)[i, [0, 2]]], "travel": [[round(float(v), 3) for v in go[k]] for k in (0, m - 1)]}
    if legs:
        told["legs_mm"] = [round(1000 * v, 1) for v in legs[:2]]; told["crossed"] = len(legs) > 2
    if hands:
        told["hands_on_thighs"] = {s: round(n / m, 2) for s, n in hands.items()}
    return {**clip, "times": np.round(t, 4).tolist(), "hips": np.round(P[:, 0], 5).tolist(), "turns": {**clip["turns"], **{n: written(new[:, of[n]]) for n in names}}}, told


def main(argv):
    glb, clips, out, *names = argv; src = json.loads(Path(clips).read_text())["clips"]; worn = clear.Worn.read(glb); new, told = {}, {}
    for name in names or src:
        new[name], told[name] = repaired(worn, src[name], name)
        if told[name]:
            print(f"  {name:22s}{json.dumps(told[name])}")
    Path(out).write_text(json.dumps({"clips": new, "told": told}, separators=(",", ":")), encoding="utf-8"); print(f"{Path(glb).stem}: a seat of {seat_of(worn)} m")


if __name__ == "__main__":
    main(sys.argv[1:])
