"""Arms free of the body, quickly: both arms of a whole movement are led out of trunk, legs, face and each other at once, a second or two a clip (numpy and scipy).

    from toon_free import freed
    clip, told = freed(worn, clip)      # worn: `toon_clear.Worn`, clip: {"times", "turns", "hips"}; the very same clip when nothing was wrong

`toon_arms` turns whole arms at the shoulder and nothing else, `toon_clear` knows every triangle and takes a minute. This stands between them: seven numbers an arm (three at the shoulder, the
bend of the elbow, three at the wrist) as slow curves over the movement, and the body as a cloud of places that each know their way out. What is asked of the curves:

* nothing of forearm, hand and the lower half of the upper arm is behind the outer side of clothes, skin or the other hand;
* the hand stays where the movement has it, as nearly as that allows, hands that belong together keep their places to each other, and nothing starts or stops with a jerk;
* an arm that hangs (`hanging`) goes on hanging: it comes out to its side, stays as near as it was, a little bent, and its upper half lies on the trunk as far as sleeve and flesh give way (`GIVES`);
* the hand turns no farther than a hand can (`TWIST`, `BEND`): the clips of the game turn it by 140 degrees on a forearm that does not turn at all. What is too much goes to elbow and shoulder;
* what is left of that turn is shared by forearm and hand (`SHARE`), as the two bones of a forearm do it, so that the wrist is not wrung.

The collar bone is never touched: no shoulder is shrugged. License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear  # noqa: E402
import toon_held  # noqa: E402
from toon_clear import HELPERS, SIDES  # noqa: E402
from toon_limits import joints_of  # noqa: E402
from toon_moves import unit  # noqa: E402

# How far (radians) a hand turns on its forearm to either side of the thumb being up, and how far it bends out of the line of the forearm.
TWIST, BEND = np.radians(78), np.radians(52)
# The straightest and the most bent elbow.
ELBOW = np.radians(4), np.radians(142)
# A movement whose hands turn less than this on the forearm, and whose arms are in nothing deeper than this (metres), stays the very same.
WRUNG, FAIR = np.radians(50), 0.003
# What is left so deep on the mean of all pictures (metres) is good enough to stop.
DONE = 0.0002
# And what is deeper than this somewhere in the end is asked for more there.
PRESSED = 0.004
# How much of the turn of a hand the forearm takes.
SHARE = 0.5
# So far off a surface the arm is led (metres), and from how near on it is looked at.
ROOM, NEAR = 0.0015, 0.02
# A knot of the curves every so many seconds.
KNOTS = 0.20
# So far (metres) an arm may be in the side of the trunk, by how high up on it (0 the elbow, .5 the middle of the upper arm, below nought the forearm): sleeve and flesh give way there, and an arm that hangs lies on them.
GIVES = (-0.30, 0.0, 0.15, 0.35), (0.0, 0.004, 0.007, 0.024)
# So much of that for an arm that does something else than hang: it does not lie on anything.
LIFTED = 0.3
# And where less than all of it is allowed (`freed`), the hand keeps up to so far (metres) off: beside a hem that stands out from the thigh a finger can be between the two, which this cloud of places does not see.
AWAY = 0.012
# An arm that hangs (`hanging`) is wanted as near as it was, so strictly (metres across, for hand and elbow), and with an elbow no straighter than this.
HANGS, LOOSE, CROOKED = (0.030, 0.025, 0.030, 0.025), np.radians(16), 0.12
# A hand that is this near to a thigh (metres) that is this level (how much its bone points down) lies on it (`lapped`): it stays there, so strictly (metres, and radians for how it is turned).
TOUCHES, LEVEL, LIES = 0.012, 0.60, (0.012, 0.25)
# A hand with a cup in it (`toon_held.holding`) takes it along, so it stays strictly too, and level: while it waits, and at the lips; the elbow goes out instead.
HOLDS = (0.030, 0.006), 0.10
# It is led so far off the cloth (metres), and what comes nearest of it is drawn back to there when it leaves it, so strictly.
LAID, DRAWN = 0.003, 0.003
# From so far out to the side (radians) an arm that hangs in the body comes down on it: straight out of a belly the nearest way is to the front, and there it would stay, like that of somebody who walks asleep.
STARTS = 0.45
# An arm still so deep in something at the end (millimetres), and hardly less deep than before, was asked for what cannot be.
STUCK = 20


def exp(v):
    return Rotation.from_rotvec(v).as_matrix()


def log(m):
    return Rotation.from_matrix(m).as_rotvec()


def back(m):
    return np.swapaxes(m, -1, -2)


def crossed(v):
    """The matrices that take the cross product with v from the left."""
    o = np.zeros(v.shape[:-1] + (3, 3))
    o[..., 0, 1], o[..., 0, 2], o[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return o - back(o)


def slope(v):
    """How a turn (rotation vector) changes with its numbers: exp(v + d) = exp(slope(v) d) exp(v)."""
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    k, small = crossed(v), a < 1e-4
    a = np.where(small, 1.0, a)
    return np.eye(3) + np.where(small, 0.5, (1 - np.cos(a)) / a ** 2) * k + np.where(small, 1 / 6, (a - np.sin(a)) / a ** 3) * (k @ k)


def twisted(m, axis):
    """How far turns go round an axis (radians)."""
    q = Rotation.from_matrix(m).as_quat()
    a = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
    return (a + np.pi) % (2 * np.pi) - np.pi


def mixing(worn, rows, ways=None):
    """The skin of some points as a matrix on the turns and places of all bones; with `ways` that of directions there."""
    w, o = worn.weights[rows], worn.order[rows]
    n, k = w.shape
    h = np.concatenate([worn.points[rows], np.ones((n, 1))], 1) if ways is None else np.concatenate([ways, np.zeros((n, 1))], 1)
    return sparse.csr_matrix(((w[:, :, None] * h[:, None]).ravel(), (np.repeat(np.arange(n), 4 * k), (o[:, :, None] * 4 + np.arange(4)).ravel())), shape=(n, 4 * len(worn.body.names)))


def spread(points, size):
    """One point out of each cube of this size."""
    return np.sort(np.unique(np.floor(points / size).astype(int), axis=0, return_index=True)[1])


class Cloud:
    """The outer side of a person, and the points of the arms that must not be behind it."""

    def __init__(self, worn):
        b, points = worn.body, worn.points
        self.worn, self.of = worn, b.of
        solid = np.isin(worn.part, ("skin", "top", "bottom", "shoes", "worn"))
        chain = {s: np.isin(worn.strong, worn.chain[s]) for s in SIDES}
        faces = worn.triangles
        ways = np.zeros_like(points)
        face = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        face *= np.where((face * worn.normals[faces].sum(1)).sum(1) < 0, -1, 1)[:, None]
        same = np.unique(np.round(points / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
        for k in range(3):
            np.add.at(ways, same[faces[:, k]], face)
        self.ways = unit(ways[same])
        body = solid[faces].all(1) & ~(chain["Left"] | chain["Right"])[faces].any(1)
        outer = faces[body & self.outer(faces)]
        self.body = self.wall(outer, True)
        # Beside a hem, a neck or the hole an arm was taken out of a place can be behind a triangle and in nothing: there only what is straight under it counts.
        edge = np.sort(np.concatenate([same[outer[:, [0, 1]]], same[outer[:, [1, 2]]], same[outer[:, [2, 0]]]]), 1)
        edge, many = np.unique(edge[edge[:, 0] != edge[:, 1]], axis=0, return_counts=True)
        there = np.zeros(same.max() + 1, bool)
        there[edge[many == 1]] = True
        used = np.unique(outer)
        self.faces = np.searchsorted(used, outer)  # among the first of the places: the corners
        back_to_front = (np.cross(points[outer[:, 1]] - points[outer[:, 0]], points[outer[:, 2]] - points[outer[:, 0]]) * worn.normals[outer].sum(1)).sum(1) < 0
        self.faces[back_to_front] = self.faces[back_to_front, ::-1]
        rim = used[there[same[used]]]
        near = cKDTree(points[rim]).query(np.concatenate([points[used], points[outer].mean(1)]))[0] if len(rim) else np.full(len(used) + len(outer), 1.0)
        self.straight = np.where(near < .035, .85, .5)
        self.arms = {}
        for s in SIDES:
            low = np.isin(worn.strong, [n for n in worn.low[s] if "Elbow" not in n])
            self.arms[s] = self.wall(faces[(solid & low)[faces].all(1)], False)
        self.meet = all(place.shape[0] for place, _ in self.arms.values())
        self.points, self.mix, self.share, self.gives, self.fingers = {}, {}, {}, {}, {}
        for s in SIDES:
            E, A = b.place[b.of[s + "ForeArm"]], b.place[b.of[s + "Arm"]]
            half = (points - E) @ (A - E) / ((A - E) @ (A - E)) < .5
            at = np.flatnonzero(solid & (np.isin(worn.strong, worn.low[s]) | (worn.strong == s + "Arm") & half))
            hand = np.char.startswith(worn.strong[at].astype(str), s + "Hand")
            at = np.concatenate([at[hand][spread(points[at[hand]], .009)], at[~hand][spread(points[at[~hand]], .016)]])
            part = {"Arm": np.zeros(len(b.names)), "ForeArm": np.zeros(len(b.names)), "Hand": np.zeros(len(b.names))}
            for n in worn.chain[s]:
                deep = 3 if n.startswith(s + "Hand") else {"ForeArm": 2, "Arm": 1, "WristHelper": 2.5, "ElbowHelper": 1.5, "ShoulderHelper": .5}.get(n[len(s):], 0)
                for k, limb in enumerate(part):
                    part[limb][b.of[n]] = np.clip(deep - k, 0, 1)
            self.points[s], self.mix[s] = at, mixing(worn, at)
            self.fingers[s] = np.char.startswith(worn.strong[at].astype(str), s + "Hand").astype(float)
            self.gives[s] = np.interp((points[at] - E) @ (A - E) / ((A - E) @ (A - E)), *GIVES) * (1 - self.fingers[s])
            self.share[s] = np.stack([(worn.weights[at] * part[limb][worn.order[at]]).sum(1) for limb in part], 1)

    def outer(self, faces):
        """Which triangles are seen from outside: no lining, no skin under cloth."""
        worn, b = self.worn, self.worn.body
        mid, way = worn.points[faces].mean(1), unit(self.ways[faces].sum(1))
        strong = worn.strong[faces[:, 0]]
        first, last = np.repeat(b.place[b.of["Hips"]][None], len(faces), 0), np.repeat(b.place[b.of["Head"]][None], len(faces), 0)
        for s in SIDES:
            for up, low in ((s + "UpLeg", s + "Leg"), (s + "Leg", s + "Foot")):
                first[strong == up], last[strong == up] = b.place[b.of[up]], b.place[b.of[low]]
        along = last - first
        away = mid - first - (np.clip(((mid - first) * along).sum(1) / (along ** 2).sum(1), 0, 1))[:, None] * along
        high = np.isin(strong, ("Head", "Neck")) | np.char.endswith(strong.astype(str), "Foot") | np.char.endswith(strong.astype(str), "ToeBase")
        seen = high | ((away * way).sum(1) > -.2 * np.linalg.norm(away, axis=1))
        at = np.flatnonzero(seen)
        tree = cKDTree(mid[at])
        for out in np.arange(.004, .045, .004):  # something over it within 4 cm that looks the same way
            far, i = tree.query(mid[at] + out * way[at], k=4, distance_upper_bound=.009)
            ok = np.isfinite(far)
            i = np.where(ok, i, 0)
            gap = mid[at][i] - mid[at][:, None]
            seen[at] &= ~(ok & ((way[at][i] * way[at][:, None]).sum(2) > .5) & ((gap * way[at][:, None]).sum(2) > .0015) & ((gap * way[at][i]).sum(2) > .0015)).any(1)
        return seen

    def wall(self, faces, middles):
        """Corners and middles of triangles as (mixing of the places, mixing of the ways out)."""
        used = np.unique(faces)
        place, way = mixing(self.worn, used), mixing(self.worn, used, self.ways[used])
        if not middles or not len(faces):
            return place, way
        number = np.zeros(len(self.worn.points), int)
        number[used] = np.arange(len(used))
        third = sparse.csr_matrix((np.full(3 * len(faces), 1 / 3), (np.repeat(np.arange(len(faces)), 3), number[faces].ravel())), shape=(len(faces), len(used)))
        return sparse.vstack([place, third @ place]).tocsr(), sparse.vstack([way, third @ way]).tocsr()

    def bones(self, P, T):
        """What a matrix of `mixing` is multiplied with, frame by frame."""
        go = P - np.einsum("tbij,bj->tbi", T, self.worn.body.place)
        return np.concatenate([back(T), go[:, :, None]], 2).reshape(len(P), -1, 3)


def behind(tree, places, ways, q, reach=.12, straight=.5):
    """How far points are under the nearest place of a wall (below nought: outside, as far as `NEAR`), and the way out."""
    far, i = tree.query(q, distance_upper_bound=reach)
    ok = np.isfinite(far)
    i = np.where(ok, i, 0)
    n = ways[i]
    under = ((places[i] - q) * n).sum(1)
    inside = ok & (under > (straight if np.isscalar(straight) else straight[i]) * far)
    # (Beside the edge of a wall it is the way to it that counts, not its side.)
    return np.where(inside, under, np.where(ok & (far < NEAR) & (under <= 0), np.minimum(under, -.7 * far), -1.0)), n


def round_about(q, middle, area):
    """How much of all directions a wall takes up as seen from points, 1 for inside and 0 for outside, holes in it or not (each triangle as one place with its area as a vector)."""
    q, middle, area = (x.astype(np.float32) for x in (q, middle, area))
    # |m - q|^2 and (m - q) . a, all points with all triangles at once
    far = np.maximum((q ** 2).sum(1)[:, None] + (middle ** 2).sum(1) - 2 * q @ middle.T, 1e-6)
    return (((middle * area).sum(1) - q @ area.T) / (far * np.sqrt(far))).sum(1) / (4 * np.pi)


class Arms:
    """The arms of one movement and what the 14 numbers of each frame make of them."""

    def __init__(self, cloud, P, W):
        b = cloud.worn.body
        self.cloud, self.b, self.of, self.P, self.W = cloud, b, b.of, P, W
        self.T = np.einsum("tbij,bkj->tbik", W, b.world)
        self.axis, self.hinge, self.rest, self.was, self.neutral, self.bent, self.wrist = {}, {}, {}, {}, {}, {}, {}
        for s in SIDES:
            at = lambda n, s=s: b.place[b.of[s + n]]
            axis = unit(at("Hand") - at("ForeArm"))
            to_arm, thumb = at("Arm") - at("ForeArm"), at("HandIndex1") - at("HandPinky1")
            to_arm, thumb = (unit(v - (v @ axis) * axis) for v in (to_arm, thumb))
            self.axis[s] = axis
            self.wrist[s] = joints_of(b).get(s + "Hand")
            # How far the thumb lies beside the way the elbow bends, as the body rests.
            self.neutral[s] = np.arctan2(np.cross(to_arm, thumb) @ axis, to_arm @ thumb)
            A, F, H = (self.T[:, self.of[s + n]] for n in ("Arm", "ForeArm", "Hand"))
            self.was[s] = twisted(back(A) @ F, axis)
            plain = F @ exp(-self.was[s][:, None] * axis)
            # The axis of the elbow: across both bones as they rest, carried by the upper arm.
            self.hinge[s] = A @ unit(np.cross(at("Arm") - at("ForeArm"), at("Hand") - at("ForeArm")))
            self.rest[s] = plain, H
            up, fore = (unit(P[:, self.of[s + x]] - P[:, self.of[s + y]]) for x, y in (("ForeArm", "Arm"), ("Hand", "ForeArm")))
            self.bent[s] = np.arctan2((np.cross(up, fore) * -self.hinge[s]).sum(1), (up * fore).sum(1))

    def bends(self, side, on):
        """The line of a hand as it rests, and how far (radians) it is bent past what a wrist does easily: `toon_limits` tells how far that is to each of the four ways, and presses back what goes farther, whatever the hand
        is then in. So nothing is asked of it here that is taken away there; and no way farther than `BEND`."""
        joint = self.wrist[side]
        if joint is None:
            return self.axis[side], np.maximum(np.arccos(np.clip(np.einsum("i,tij,j->t", self.axis[side], on, self.axis[side]), -1, 1)) - BEND, 0)
        x, y, _ = joint.told(on)
        ends = [np.where(v < 0, *(min(end[0], BEND) for end in pair)) for v, pair in zip((x, y), joint.limits())]
        far = np.hypot(x / ends[0], y / ends[1])
        return joint.along, np.hypot(x, y) * (1 - 1 / np.maximum(far, 1))

    def laid(self, q):
        """Places and turns (from the rest) of all bones; and for each arm its joints, axes and what its wrist does."""
        P, T, told = self.P.copy(), self.T.copy(), {}
        of = self.of
        for k, s in enumerate(SIDES):
            x = q[:, 7 * k:7 * k + 7]
            a, e, h = (of[s + n] for n in ("Arm", "ForeArm", "Hand"))
            S, E, H = (self.P[:, i] for i in (a, e, h))
            up = exp(x[:, :3])
            low = up @ exp(self.hinge[s] * -x[:, 3:4])
            spin = exp(x[:, 4:7])
            hand = spin @ low
            E1 = S + np.einsum("tij,tj->ti", up, E - S)
            H1 = E1 + np.einsum("tij,tj->ti", low, H - E)
            T[:, a] = up @ self.T[:, a]
            plain = low @ self.rest[s][0]
            for n in self.cloud.worn.chain[s]:
                if n.startswith(s + "Hand"):
                    i = of[n]
                    T[:, i] = hand @ self.T[:, i]
                    P[:, i] = H1 + np.einsum("tij,tj->ti", hand, self.P[:, i] - H)
            for n, p in (("ForeArm", E1), ("ElbowHelper", E1), ("WristHelper", H1)):
                if s + n in of:
                    P[:, of[s + n]] = p
            on = back(plain) @ T[:, h]
            turn = np.unwrap(twisted(on, self.axis[s]))
            turn -= 2 * np.pi * np.round((np.median(turn) + self.neutral[s]) / (2 * np.pi))
            line, bend = self.bends(s, on)
            T[:, e] = plain @ exp((SHARE * turn)[:, None] * self.axis[s])
            for above, below, helper in HELPERS:
                if s + helper not in of:
                    continue
                up_, lo = T[:, of[s + above]], T[:, of[s + below]]
                T[:, of[s + helper]] = up_ @ exp(log(back(up_) @ lo) / 2)
            fore = unit(H1 - E1)
            told[s] = dict(S=S, E=E1, H=H1, hinge=np.einsum("tij,tj->ti", up, self.hinge[s]), fore=fore, turn=turn, bend=bend, along=np.einsum("tij,j->ti", T[:, h], line), hand=hand, spin=spin)
        return P, T, told


def even(values, t, seconds, loop, most=False):
    """Numbers along the time made soft; with `most` the highest within that time first."""
    n = seconds * (len(t) - 1) / (t[-1] - t[0])
    mode = "wrap" if loop else "nearest"
    values = maximum_filter1d(values, 2 * int(np.ceil(n)) + 1, axis=0, mode=mode) if most else values
    return gaussian_filter1d(values, max(n / 2, .5), axis=0, mode=mode)


def curves(t, loop, quick=None):
    """Curves with a knot every `KNOTS` seconds at the times `t`, and up to twice as many where `quick` (1 to 2) says so: (times, knots), and their second derivative."""
    m, long = len(t), t[-1] - t[0]
    quick = np.ones(m) if quick is None else quick
    way = np.concatenate([[0], np.cumsum(np.diff(t) * (quick[1:] + quick[:-1]) / 2)])
    n = max(4 if loop else 2, int(round(way[-1] / KNOTS)))
    u = way / way[-1] * n
    i = np.minimum(u.astype(int), n - 1)
    f = u - i
    K = n if loop else n + 3
    B = np.zeros((m, K))
    for k, w in enumerate(((1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6, (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6)):
        np.add.at(B, (np.arange(m), (i + k) % K if loop else i + k), w)
    D = np.zeros((m, K))
    D[1:-1] = np.diff(B, 2, axis=0)
    D[0] = D[-1] = B[1] - 2 * B[0] + B[-2] if loop else 0
    return B, D * ((m - 1) / long) ** 2


def tied(P, of, t, loop):
    """How much the two hands belong together, frame by frame: 1 where they touch."""
    return np.clip(even(np.clip((.125 - toon_clear.apart(P, of)) / .05, 0, 1), t, .2, loop, True), 0, 1)


def alike(P, T, of):
    """How much the left arm does what the right one does, as in a mirror, frame by frame (0 to 1): who jumps with both arms, or shrugs."""
    chest = T[:, of["Spine2"]]
    seen = lambda side, bone: np.einsum("tji,tj->ti", chest, P[:, of[side + bone]] - P[:, of[side + "Arm"]])
    off = np.maximum(*(np.linalg.norm(seen("Left", bone) - seen("Right", bone) * [-1, 1, 1], axis=1) for bone in ("ForeArm", "Hand")))
    return np.clip((.14 - off) / .07, 0, 1)


def hanging(P, T, of, side, t, loop, down=(.60, .73)):
    """How much an arm hangs, frame by frame (0 to 1): it points down, from shoulder to elbow and from there to the hand (`down`: from so much of its way on, and wholly). (Of who walks too: it swings to and fro.)
    Down is where things fall: seen from the chest, which leans by a hand's breadth from one body to the next, the arms of whoever is short in the neck hung nowhere."""
    ways = [unit(P[:, of[side + b]] - P[:, of[side + a]]) for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand"))]
    down = np.minimum(*(np.clip((-way[:, 1] - down[0]) / (down[1] - down[0]), 0, 1) for way in ways))
    return np.clip(even(down, t, .15, loop), 0, 1)


def level(P, of):
    """Which thighs are level enough for a hand to lie on, frame by frame: (frames, left and right)."""
    return np.stack([np.abs(unit(P[:, of[s + "Leg"]] - P[:, of[s + "UpLeg"]])[:, 1]) < LEVEL for s in SIDES], 1)


def lapped(cloud, P, places, d, levels, side):
    """How deep (metres, below nought: how far off) a hand is in the thighs under it, at one picture, and with which of its places; -1 where it is on none. `places` of the arm, `d` how deep each of them is in whatever is nearest."""
    deep, which = -1.0, 0
    for leg, there in zip(SIDES, levels):
        a = P[cloud.of[leg + "UpLeg"]]
        along = P[cloud.of[leg + "Leg"]] - a
        u = (places - a) @ along / (along @ along)
        off = places - a - u[:, None] * along
        on = there & (cloud.fingers[side] > 0) & (u > .15) & (u < 1.1) & (off[:, 1] > .5 * np.linalg.norm(off, axis=1)) & (np.linalg.norm(off, axis=1) < .20)
        if on.any() and d[on].max() > deep:
            which = int(np.flatnonzero(on)[d[on].argmax()])
            deep = float(d[which])
    return deep, which


def freed(worn, clip, rounds=18, told_all=False, gives=None, begin=None):
    """The movement with both arms out of everything, and what was done. `gives`: {side: how much of `GIVES` the side of the trunk gives way, picture by picture}; all of it when nobody says. `begin`: the knots of a solution
    of the same movement (what `told_all` tells) to go on from."""
    b, of = worn.body, worn.body.of
    cloud = worn.__dict__.setdefault("_cloud", None) or Cloud(worn)
    worn._cloud = cloud
    t = np.array(clip["times"], float)
    m = len(t)
    if m < 4 or t[-1] - t[0] < .1:
        return clip, {"short": True}
    own = np.repeat(b.turn[None], m, 0)
    for n, q in clip["turns"].items():
        if n in of:
            own[:, of[n]] = Rotation.from_quat(np.array(q, float)).as_matrix()
    P0, W0 = toon_clear.walk(b, own, np.array(clip["hips"], float))
    arms = Arms(cloud, P0, W0)
    loop = bool(m > 9 and np.linalg.norm((P0[0] - P0[0, 0]) - (P0[-1] - P0[-1, 0]), axis=1).max() < .02)
    seat = np.stack([np.einsum("tji,tj->ti", arms.T[:, of["Spine2"]], P0[:, of[s + "Hand"]] - P0[:, of["Spine2"]]) for s in SIDES], 1)
    fast = np.linalg.norm(np.gradient(seat, t, axis=0), axis=2).max(1)
    B, D = curves(t, loop, 1 + np.clip(even(fast, t, .1, loop, True) / 2 - .5, 0, 1))
    K = B.shape[1]
    # The body stays as it is: its places are worked out once.
    base = cloud.bones(P0, arms.T)
    every = np.unique(np.linspace(0, m - 1, max(4, int((t[-1] - t[0]) * (15 if t[-1] - t[0] < 10 else 10)) + 1)).round().astype(int)) if m > 40 else np.arange(m)
    walls = {}

    def wall(i):
        if i not in walls:
            p, n = (x @ base[i] for x in cloud.body)
            all_ = p
            near = np.zeros(len(p), bool)
            for s in SIDES:  # nothing an arm cannot get to
                S, E, H = (P0[i, of[s + x]] for x in ("Arm", "ForeArm", "Hand"))
                near |= ((p - S) ** 2).sum(1) < (np.linalg.norm(E - S) + np.linalg.norm(H - E) + .25) ** 2
            p, n = p[near], n[near]
            corners = all_[cloud.faces]
            area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
            walls[i] = cKDTree(p, balanced_tree=False, compact_nodes=False), p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), cloud.straight[near], cloud.straight[near] > .6, corners.mean(1), area
        return walls[i]
    tie = tied(P0, of, t, loop)
    head = {s: np.linalg.norm(P0[:, of[s + "Hand"]] - P0[:, of["Head"]], axis=1) for s in SIDES}
    same = even(alike(P0, arms.T, of), t, .15, loop)
    chest = arms.T[:, of["Spine2"]]
    hang = {s: hanging(P0, arms.T, of, s, t, loop) for s in SIDES}
    yields = {s: (LIFTED + (1 - LIFTED) * hang[s]) * (1.0 if gives is None else gives[s]) * np.ones(m) for s in SIDES}
    # (A hand that hangs beside the hip is not sent off it for what the upper arm has in the flank.)
    keeps = {s: AWAY * (1 - (1.0 if gives is None else gives[s])) * (1 - hang[s]) * np.ones(m) for s in SIDES}
    mirror = np.zeros((m, 7, 7))
    mirror[:, :3, :3] = mirror[:, 4:, 4:] = chest @ (back(chest) * np.array([1.0, -1, -1])[:, None])
    mirror[:, 3, 3] = 1
    far = {}
    # (The first look at how deep everything is tells what lies on a thigh.)
    sits, touch, lies = level(P0, of), np.full((m, 2), -1.0), dict.fromkeys(SIDES, np.zeros(m))
    ear = at_the_ear(worn, P0, arms.T, t, loop)
    holds = {s: even(much, t, .1, loop) for s, much in toon_held.holding(worn, W0).items()}
    ear = {s: ear[s] * (1 - holds[s].max()) for s in SIDES}  # (a cup is no telephone)
    goal = {s: P0[:, of[s + "Hand"]] + ear[s] for s in SIDES}
    x = np.zeros((K, 14))
    scale = np.tile([.45, .45, .45, .45, .35, .35, .35], 2)
    deepest, press = [], np.ones((m, 3))
    best, lately = (np.inf, x), 0
    for r in range(rounds + 1) if begin is None else (0, *range(rounds // 2, rounds + 1)):
        if best[0] < DONE or r > lately + 4 > 5:
            r = rounds
        if r == rounds:
            x = best[1]
        q = B @ x
        P, T, told = arms.laid(q)
        bones = cloud.bones(P, T)
        last = r == rounds
        frames = np.arange(m) if last else every
        rows, lap = {s: [] for s in SIDES}, {s: [] for s in SIDES}
        worst = np.zeros((m, 3))
        for i in frames:
            tree, places, ways, straight, rim, middle, area = wall(i)
            both = {s: cloud.mix[s] @ bones[i] for s in SIDES}
            for k, s in enumerate(SIDES):
                d, n = behind(tree, places, ways, both[s], .12 if r < 4 else .08, straight)
                d = np.where(d > -1, np.maximum(d - yields[s][i] * cloud.gives[s] + (not last) * (keeps[s][i] * (1 - lies[s][i]) + LAID * lies[s][i]) * cloud.fingers[s], -.99), -1)
                # A head without the skin under its hair, or a neck, is open: who looks at the inside of the far wall from there is in nothing.
                doubt = np.flatnonzero(d > .02)
                doubt = doubt[rim[tree.query(both[s][doubt])[1]]] if len(doubt) else doubt
                if len(doubt):
                    d[doubt[round_about(both[s][doubt], middle, area) < .5]] = -1
                worst[i, k] = max(worst[i, k], d.max(initial=-1))
                if sits[i].any() and (not r or lies[s][i] > .05):
                    keep = keeps[s][i] * (1 - lies[s][i]) + LAID * lies[s][i]
                    gap, which = lapped(cloud, P0[i], both[s], d - (not last) * keep * cloud.fingers[s], sits[i], s)
                    if not r:
                        touch[i, k] = gap
                    elif -1 < gap < -LAID:
                        lap[s].append((i, both[s][which], -LAID - gap, n[which]))
                at = np.flatnonzero(d > -NEAR)
                if len(at):
                    rows[s].append((np.full(len(at), i), at, d[at], n[at], both[s][at], False))
            if cloud.meet and np.linalg.norm(P[i, of["LeftHandMiddle1"]] - P[i, of["RightHandMiddle1"]]) < .30:
                for k, s in enumerate(SIDES):
                    p, n = (y @ bones[i] for y in cloud.arms[SIDES[1 - k]])
                    d, n = behind(cKDTree(p, balanced_tree=False, compact_nodes=False), p, n, both[s], .06)
                    worst[i, 2] = max(worst[i, 2], d.max(initial=-1))
                    at = np.flatnonzero(d > -.006)
                    if len(at):
                        rows[s].append((np.full(len(at), i), at, d[at], n[at], both[s][at], True))
        if not r:  # so far hand and elbow may be led at most, by how deep the arm was: what asks for more has its reasons elsewhere
            whole = np.interp(np.arange(m), every, np.arange(len(every)))
            for k, s in enumerate(SIDES):
                deep = np.maximum(worst[every, k], np.where(worst[every, 2] > .004, worst[every, 2], 0)).clip(0, .12)
                far[s] = even(np.interp(whole, np.arange(len(every)), deep), t, .3, loop, True)
                lies[s] = even(np.interp(whole, np.arange(len(every)), np.clip((touch[every, k] + TOUCHES) / .005, 0, 1)), t, .2, loop)
        deepest.append((worst * 1000).max(0).round(1).tolist())
        if last:
            break
        left = float(np.maximum(worst[every] - .0025, 0).sum(1).mean() + .5 * np.maximum(worst[every] - .004, 0).max())
        if r > (5 if begin is None else rounds // 2 + 2) and left < best[0]:  # (what it goes on from was good enough for less than is asked now)
            lately, best = r if left < .85 * best[0] else lately, (left, x)
        if not r and worst.max() < FAIR and not any(v.any() for v in ear.values()) and all((abs(told[s]["turn"] - arms.was[s]) < WRUNG).all() and (abs(told[s]["turn"] + arms.neutral[s]) < TWIST).all() and (told[s]["bend"] < .15).all() for s in SIDES):
            return clip, {"deep": [deepest[0], deepest[0]], "moved": dict.fromkeys(SIDES, 0)}
        if not r and begin is not None:
            x = begin
            continue
        if not r and STARTS:
            aside = np.zeros((m, 14))
            for k, s in enumerate(SIDES):
                aside[:, 7 * k:7 * k + 3] = chest[:, :, 2] * ((1, -1)[k] * STARTS * hang[s] * np.clip(far[s] / .02, 0, 1))[:, None]
            if aside.any():
                x = np.linalg.solve(B.T @ B + 1e-3 * np.eye(K), B.T @ aside)
                continue
        if r > 8:  # what is still in something by now is asked for louder and louder
            press = np.minimum(press * (1 + np.clip((worst - PRESSED) / .002, 0, 2)), 30)
        hard = .004 if r < 4 else .0015 if r < 9 else .0006
        A, g, sure = np.zeros((m, 14, 14)), np.zeros((m, 14)), []
        heavy = m / len(every)

        def wish(J, off, k):
            """Rows (frames, some, 7) that want their `off` to go to nought."""
            c = slice(7 * k, 7 * k + 7)
            A[:, c, c] += np.einsum("tac,tad->tcd", J, J)
            g[:, c] -= np.einsum("tac,ta->tc", J, off)
        hands = {}
        slopes = {s: (slope(q[:, 7 * k:7 * k + 3]), slope(q[:, 7 * k + 4:7 * k + 7]), -told[s]["hinge"]) for k, s in enumerate(SIDES)}

        def moves(p, fr, share, side=None):
            """How places on an arm go with its seven numbers: (n, 3, 7)."""
            y, (turn3, spin3, hinge) = told[side or s], slopes[side or s]
            J = np.zeros((len(p), 3, 7))
            J[:, :, :3] = -share[:, 0, None, None] * (crossed(p - y["S"][fr]) @ turn3[fr])
            J[:, :, 3] = share[:, 1, None] * np.cross(hinge[fr], p - y["E"][fr])
            J[:, :, 4:] = -share[:, 2, None, None] * (crossed(p - y["H"][fr]) @ spin3[fr])
            return J
        for k, s in enumerate(SIDES):
            y, c = told[s], slice(7 * k, 7 * k + 7)
            turn3, spin3, hinge = slopes[s]
            fr = np.arange(m)
            J = moves(y["H"], fr, np.ones((m, 3)))
            hands[s] = J, moves(P[:, of[s + "HandMiddle1"]], fr, np.ones((m, 3)))
            # The hand stays: strictly at the head, less so where it only hangs.
            low = np.clip((P0[:, of["Spine"], 1] - P0[:, of[s + "Hand"], 1]) / .15, 0, 1)
            soft = .05 + .07 * low - .025 * np.clip((.32 - head[s]) / .1, 0, 1)
            soft = soft + (LIES[0] - soft) * lies[s]
            soft = soft + (HOLDS[0][0] + (HOLDS[0][1] - HOLDS[0][0]) * np.clip((.32 - head[s]) / .1, 0, 1) - soft) * holds[s]
            wish(J / soft[:, None, None], (y["H"] - goal[s]) / soft[:, None], k)
            if lap[s]:
                fr_, p, gap, n = (np.array(v) for v in zip(*lap[s]))
                J, off = np.zeros((m, 1, 7)), np.zeros((m, 1))
                w = lies[s][fr_] * np.sqrt(heavy) / DRAWN
                J[fr_, 0], off[fr_, 0] = np.einsum("ni,nij->nj", n, moves(p, fr_, np.ones((len(fr_), 3)))) * w[:, None], gap * w
                wish(J, off, k)
            # An elbow gives way to the side sooner than up: who claps does not flap.
            J = moves(y["E"], fr, np.ones((m, 3)) * [1, 0, 0])[:, 1:2]
            up = (y["E"] - P0[:, of[s + "ForeArm"]])[:, 1:2]
            wish(J * (up > 0)[:, :, None] / .05, np.maximum(up, 0) / .05, k)
            # An arm that hangs stays near the body, hand and elbow: ahead of it or behind it there is room, away from it only somebody with two buckets has it.
            for was, p, share, soft in ((goal[s], y["H"], (1, 1, 1), HANGS[:2]), (P0[:, of[s + "ForeArm"]], y["E"], (1, 0, 0), HANGS[2:])):
                to = np.swapaxes(chest[:, :, [0, 2]], 1, 2) * (hang[s][:, None] / soft)[:, :, None]
                wish(to @ moves(p, fr, np.ones((m, 3)) * share), np.einsum("tai,ti->ta", to, p - was), k)
            for was, p, share, most in ((goal[s], y["H"], (1, 1, 1), .06 + 2.5 * far[s]), (P0[:, of[s + "ForeArm"]], y["E"], (1, 0, 0), .06 + 1.5 * far[s] + np.linalg.norm(ear[s], axis=1))):
                go = p - was
                size = np.linalg.norm(go, axis=1)
                J = np.einsum("ti,tij->tj", go / np.maximum(size, 1e-6)[:, None], moves(p, fr, np.ones((m, 3)) * share))[:, None]
                over = np.maximum(size - most, 0)[:, None]
                wish(J * (over > 0)[:, :, None] / .003, over / .003, k)
            # Its turn in the world: the arm that swings out takes it along, a hand that shows something shows it still.
            whole = np.zeros((m, 3, 7))
            whole[:, :, :3], whole[:, :, 3], whole[:, :, 4:] = y["spin"] @ turn3, np.einsum("tij,tj->ti", y["spin"], hinge), spin3
            soft = .6 + .6 * low
            soft = soft + (LIES[1] - soft) * lies[s]
            soft = soft + (HOLDS[1] - soft) * holds[s]
            wish(whole / soft[:, None, None], log(y["hand"]) / soft[:, None], k)
            A[:, range(7 * k, 7 * k + 7), range(7 * k, 7 * k + 7)] += scale[c] ** -2
            g[:, c] -= q[:, c] * scale[c] ** -2
            # What a wrist cannot do. The turn of the hand on the forearm changes with the hand's own numbers and with the forearm it sits on.
            angle, fore = y["turn"] + arms.neutral[s], y["fore"]
            J = np.zeros((m, 1, 7))
            J[:, 0, 4:] = np.einsum("ti,tij->tj", fore, spin3)
            over = np.sign(angle) * np.maximum(np.abs(angle) - TWIST, 0)
            on = (over != 0)[:, None, None]
            wish(J * on / .05, over[:, None] / .05, k)
            # (An elbow that swings out turns the forearm under the hand: here the hand keeps its turn in the world and the arm goes round the line from shoulder to hand.)
            across = np.cross(fore, y["along"])
            size = np.linalg.norm(across, axis=1, keepdims=True)
            J[:, 0, 4:] = np.einsum("ti,tij->tj", across / np.maximum(size, 1e-6), spin3)
            over = y["bend"]
            on = (over > 0)[:, None, None]
            wish(J * on / .05, over[:, None] / .05, k)
            bent = arms.bent[s] + q[:, 7 * k + 3]
            J = np.zeros((m, 1, 7))
            J[:, 0, 3] = 1
            over = np.minimum(bent - ELBOW[0], 0) + np.maximum(bent - ELBOW[1], 0)
            wish(J * (over != 0)[:, None, None] / .05, over[:, None] / .05, k)
            easy = bent - np.maximum(arms.bent[s], LOOSE)
            wish(J * hang[s][:, None, None] / CROOKED, (easy * hang[s])[:, None] / CROOKED, k)
            if rows[s]:
                many = np.bincount(np.concatenate([z[0][z[2] > -ROOM] for z in rows[s]]), minlength=m)
                for hands_ in (False, True):
                    some = [z for z in rows[s] if z[5] == hands_]
                    if not some:
                        continue
                    fr, at, d, n, p = (np.concatenate([z[c_] for z in some]) for c_ in range(5))
                    J, width = np.einsum("ni,nij->nj", n, moves(p, fr, cloud.share[s][at])), c
                    if hands_:  # the other hand gives way too
                        o = SIDES[1 - k]
                        y_, own, width = told[o], J, slice(0, 14)
                        J = np.zeros((len(fr), 14))
                        J[:, c] = own
                        J[:, 7 * (1 - k):7 * (1 - k) + 7] = -np.einsum("ni,nij->nj", n, moves(p, fr, np.tile([1, 1, .7], (len(fr), 1)), o))
                    # A crowd of neighbours asks for the same: together as much as a few.
                    w = np.sqrt(heavy * np.minimum(1, 12 / np.maximum(many[fr], 1))) / (max(hard, .002) if hands_ else hard)
                    w = w * np.sqrt(press[fr, 2 if hands_ else k])
                    J = J * w[:, None]
                    first = np.flatnonzero(np.concatenate([[True], fr[1:] != fr[:-1]]))
                    sure.append((fr, J, (np.minimum(d, .04) + (.0005 if hands_ else ROOM)) * w, (J[:, :, None] * J[:, None]).reshape(len(J), -1), first, width))
        if tie.any():  # hands that belong together keep their places to each other
            l, r_ = (P[:, of[s + "HandMiddle1"]] for s in SIDES)
            L = told["Left"]["hand"]
            gone = r_ - l - np.einsum("tij,tj->ti", L, P0[:, of["RightHandMiddle1"]] - P0[:, of["LeftHandMiddle1"]])
            w = tie[:, None] / .006
            J = np.concatenate([-hands["Left"][1], hands["Right"][1]], 2)
            A += np.einsum("tac,tad->tcd", J * w[:, :, None], J * w[:, :, None])
            g -= np.einsum("tac,ta->tc", J * w[:, :, None], gone * w)
            spun = log(told["Right"]["hand"] @ back(L))
            J = np.zeros((m, 3, 14))
            for k, sign in ((0, -1), (1, 1)):
                J[:, :, 7 * k:7 * k + 3] = sign * told[SIDES[k]]["spin"] @ slope(q[:, 7 * k:7 * k + 3])
                J[:, :, 7 * k + 3] = -sign * np.einsum("tij,tj->ti", told[SIDES[k]]["spin"], told[SIDES[k]]["hinge"])
                J[:, :, 7 * k + 4:7 * k + 7] = sign * slope(q[:, 7 * k + 4:7 * k + 7])
            w = tie[:, None] / .15
            A += np.einsum("tac,tad->tcd", J * w[:, :, None], J * w[:, :, None])
            g -= np.einsum("tac,ta->tc", J * w[:, :, None], spun * w)
        if same.any():  # and arms that do the same go on doing the same
            J = np.concatenate([np.repeat(np.eye(7)[None], m, 0), -mirror], 2) * (same / .005)[:, None, None]
            A += np.einsum("tac,tad->tcd", J, J)
            g -= np.einsum("tac,tc->ta", J.transpose(0, 2, 1), np.einsum("tac,tc->ta", J, q))
        acc = D @ x
        calm = np.tile([1 / 9.0] * 4 + [1 / 14.0] * 3, 2) ** 2
        dx = np.zeros_like(x)
        for _ in range(3):
            A_, g_ = A.copy(), g.copy()
            dq = B @ dx
            for fr, J, need, squares, first, c in sure:
                on = np.where(need > (J * dq[fr][:, c]).sum(1), 1.0, 0.0)[:, None]
                here = fr[first]
                wide = J.shape[1]
                A_[np.ix_(here, range(c.start, c.stop), range(c.start, c.stop))] += np.add.reduceat(squares * on, first).reshape(-1, wide, wide)
                g_[here, c] += np.add.reduceat(J * (need[:, None] * on), first)
            dx = solved(B, D, A_, g_, calm, acc, .003 if r < 5 else .03 if r < 9 else .15)
        go = np.abs(B @ dx).max(0)
        x = x + dx * min(1.0, .35 / max(go.max(), 1e-9))
    new = dict(clip["turns"])
    for s in SIDES:
        for n in worn.chain[s]:
            i, j = of[n], b.parent[of[n]]
            if n.endswith("Shoulder"):
                continue
            Wj, Wi = T[:, j] @ b.world[j], T[:, i] @ b.world[i]
            v = Rotation.from_matrix(back(Wj) @ Wi).as_quat()
            f = np.where((v[1:] * v[:-1]).sum(1) < 0, -1.0, 1.0)
            new[n] = np.round(v * np.concatenate([[1.0], np.cumprod(f)])[:, None], 6).tolist()
    going = {s: float(np.linalg.norm(P[:, of[s + "Hand"]] - P0[:, of[s + "Hand"]], axis=1).max()) for s in SIDES}
    out = {"deep": [deepest[0], deepest[-1]], "moved": {s: round(1000 * v) for s, v in going.items()}, "loop": loop}
    for k, s in enumerate(SIDES):
        still, was = max(deepest[-1][k], deepest[-1][2]), max(deepest[0][k], deepest[0][2])
        if still > STUCK and still > was / 3 and going[s] - np.linalg.norm(ear[s], axis=1).max() > .10:  # led far for little: rather as it was
            return clip, out | {"given_up": s}
    if told_all:
        out |= {"each": deepest, "worst": worst, "q": q, "knots": x}
    return {**clip, "turns": new}, out


def at_the_ear(worn, P, T, t, loop):
    """{side: how far the hand has to go, frame by frame}: a hand that stays beside the head for a while with its palm to it holds a telephone, and that belongs to the ear.
    (Laid on a wider body with a larger head, the arm of the movement ends at the corner of the mouth.) The hand goes there as a whole and keeps all its small movements."""
    b, of = worn.body, worn.body.of
    head = T[:, of["Head"]]
    skin = worn.points[(worn.part == "skin") & (worn.strong == "Head")] - b.place[of["Head"]]
    beside = skin[(abs(skin[:, 1]) < .03) & (abs(skin[:, 2]) < .04)]
    out = {}
    for s, sign in zip(SIDES, (1, -1)):
        palm = np.einsum("tji,tj->ti", head, (P[:, of[s + "Hand"]] + P[:, of[s + "HandMiddle1"]]) / 2 - P[:, of["Head"]])
        looks = np.einsum("tji,tj->ti", head, toon_clear.flat(b, T @ b.world, s))
        slow = np.linalg.norm(np.gradient(palm, t, axis=0), axis=1) < .25
        on = (even(((palm[:, 0] * sign > .02) & (abs(palm - [.10 * sign, -.10, .09]) < [.10, .12, .14]).all(1) & (looks[:, 0] * sign < -.8) & slow).astype(float), t, .5, loop) > .5) if len(beside) else np.zeros(len(t), bool)
        go = np.zeros((len(t), 3))
        ends = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
        for a, z in ends.reshape(-1, 2):
            if t[z - 1] - t[a] > 3:
                go[a:z] = np.array([sign * (abs(beside[:, 0]).max() + .03), -.05, .03]) - np.median(palm[a:z], axis=0)
        out[s] = np.einsum("tij,tj->ti", head, even(go, t, .5, loop))
    return out


def solved(B, D, A, g, calm, acc, hold):
    """The change of the knots that serves all wishes: (knots, 14)."""
    K, n = B.shape[1], 14
    right, gc = np.zeros((K, n)), -acc * calm
    rows, columns, values = [], [], []
    for i in range(K):
        fi = np.flatnonzero(B[:, i])
        right[i] = B[fi, i] @ g[fi] + D[fi, i] @ gc[fi]
        for j in np.flatnonzero((B[fi] != 0).any(0)):
            h = np.tensordot(B[fi, i] * B[fi, j], A[fi], 1) + np.diag((D[fi, i] * D[fi, j]).sum() * calm)
            if i == j:
                h[range(n), range(n)] += 1e-2 + hold * np.diag(h)
            rows.append(np.repeat(np.arange(n), n) + n * i)
            columns.append(np.tile(np.arange(n), n) + n * j)
            values.append(h.ravel())
    H = sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(n * K, n * K))
    return spsolve(H, right.ravel()).reshape(K, n)
