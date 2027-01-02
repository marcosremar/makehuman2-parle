"""
Movements of our own, made from poses by this file alone: nothing recorded, bought or taken from a library. What somebody in Rio does in a day and the game has no
movement for: to hail the bus, to pay with the card, to say "mais ou menos" with the hand, to drink from a coconut...

    python tools/toon_moves.py BODY.glb OUT.json [NAME ...]        the movements worked out ON this body: {"clips": {name: {times, turns, hips}}}
    python tools/toon_moves.py --into BODY.glb OUT.glb [NAME ...]  the body with them in it

A movement says where the hands go and what they touch, in words of the body ("mouth", so far in front of the chest), and when. The rest follows from it, as in
a person: the arm is solved from the hand back to the shoulder, the trunk leans and turns after the hand, the collar bone lifts with a high hand, the eyes are
there before the hand, the fingers close last, and both feet stay where they stand. Being solved on the body itself, the hand meets the mouth of whoever it is,
which a movement carried over from another body does not.

    python tools/toon_moves.py --game BODY.glb FOLDER              the files the game registers, made on one body (it carries them to the others itself)

Axes of the GLB: y up, z to the front, the left of the person at +x. Metres, radians, seconds.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_alive as alive  # noqa: E402
import toon_glb  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_things as things  # noqa: E402

FPS = 30
FINGERS = ("Index", "Middle", "Ring", "Pinky")
SIDES = {"Left": 1.0, "Right": -1.0}
UP, FRONT = np.array([0.0, 1, 0]), np.array([0.0, 0, 1])
# How much each finger bends at its three joints, and where the thumb points (to the side of the index, along the fingers, out of the palm) and bends.
SHAPES = {
    "loose": ((.20, .44, .22), (.25, .48, .26), (.30, .52, .29), (.35, .55, .32), (.36, .86, .30), (.14, .22), .75),
    "relaxed": ((.92, 1.18, .6), (.98, 1.25, .62), (1.04, 1.28, .65), (1.10, 1.28, .65), (.30, .70, .62), (.22, .38), 1.1),
    "open": ((.0, .05, .02), (.02, .06, .03), (.04, .08, .04), (.06, .1, .05), (.75, .62, .1), (.0, .0)),
    "flat": ((-.02, .03, .0), (-.02, .03, .0), (-.02, .04, .0), (-.02, .05, .0), (.42, .9, .02), (.0, .0)),
    "push": ((.16, .22, .12), (.18, .24, .12), (.20, .26, .13), (.24, .30, .15), (.30, .85, .10), (.05, .08), .8),
    "over": ((.30, .34, .16), (.32, .36, .17), (.34, .38, .18), (.36, .40, .18), (.40, .85, .10), (.05, .08), .6),
    "slap": ((-.17, .0, .0), (-.17, .0, .0), (-.17, .0, .0), (-.17, .0, .0), (.42, .7, .02), (.0, .0)),
    "fist": ((1.35, 1.6, 1.0), (1.4, 1.65, 1.0), (1.42, 1.65, 1.0), (1.45, 1.6, 1.0), (.1, .75, .65), (.5, .6)),
    "thumb": ((1.4, 1.65, 1.05), (1.42, 1.68, 1.05), (1.45, 1.68, 1.05), (1.45, 1.65, 1.05), (.97, .2, .1), (-.05, -.12)),
    "card": ((.75, .75, .3), (.95, .9, .4), (1.05, 1.0, .5), (1.1, 1.05, .5), (.2, .85, .5), (.1, .1)),
    "cup": ((.55, .7, .4), (.6, .75, .45), (.65, .8, .45), (.7, .8, .45), (.25, .45, .85), (.2, .35)),
    "round": ((.3, .4, .25), (.3, .42, .28), (.32, .45, .3), (.35, .45, .3), (.55, .4, .7), (.1, .2)),
    "notes": ((.95, .65, .25), (1.05, .8, .35), (1.15, .9, .4), (1.2, .95, .45), (.12, .85, .5), (.15, .1)),
    "hook": ((.75, 1.25, .75), (.8, 1.3, .8), (.85, 1.3, .8), (.9, 1.3, .8), (.3, .8, .55), (.25, .35)),
    "grip": ((.85, 1.0, .6), (.9, 1.05, .6), (.95, 1.05, .65), (1.0, 1.05, .65), (.15, .6, .8), (.35, .45)),
    "shake": ((.22, .42, .3), (.3, .5, .35), (.38, .55, .35), (.45, .6, .35), (.85, .5, .35), (.1, .3)),
    "point": ((.18, .22, .12), (1.15, 1.35, .7), (1.25, 1.4, .8), (1.3, 1.4, .8), (.2, .7, .75), (.35, .4)),
    "wide": ((-.08, .12, .08), (-.06, .15, .1), (-.04, .18, .1), (-.02, .2, .1), (.95, .5, .25), (.0, .05)),
    "pinch": ((.62, .75, .35), (.75, .8, .4), (.9, .9, .45), (1.0, .95, .45), (.12, .72, .68), (.12, .15)),
    "rub": ((.7, .55, .25), (.95, .75, .35), (1.1, .9, .4), (1.2, .95, .45), (.25, .8, .55), (.05, .05)),
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def about(axis, angle):
    """Turns about an axis: (T, 3, 3) for T angles."""
    return Rotation.from_rotvec(unit(axis) * np.asarray(angle, float)[..., None]).as_matrix()


def frame(first, second):
    """Three square axes: the first, what is left of the second, and their cross."""
    a = unit(first); b = unit(np.asarray(second, float) - (np.asarray(second, float) * a).sum(-1, keepdims=True) * a)
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def evened(x, width, loop=False):
    """A line over time without corners; of what goes round, `loop`, the end and the beginning are evened as one, so that it closes."""
    if not loop or len(x) < 3:
        return gaussian_filter1d(x, width, axis=0, mode="nearest")
    out = gaussian_filter1d(x[:-1], width, axis=0, mode="wrap"); return np.concatenate([out, out[:1]])


def track(keys, t, soft=0.05, loop=False):
    """A value through its keys [(second, value)]: it comes to rest where it turns back, passes the others without stopping, and has no corner, nor, going round, where it begins anew."""
    at = np.array([k for k, _ in keys], float); v = np.array([np.atleast_1d(x) for _, x in keys], float)
    if len(keys) == 1:
        return np.repeat(v, len(t), 0)
    out = PchipInterpolator(at, v, axis=0)(np.clip(t, at[0], at[-1]))
    return evened(out, soft / (t[1] - t[0]), loop)


@dataclass
class Body:
    """The bones of a person as they lie, and the places a hand goes to."""
    names: list
    parent: list
    local: np.ndarray   # (bones, 3): where each starts, seen from the one it hangs on
    turn: np.ndarray    # (bones, 3, 3): the same for its turn
    points: np.ndarray
    strong: np.ndarray
    part: np.ndarray

    @classmethod
    def read(cls, path):
        from core.toon.figure import Figure
        doc, _ = toon_glb.read(path); joints = doc["skins"][0]["joints"]; up = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
        order = []

        def visit(i):
            order.append(i); [visit(c) for c in doc["nodes"][i].get("children", []) if c in joints]
        visit(next(i for i in joints if up.get(i) not in joints)); nodes = [doc["nodes"][i] for i in order]
        f = Figure.read(path, images=False); w = f.whole; p = w.points[:, [0, 2, 1]] * [1, 1, -1]; names = [n["name"] for n in nodes]; there = list(f.bones.names)
        part = np.empty(len(p), object)
        for piece, at, _ in w.spans:
            part[at] = piece.part
        strong = np.array(there, object)[w.bones[np.arange(len(p)), w.weights.argmax(1)]]
        body = cls(names, [order.index(up[i]) if up.get(i) in order else -1 for i in order], np.array([n.get("translation", [0, 0, 0]) for n in nodes], float),
                   Rotation.from_quat([n.get("rotation", [0, 0, 0, 1]) for n in nodes]).as_matrix(), p, strong, part)
        body.normals = w.normals[:, [0, 2, 1]] * [1, 1, -1]; body.shared, body.shares, body.sharers = w.bones, w.weights, there
        told, m = getattr(f.marks, "told", None) or {}, f.marks
        if "mouth" in told:  # where the lips meet, as the figure itself has it: the furthest point round there is the upper lip, or the nose
            body.mouth = np.array([0, m.middle[2] + told["mouth"] * m.unit, -m.middle[1] - told["mouth_front"] * m.unit])
        return body

    def __post_init__(self):
        self.of = {n: i for i, n in enumerate(self.names)}; n = len(self.names); self.world = np.empty((n, 3, 3)); self.place = np.empty((n, 3))
        for i, j in enumerate(self.parent):
            self.world[i] = self.turn[i] if j < 0 else self.world[j] @ self.turn[i]
            self.place[i] = self.local[i] if j < 0 else self.place[j] + self.world[j] @ self.local[i]
        self.floor = self.points[:, 1].min(); trunk = np.isin(self.strong, ("Hips", "Spine", "Spine1", "Spine2")) & (self.part != "hair"); self.trunk = self.points[trunk]
        teeth = self.points[self.part == "mouth"]; skin = self.points[self.part == "skin"]; high = teeth[:, 1].mean()
        lips = skin[(abs(skin[:, 0]) < .012) & (abs(skin[:, 1] - high) < .02)]; self.mouth = lips[lips[:, 2].argmax()]
        self.arm = {s: (self.long(s + "Arm", s + "ForeArm"), self.long(s + "ForeArm", s + "Hand")) for s in SIDES}; self.reach = sum(self.arm["Right"]); self.high = self.at("RightArm")[1]
        self.hand = {}
        for s, side in SIDES.items():
            wrist, fingers = self.at(s + "Hand"), unit(self.at(s + "HandMiddle1") - self.at(s + "Hand")); palm = np.cross(self.at(s + "HandIndex1") - wrist, self.at(s + "HandPinky1") - wrist)
            self.hand[s] = frame(fingers, palm if palm @ np.array([-.5 * side, -1, 0]) > 0 else -palm)
        self.knuckle = self.long("RightHand", "RightHandMiddle1")

    def at(self, bone):
        return self.place[self.of[bone]]

    def long(self, a, b):
        return float(np.linalg.norm(self.at(a) - self.at(b)))

    def stand(self, bone):
        """Where a bone of the foot is as one stands in every movement. The body lies with its legs apart; standing, the ankles are under the hips (`half`: how far each is from the middle; `toon_shop.at_rest` looks for it where the thighs or the trousers ask for more)."""
        k = SIDES[bone[:4] if bone.startswith("Left") else "Right"]; own = abs(self.at(bone[:-len("ToeBase")] + "Foot" if bone.endswith("ToeBase") else bone)[0]); half = getattr(self, "half", None) or UNDER * abs(self.at("LeftUpLeg")[0]); return self.at(bone) - [k * max(0.0, own - half), 0, 0]

    rest = (0.0, .35, .035)  # the arm at rest: how much farther aside the wrist is than beside the hip, how far the elbow looks out, how far ahead of the shoulder the wrist is (`toon_shop.at_rest`)

    def taller(self):
        """How much higher the hips are then than in the body as it lies: legs that stand straight down reach farther."""
        d = self.at("LeftUpLeg") - self.at("LeftFoot"); e = self.at("LeftUpLeg") - self.stand("LeftFoot"); return float(np.sqrt(d @ d - e[0] ** 2 - e[2] ** 2) - d[1]) - SOFT

    def hangs(self, side, aside=0.0):
        """An arm that does nothing: how far from the middle its wrist is, and how far from the shoulder. """
        drop = HANGS * sum(self.arm[side]); low = self.high - drop; return np.maximum(self.side(low - .1, low + .22) + .060 + self.rest[0] + aside, abs(self.at(side + "Arm")[0]) + .02), drop

    def at_thigh(self, side):
        """How that hand lies: the fingers to the floor and half as far out as the whole arm, so that the palm lies along hip and thigh; the palm to them, and a little back."""
        k = SIDES[side]; out, drop = self.hangs(side); return frame([k * .5 * (out - abs(self.at(side + "Arm")[0])) / drop, -1, .10], [-k, 0, -.28])

    def front(self, height, wide=.13):
        """How far to the front the trunk (with what is worn) comes at a height."""
        near = self.trunk[(abs(self.trunk[:, 1] - height) < .05) & (abs(self.trunk[:, 0]) < wide)]
        return float(near[:, 2].max()) if len(near) else .1

    def around(self, height, angle):
        """A place on the clothes at a height, so many radians from the front to the right of the person, and the way out of them there."""
        near = self.points[np.isin(self.strong, ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg")) & (self.part != "hair") & (abs(self.points[:, 1] - height) < .025)]; way = np.array([-np.sin(angle), 0, np.cos(angle)])
        along = near @ way; beside = abs(near @ np.cross(UP, way)); far = along[beside < .035] if (beside < .035).any() else along; return np.array([0, height, 0]) + way * float(far.max()), way

    def tip(self, side, shape, finger="Index"):
        """Where the end of a finger is in a hand of that shape: along the fingers, out of the palm, and across (towards the little finger or the index, as the hand's own axes go)."""
        H = self.hand[side]; across = np.cross(H[:, 0], H[:, 1]); bends = np.cumsum(SHAPES[shape][FINGERS.index(finger)]); bones = [f"{side}Hand{finger}{j}" for j in (1, 2, 3, 4)]; p = self.at(bones[0]) - self.at(side + "Hand")
        for j, a in enumerate(bends):
            far = self.at(bones[j + 1]) - self.at(bones[j]) if bones[j + 1] in self.of else (self.at(bones[j]) - self.at(bones[j - 1])) * .9
            p = p + about(across, np.array([a]))[0] @ far
        return H.T @ p

    def palm(self, side="Right"):
        """How far the skin of the palm lies from the bones of the hand (metres)."""
        H = self.hand[side]; q = (self.points[np.isin(self.strong, [side + "Hand"] + [f"{side}Hand{f}1" for f in FINGERS])] - self.at(side + "Hand")) @ H; q = q[(q[:, 0] > .5 * self.knuckle) & (q[:, 0] < 1.0 * self.knuckle) & (abs(q[:, 2]) < .022)]
        return float(np.percentile(q[:, 1], 92)) if len(q) > 8 else .02

    def belly(self):
        """How far the trunk stands out before the shoulders, where a hand passes on its way up."""
        return max(0.0, max(self.front(y) for y in np.arange(self.at("Hips")[1], self.high - .1, .04)) - self.at("RightArm")[2] - .15)

    def inside(self, p):
        """How deep places (..., 3) are in the trunk, taken as an oval at each height (metres; below nought is outside)."""
        if not hasattr(self, "ovals"):
            ys = np.arange(self.at("Hips")[1], self.high - .02, .02); rows = []
            for y in ys:
                q = self.trunk[abs(self.trunk[:, 1] - y) < .025]; q = q if len(q) > 8 else self.trunk; rows.append([y, np.percentile(abs(q[:, 0]), 97), q[:, 2].max(), q[:, 2].min()])
            self.ovals = np.array(rows).T
        y, w, f, k = self.ovals; w, f, k = (np.interp(p[..., 1], y, v) for v in (w, f, k)); mid, deep = (f + k) / 2, (f - k) / 2; far = np.sqrt((p[..., 0] / w) ** 2 + ((p[..., 2] - mid) / deep) ** 2)
        return np.where((p[..., 1] > y[0]) & (p[..., 1] < y[-1]), (1 - far) * np.minimum(w, deep), -.1)

    def side(self, low, high):
        near = self.trunk[(self.trunk[:, 1] > low) & (self.trunk[:, 1] < high)]
        legs = self.points[np.isin(self.strong, ("LeftUpLeg",)) & (self.points[:, 1] > low) & (self.points[:, 1] < high)]
        return max(float(abs(near[:, 0]).max()) if len(near) else 0, float(legs[:, 0].max()) if len(legs) else 0)

    def before(self, across, height, out):
        """A place in front of the trunk: across (metres, the left positive), height as a share between hips (0) and shoulders (1), so far off the clothes."""
        y = self.at("Hips")[1] + height * (self.high - self.at("Hips")[1])
        return np.array([across, y, max(self.front(y), self.front(y - .08)) + out])


# Standing: the ankles so much farther from the middle than the joints of the hips, the hips so much (metres) lower than straight legs carry them, the wrist at so much of the length of the arm.
UNDER, SOFT, HANGS = 1.08, .008, .985


ASIDE, BEHIND = 25.0, 32.0  # degrees: people carry the elbow no farther out from the trunk, and no farther back, than this


def tucked(body, side, S, d, goal, up, c, chest, middle, off, rest, down, hand):
    """Which way the elbow points, picture by picture: low and behind, out from the trunk only as far as trunk and clothes ask for (`off`: metres from them), and never in a hurry.
    All angles round the line from shoulder to hand are weighed at every moment, then the smoothest way through them is taken."""
    many = len(S); flat = lambda v: unit(v - (v * d).sum(1, keepdims=True) * d); low = flat(np.broadcast_to(np.array([0, -1.0, -.6]), S.shape)); a = np.radians(np.arange(-30, 111, 5)); to_chest = np.swapaxes(chest, 1, 2); cost = np.empty((many, len(a)))
    for k, x in enumerate(a):
        q = np.einsum("tij,tj->ti", Rotation.from_rotvec(side * x * d).as_matrix(), low); e = S + d * (up * c)[:, None] + q * (up * np.sqrt(1 - c ** 2))[:, None]; u = np.einsum("tij,tj->ti", to_chest, (e - S) / up)
        spots = np.stack([S + (e - S) * j for j in (.55, .8, 1)] + [e + (goal - e) * j for j in (.3, .6)], 1) - middle[:, None]; near = np.maximum(0, body.inside(np.einsum("tij,tkj->tki", to_chest, spots) + body.at("Spine2")) + off).max(1)
        aside, back = np.degrees(np.arcsin(np.clip(side * u[:, 0], -1, 1))), np.degrees(np.arcsin(np.clip(-u[:, 2], -1, 1))); tight = np.maximum(0, np.arccos(np.clip(np.einsum("ti,ti->t", hand[:, :, 0], unit(goal - e)), -1, 1)) - .30)
        cost[:, k] = 60 * near + (np.maximum(0, aside - ASIDE) / 12) ** 2 + (np.maximum(0, back - BEHIND) / 12) ** 2 + .6 * tight + .05 * x ** 2
    step = .10 * np.subtract.outer(np.arange(len(a)), np.arange(len(a))) ** 2.0; best, came = cost[0], []
    for i in range(1, many):
        way = best[:, None] + step; came.append(way.argmin(0)); best = way.min(0) + cost[i]
    k = [int(best.argmin())]
    for row in came[::-1]:
        k.append(int(row[k[-1]]))
    x = a[k[::-1]]
    if down is not None:  # at rest it hangs as it always hangs
        x = x * (1 - down) + down * side * np.arctan2((np.cross(low, rest) * d).sum(1), (low * rest).sum(1))
    x = gaussian_filter1d(x, 3, mode="nearest"); return np.einsum("tij,tj->ti", Rotation.from_rotvec(side * x[:, None] * d).as_matrix(), low)


@dataclass
class Hand:
    """Where a hand is over time. `keys`: (second, None) hanging, or (second, place, fingers point to, palm faces); `grip`: which spot of the hand is meant to be
    there, along the fingers and out of the palm; `shape`: (second, word)."""
    keys: list
    shape: list
    grip: tuple = (.085, .03)
    elbow: tuple = (.45, -1, -.35)
    bulge: float = .04
    lift: float = 1.0  # how much the collar bone goes along with a high or far hand
    aside: object = None  # frame by frame: how much farther from the body the arm hangs that does nothing (metres)
    down: object = None  # frame by frame: how far (0 to 1) the arm hangs at rest, where its elbow has nothing to give way to
    sure: bool = False  # the hand stays turned as told: who tells it has seen to its wrist
    tuck: float = None  # the elbow is carried low and near the trunk, so far (metres) off it, instead of by `elbow`: see `tucked`
    chain: object = None  # how late (seconds) each number of the hand comes, so that the fingers go one after the other (`toon_alive.delays`)
    play: object = None  # frame by frame: what the fingers do besides their shape

    def own(self):
        """Whether some key says itself which spot of the hand it means (a fifth word: along, out of the palm, across; metres of this very hand)."""
        return any(len(k) > 4 for k in self.keys)


def stepped(keys, t, base, ball):
    """A foot over time. `keys`: (second, (across, forward), turn, heel up) from where it stood. Between two places it is lifted, heel first, and comes down on the heel.
    Gives the place and turn of the ankle and the turn of the toes."""
    at = [k[0] for k in keys]; spot = np.zeros((len(t), 3)); yaw = np.zeros(len(t)); pitch = np.zeros(len(t))
    for i in range(len(t)):
        j = int(np.clip(np.searchsorted(at, t[i], "right") - 1, 0, len(keys) - 1)); k = keys[j]; n = keys[min(j + 1, len(keys) - 1)]; u = 0.0 if n is k else float(np.clip((t[i] - k[0]) / (n[0] - k[0]), 0, 1)); e = u ** 3 * (10 - 15 * u + 6 * u * u)
        a, b = np.array(k[1], float), np.array(n[1], float); far = float(np.linalg.norm(b - a)); h = [(x[3] if len(x) > 3 else 0.0) for x in (k, n)]; flat = a + (b - a) * e; up = min(1.0, far / .25)
        spot[i] = [flat[0], up * .055 * np.sin(np.pi * e) ** 1.0, flat[1]]; yaw[i] = k[2] + (n[2] - k[2]) * e; pitch[i] = h[0] + (h[1] - h[0]) * e + up * (.42 * np.sin(np.pi * min(1, e / .62)) - (.22 * np.sin(np.pi * (e - .55) / .45) if e > .55 else 0))
    smooth = lambda v: gaussian_filter1d(v, 1.2, axis=0, mode="nearest"); spot, yaw, pitch = smooth(spot), smooth(yaw), smooth(pitch)
    toes = about(UP, yaw); foot = toes @ about([1, 0, 0], pitch); return ball + spot + np.einsum("tij,j->ti", foot, base - ball), foot, toes


def solve(body, length, hands, bend=((0, 0),), twist=((0, 0),), tilt=((0, 0),), look=((0, (0, 0, 0)),), hips=((0, (0, 0, 0)),), seed=1, loop=False, after=.22, sway=1.0, stoop=((0, 0),), feet=None, upright=False):
    """The movement as turns of every bone. `look`: the head's turn to the left, down and tilt; or ("at", place): what they look at; `after`: how much of a hand's way the trunk goes along;
    `stoop`: how far the pelvis tips to the front; `feet`: where the feet go (`stepped`), else they stay where the body has them;
    `upright`: the pelvis as high as the legs carry it, as long as they are when standing, over the feet where they are (a few millimetres lower is already 15 degrees of knee)."""
    many = int(round(length * FPS)) + 1; t = np.arange(many) / FPS; n = len(body.names); of = body.of; rng = np.random.default_rng(seed)
    eye = np.eye(3)[None].repeat(many, 0); W = body.world[:, None].repeat(many, 1).copy(); L = body.turn[:, None].repeat(many, 1).copy(); P = np.zeros((n, many, 3))

    def wave(a, b):  # slow, never twice the same, and closed at the ends
        k = np.maximum(1, np.round(length * np.array([a, b]))); ph = rng.uniform(0, 2 * np.pi, 2); w = .7 * np.sin(2 * np.pi * k[0] * t / length + ph[0]) + .3 * np.sin(2 * np.pi * k[1] * t / length + ph[1]); return w
    calm = np.ones(many) if loop else np.clip(np.minimum(t, length - t) / .4, 0, 1)
    breath = np.sin(2 * np.pi * max(1, round(length * .27)) * t / length)
    # where the hands go, before the body follows
    way = {}
    for s, side in SIDES.items():
        h = hands.get(s) or Hand([(0, None)], [(0, "loose")]); keys = h.keys; there = [k for k in keys if k[1] is not None]
        on = track([(k[0], 0.0 if k[1] is None else 1.0) for k in keys], t, .06, loop)[:, :1]; hang = body.at_thigh(s); hands_turn = [hang if k[1] is None else frame(k[2], k[3]) for k in keys]
        if there:
            if h.own():
                size = body.knuckle / .096; grips = [np.array(k[4], float) if len(k) > 4 else np.array([*h.grip, 0]) * size for k in there]; place = track([(k[0], np.array(k[1]) - frame(k[2], k[3]) @ g) for k, g in zip(there, grips)], t, .05, loop); held = track([(k[0], g) for k, g in zip(there, grips)], t, .05, loop)
            else:
                place = track([(k[0], k[1]) for k in there], t, .05, loop); held = np.array([*h.grip, 0])[None].repeat(many, 0) * body.knuckle / .096
            q = Rotation.from_matrix(np.array([x @ body.hand[s].T for x in hands_turn])).as_quat()
            for i in range(1, len(q)):
                q[i] *= 1 if q[i] @ q[i - 1] >= 0 else -1
            q = track([(k[0], x) for k, x in zip(keys, q)], t, .06, loop) if len(keys) > 1 else q.repeat(many, 0); turn = Rotation.from_quat(q).as_matrix()
        else:
            place = held = np.zeros((many, 3)); turn = (hang @ body.hand[s].T)[None].repeat(many, 0)
        way[s] = (h, on, place, turn, held)
    lead = {s: np.roll(way[s][1][:, 0], -2) if loop else np.concatenate([way[s][1][2:, 0], way[s][1][-1:, 0].repeat(2)]) for s in SIDES}
    # hips, trunk and head
    hx = track([(k, v) for k, v in hips], t, .12, loop); shift = np.stack([hx[:, 0] + sway * .006 * wave(.12, .31) * calm, hx[:, 1] + body.taller() + 0 * t, hx[:, 2] + sway * .003 * wave(.17, .4) * calm], 1)
    P[of["Hips"]] = body.at("Hips") + shift; roll = -shift[:, 0] * (.25 if upright else 1.3)
    b, tw, ti, st = (track(list(k), t, .1, loop)[:, 0] for k in (bend, twist, tilt, stoop)); gone = {}
    for s, side in SIDES.items():
        far = np.linalg.norm(way[s][2] - body.at(s + "Arm"), axis=1) / body.reach; gone[s] = lead[s] * np.clip(far - .45, 0, 1)
    tw = tw + after * (gone["Right"] - gone["Left"]); b = b + .35 * after * (gone["Right"] + gone["Left"]); b = b + sway * .006 * wave(.2, .45) * calm
    W[of["Hips"]] = about(FRONT, roll) @ about(UP, .15 * tw) @ about([1, 0, 0], st) @ body.world[of["Hips"]]
    if upright:
        high = []
        for s in SIDES:
            turned_ = np.einsum("tij,j->ti", W[of["Hips"]] @ body.world[of["Hips"]].T, body.at(s + "UpLeg") - body.at("Hips")); ankle = stepped(feet[s], t, body.stand(s + "Foot"), body.stand(s + "ToeBase"))[0] if feet else body.stand(s + "Foot")[None].repeat(many, 0)
            legs = float(np.linalg.norm(body.at(s + "UpLeg") + [0, body.taller(), 0] - body.stand(s + "Foot"))); d = ankle - P[of["Hips"]] - turned_; high.append(ankle[:, 1] + np.sqrt(np.maximum(legs ** 2 - d[:, 0] ** 2 - d[:, 2] ** 2, .25 * legs ** 2)) - turned_[:, 1])
        P[of["Hips"]][:, 1] = gaussian_filter1d(np.minimum(*high), 2, mode="nearest") + hx[:, 1]
    share = {"Spine": .25, "Spine1": .6, "Spine2": 1.0}
    for name, k in share.items():
        W[of[name]] = about(UP, (.15 + .85 * k) * tw) @ about([1, 0, 0], st + k * b + (.012 * breath * calm if name == "Spine2" else 0)) @ about(FRONT, roll * (1 - 1.15 * k) + k * ti) @ body.world[of[name]]
    for name in ("Spine", "Spine1", "Spine2"):
        i = of[name]; j = body.parent[i]; P[i] = P[j] + np.einsum("tij,j->ti", W[j], body.local[i])
    keyed = []
    for second, what in look:
        if what[0] == "at":
            i = min(many - 1, int(round(second * FPS))); chest = W[of["Spine2"]][i] @ body.world[of["Spine2"]].T; d = np.array(what[1]) - P[of["Spine2"]][i] - chest @ (body.at("Head") + [0, .07, .06] - body.at("Spine2")); tipped = float(st[i] + b[i])
            what = (float(np.clip(.9 * np.arctan2(d[0], max(d[2], .05)), -1.1, 1.1)), float(np.clip(-.88 * np.arctan2(d[1], np.hypot(d[0], d[2])), -.4, .55 + .8 * tipped)), what[2] if len(what) > 2 else 0.0)
        keyed.append((second, what))
    lk = track(keyed, t, .07, loop); yaw, down, lean = (lk[:, i] + sway * .012 * wave(.25 + .1 * i, .6) * calm for i in range(3))
    turned = about(UP, yaw) @ about([1, 0, 0], down) @ about(FRONT, lean); chest = W[of["Spine2"]] @ body.world[of["Spine2"]].T
    half = Rotation.from_matrix(chest).as_rotvec() * .5 + Rotation.from_matrix(turned).as_rotvec() * .5
    W[of["Neck"]] = Rotation.from_rotvec(half).as_matrix() @ body.world[of["Neck"]]; W[of["Head"]] = turned @ body.world[of["Head"]]
    done = {"Hips"}

    def put(name):  # its place, the one it hangs on being known
        i = of[name]; j = body.parent[i]; P[i] = P[j] + np.einsum("tij,j->ti", W[j], body.local[i])
    for name in ("Spine", "Spine1", "Spine2", "Neck", "Head"):
        put(name); done.add(name)
    short, bents, shapes = {}, {}, {}
    # arms: the collar bone goes along with a high or far hand, then two bones and the elbow
    for s, side in SIDES.items():
        h, on, place, turn, held = way[s]; rise = np.clip((place[:, 1] - body.high) / .3 + .35, 0, 1.2) * lead[s]; put(s + "Shoulder"); i = of[s + "Shoulder"]
        W[i] = chest @ about(FRONT, side * (.16 * rise * h.lift + .01 * breath * calm)) @ about(UP, -side * .12 * gone[s] * h.lift) @ body.world[i]; done.add(s + "Shoulder"); put(s + "Arm"); S = P[of[s + "Arm"]]
        idle = not on.any(); up, fore = body.arm[s]; _, elbow_out, ahead = body.rest; out, drop = body.hangs(s, 0 if h.aside is None else np.asarray(h.aside))
        rest = S + np.stack([side * out * np.ones(many) + (np.where(side * shift[:, 0] > 0, 1.0, .4) if idle else .4) * shift[:, 0] - S[:, 0], -np.sqrt(np.maximum(drop ** 2 - (out - abs(S[:, 0])) ** 2, .01)), ahead + 0 * t], 1)
        wrist = place if h.own() else place - np.einsum("tij,tj->ti", turn @ body.hand[s], held); bow = 4 * on * (1 - on) * h.bulge * np.array([[side, 0, .8]])
        for turn_ in range(4):
            free = np.array([np.linalg.norm(rest * (1 - on) + wrist * on + bow * k - S, axis=1) for k in np.linspace(1, 0, 21)]) < .97 * (up + fore); most_ = np.where(free.any(0), np.linspace(1, 0, 21)[free.argmax(0)], 0.0); most_ = gaussian_filter1d(minimum_filter1d(most_, 7, mode="nearest"), 2, mode="nearest")  # the way round goes no farther than the arm
            goal = rest * (1 - on) + wrist * on + bow * most_[:, None]; way_to = goal - S; far = np.linalg.norm(way_to, axis=1); most = .995 * (up + fore); short[s] = np.maximum(0, far - most); d = unit(way_to); far = np.minimum(far, most); goal = S + d * far[:, None]
            pole = unit(np.array(h.elbow) * [side, 1, 1]) * on + unit(np.array([elbow_out * side, -.1, -1])) * (1 - on); pole = pole - (pole * d).sum(1, keepdims=True) * d; pole = unit(pole)
            c = np.clip((up ** 2 + far ** 2 - fore ** 2) / (2 * up * far), -1, 1); to_chest = np.swapaxes(chest, 1, 2); swing = np.radians(np.arange(-25, 96, 5)); cost = []
            for a in swing:  # the elbow goes out round the line from shoulder to hand as far as the trunk asks for
                q = np.einsum("tij,tj->ti", Rotation.from_rotvec(side * a * d).as_matrix(), pole); e = S + d * (up * c)[:, None] + q * (up * np.sqrt(1 - c ** 2))[:, None]
                spots = np.stack([S + (e - S) * k for k in (.55, .8, 1)] + [e + (goal - e) * k for k in (.3, .6)], 1) - P[of["Spine2"]][:, None]
                tight = np.maximum(0, np.arccos(np.clip(np.einsum("tji,tj->ti", turn @ body.hand[s], unit(goal - e))[:, 0], -1, 1)) - .30)
                cost.append(.05 * tight * on[:, 0] + np.maximum(0, body.inside(np.einsum("tij,tkj->tki", to_chest, spots) + body.at("Spine2")) + .042).max(1) + .012 * a ** 2)
            if h.tuck is not None:
                pole = tucked(body, side, S, d, goal, up, c, chest, P[of["Spine2"]], h.tuck, pole, h.down, turn @ body.hand[s]); swing = np.zeros(1); cost = [np.zeros(many)]
            ends = "wrap" if loop else "nearest"; a = swing[np.argmin(cost, 0)] * np.clip(on[:, 0] * 1.5, 0, 1) * (1 if h.down is None else 1 - h.down); a = gaussian_filter1d(np.maximum(a, gaussian_filter1d(a, 4, mode=ends)), 4, mode=ends)
            pole = np.einsum("tij,tj->ti", Rotation.from_rotvec(side * a[:, None] * d).as_matrix(), pole); E = S + d * (up * c)[:, None] + pole * (up * np.sqrt(1 - c ** 2))[:, None]; u, f = unit(E - S), unit(goal - E); hinge = unit(np.cross(u, f))
            if turn_ < 3 and not h.sure:  # the wrist bends no more than a wrist does: the hand turns back round what it holds, and what it holds comes along
                now = turn @ body.hand[s]; new = grip.eased(now, f); wrist = wrist + np.einsum("tij,tj->ti", now - new, held); turn = new @ body.hand[s].T
        u0, f0 = unit(body.at(s + "ForeArm") - body.at(s + "Arm")), unit(body.at(s + "Hand") - body.at(s + "ForeArm")); h0 = unit(np.cross(u0, f0))
        a, e, w = of[s + "Arm"], of[s + "ForeArm"], of[s + "Hand"]
        W[a] = frame(u, hinge) @ frame(u0, h0).T @ body.world[a]; bent = frame(f, hinge) @ frame(f0, h0).T
        # the hand turns in the forearm, not in the wrist: the forearm takes most of the turn about its own length
        rel = np.swapaxes(bent, 1, 2) @ turn; q = Rotation.from_matrix(rel).as_quat(); spin = 2 * np.arctan2(q[:, :3] @ f0, q[:, 3]); spin = (spin + np.pi) % (2 * np.pi) - np.pi
        spin = np.unwrap(spin); W[e] = bent @ about(f0, .6 * spin) @ body.world[e]; W[w] = turn @ body.world[w]; P[e], P[w] = E, goal; done |= {s + "Arm", s + "ForeArm", s + "Hand"}; bents[s] = grip.bend_of(turn @ body.hand[s], f)
        # fingers
        v = track([(k, grip.flat(SHAPES[x] if isinstance(x, str) else x)) for k, x in h.shape], t, .05, loop)
        if h.chain is not None:
            v = alive.chained(v, t, h.chain, loop)
        if h.play is not None:
            v = v + h.play
        shapes[s] = v
        for name, r in grip.digits(body, s, v).items():
            W[of[name]] = turn @ r @ body.world[of[name]]; done.add(name)
    # legs: both feet stay, or go where they are told
    for s, side in SIDES.items():
        put(s + "UpLeg"); a, e, w = (of[s + x] for x in ("UpLeg", "Leg", "Foot")); up, fore = body.long(s + "UpLeg", s + "Leg"), body.long(s + "Leg", s + "Foot"); S = P[a]; goal = body.stand(s + "Foot")[None].repeat(many, 0); walk = feet and stepped(feet[s], t, body.stand(s + "Foot"), body.stand(s + "ToeBase"))
        if walk:
            goal, W[w], toes = walk; W[w] = W[w] @ body.world[w]; W[of[s + "ToeBase"]] = toes @ body.world[of[s + "ToeBase"]]
        d = unit(goal - S); far = np.minimum(np.linalg.norm(goal - S, axis=1), .9995 * (up + fore)); pole = np.array([[.12 * side, 0, 1.0]]).repeat(many, 0); pole = np.einsum("tij,tj->ti", toes, pole) if walk else pole; pole = unit(pole - (pole * d).sum(1, keepdims=True) * d)
        c = np.clip((up ** 2 + far ** 2 - fore ** 2) / (2 * up * far), -1, 1); E = S + d * (up * c)[:, None] + pole * (up * np.sqrt(1 - c ** 2))[:, None]
        for i, new, old in ((a, E - S, body.at(s + "Leg") - body.at(s + "UpLeg")), (e, goal - E, body.at(s + "Foot") - body.at(s + "Leg"))):
            W[i] = frame(new, [1.0, 0, 0]) @ frame(old, [1.0, 0, 0]).T @ body.world[i]
        P[e], P[w] = E, goal; done |= {s + "UpLeg", s + "Leg", s + "Foot", s + "ToeBase"}
    for i, name in enumerate(body.names):  # whoever was not moved goes with what it hangs on
        j = body.parent[i]
        if name in done:
            L[i] = W[i] if j < 0 else np.swapaxes(W[j], 1, 2) @ W[i]
        else:
            W[i] = W[j] @ body.turn[i]
    for low, helper in ((of[s + x], of[s + y]) for s in SIDES for x, y in (("Arm", "ShoulderHelper"), ("ForeArm", "ElbowHelper"), ("Hand", "WristHelper")) if s + y in of):
        # a helper turns half as far as its joint; left where it lies at rest it held the skin of the elbow fast, and a bent arm tore round it
        if body.names[low] in done and body.parent[low] == body.parent[helper]:
            L[helper] = body.turn[helper] @ Rotation.from_rotvec(Rotation.from_matrix(body.turn[low].T @ L[low]).as_rotvec() / 2).as_matrix(); done.add(body.names[helper])
    turns = {}
    for i, name in enumerate(body.names):
        if name in done:
            q = Rotation.from_matrix(L[i]).as_quat(); flip = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0); q *= np.concatenate([[1.0], np.cumprod(flip)])[:, None]; turns[name] = np.round(q, 5).tolist()
    return {"times": np.round(t, 4).tolist(), "turns": turns, "hips": np.round(P[of["Hips"]], 5).tolist(), "places": {n: P[of[n]] for n in SEEN if n in of}, "world": {n: W[of[n]] for n in SEEN if n in of}, **({"feet": {s: [tuple(k) for k in feet[s]] for s in SIDES}} if feet else {}),
            "short": short, "wrist": bents, "shape": shapes}


SEEN = ("LeftHand", "RightHand", "Head", "Spine2", "Hips", "LeftArm", "RightArm", "LeftShoulder", "RightShoulder", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "LeftForeArm", "RightForeArm")


def gripped(b, what, side="Right"):
    """The grip of a hand on a thing, worked out once for a body."""
    if not hasattr(b, "grips"):
        b.grips = {}
    if (what, side) not in b.grips:
        b.grips[what, side] = {"card": grip.card, "wad": grip.wad, "pinch": grip.pinch, "glass": grip.cup, "stand": lambda b, s: grip.cup(b, s, slant=-.08), "low": lambda b, s: grip.cup(b, s, slant=-.30), "clasp": lambda b, s: grip.clasp(b, [.30, -.42, 1], [1, -.05, -.30], s), "handle": grip.handle, "lever": lambda b, s: grip.handle(b, s, .010), "nut": lambda b, s: grip.round_(b, s, COCONUT), "thumb": grip.thumbs}[what](b, side)
    return b.grips[what, side]


def ready(g, share=.55):
    """The hand on its way to a thing: open to the measure of it."""
    return share * g.shape + (1 - share) * grip.flat(SHAPES["open"])


def with_hand(b, clip, side, g):
    """Where the thing of a grip is, going with the hand."""
    n = side + "Hand"; F = clip["world"][n] @ (b.world[b.of[n]].T @ b.hand[side]); return clip["places"][n] + F @ g.at, F @ g.turn


def lies(up, ahead):
    """How a flat thing lies: its face up to there, its far end ahead."""
    return grip.axes(y=up, z=-np.asarray(ahead, float))


def lever_in_hand(b, clip, i, side="Right"):
    """The bar of a door handle as the hand has it at frame `i`: where, and how it lies."""
    n = side + "Hand"; F = clip["world"][n][i] @ (b.world[b.of[n]].T @ b.hand[side]); q = np.array(clip["props"]["lever"]["track"][i]); T = Rotation.from_quat(q[3:]).as_matrix() @ np.array([[0, 1.0, 0], [0, 0, 1], [1, 0, 0]])
    return F.T @ (q[:3] + T[:, 1] * .0575 * clip["props"]["lever"]["toward"] - clip["places"][n][i]), F.T @ T


def told_grips(b, clip):
    """How well a movement holds its things, looked at in the clip itself: for each of `grips` the fingers that touch and the deepest poke (mm), the worst of the moments held."""
    out = []
    for side, what, g, a, z in clip.get("grips", []):
        thing = clip["props"].get(what) if "props" in clip else None; worst = dict(g.told)
        if thing and "track" in thing and what != "strap" and len(thing["track"]) > 1:
            n = side + "Hand"; s = grip.skin(b, side); worst = None
            for t in np.linspace(a, z, 7):
                i = min(int(round(t * FPS)), len(clip["times"]) - 1); F = clip["world"][n][i] @ (b.world[b.of[n]].T @ b.hand[side]); q = np.array(thing["track"][i]); T = Rotation.from_quat(q[3:]).as_matrix()
                if what == "lever":  # its bar goes along x of the thing, from the middle of the hand's hold
                    T = T @ np.array([[0, 1.0, 0], [0, 0, 1], [1, 0, 0]]); q = q.copy(); q[:3] += T[:, 1] * .0575 * thing["toward"]
                at, turn = F.T @ (q[:3] - clip["places"][n][i]), F.T @ T; k = {"card": ("leaf", grip.CARD), "note": ("leaf", grip.NOTE), "wad": ("leaf", grip.WAD)}.get(what)
                far = grip.leaf(s, k[1], at, turn) if k else grip.placed({"glass": grip.cone(*grip.GLASS), "coconut": grip.ball(COCONUT), "lever": grip.bar(.010)}[what], at, turn); now = grip.judged(s, clip["shape"][side][i] if what == "lever" else g.shape, far)
                worst = now if worst is None or (now["poke"], -now["touch"]) > (worst["poke"], -worst["touch"]) else worst
        out.append({"hand": side, "thing": what, "touch": worst["touch"], "poke": worst["poke"], "who": worst["who"]})
    return out


BELLY = 1.0  # how much farther out a hand swings for each metre of belly


# ---- the movements. `side` of a body: the right hand does it, as with most people.
def hail_bus(b):
    """At the stop: sees the bus come from the left, puts the arm out, palm to the driver, and beats twice with the hand."""
    s = b.at("RightArm"); r = b.reach; out = s + unit([-.24, .20, 1.0]) * r * 1.12; up = out + [0, .045, 0]
    f, p = [-.20, .55, 1], [.15, -.8, .6]; f2 = [-.22, .12, 1]
    keys = [(0, None), (.35, None), (1.05, out, f, p), (1.35, up, f, p), (1.6, out, f2, p), (1.85, up, f, p), (2.1, out, f2, p), (2.7, out + [0, .01, 0], f, p), (3.45, None), (3.8, None)]
    return solve(b, 3.8, {"Right": Hand(keys, [(0, "loose"), (.6, "loose"), (1.0, "open"), (2.7, "open"), (3.2, "loose"), (3.8, "loose")], grip=(0, 0), elbow=(.6, -1, 0))},
                 bend=[(0, 0), (.4, 0), (1.05, .05), (2.7, .05), (3.4, 0), (3.8, 0)], look=[(0, (0, 0, 0)), (.35, (.62, .02, 0)), (2.2, (.55, .02, 0)), (2.9, (.25, 0, 0)), (3.6, (0, 0, 0)), (3.8, (0, 0, 0))],
                 hips=[(0, (0, 0, 0)), (1.05, (-.012, -.002, .02)), (2.6, (-.012, -.002, .02)), (3.6, (0, 0, 0))], seed=3)


def tap_to_pay(b):
    """At the till: the card flat between thumb and index over the machine on the counter till it beeps, a look up at the seller, card back."""
    g = gripped(b, "card"); top = .98; near = b.front(top) + .06; c = np.array([.03, top + .05, near + .16 * min(1, b.reach / .46) - max(0, b.belly() - .08)]); way = [.80, -.30, .52]; flat = lies([.30, 1, .10], way); over = c + [-.030, .045, .030]; start = np.array([-.13, top + .14, near + .05])
    keys = [(0, None), (.2, None), (.95, *grip.hold(g, start, lies([.25, 1, 0], [.55, 0, .85]))), (1.35, *grip.hold(g, over + [0, .03, 0], flat)), (1.6, *grip.hold(g, over, flat)), (2.6, *grip.hold(g, over + [0, .003, 0], flat)), (3.0, *grip.hold(g, start, lies([.25, 1, 0], [.55, 0, .85]))), (3.7, None), (4.0, None)]
    clip = solve(b, 4.0, {"Right": Hand(keys, [(0, g.shape)], elbow=(.4, -1, -.45), bulge=.04 + BELLY * b.belly())},
                 bend=[(0, 0), (.4, .01), (1.5, .07), (2.5, .07), (3.3, 0), (4, 0)], look=[(0, (0, 0, 0)), (.35, (-.15, .30, 0)), (1.1, ("at", c)), (2.0, ("at", c)), (2.45, (0, -.02, .03)), (4, (0, 0, 0))], seed=5)
    clip["props"] = {"card": {"pieces": things.card(), "track": things.rows(*with_hand(b, clip, "Right", g)), "held": [[0, 4.0, "right"]]}, "machine": till(c), "counter": counter(top, near)}; clip["grips"] = [("Right", "card", g, 0, 4.0)]; return clip


def till(c, yaw=.0, lean=0.0, stand=0.0):
    """The machine a card goes to, its middle at `c`."""
    keys = [things.box((.013, .004, .012), ((1 - i) * .018, .0215, -(.028 + .0165 * j)), "#d8dde0" if j < 3 else ("#c0392b", "#d9a441", "#3c9d5a")[2 - i]) for i in range(3) for j in range(4)]
    return {"pieces": [things.plate((.080, .040, .170), "#22262b", .012), things.box((.060, .002, .045), (0, .0205, .045), "#7fc4b8"), things.box((.066, .06 + stand, .075), (0, -.035 - stand / 2, .02), "#33383f")] + keys, "track": things.rows([c], about(UP, np.array([yaw])) @ about([1, 0, 0], np.array([-lean])))}


def counter(top, near, wide=1.2):
    return {"pieces": [things.box((wide, .04, .5), (0, -.02, .25), "#8a6a45"), things.box((wide - .04, top - .04, .44), (0, -.04 - (top - .04) / 2, .27), "#5f7f86")], "track": things.rows([[0, top, near]], np.eye(3))}


def so_so(b):
    """«Mais ou menos»: the flat hand rocks in front of the chest, the head leans to the side with it."""
    at = b.before(-.12, .72, .13); f = np.array([.38, .12, 1]); down = np.array([0, -1.0, .1]); keys = [(0, None), (.15, None), (.65, at, f, down)]; side = np.cross(unit(f), down)
    for k in range(7):
        keys.append((.80 + .19 * k, at + [0, .004 * (-1) ** k, 0], f, down + (.52 if k < 5 else .3) * (-1) ** k * side))
    keys += [(2.25, at, f, down), (2.9, None), (3.2, None)]
    return solve(b, 3.2, {"Right": Hand(keys, [(0, "loose"), (.25, "loose"), (.6, "flat"), (2.2, "flat"), (2.8, "loose"), (3.2, "loose")], grip=(.07, 0), elbow=(.55, -1, -.25))},
                 look=[(0, (0, 0, 0)), (.6, (0, .02, .02)), (1.1, (.05, .04, .16)), (1.6, (-.05, .04, -.10)), (2.1, (0, .02, .06)), (2.8, (0, 0, 0)), (3.2, (0, 0, 0))], tilt=[(0, 0), (1.1, .02), (1.7, -.015), (2.5, 0), (3.2, 0)], seed=7)


def arm_out(b, side, upper, fore):
    """Where the hand comes to when the upper arm and the forearm lie along these two ways: (place, the way of the forearm, the way of the elbow), all as [outwards, up, ahead]."""
    k = SIDES[side]; u, f = (unit(np.array(v, float) * [k, 1, 1]) for v in (upper, fore)); return b.at(side + "Arm") + u * b.arm[side][0] + f * b.arm[side][1], f, u * [k, 1, 1]


# The way of the wrist in three films of people giving a thumbs-up (Mixkit 31139, 43823, 43819, free licence): seconds, then [outwards, up, ahead] from the shoulder in lengths of the arm, and where the elbow is while the hand is held.
# First out and ahead, only then up; a little too near the shoulder, then pushed to the other one: that is how they do it. The rise is played faster than the delivery person's (1.2 s), as in 43819.
JOINHA = {"beside": {"way": [(.20, (.28, -.88, .33)), (.30, (.32, -.72, .53)), (.39, (.32, -.52, .65)), (.47, (.29, -.28, .69)), (.55, (.28, -.05, .66)), (.64, (.23, .13, .54)), (.74, (.21, .20, .50)), (.92, (.26, .20, .62)), (1.25, (.28, .22, .62)), (1.95, (.28, .20, .63))], "elbow": (.34, -.18, .37), "hand": (-.30, .42, .85)},
          "ahead": {"way": [(.20, (.22, -.86, .35)), (.32, (.27, -.62, .50)), (.44, (.29, -.28, .52)), (.56, (.27, -.02, .45)), (.66, (.25, .05, .43)), (.88, (.15, .00, .72)), (1.05, (.16, -.01, .70)), (1.95, (.16, -.02, .70))], "elbow": (.37, -.21, .25), "hand": (-.24, .16, 1)},
          "both": {"way": [(.20, (.26, -.86, .36)), (.30, (.30, -.66, .52)), (.40, (.27, -.36, .56)), (.50, (.20, -.05, .52)), (.60, (.13, .08, .52)), (.76, (.10, .06, .60)), (1.0, (.10, .04, .62)), (1.95, (.11, .03, .60))], "elbow": (.32, -.26, .29), "hand": (-.42, .24, .85)}}


def thumb_up(b, how="beside"):
    """«Joia!», copied from people: the fist goes out and up beside the shoulder ("beside"), or is pushed to the other one ("ahead"), or both hands do it ("both"); held with a nod, and softly down again."""
    J = JOINHA[how]; hands = {}
    for s in ("Right", "Left") if how == "both" else ("Right",):
        k = SIDES[s]; S = b.at(s + "Arm"); f = unit(np.array(J["hand"]) * [k, 1, 1]); p = np.array([-k, 0, 0]); p = unit(p - (p @ f) * f); late = .03 if s == "Left" else 0; g = gripped(b, "thumb", s)
        keys = [(0, None), (.08 + late, None)] + [(x + late, S + b.reach * np.array(q) * [k, 1, 1], f, p) for x, q in J["way"]] + [(2.72 + late, None), (3.1, None)]
        hands[s] = Hand(keys, [(0, "loose"), (.22 + late, "loose"), (.54 + late, g.shape), (2.02 + late, g.shape), (2.45 + late, "loose"), (3.1, "loose")], grip=(0, 0), elbow=tuple(unit(J["elbow"])), bulge=.03 + BELLY * b.belly())
    lean = {"beside": .02, "ahead": .09, "both": .03}[how]; aside = {"beside": .05, "ahead": .09, "both": -.05}[how]
    return solve(b, 3.1, hands, look=[(0, (0, 0, 0)), (.45, (0, -.04, 0)), (.80, (0, .10, aside * .6)), (1.10, (0, .0, aside)), (1.9, (0, .01, aside)), (2.6, (0, 0, 0)), (3.1, (0, 0, 0))], bend=[(0, 0), (.50, -.015), (.90, lean), (1.9, .7 * lean), (2.6, 0), (3.1, 0)], seed=9)


def lips_at(b, clip, second):
    """Where the lips are at a moment of a movement."""
    i = int(round(second * FPS)); h = clip["world"]["Head"][i] @ b.world[b.of["Head"]].T; return clip["places"]["Head"][i] + h @ (b.mouth - b.at("Head"))


def met(b, move, second):
    """A movement that ends at the lips: worked out once to see where they come to, and then to meet them there."""
    lips = b.mouth
    for _ in range(3):
        clip = move(b, lips); lips = lips_at(b, clip, second)
    return clip


# A green coconut, how far its straw stands out of it; a cup, how high and how wide (half).
COCONUT, STRAW = .078, (.062, .052)  # and its straw: how far the mouthpiece is above the top and nearer to who drinks
CUP = grip.GLASS


def straw_of(r):
    """The bent straw of a coconut so wide (half), from inside it to its mouthpiece."""
    return [[0, r * .5, .012], [0, r + .010, .010], [0, r + .026, .006], [0, r + .038, -.006], [0, r + .050, -.028], [0, r + STRAW[0], -STRAW[1]]]


def drink_coconut(b):
    """At the kiosk: the coconut in both hands before the chest, up to the straw, three sips, down again. Goes round without a seam."""
    return met(b, _coconut, 2.6)


def _coconut(b, lips):
    r = COCONUT; g = {s: gripped(b, "nut", s) for s in SIDES}; look = (0, .22, 0); rest = b.before(0, .50, r + .03); tip = np.array([0, r + STRAW[0], -STRAW[1]])
    for lean in np.arange(.15, 1.3, .05):  # a big chest keeps the coconut off: then it leans more
        off = about([1, 0, 0], np.array([-lean]))[0] @ tip; sip = lips - off
        if sip[2] - r > max((b.front(y) for y in np.arange(sip[1] - r, min(sip[1] + r, b.high), .03)), default=0) + .006:
            break
    half = (rest + sip) / 2 + [0, 0, .03]; out = {}
    times = [(0, rest, 0), (.7, rest + [0, .004, 0], 0), (1.25, half, .6 * lean), (1.75, sip, lean), (2.6, sip, lean), (3.4, sip, lean), (3.9, half, .6 * lean), (4.5, rest, 0), (5.4, rest, 0)]
    for s, side in SIDES.items():
        keys = []
        for k, c, a in times:  # the hands go half the way round with it, the rest slips under them
            back = about([1, 0, 0], np.array([-.5 * a]))[0]; f, p = back @ [-.22 * side, .30, 1], back @ [-side, .38, -.18]; keys.append((k, c, f, p, g[s].at))
        out[s] = Hand(keys, [(0, g[s].shape)], elbow=(.55, -1, -.2))
    c = solve(b, 5.4, out, look=[(0, (.10, .02, 0)), (.6, (.10, .02, 0)), (1.2, (0, .30, 0)), (1.75, look), (3.4, look), (3.9, (0, .12, 0)), (4.6, (.10, .02, 0)), (5.4, (.10, .02, 0))], bend=[(0, 0), (1.0, 0), (1.75, .09), (3.4, .09), (4.2, 0), (5.4, 0)], seed=11, loop=True, after=0)
    c["thing"] = np.round(track([(k, [*x, a]) for k, x, a in times], np.array(c["times"]), .05), 4).tolist(); way = np.array(c["thing"]); straw = straw_of(r)
    c["props"] = {"coconut": {"pieces": things.coconut(r, straw), "track": things.rows(way[:, :3], about([1, 0, 0], -way[:, 3])), "held": [[0, 5.4, "both"]]}}; c["grips"] = [(s, "coconut", g[s], 0, 5.4) for s in SIDES]; return c


def drink_cup(b):
    """Standing with a glass in the hand, two swallows: the rim lies on the LOWER lip, the elbow is low, and the head goes back with the glass, so that it does not cover the nose. Goes round."""
    best = None
    for yaw in (.3, .6, .9, 1.2):  # the hand may lie anywhere round the glass: where the wrist is straightest
        lips = lambda t: b.mouth
        for n in range(5):  # the lips are elsewhere at each moment, the head going back: worked out where, and met there
            clip = _cup(b, lips, yaw); H = clip["world"]["Head"] @ b.world[b.of["Head"]].T; way = clip["places"]["Head"] + H @ (b.mouth + LOWER - b.at("Head")); lips = lambda t, way=way: way[int(round(t * FPS))]
            if n == 1 and best is not None and clip["off"] > best[0] * 1.3:
                break
        best = (clip["off"], clip) if best is None or clip["off"] < best[0] else best
    return best[1]


LOWER = np.array([0, -.011, -.003])  # the middle of the lower lip, seen from where the lips meet


def _cup(b, lips, yaw):
    g = gripped(b, "glass"); low, wide, high = CUP; rest = b.before(-.15, .42, .10); mid = b.before(-.10, .85, .15); side = about(UP, np.array([yaw]))[0]

    def held(t, tipped, off=(0, 0, 0), at=None):  # the glass so far tipped to the lips, its rim at them, or upright somewhere
        turn = about([1, 0, 0], np.array([-tipped]))[0]; return grip.hold(g, lips(t) + np.array(off) - turn @ [0, high / 2, -wide] if at is None else at, turn @ side)
    keys = [(0, *held(0, 0, at=rest)), (.8, *held(0, 0, at=rest + [0, .004, 0])), (1.35, *held(0, .10, at=mid)), (1.80, *held(1.80, .34, (0, -.006, .012)))]
    keys += [(t, *held(t, k)) for t, k in ((2.0, .46), (2.2, .62), (2.4, .74), (2.6, .82), (2.8, .86), (3.0, .88), (3.2, .70))] + [(3.45, *held(3.45, .34, (0, -.010, .022))), (3.95, *held(0, .10, at=mid)), (4.55, *held(0, 0, at=rest)), (5.6, *held(0, 0, at=rest))]
    clip = solve(b, 5.6, {"Right": Hand(keys, [(0, g.shape)], elbow=(.45, -1, -.1))}, look=[(0, (.08, 0, 0)), (.9, (.08, .02, 0)), (1.6, (0, .10, 0)), (1.95, (0, .0, 0)), (2.4, (0, -.24, 0)), (2.7, (0, -.32, 0)), (3.0, (0, -.33, 0)), (3.5, (0, .04, 0)), (4.3, (.08, 0, 0)), (5.6, (.08, 0, 0))],
                 bend=[(0, 0), (1.6, .02), (2.7, -.04), (3.5, 0), (5.6, 0)], seed=13, loop=True, after=.05)
    at, turn = with_hand(b, clip, "Right", g); i = [int(t * FPS) for t in (2.2, 2.6, 3.0)]; want = [held(t, k) for t, k in ((2.2, .62), (2.6, .82), (3.0, .88))]; clip["rim"] = (at + turn @ [0, high / 2, 0])
    clip["off"] = float(sum(np.degrees(np.arccos(np.clip(((turn[j] @ [0, 1, 0]) @ (np.stack([w[1], w[2], np.cross(w[1], w[2])], 1) @ g.turn @ [0, 1, 0])), -1, 1))) for j, w in zip(i, want)) + np.degrees(abs(clip["wrist"]["Right"][i[0]:i[2]]).max()) + 150 * max(0, clip["places"]["RightForeArm"][i[1]][1] - b.high + .13))
    clip["props"] = {"glass": {"pieces": things.glass(CUP), "track": things.rows(at, turn), "held": [[0, 5.6, "right"]]}}; clip["grips"] = [("Right", "glass", g, 0, 5.6)]; return clip


def count_money(b):
    """The seller counts notes: the wad between thumb and fingers of the left hand; thumb and index of the right one draw a note off its edge, and it goes behind the others. Four times, the eyes on them."""
    g, q = gripped(b, "wad", "Left"), gripped(b, "pinch"); at = b.before(.04, .60, .20 * min(1, b.reach / .46) - .05 * (b.reach < .42) - max(0, b.belly() - .08)); n, e = unit([-.55, .34, -.76]), unit([.02, .90, .40]); fan = .022; hold = lies(n, -e); end = 6.0
    left = [(0, None), (.15, None), (.9, *grip.hold(g, at, hold)), (5.0, *grip.hold(g, at + [0, .004, 0], hold)), (5.7, None), (end, None)]; grab = lambda up, out, aside=0: at + hold @ np.array([-fan - aside, .0024 + out, up])
    take = hold; right = [(0, None), (.25, None), (.95, *grip.hold(q, grab(.012, .03), take))]; shape = [(0, "loose"), (.5, "loose"), (.9, ready(q, .8))]; moves = []
    for k in range(4):
        t = 1.15 + .92 * k; moves.append(t); right += [(t, *grip.hold(q, grab(0, .001), take)), (t + .08, *grip.hold(q, grab(0, .001), take)), (t + .36, *grip.hold(q, grab(.055, .010, .05), take)), (t + .54, *grip.hold(q, grab(.050, -.012, .035), take)), (t + .66, *grip.hold(q, grab(.030, -.008, .008), take)), (t + .80, *grip.hold(q, grab(.030, .020, .03), take))]
        shape += [(t - .06, ready(q, .8)), (t + .02, q.shape), (t + .64, q.shape), (t + .74, ready(q, .8))]
    right += [(5.0, *grip.hold(q, grab(.02, .03), take)), (5.7, None), (end, None)]; shape += [(5.0, ready(q, .8)), (5.5, "loose"), (end, "loose")]; nod = [(t + .2, (.03 * (-1) ** i, .42 + .03 * (i % 2), 0)) for i, t in enumerate(moves)]
    clip = solve(b, end, {"Left": Hand(left, [(0, g.shape)], elbow=(.45, -1, -.35), bulge=.04 + BELLY * b.belly()), "Right": Hand(right, shape, elbow=(.55, -1, -.3), bulge=.04 + BELLY * b.belly())},
                 look=[(0, (0, 0, 0)), (.5, (.02, .40, 0))] + nod + [(4.9, (0, .40, 0)), (5.4, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (.9, .03), (4.9, .03), (5.6, 0), (end, 0)], seed=15, after=0)
    w, W = with_hand(b, clip, "Left", g); p, P = with_hand(b, clip, "Right", q); t = np.array(clip["times"]); place, turn = w + W @ [0, .0024, 0], W.copy(); ease = lambda x: (lambda u: u * u * (3 - 2 * u))(np.clip(x, 0, 1))

    def between(i, u, a, A, z, Z):  # from one place and turn to another
        place[i], turn[i] = a * (1 - u) + z * u, Rotation.from_rotvec(Rotation.from_matrix(Z @ A.T).as_rotvec() * u).as_matrix() @ A
    for t0 in moves:  # the left thumb pushes the next one a little out, the right hand takes it off the wad, it goes behind the others and is let go
        for i in np.flatnonzero((t > t0 - .24) & (t < t0 + .90)):
            top = w[i] + W[i] @ [-fan * float(ease((t[i] - t0 + .22) / .16)), .0024, 0]; under = w[i] + W[i] @ [0, -.0024, 0]
            if t[i] <= t0 + .68:
                between(i, float(ease((t[i] - t0 + .05) / .14)), top, W[i], p[i], P[i])
            else:
                between(i, float(ease((t[i] - t0 - .68) / .16)), p[i], P[i], under, W[i])
    clip["props"] = {"wad": {"pieces": things.wad(), "track": things.rows(w, W), "held": [[0, end, "left"]]}, "note": {"pieces": things.note(.0), "track": things.rows(place, turn), "held": [[t0 + .04, t0 + .68, "right"] for t0 in moves]}}
    clip["grips"] = [("Left", "wad", g, 0, end)] + [("Right", "note", q, t0 + .1, t0 + .6) for t0 in moves]; return clip


def watch_time(b):
    """«Que horas são?»: the left wrist comes up with the face of the watch to the eyes, the hand in line with the arm, the eyes go to it, then back to who asked."""
    at = b.before(.02, .74, .13 - .8 * max(0, b.belly() - .08)); eyes = b.mouth + [0, .07, 0]; p = -unit(eyes - at); f = np.array([-.86, .16, .48]); at = at - unit(f) * .03; f = unit(f)
    for _ in range(4):  # the hand in line with the forearm, the face of the watch to the eyes
        S, (up, fore) = b.at("LeftArm") + [0, 0, .01], b.arm["Left"]; d = at - S; far = min(np.linalg.norm(d), .99 * (up + fore)); d = unit(d); pole = np.array([.75, -.75, -.1]); pole = unit(pole - (pole @ d) * d); c = (up ** 2 + far ** 2 - fore ** 2) / (2 * up * far); f = unit(S + d * far - (S + d * up * c + pole * up * np.sqrt(1 - c * c))); p = -unit(eyes - at); p = unit(p - (p @ f) * f)
    keys = [(0, None), (.15, None), (.85, at, f, p), (1.9, at + [0, .004, 0], f, p), (2.6, None), (3.0, None)]; calm = "relaxed"
    clip = solve(b, 3.0, {"Left": Hand(keys, [(0, "loose"), (.6, calm), (2.1, calm), (3, "loose")], grip=(0, 0), elbow=(.75, -.75, -.1), bulge=.05 + BELLY * b.belly(), lift=0.0)}, look=[(0, (0, 0, 0)), (.45, (.06, .36, 0)), (.85, ("at", at)), (1.75, ("at", at)), (2.2, (0, 0, 0)), (3, (0, 0, 0))], seed=17, after=.05)
    pieces, place, turn = wrist_watch(b); n = "LeftForeArm"; W = clip["world"][n] @ b.world[b.of[n]].T; clip["props"] = {"watch": {"pieces": pieces, "track": things.rows(clip["places"][n] + W @ (place - b.at(n)), W @ turn), "held": [[0, 3.0, "forearm"]]}}; clip["grips"] = []
    i = int(1.4 * FPS); q = np.array(clip["props"]["watch"]["track"][i]); clip["dial"] = float(np.degrees(np.arccos(np.clip(Rotation.from_quat(q[3:]).as_matrix() @ [0, -1, 0] @ unit(clip["places"]["Head"][i] + clip["world"]["Head"][i] @ b.world[b.of["Head"]].T @ (eyes - b.at("Head")) - q[:3]), -1, 1)))); return clip


def wrist_watch(b, up=.030):
    """A watch for the left wrist of a body: its pieces, and where and how it lies on the forearm as the body stands."""
    a, c = b.at("LeftForeArm"), b.at("LeftHand"); z = unit(c - a); y = b.hand["Left"][:, 1]; y = unit(y - (y @ z) * z); T = np.stack([np.cross(y, z), y, z], 1); near = b.points[np.isin(b.strong, ("LeftForeArm", "LeftHand")) & (b.part == "skin")]; q = (near - c) @ T; ring = q[abs(q[:, 2] + up) < .011]
    lo, hi = ring[:, :2].min(0), ring[:, :2].max(0); return things.watch((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, tuple((hi + lo) / 2)), c - z * up, T


MOVES = {"parleHailBus": hail_bus, "parleTapToPay": tap_to_pay, "parleSoSo": so_so, "parleThumbUp": thumb_up, "parleThumbUpAhead": lambda b: thumb_up(b, "ahead"), "parleThumbUpBoth": lambda b: thumb_up(b, "both"), "parleDrinkCoconut": drink_coconut, "parleDrinkCup": drink_cup, "parleCountMoney": count_money, "parleCheckWatch": watch_time}


def made(path, names=()):
    body = Body.read(path); return body, {n: MOVES[n](body) for n in names or MOVES}


def plain(clips):
    return {n: {k: c[k] for k in ("times", "turns", "hips", "thing", "props") if k in c} for n, c in clips.items()}


def channels(clip):
    t = np.array(clip["times"]); return [("Hips", "translation", t, np.array(clip["hips"]), "LINEAR")] + [(b, "rotation", t, np.array(q), "LINEAR") for b, q in clip["turns"].items()]


TOLD = {  # hand, whether it goes round, when the hand is there, and what it is (for whoever looks for a movement)
    "parleHailBus": ("right", False, 1.05, "Dar sinal para o ônibus ou o táxi: olha para a esquerda, estica o braço e bate a mão duas vezes"),
    "parleTapToPay": ("right", False, 1.6, "Pagar por aproximação: encosta o cartão na maquininha do balcão, espera e guarda"),
    "parleSoSo": ("right", False, .65, "«Mais ou menos»: a mão aberta balança na frente do peito"),
    "parleThumbUp": ("right", False, .8, "Joinha ao lado do ombro, com um aceno de cabeça"),
    "parleThumbUpAhead": ("right", False, .88, "Joinha esticado para a outra pessoa"),
    "parleThumbUpBoth": ("both", False, .76, "Joinha com as duas mãos"),
    "parleDrinkCoconut": ("both", True, 1.75, "Beber água de coco de canudo, o coco nas duas mãos"),
    "parleDrinkCup": ("right", True, 1.85, "Beber em pé com o copo na mão direita"),
    "parleCountMoney": ("both", False, .85, "Contar notas: a esquerda segura o maço, a direita puxa cinco notas"),
    "parleCheckWatch": ("left", False, .8, "Ver as horas no pulso esquerdo"),
}


def wire(body, name, clip):
    """The movement as the web game reads a clip: tracks by bone, and how the body stood before it."""
    t = clip["times"]; tracks = [{"name": "Hips.position", "type": "vector", "times": t, "values": np.ravel(clip["hips"]).tolist()}]
    tracks += [{"name": b + ".quaternion", "type": "quaternion", "times": t, "values": np.ravel(q).tolist()} for b, q in clip["turns"].items()]; q = lambda m: np.round(Rotation.from_matrix(m).as_quat(), 6).tolist()
    return {"clip": {"name": name, "duration": t[-1], "tracks": tracks, "blendMode": 2500}, "bindPositions": [[n, np.round(p, 6).tolist()] for n, p in zip(body.names, body.local)],
            "bindRotations": [[n, q(body.world[i]), q(body.world[j]) if j >= 0 else [0, 0, 0, 1]] for i, (n, j) in enumerate(zip(body.names, body.parent))], "groundSpeed": 0,
            "legLengthM": round(float(body.at("LeftUpLeg")[1] - body.floor), 4)}


def bare(body, name, clip):
    """The movement as the Godot game reads a clip: a GLB with the bones, a speck of mesh to hold them, and one animation."""
    import struct
    data = bytearray(); views, accessors = [], []

    def add(a, kind, ends=False, code=5126, target=None):
        a = np.asarray(a, "<f4" if code == 5126 else "<u2"); a = a.reshape(len(a), -1); views.append({"buffer": 0, "byteOffset": len(data), "byteLength": a.nbytes, **({"target": target} if target else {})}); data.extend(a.tobytes())
        accessors.append({"bufferView": len(views) - 1, "componentType": code, "count": len(a), "type": kind, **({"min": a.min(0).tolist(), "max": a.max(0).tolist()} if ends else {})}); return len(accessors) - 1
    hips = body.at("Hips"); mesh = {"POSITION": add([hips, hips + [.01, 0, 0], hips + [0, .01, 0]], "VEC3", True, target=34962), "JOINTS_0": add([[0] * 4] * 3, "VEC4", code=5123, target=34962), "WEIGHTS_0": add([[1, 0, 0, 0]] * 3, "VEC4", target=34962)}
    inverse = np.tile(np.eye(4), (len(body.names), 1, 1)); inverse[:, :3, :3] = np.swapaxes(body.world, 1, 2); inverse[:, :3, 3] = -np.einsum("nij,nj->ni", inverse[:, :3, :3], body.place); ibm = add(np.swapaxes(inverse, 1, 2).reshape(-1, 16), "MAT4")
    nodes = [{"name": "Armature", "children": [2, 1]}, {"name": "Body", "mesh": 0, "skin": 0}] + [{"name": "mixamorig:" + n, "translation": p.tolist(), "rotation": Rotation.from_matrix(r).as_quat().tolist()} for n, p, r in zip(body.names, body.local, body.turn)]
    for i, j in enumerate(body.parent):
        if j >= 0:
            nodes[j + 2].setdefault("children", []).append(i + 2)
    when = add(clip["times"], "SCALAR", True); samplers = [{"input": when, "output": add(clip["hips"], "VEC3"), "interpolation": "LINEAR"}]; ways = [{"sampler": 0, "target": {"node": 2 + body.of["Hips"], "path": "translation"}}]
    for b, q in clip["turns"].items():
        ways.append({"sampler": len(samplers), "target": {"node": 2 + body.of[b], "path": "rotation"}}); samplers.append({"input": when, "output": add(q, "VEC4"), "interpolation": "LINEAR"})
    doc = {"asset": {"version": "2.0", "generator": "tools/toon_moves.py"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "meshes": [{"primitives": [{"attributes": mesh}]}], "skins": [{"joints": list(range(2, len(nodes))), "inverseBindMatrices": ibm, "skeleton": 2}],
           "animations": [{"name": name, "channels": ways, "samplers": samplers, **toon_glb.whole(name)}], "buffers": [{"byteLength": len(data)}], "bufferViews": views, "accessors": accessors}
    text = json.dumps(doc, separators=(",", ":")).encode(); text += b" " * (-len(text) % 4); data += b"\0" * (-len(data) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(data), 0x004E4942) + bytes(data)


def file_of(name):
    return "".join("-" + c.lower() if c.isupper() else c for c in name) + ".glb"


def for_game(path, folder, names=(), made_by=None, told=None, source="tools/toon_moves.py"):
    """All a game needs of the movements: a GLB and a web clip of each, and the list of them."""
    body, clips = (made_by or made)(path, names); told = told or TOLD; folder = Path(folder); (folder / "parle").mkdir(parents=True, exist_ok=True); (folder / "clips").mkdir(exist_ok=True); rows = []
    for name, clip in sorted(clips.items()):
        hand, loop, contact, use = told[name]; q = np.stack([np.array(clip["turns"][s + b]) for s in SIDES for b in ("Arm", "ForeArm", "Hand")]); energy = 2 * np.arccos(np.clip(abs((q[:, 1:] * q[:, :-1]).sum(2)), 0, 1)).sum() / clip["times"][-1]
        hips = np.array(clip["hips"]); (folder / "parle" / file_of(name)).write_bytes(bare(body, name, clip)); (folder / "clips" / f"{name}.clip.json").write_text(json.dumps(wire(body, name, clip), separators=(",", ":")))
        rows.append({"contact": contact, "drift": round(float(np.ptp(hips[:, [0, 2]], axis=0).max()), 4), "energy": round(float(energy), 3), "file": file_of(name), "hand": hand, "length": clip["times"][-1], "loop": loop, "name": name, "source": source, "use": use})
    (folder / "parle" / "parle-clips.json").write_text(json.dumps({"bones": len(body.names), "clips": rows, "fps": FPS, "pack": "Parle (nosso)"}, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"); return rows


def main(argv):
    if argv[0] == "--game":
        print(len(for_game(*argv[1:3], argv[3:])), "movements for the game"); return
    into = argv[0] == "--into"; body, out, *names = argv[1:] if into else argv; clips = made(body, names)[1]
    if into:
        doc, binary = toon_glb.read(body); binary = bytearray(binary); toon_glb.add_clips(doc, binary, {n: channels(c) for n, c in clips.items()}); toon_glb.write(out, doc, binary)
    else:
        Path(out).write_text(json.dumps({"clips": plain(clips)}))
    print(Path(body).stem, {n: round(c["times"][-1], 2) for n, c in clips.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
