"""
Arms that do nothing hang, and arms that do something do it without an elbow like a puppet's: how the arms of a borrowed movement are carried on this body, before they are led out of it (numpy and scipy).

    from toon_rest import repaired
    clip, told = repaired(worn, clip, name)     # worn = toon_clear.Worn; the very same clip when there was nothing to do

`toon_free` leads an arm out of the body, but it knows nothing of how one looks best there. An arm that was laid straight down, through the hips of somebody broad, came out of it by its elbow alone: 41 degrees out at the shoulder and the
hand back at the thigh, like a strong man or a doll, where 20 degrees of the whole arm are free of the same body. So an arm is put where it can stay, here:

    hanging      an arm that points to the ground lies with its upper half at the flank, and its forearm falls straight down from there. Where hips or belly are in the way of the hand it goes ahead round their widest place and not
                 out over it (`room`: looked for on this body in these clothes). The elbow is bent a little and to the front, the thumb looks ahead and a little in, the wrist is straight, the fingers are curled a little, more and
                 more to the small one. What the arm does while it hangs stays; only far to the side it goes no more. One that hangs well is left as it is, and so is one that swings, unless it swings through the body: then it goes
                 as far ahead and behind as before, beside it. A hand that comes ahead from where it hangs begins to do something, and is left to it.
    elbows       an elbow that stands off sideways over a hand that hangs from it comes down, round the line from the shoulder to the hand: the hand stays where it is, and goes with the forearm.
    before the face   a raised hand that shows its palm to others (it waves) stays beside the face. One that looks at the face is bound for mouth, ear or head, and is left alone.
    wrists       one that is bent far for nothing is bent less.

told: "hangs" {side: [degrees ahead and out of the upper arm, and out of the forearm; and the share of the time]}, "elbows" {side: degrees it came down at most}, "aside" {side: mm the hand went at most}, "wrists" {side: degrees}.

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_free as free  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_held as held  # noqa: E402
import toon_reach as reach  # noqa: E402
from toon_moves import unit  # noqa: E402

SIDES = {"Left": 1.0, "Right": -1.0}
UP = np.array((0.0, 1.0, 0.0))
# ---- an arm that hangs
# How steep both its bones are (`toon_free.hanging`): from here on it begins to hang, and there it does; and over so long (s) it goes from one to the other.
DOWN, SOON = (0.50, 0.62), 0.3
# How far ahead (degrees) of the upper arm the forearm points, and the hand of the forearm: so the elbow has its small bend, to the front.
AHEAD = (12.0, 2.0)
# So much nearer to the body than the forearm (degrees) the hand goes down; and so far in from straight ahead the thumb looks.
NEARER, THUMB = 1.0, 18.0
# An arm swings that goes to and fro by more than the second of these (degrees), by less than the first it only hangs.
SWINGS = (10.0, 20.0)
# It hangs well with the hand so far (degrees: from, to) ahead of the shoulder and aside of it, and the elbow so much bent.
WELL = (-5.0, 7.5), (-6.0, 7.5), (0.0, 12.5)
# A hand that comes so much (m: from, wholly) farther ahead than it is as a rule while it hangs begins a gesture.
BEGINS = (0.05, 0.10)
# What an arm goes aside while it hangs gets softer and softer and ends here (degrees); the same ahead and behind; and for thumb and wrist.
ASIDE, TO_AND_FRO, TURNS = 3.0, 9.0, 12.0
# How the arm may lie beside a body (degrees): the upper arm ahead and out, the forearm out; and what is taken when nothing is known of the body. It is looked for every `APART` seconds.
A_, U_, F_, USUAL, APART = (0.0, 4.0, 8.0, 12.0, 16.0), (10.0, 14.0, 18.0, 22.0, 26.0, 30.0), (0.0, 3.0, 6.0, 9.0), (0.0, 13.0, 4.0), 0.25
WAYS = np.array([(ahead, out, below) for ahead in A_ for out in U_ for below in F_ if below < out])
# What is bad about one of them, each as one: so deep (mm, as `toon_ruler` finds it) in the body and so much more; a hand so far (mm) from the cloth and so much farther; and degrees out of the forearm, out of the upper arm from the
# first of `WAYS` on, and ahead. And so many degrees it changes from one look to the next.
LIES, HAND, SPREAD, CHANGES = (3.0, 1.2), (15.0, 12.0), (6.0, 9.0, 16.0), 7.0
# The fingers of a hand at rest (`toon_grip.flat`, radians): each a little more curled than the one before it, and a little apart.
LOOSE = ((0.16, 0.30, 0.17), (0.22, 0.39, 0.22), (0.29, 0.47, 0.27), (0.35, 0.53, 0.31), (0.40, 0.86, 0.26), (0.12, 0.22), 0.55)
# ---- an elbow: how far (degrees) it may be round the line from the shoulder to the hand, from straight below it to straight aside, before it comes down, and where that ends. A hand higher than the shoulder by this share of its way (from, wholly) has its elbow where it wants.
# From `OVER` on (from, wholly) it is over the line, and is left there.
FREE, MOST, OVER, RAISED = 24.0, 42.0, (105.0, 145.0), (0.10, 0.40)
# So many times it is tried how far they come down after the arms were led out of the body.
LOOKS = 7
# ---- a hand before the face: so far (m) its bones stay beside the widest place of the face, how long (s) they stay there about it, and the farthest they are led.
BESIDE, LONG, FARTHEST = 0.060, 0.9, 0.20
# How much the palm looks where the face looks: (it may be bound for the head, it shows itself).
SHOWS = (0.05, 0.40)
# ---- a wrist: bent by more than the first (degrees) for nothing it is bent less, and no farther than the second.
EASY, BENT = 26.0, 44.0
# How near (m) a palm is to the front of the chest, to the head or to the other hand that does something there (wholly, not at all).
AT = (0.05, 0.10)


def rising(value, nothing, whole):
    u = np.clip((np.asarray(value, float) - nothing) / (whole - nothing), 0, 1)
    return u * u * (3 - 2 * u)


def soft(value, most):
    """The same near nought, and never more than `most`."""
    return most * np.tanh(value / most)


def over(value, first, most):
    """The same up to `first`, then slower and slower up to `most`."""
    return np.where(value > first, first + soft(np.maximum(value - first, 0), most - first), value)


def about(axis, angle):
    return Rotation.from_rotvec(axis * np.asarray(angle, float)[..., None]).as_matrix()


def frame(along, aside):
    """Axes (as columns) with the first along the one way and the second as near to the other as that allows."""
    one = unit(along)
    two = unit(aside - (aside * one).sum(axis=-1, keepdims=True) * one)
    return np.stack([one, two, np.cross(one, two)], axis=-1)


def part_of(was, now, much):
    """So much of the way from one turn to the other."""
    return Rotation.from_rotvec(Rotation.from_matrix(now @ np.swapaxes(was, -1, -2)).as_rotvec() * np.asarray(much, float)[:, None]).as_matrix() @ was


class Carried:
    """The arms of a movement in the axes of the ground: places, turns since the rest, and what changes them."""

    def __init__(self, worn, clip):
        self.worn, self.body, self.clip = worn, worn.body, clip
        self.times = np.asarray(clip["times"], float)
        _, own, hips = clear.laid_out(self.body, clip, (len(self.times) - 1) / self.times[-1])
        self.P, self.W = clear.walk(self.body, own, hips)
        self.T = np.einsum("tbij,bkj->tbik", self.W, self.body.world)
        P = self.P
        self.loop = bool(np.linalg.norm((P[0] - P[0, 0]) - (P[-1] - P[-1, 0]), axis=1).max() < 0.02)
        ahead = self.since("Spine2")[:, :, 2] * (1, 0, 1)
        self.front = unit(ahead)
        self.left = np.cross(UP, self.front)
        self.changed = set()
        marks, joints = held.marks_of(worn), {name: self.body.at(name) for name in self.body.names}
        self.mouth = reach.Measures({"HeadTop_End": joints["Head"] + 0.2 * UP, **joints}, marks).mouth - joints["Head"]  # (where it is seen from the joint of the head)
        self.fingers = {side: [name for name in self.body.names if name.startswith(side + "Hand") and name != side + "Hand"] for side in SIDES}
        self.whole = all(f"{side}Hand{finger}{number}" in self.body.of for side in SIDES for finger in grip.FINGERS + ("Thumb",) for number in (1, 2, 3))

    def at(self, name):
        return self.P[:, self.body.of[name]]

    def since(self, name):
        return self.T[:, self.body.of[name]]

    def even(self, values, seconds, most=False):
        return free.even(values, self.times, seconds, self.loop, most)

    def put(self, side, upper, fore, hand):
        """Other turns for the three bones of an arm; all that hangs on them goes along."""
        body, of = self.body, self.body.of
        self.changed |= {side + "Arm", side + "ForeArm", side + "Hand"}
        moved = hand @ np.swapaxes(self.since(side + "Hand"), 1, 2)
        old = self.at(side + "Hand").copy()
        go = lambda turns, first, last: np.einsum("tij,j->ti", turns, body.at(side + last) - body.at(side + first))
        elbow = self.at(side + "Arm") + go(upper, "Arm", "ForeArm")
        wrist = elbow + go(fore, "ForeArm", "Hand")
        for name in self.fingers[side]:
            self.P[:, of[name]] = wrist + np.einsum("tij,tj->ti", moved, self.at(name) - old)
            self.T[:, of[name]] = moved @ self.since(name)
        for name, place, turns in (("Arm", self.at(side + "Arm"), upper), ("ForeArm", elbow, fore), ("Hand", wrist, hand)):
            self.P[:, of[side + name]], self.T[:, of[side + name]] = place, turns

    def bend(self, side, turns, much):
        """Other turns for the fingers, as much of them as `much`; `turns`: {bone: how it is turned in the hand as the body rests}."""
        hand = self.since(side + "Hand")
        for name in self.fingers[side]:
            turn = turns.get(name, turns.get(name[:-1] + "3"))
            self.T[:, self.body.of[name]] = part_of(self.since(name), hand @ turn, much)
            self.changed.add(name)

    def written(self):
        return held.written(self.body, self.clip, self.W, {name: self.since(name) for name in self.changed}) if self.changed else self.clip


def built(body, side, upper, fore, along, thumb):
    """The turns of the three bones of an arm that points these ways, with the elbow bent as an elbow bends and the thumb to `thumb`; the forearm takes half of what the hand is turned on it."""
    at = lambda name: body.at(side + name)
    rest = {name: at(name) for name in ("Arm", "ForeArm", "Hand", "HandMiddle1", "HandIndex1", "HandPinky1")}
    hinge, was = np.cross(upper, fore), held.hinge_of({side + name: place for name, place in rest.items()}, side)
    first, second = unit(rest["ForeArm"] - rest["Arm"]), unit(rest["Hand"] - rest["ForeArm"])
    arm = frame(upper, hinge) @ frame(first, was).T
    plain = frame(fore, hinge) @ frame(second, was).T
    hand = frame(along, thumb) @ frame(rest["HandMiddle1"] - rest["Hand"], rest["HandIndex1"] - rest["HandPinky1"]).T
    return arm, halved(plain, hand, second), hand


def halved(plain, hand, line):
    """A forearm that is turned round its own length by half of what the hand on it is."""
    seen = Rotation.from_matrix(np.swapaxes(plain, 1, 2) @ hand).as_quat()
    twist = 2 * np.arctan2(seen[:, :3] @ line, seen[:, 3])
    twist = np.unwrap((twist + np.pi) % (2 * np.pi) - np.pi)
    twist -= 2 * np.pi * np.round(np.median(twist) / (2 * np.pi))
    return plain @ about(line, twist / 2)


# ---- an arm that hangs

def mated(worn, side, shape):
    """The turns of the fingers of a hand that hangs, of this side, for a shape drawn for the left one (`toon_grip.mated`)."""
    return grip.mated(held.marks_of(worn)["hands"], side, grip.flat(shape), on=worn.body)


def palm_in(worn, side):
    """So much farther in (degrees) the thumb of this side goes for its palm to look at the thigh as the left one does (`toon_grip.rolled`)."""
    return float(np.degrees(Rotation.from_matrix(grip.rolled(worn.body)).as_rotvec()[0])) if side == "Right" else 0.0


def goes(arms, wholly, way):
    """How far (degrees) a hand that hangs goes to and fro. (Of who bows the arm goes to and fro on the ground, but not on the chest; of who leans back and forth with loose arms the other way about.)"""
    there = np.einsum("tji,tj->ti", arms.since("Spine2"), way)
    rows = np.arctan2((way * arms.front).sum(axis=1), -way[:, 1]), np.arctan2(there[:, 2], -there[:, 1])
    return min(np.ptp(np.percentile(np.degrees(row[wholly]), (10, 90))) for row in rows)


def hanging(arms, side):
    """How much an arm hangs and does nothing, picture by picture (0 to 1), and whether it swings (the same, for all the time)."""
    much = arms.even(free.hanging(arms.P, arms.T, arms.body.of, side, arms.times, arms.loop, DOWN), SOON)
    wholly = much > 0.9
    if wholly.sum() < 4:
        return much, 0.0
    way = arms.at(side + "Hand") - arms.at(side + "Arm")
    swings = float(np.clip((goes(arms, wholly, way) - SWINGS[0]) / (SWINGS[1] - SWINGS[0]), 0, 1))
    ahead = (way * arms.front).sum(axis=1)
    begins = arms.even(rising(ahead - float(np.median(ahead[wholly])), *BEGINS), SOON / 2, True)
    return np.minimum(much, 1 - (1 - swings) * begins), swings


def hang(arms, measure, told):
    """Arms that point to the ground hung beside this body, as they swing."""
    body = arms.body
    levels = arms.even(free.level(arms.P, body.of).any(axis=1).astype(float), SOON)
    holds = held.holding(arms.worn, arms.W)
    for side, sign in SIDES.items():
        shoulder, elbow, wrist, root = (arms.at(side + name) for name in ("Arm", "ForeArm", "Hand", "HandMiddle1"))
        much, swings = hanging(arms, side)
        much = np.clip((much * (1 - levels) * (1 - holds[side]) - 0.08) / 0.88, 0, 1)
        wholly = much > 0.9
        if wholly.sum() < 4:
            continue
        usual = lambda row: float(np.median(row[wholly]))
        if arms.whole and all(name in arms.clip["turns"] for name in arms.fingers[side] if name[-1] != "4"):   # (of fingers nobody spoke of there is nothing to mend)
            arms.bend(side, mated(arms.worn, side, LOOSE), much)
        ways = [unit(below - above) for above, below in ((shoulder, elbow), (elbow, wrist), (wrist, root))]
        low = lambda way: np.maximum(-way[:, 1], 0.25)
        angle = lambda way: (np.degrees(np.arctan2((way * arms.front).sum(axis=1), low(way))), np.degrees(np.arctan2(sign * (way * arms.left).sum(axis=1), low(way))))
        (ahead, out), whole = tuple(zip(*(angle(way) for way in ways))), angle(unit(wrist - shoulder))
        bent = np.degrees(np.arccos(np.clip((ways[0] * ways[1]).sum(axis=1), -1, 1)))
        well = swings > 0.5 or all(least < usual(row) < most for row, (least, most) in zip((*whole, bent), WELL))
        look = Look(arms, side, wholly, measure) if measure else None
        if well and (not look or look.deepest() <= LIES[0] + 2 * LIES[1]):
            continue
        # To and fro: who stands still has the arm where it hangs, who swings it keeps that, and the hand goes with the forearm.
        loose = [ahead[2] - ahead[1], out[2] - out[1]]
        thumb = unit(arms.at(side + "HandIndex1") - arms.at(side + "HandPinky1"))
        turned = np.arctan2(-sign * (thumb * arms.left).sum(axis=1), (thumb * arms.front).sum(axis=1))
        # (By the sine: a hand that went once round in a gesture hangs after it as before.)
        middle = np.arctan2(np.sin(turned[wholly]).mean(), np.cos(turned[wholly]).mean())
        turned = np.radians(THUMB + palm_in(arms.worn, side) + soft(np.degrees(np.sin(turned - middle)), TURNS))
        points = np.cos(turned)[:, None] * arms.front - (sign * np.sin(turned))[:, None] * arms.left

        def pose(much_ahead, much_out, below):
            """The three bones with the upper arm so many degrees ahead and out, and the forearm out by the last."""
            still = lambda row, there: swings * (row + much_ahead - A_[0]) + (1 - swings) * (there + soft(row - usual(row), TO_AND_FRO))
            to = [still(ahead[0], much_ahead), still(ahead[1], much_ahead + AHEAD[0])]
            to.append(to[1] + AHEAD[1] + soft(loose[0] - usual(loose[0]), TURNS))
            # (What it does aside it does away from the body: nearer there is no room.)
            first = much_out + (soft(out[0] - usual(out[0]), ASIDE) + ASIDE) / 2
            second = below + soft((out[1] - out[0]) - usual(out[1] - out[0]), ASIDE)
            third = second - NEARER + soft(loose[1] - usual(loose[1]), ASIDE)
            way = lambda o, a: unit(-UP + np.tan(np.radians(sign * np.clip(o, -60, 60)))[:, None] * arms.left + np.tan(np.radians(np.clip(a, -65, 65)))[:, None] * arms.front)
            return built(body, side, way(first, to[0]), way(second, to[1]), way(third, to[2]), points)
        there = room(look, pose, arms) if look else np.tile(np.array(USUAL)[:, None], len(much))
        new = pose(*there)
        arms.put(side, *(part_of(arms.since(side + name), turns, much) for name, turns in zip(("Arm", "ForeArm", "Hand"), new)))
        told.setdefault("hangs", {})[side] = [round(usual(row)) for row in there] + [round(float(much.mean()), 2)]


class Look:
    """How an arm lies beside trunk and legs in some of the pictures in which it hangs."""

    def __init__(self, arms, side, wholly, measure):
        self.arms, self.side = arms, side
        many = int(np.clip(np.ceil(wholly.sum() * (arms.times[-1] - arms.times[0]) / len(wholly) / APART), 9, 40))
        self.pictures = np.flatnonzero(wholly)[np.unique(np.linspace(0, wholly.sum() - 1, many).astype(int))]
        self.arm = measure.sets["arm" + side]
        wall = measure.sets["trunk"]
        # (Trunk and legs stay as they are, whatever the arm does.)
        self.walls = []
        for picture in self.pictures:
            points, ways = laid(arms.worn, arms.P[picture], arms.T[picture], wall)
            self.walls.append((points, ways, cKDTree(points)))
        self.hand = np.char.startswith(np.asarray(arms.worn.strong[self.arm]).astype(str), side + "Hand")

    def __call__(self):
        """How deep (mm) the arm lies in them and how far (mm) the hand is off, picture by picture."""
        arms, side, of, out = self.arms, self.side, self.arms.body.of, []
        for picture, (points, ways, tree) in zip(self.pictures, self.walls):
            turns, place = arms.T[picture].copy(), arms.P[picture].copy()
            for above, below, helper in clear.HELPERS:   # (the bones between two others are half way)
                if side + helper in of:
                    turns[of[side + helper]] = Rotation.from_matrix(np.stack([turns[of[side + above]], turns[of[side + below]]])).mean().as_matrix()
            for helper, joint in (("ElbowHelper", "ForeArm"), ("WristHelper", "Hand")):
                if side + helper in of:
                    place[of[side + helper]] = place[of[side + joint]]
            arm, _ = laid(arms.worn, place, turns, self.arm)
            far, near = tree.query(arm)
            along = ((points[near] - arm) * ways[near]).sum(axis=1)
            inside = np.sort(np.where((along > 0.6 * far) & (far < 0.1), along, 0))
            out.append((1000 * inside[-max(len(arm) // 60, 3):].mean(), 1000 * far[self.hand].min() if self.hand.any() else 0.0))
        return np.array(out).T

    def deepest(self):
        return float(self()[0].max())


def room(look, pose, arms, ways=WAYS, price=None):
    """Which of `ways` the arm takes beside the body, picture by picture: the one with the least that is bad about it, and that does not leap about. (Of who leans to the one side the arm there hangs off the trunk; the hips lead
    that of the other side round them.) `price`: (how deep, how far off, the way) -> what is bad about it."""
    keep, cost = (arms.P.copy(), arms.T.copy(), set(arms.changed)), np.zeros((len(ways), len(look.pictures)))
    for number, way in enumerate(ways):
        arms.put(look.side, *pose(*way))
        deep, off = look()
        if price:
            cost[number] = price(deep, off, way)
            arms.P, arms.T = keep[0].copy(), keep[1].copy()
            continue
        spread = (way[[2, 1, 0]] - (0, U_[0], 0)) / SPREAD
        cost[number] = (np.maximum(deep - LIES[0], 0) / LIES[1]) ** 2 + np.maximum(off - HAND[0], 0) / HAND[1] + (spread ** 2).sum()
        arms.P, arms.T = keep[0].copy(), keep[1].copy()
    arms.changed = keep[2]
    # The cheapest way through all the pictures; of a loop three times round, for its end is its beginning.
    apart = ((ways[:, None] - ways[None]) ** 2).sum(axis=2) / CHANGES ** 2
    rounds = 3 if arms.loop else 1
    row, back = cost[:, 0].copy(), []
    order = np.tile(np.arange(len(look.pictures)), rounds)
    for picture in order[1:]:
        whole = row[:, None] + apart
        back.append(whole.argmin(axis=0))
        row = whole.min(axis=0) + cost[:, picture]
    path = [int(row.argmin())]
    for step in back[::-1]:
        path.append(int(step[path[-1]]))
    many = len(look.pictures)
    path = path[::-1][many * (rounds // 2):][:many]
    count = len(arms.times)
    return [arms.even(np.interp(np.arange(count), look.pictures, ways[path, k], period=count - 1 if arms.loop else None), 1.5 * APART) for k in range(3)]


# ---- an arm that hangs, once all is done that leads it out of the body: each step gave it a little more room than the last, and it ended like a gunman's.
# The ways it may lie (degrees): so much farther ahead than it is, the upper arm out, the forearm out; the thumb in from straight ahead; and what it may still do to and fro and aside.
AT_SIDE = np.array([(more, out, below) for more in (0.0, 4.0, 9.0) for out in (8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0) for below in (0.0, 4.0, 8.0, 12.0, 16.0) if below <= out])
INWARD, DRIFTS, STRAYS, TURNS_IN = 9.0, 5.0, 2.0, 36.0
# So deep (mm) an upper arm lies in sleeve and flank and nobody sees it, and each so much more counts; a hand so far (mm) from the cloth, and so much more; an elbow that stands off: so many degrees between its two bones, and so much more; and the
# upper arm out from so many degrees on, the forearm out, and ahead.
SOFTLY, NEAR_BY, FLARES, STANDS_OFF = (7.0, 2.0), (12.0, 14.0), (10.0, 6.0), (10.0, 10.0, 11.0, 8.0)
# Where it is deeper than this (mm) in some picture all the same it goes out there by so many degrees for each, so many times.
AT_MOST, GOES_OUT, TIMES = 11.0, 0.5, 2
# An arm that hangs for so much of the time and never leaves straight down by more than this (degrees) means nothing when it jumps out and back: it hangs all the time.
MOSTLY, TWITCH = 0.6, 52.0


# An arm that hangs by so much at both ends of a gesture is at rest there.
AT_ENDS = 0.6
# The palm of who stands hangs beside the thigh: so far (m) ahead of the seam of the trousers, the line from hip to knee, no arm as the other; the upper arm no farther back and ahead than this (degrees) for it, the elbow bent so much; what it still does to and fro; and so much straighter (degrees a degree) the elbow is where the arm has to go ahead.
SEAM, BACK, ELBOW, LIVES, STRAIGHTER = {"Left": 0.030, "Right": 0.018}, (-20.0, 9.0), (6.0, 13.0), 3.0, 1.6


def at_seam(arms, side, wholly, bend, wrist):
    """How far ahead (degrees) the upper arm is when the palm hangs beside the seam of the trousers, picture by picture."""
    at, body = lambda name: arms.at(side + name), arms.body
    long = [body.long(side + "Arm", side + "ForeArm"), body.long(side + "ForeArm", side + "Hand"), 0.5 * body.long(side + "Hand", side + "HandMiddle1")]
    hip, knee, palm = at("UpLeg"), at("Leg"), (at("Hand") + at("HandMiddle1")) / 2
    low = np.clip((hip[:, 1] - palm[:, 1]) / np.maximum(hip[:, 1] - knee[:, 1], 0.05), 0, 1)
    low = np.full(len(low), float(np.median(low[wholly])))[:, None]
    goal = ((hip + low * (knee - hip) - at("Arm")) * arms.front).sum(axis=1) + SEAM[side]
    least, most = np.full(len(goal), BACK[0]), np.full(len(goal), BACK[1])
    for _ in range(12):
        middle = (least + most) / 2
        far = sum(one * np.sin(np.radians(turn)) for one, turn in zip(long, (middle, middle + bend, middle + bend + wrist)))
        least, most = np.where(far < goal, middle, least), np.where(far < goal, most, middle)
    return arms.even((least + most) / 2, 0.4)


def dear(deep, off, way):
    """What is bad about an arm that hangs this way at the side."""
    more, out, below = way
    return (np.maximum(deep - SOFTLY[0], 0) / SOFTLY[1]) ** 2 + np.maximum(off - NEAR_BY[0], 0) / NEAR_BY[1] + (max(out - below - FLARES[0], 0) / FLARES[1]) ** 2 + (max(out - STANDS_OFF[0], 0) / STANDS_OFF[1]) ** 2 + (below / STANDS_OFF[2]) ** 2 + (more / STANDS_OFF[3]) ** 2


def beside(worn, clip, name="", only=("Left", "Right"), more=0.0):
    """The movement with arms that hang laid at the side, the upper half at the flank and the hand by the thigh, and what was done: {side: [degrees farther ahead, upper arm out, forearm out]}. One that holds something, or lies on a lap, stays.
    `more`: an arm that lies deeper than `AT_MOST` goes out by so many degrees besides."""
    times = np.asarray(clip["times"], float)
    if len(times) < 10 or times[-1] - times[0] < 0.4:
        return clip, {}
    if "_ruler" not in worn.__dict__ and len(worn.points) != len(worn.body.points):   # (the ruler knows only clothes that are points of the body)
        return clip, {}
    import toon_ruler
    measure = worn.__dict__.setdefault("_ruler", None) or toon_ruler.Ruler(worn)
    worn._ruler = measure
    arms, told = Carried(worn, clip), {}
    levels = arms.even(free.level(arms.P, arms.body.of).any(axis=1).astype(float), SOON)
    holds = held.holding(worn, arms.W)
    for side in only:
        sign = SIDES[side]
        much, swings = hanging(arms, side)
        both = float(min(much[0], much[-1]))
        if (much > 0.9).sum() < len(much) // 6 and both > AT_ENDS and "speed" not in clip:   # (a short gesture hardly hangs before it and after it, and yet that is where the hand is at rest)
            much = np.clip(much / (0.7 * both), 0, 1)
        swings *= "speed" in clip   # (an arm led out of the cloth here and there goes to and fro as well, and who stands does not swing it)
        down = np.degrees(np.arccos(np.clip(-unit(arms.at(side + "Hand") - arms.at(side + "Arm"))[:, 1], -1, 1)))
        if (much > 0.9).mean() > MOSTLY and much.min() < 0.9 and down.max() < TWITCH and not holds[side].any():
            if arms.whole:
                arms.bend(side, mated(worn, side, LOOSE), 1 - much)
            arms.changed |= {side + "Hand"}
            much = np.ones(len(much))
        much = np.clip((much * (1 - levels) * (1 - holds[side]) - 0.08) / 0.88, 0, 1)
        wholly = much > 0.9
        if wholly.sum() < 4:
            continue
        usual = lambda row: float(np.median(row[wholly]))
        ways = [unit(arms.at(side + below) - arms.at(side + above)) for above, below in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "HandMiddle1"))]
        ahead, out = zip(*((np.degrees(np.arctan2((way * arms.front).sum(axis=1), np.maximum(-way[:, 1], 0.25))), np.degrees(np.arctan2(sign * (way * arms.left).sum(axis=1), np.maximum(-way[:, 1], 0.25)))) for way in ways))
        calm = lambda row, least, most: swings * row + (1 - swings) * (np.clip(usual(row), least, most) + soft(row - usual(row), DRIFTS))
        upper, bend = calm(ahead[0], -4.0, 9.0), np.clip(calm(ahead[1] - ahead[0], *ELBOW), 3.0, None)
        wrist = soft(ahead[2] - ahead[1], TURNS)
        upper = swings * upper + (1 - swings) * (at_seam(arms, side, wholly, bend, wrist) + soft(ahead[0] - usual(ahead[0]), LIVES))
        inward = np.radians(INWARD + palm_in(worn, side) + TURNS_IN * swings * rising(upper, 0.0, 22.0))[:, None]   # (a hand that swings ahead shows its back)
        points = np.cos(inward) * arms.front - sign * np.sin(inward) * arms.left
        aside = [soft(row - usual(row), STRAYS) for row in out]

        def pose(on, far, below):
            way = lambda o, a: unit(-UP + np.tan(np.radians(sign * np.clip(o, -60, 60)))[:, None] * arms.left + np.tan(np.radians(np.clip(a, -65, 65)))[:, None] * arms.front)
            first = upper + on
            bends = np.where(swings > 0.5, bend, np.maximum(bend - STRAIGHTER * np.maximum(on, 0), np.minimum(bend, 4.0)))   # (the elbow goes round the belly, and the hand stays at the seam)
            return built(arms.body, side, way(far + aside[0], first), way(below + aside[1], first + bends), way(below - NEARER + aside[2], first + bends + wrist), points)
        look = Look(arms, side, wholly, measure)
        there = room(look, pose, arms, AT_SIDE, dear)
        was, count, least = [arms.since(side + part).copy() for part in ("Arm", "ForeArm", "Hand")], len(times), np.inf
        lay = lambda ways_: arms.put(side, *(part_of(old, turns, much) for old, turns in zip(was, pose(*ways_))))
        for turn in range(TIMES + 1):
            lay(there)
            deep = np.maximum(look()[0] - AT_MOST, 0)
            if deep.max() > least - 1:   # (what is in the armpit does not come out of it that way)
                there = before
                lay(there)
                break
            if turn == TIMES or deep.max() < 0.5:
                break
            least, before = deep.max(), there
            out_by = arms.even(np.interp(np.arange(count), look.pictures, GOES_OUT * deep, period=count - 1 if arms.loop else None), 2 * APART, True)
            there = [there[0], there[1] + out_by, there[2] + 0.5 * out_by]
        if more and look.deepest() > AT_MOST:
            there = [there[0], there[1] + more, there[2] + 0.5 * more]
            lay(there)
        told[side] = [round(usual(row)) for row in there]
    return (arms.written(), told) if told else (clip, {})


def laid(worn, place, turns, rows):
    """Points of a person and the ways out there, in one picture (`turns` since the rest)."""
    of, share = worn.order[rows], worn.weights[rows][:, :, None]
    points, ways = worn.points[rows], worn.normals[rows]
    go = place - np.einsum("bij,bj->bi", turns, worn.body.place)
    return ((np.einsum("nkij,nj->nki", turns[of], points) + go[of]) * share).sum(axis=1), unit((np.einsum("nkij,nj->nki", turns[of], ways) * share).sum(axis=1))


# ---- an arm that does something

def touching(arms, side):
    """How much a hand is at the chest, at the head or at the other hand, picture by picture (0 to 1)."""
    other = "Right" if side == "Left" else "Left"
    palm = lambda one: (arms.at(one + "Hand") + arms.at(one + "HandMiddle1")) / 2
    mine = palm(side)
    from_chest = np.einsum("tji,tj->ti", arms.since("Spine2"), mine - arms.at("Spine2"))
    whole, spine = arms.body, arms.body.at("Spine2")
    breast = whole.points[np.isin(whole.strong, ("Spine", "Spine1", "Spine2")) & (whole.part != "worn") & (np.abs(whole.points[:, 1] - spine[1]) < 0.12)]
    front = (float(np.percentile(breast[:, 2], 98)) if len(breast) else spine[2] + 0.12) - spine[2]
    chest = np.where((np.abs(from_chest[:, 0]) < 0.16) & (from_chest[:, 1] > -0.12), np.maximum(from_chest[:, 2] - front, 0), 1.0)
    head = np.linalg.norm(mine - arms.at("Head") - np.einsum("tij,j->ti", arms.since("Head"), arms.mouth), axis=1) - 0.05
    near = np.minimum(np.minimum(chest, head), np.linalg.norm(mine - palm(other), axis=1) - 0.02)
    return arms.even(1 - rising(near, *AT), 0.15)


def led(arms, side, wrist, drop, hand=None):
    """The arm with its wrist at another place and its elbow turned down round the line to it by `drop` (radians, towards straight below)."""
    shoulder, elbow, was = arms.at(side + "Arm"), arms.at(side + "ForeArm"), arms.at(side + "Hand")
    upper, lower = np.linalg.norm(elbow - shoulder, axis=1), np.linalg.norm(was - elbow, axis=1)
    whole = free_least(unit(was - shoulder), unit(wrist - shoulder))
    line = unit(wrist - shoulder)
    far = np.clip(np.linalg.norm(wrist - shoulder, axis=1), np.abs(upper - lower) * 1.02, 0.995 * (upper + lower))
    along = (upper ** 2 + far ** 2 - lower ** 2) / (2 * far)
    aside = np.einsum("tij,tj->ti", whole, elbow - shoulder)
    aside = unit(aside - (aside * line).sum(axis=1, keepdims=True) * line)
    spin = about(line, drop)
    aside = np.einsum("tij,tj->ti", spin, aside)
    joint = shoulder + along[:, None] * line + np.sqrt(np.maximum(upper ** 2 - along ** 2, 0))[:, None] * aside
    end = shoulder + far[:, None] * line
    first = free_least(np.einsum("tij,tj->ti", spin @ whole, unit(elbow - shoulder)), unit(joint - shoulder)) @ spin @ whole
    second = free_least(np.einsum("tij,tj->ti", spin @ whole, unit(was - elbow)), unit(end - joint)) @ spin @ whole
    goes = second @ arms.since(side + "ForeArm")
    arms.put(side, first @ arms.since(side + "Arm"), goes, second @ arms.since(side + "Hand") if hand is None else hand)


def free_least(one, other):
    """The least turn from one way to another, picture by picture."""
    axis = np.cross(one, other)
    size, along = np.linalg.norm(axis, axis=1), (one * other).sum(axis=1)
    return about(axis / np.maximum(size, 1e-9)[:, None], np.arctan2(size, along))


def swivel(arms, side):
    """Where an elbow is round the line from the shoulder to the hand (radians): 0 below it, and up to pi over it; the sense in which it is that; and how plain that is (0 where the line itself goes down)."""
    shoulder, elbow, wrist = (arms.at(side + name) for name in ("Arm", "ForeArm", "Hand"))
    line = unit(wrist - shoulder)
    # (Of an arm whose hand is low the elbow belongs behind it, of one that is held out below it.)
    down = -UP - 0.6 * arms.front
    down = unit(down - (down * line).sum(axis=1, keepdims=True) * line)
    out = np.cross(line, down)
    out = out * np.sign((out * arms.left).sum(axis=1, keepdims=True) * SIDES[side])
    off = elbow - shoulder
    off = off - (off * line).sum(axis=1, keepdims=True) * line
    size = np.linalg.norm(off, axis=1)
    angle = np.arctan2((off * out).sum(axis=1), (off * down).sum(axis=1))
    sense = np.sign((np.cross(out, down) * line).sum(axis=1))
    return angle, sense, rising(size, 0.03, 0.07), line


def elbows(arms, told, shares=None):
    """Elbows that stand off sideways come down; `shares`: {side: how much of the way, picture by picture}."""
    for side in SIDES:
        angle, sense, plain, line = swivel(arms, side)
        busy = np.maximum(touching(arms, side), held.holding(arms.worn, arms.W)[side])
        # (How one hangs that hangs altogether is a matter for `hang`.)
        hangs, _ = hanging(arms, side)
        much = plain * (1 - busy) * (1 - rising(line[:, 1], *RAISED)) * (1 - hangs)
        # (Of an elbow that is over the line it cannot be said to which side it should come down: it stays.)
        far = np.degrees(np.where(angle < -np.pi / 2, angle + 2 * np.pi, angle))
        drop = np.radians(far - over(far, FREE, MOST)) * much * (1 - rising(far, *OVER))
        drop = arms.even(drop, 0.12) * (1 if shares is None else shares[side])
        if np.degrees(drop).max() < 2:
            continue
        led(arms, side, arms.at(side + "Hand").copy(), sense * drop)
        told.setdefault("elbows", {})[side] = round(float(np.degrees(drop).max()))


def lowered(worn, clip, lying, most):
    """The elbows once more, after the arms were led out of the body: that lifts them. They come down again as far as there is room. `lying`: clip -> {side: how deep (mm) the arm is, picture by picture}; `most`: how deep it may be."""
    begin = {side: np.maximum(row, most) for side, row in lying(clip).items()}
    shares = {side: np.ones(len(clip["times"])) for side in SIDES}
    for _ in range(LOOKS):
        arms, told = Carried(worn, clip), {}
        elbows(arms, told, shares)
        if not told:
            return clip, {}
        new = arms.written()
        over_ = {side: np.maximum(row - begin[side], 0) for side, row in lying(new).items()}
        if max(row.max() for row in over_.values()) < 0.05:
            return new, told["elbows"]
        shares = {side: shares[side] * (1 - arms.even((row > 0.05) * 0.4, 0.3, True)) for side, row in over_.items()}
    return clip, {}


# Hands that go to the face because they mean it (tears, fear, a yawn), or past it, both alike.
AT_THE_FACE = ("crying", "terrified", "yawn", "jumpingJacks")


def beside_the_face(arms, told):
    """A raised hand that shows its palm goes beside the face."""
    head, whole = arms.since("Head"), arms.body
    seen = lambda place: np.einsum("tji,tj->ti", head, place - arms.at("Head"))
    skin = whole.points[(whole.part == "skin") & (whole.strong == "Head")] - whole.at("Head")
    if not len(skin):
        return
    mouth = arms.mouth
    face = skin[(skin[:, 2] > 0.3 * mouth[2]) & (skin[:, 1] > mouth[1])]
    wide, top, chin = float(np.percentile(np.abs(face[:, 0]), 97)), float(face[:, 1].max()), float(mouth[1]) - 0.04
    for side, sign in SIDES.items():
        names = [name for name in (side + "Hand", side + "HandMiddle1", side + "HandIndex1", side + "HandIndex3", side + "HandMiddle3", side + "HandThumb3") if name in arms.body.of]
        places = np.stack([seen(arms.at(name)) for name in names])
        before = rising(places[:, :, 2], -0.02, 0.03) * rising(places[:, :, 1], chin - 0.03, chin + 0.02) * (1 - rising(places[:, :, 1], top + 0.03, top + 0.10))
        way = np.cross(arms.at(side + "HandIndex1") - arms.at(side + "Hand"), arms.at(side + "HandPinky1") - arms.at(side + "Hand")) * -sign
        shows = arms.even(rising((unit(way) * head[:, :, 2]).sum(axis=1), *SHOWS), 0.4)
        need = (before * np.maximum(wide + BESIDE - sign * places[:, :, 0], 0)).max(axis=0) * shows
        if need.max() < 0.005:
            continue
        go = np.minimum(arms.even(need, LONG, True), FARTHEST)
        # (Out and a little to the front keeps the forearm upright; the hand keeps its turn in the world.)
        wrist = arms.at(side + "Hand") + (sign * go)[:, None] * arms.left
        led(arms, side, wrist, np.zeros(len(go)), arms.since(side + "Hand").copy())
        told.setdefault("aside", {})[side] = round(1000 * float(go.max()))


def wrists(arms, told):
    """Wrists that are bent far while the hand is at nothing."""
    for side in SIDES:
        fore = unit(arms.at(side + "Hand") - arms.at(side + "ForeArm"))
        rest = unit(arms.body.at(side + "Hand") - arms.body.at(side + "ForeArm"))
        # (How the hand lies on the forearm as the body rests is straight.)
        straight = np.einsum("tij,j->ti", arms.since(side + "Hand"), rest)
        axis = np.cross(straight, fore)
        size = np.linalg.norm(axis, axis=1)
        bent = np.degrees(np.arctan2(size, (straight * fore).sum(axis=1)))
        busy = np.maximum(touching(arms, side), held.holding(arms.worn, arms.W)[side])
        less = arms.even((bent - over(bent, EASY, BENT)) * (1 - busy), 0.12)
        if less.max() < 1.5:
            continue
        hand = about(axis / np.maximum(size, 1e-9)[:, None], np.radians(np.minimum(less, bent))) @ arms.since(side + "Hand")
        arms.put(side, arms.since(side + "Arm").copy(), arms.since(side + "ForeArm").copy(), hand)
        told.setdefault("wrists", {})[side] = round(float(less.max()))


def repaired(worn, clip, name="", measure=None):
    """The arms of the movement carried as this person carries them, and what was done."""
    times = np.asarray(clip["times"], float)
    if len(times) < 4 or times[-1] - times[0] < 0.1:
        return clip, {}
    arms, told = Carried(worn, clip), {}
    elbows(arms, told)
    if name not in AT_THE_FACE:
        beside_the_face(arms, told)
    wrists(arms, told)
    hang(arms, measure, told)
    return arms.written(), told
