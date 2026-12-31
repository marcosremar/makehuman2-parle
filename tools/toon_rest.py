"""
Arms that do nothing hang, and arms that do something do it without an elbow like a puppet's: how the arms of a borrowed movement are carried on this body, before they are led out of it (numpy and scipy).

    from toon_rest import repaired
    clip, told = repaired(worn, clip, name)     # worn = toon_clear.Worn; the very same clip when there was nothing to do

`toon_free` leads an arm out of the body, but it knows nothing of how one looks best there. An arm that was laid straight down, through the hips of somebody broad, came out of it by its elbow alone: 41 degrees out at the shoulder and the
hand back at the thigh, like a strong man or a doll, where 20 degrees of the whole arm are free of the same body. So an arm is put where it can stay, here:

    hanging      an arm that points to the ground hangs as a whole as near to the flank as this body in these clothes lets it (`room`: looked for on the body), the elbow bent a little and to the front, the thumb ahead and a little in,
                 the wrist straight, the fingers curled a little, more and more to the small one. What the arm does while it hangs (it swings, it breathes) stays; only far to the side it goes no more.
    elbows       an elbow that stands off sideways over a hand that hangs from it comes down, round the line from the shoulder to the hand: the hand stays where it is, and goes with the forearm.
    before the face   a raised hand that shows its palm to others (it waves) stays beside the face. One that looks at the face is bound for mouth, ear or head, and is left alone.
    wrists       one that is bent far for nothing is bent less.

told: "hangs" {side: [degrees the upper arm is out, before and after, and the share of the time]}, "elbows" {side: degrees it came down at most}, "aside" {side: mm the hand went at most}, "wrists" {side: degrees}.

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np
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
# How far ahead (degrees) the upper arm, the forearm and the hand point of who stands still: so the elbow has its small bend, to the front.
AHEAD = (-4.0, 11.0, 14.0)
# So much nearer to the body than the upper arm (degrees) the forearm goes down, and the hand than the forearm; and so far in from straight ahead the thumb looks.
NEARER, THUMB = (5.0, 3.0), 28.0
# Whose ankles pass each other by so much (in lengths of the leg: from, wholly) walks, and swings the arms: what they do ahead and behind is their own.
STRIDES = (0.25, 0.5)
# What an arm goes aside while it hangs gets softer and softer and ends here (degrees); the same ahead and behind, of who stands; and for thumb and wrist.
ASIDE, TO_AND_FRO, TURNS = 3.0, 9.0, 12.0
# The upper arm is out by one of these (degrees), the least with which it lies no deeper (mm, as `toon_ruler` finds it) in the body than `LIES`; the last is what is taken when nothing is known of the body. It is looked for twice every `APART` seconds.
OUT, LIES, USUAL, APART = np.arange(5.0, 36.0, 3.0), 5.5, 16.0, 0.7
# The fingers of a hand at rest (`toon_grip.flat`, radians).
LOOSE = ((0.20, 0.34, 0.18), (0.28, 0.42, 0.22), (0.36, 0.48, 0.26), (0.42, 0.52, 0.30), (0.42, 0.86, 0.30), (0.12, 0.20), 0.75)
# ---- an elbow: how far (degrees) it may be round the line from the shoulder to the hand, from straight below it to straight aside, before it comes down, and where that ends. A hand higher than the shoulder by this share of its way (from, wholly) has its elbow where it wants.
# From `OVER` on (from, wholly) it is over the line, and is left there.
FREE, MOST, OVER, RAISED = 24.0, 42.0, (105.0, 145.0), (0.10, 0.40)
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

def hang(arms, measure, told):
    """Arms that point to the ground hung beside this body, as they swing."""
    body = arms.body
    levels = arms.even(free.level(arms.P, body.of).any(axis=1).astype(float), SOON)
    holds = held.holding(arms.worn, arms.W)
    apart = ((arms.at("LeftFoot") - arms.at("RightFoot")) * arms.front).sum(axis=1)
    walks = float(rising(np.ptp(np.percentile(apart, (5, 95))) / np.linalg.norm(body.at("LeftUpLeg") - body.at("LeftFoot")), *STRIDES))
    for side, sign in SIDES.items():
        much = arms.even(free.hanging(arms.P, arms.T, body.of, side, arms.times, arms.loop, DOWN), SOON) * (1 - levels) * (1 - holds[side])
        much = rising(much, 0.05, 0.95)
        wholly = much > 0.9
        if wholly.sum() < 4:
            continue
        shoulder, elbow, wrist, root = (arms.at(side + name) for name in ("Arm", "ForeArm", "Hand", "HandMiddle1"))
        ways = [unit(below - above) for above, below in ((shoulder, elbow), (elbow, wrist), (wrist, root))]
        low = lambda way: np.maximum(-way[:, 1], 0.25)
        out, ahead = (np.degrees([np.arctan2(sign * (way * arms.left).sum(axis=1), low(way)) for way in ways]), np.degrees([np.arctan2((way * arms.front).sum(axis=1), low(way)) for way in ways]))
        usual = lambda row: float(np.median(row[wholly]))
        # To and fro: who stands still has the arm where it hangs, who swings it keeps that, and the hand goes with the forearm.
        to = [walks * ahead[k] + (1 - walks) * (AHEAD[k] + soft(ahead[k] - usual(ahead[k]), TO_AND_FRO)) for k in (0, 1)]
        loose = [ahead[2] - ahead[1], out[2] - out[1]]
        to.append(to[1] + AHEAD[2] - AHEAD[1] + soft(loose[0] - usual(loose[0]), TURNS))
        thumb = unit(arms.at(side + "HandIndex1") - arms.at(side + "HandPinky1"))
        turned = np.arctan2(-sign * (thumb * arms.left).sum(axis=1), (thumb * arms.front).sum(axis=1))
        # (By the sine: a hand that went once round in a gesture hangs after it as before.)
        middle = np.arctan2(np.sin(turned[wholly]).mean(), np.cos(turned[wholly]).mean())
        turned = np.radians(THUMB + soft(np.degrees(np.sin(turned - middle)), TURNS))
        points = np.cos(turned)[:, None] * arms.front - (sign * np.sin(turned))[:, None] * arms.left

        def pose(much_out):
            """The three bones with the upper arm out by so many degrees."""
            first = much_out + np.zeros(len(out[0]))
            second = first - NEARER[0] + soft((out[1] - out[0]) - usual(out[1] - out[0]), ASIDE)
            third = second - NEARER[1] + soft(loose[1] - usual(loose[1]), ASIDE)
            way = lambda o, a: unit(-UP + np.tan(np.radians(sign * np.clip(o, -60, 60)))[:, None] * arms.left + np.tan(np.radians(np.clip(a, -65, 65)))[:, None] * arms.front)
            return built(body, side, way(first, to[0]), way(second, to[1]), way(third, to[2]), points)
        angle = room(arms, side, pose, wholly, measure) if measure else np.full(len(much), USUAL)
        # (What it does aside it does away from the body: nearer there is no room.)
        new = pose(angle + (soft(out[0] - usual(out[0]), ASIDE) + ASIDE) / 2)
        arms.put(side, *(part_of(arms.since(side + name), turns, much) for name, turns in zip(("Arm", "ForeArm", "Hand"), new)))
        if arms.whole:
            arms.bend(side, {name: turn[0] for name, turn in grip.digits(held.marks_of(arms.worn)["hands"], side, grip.flat(LOOSE)).items()}, much)
        told.setdefault("hangs", {})[side] = [round(usual(out[0])), round(usual(angle)), round(float(much.mean()), 2)]


def room(arms, side, pose, wholly, measure):
    """The least of `OUT` with which the arm is as good as free of trunk and legs, picture by picture: looked for in some of the pictures in which it hangs. (Of who leans to the one side the arm there hangs off the trunk; the hips
    lead that of the other side out.)"""
    import toon_ruler

    body, worn = arms.body, arms.worn
    many_ = int(np.clip(np.ceil(wholly.sum() * (arms.times[-1] - arms.times[0]) / len(wholly) / APART * 2), 9, 24))
    pictures = np.flatnonzero(wholly)[np.unique(np.linspace(0, wholly.sum() - 1, many_).astype(int))]
    keep = arms.P.copy(), arms.T.copy(), set(arms.changed)
    rows = np.concatenate([measure.sets["trunk"], measure.sets["arm" + side]])
    many, deep = len(measure.sets["trunk"]), np.zeros((len(OUT), len(pictures)))
    for number, angle in enumerate(OUT):
        arms.put(side, *pose(angle))
        for one, picture in enumerate(pictures):
            if number and deep[number - 1, one] <= LIES:
                continue
            turns = arms.T[picture].copy()
            for above, below, helper in clear.HELPERS:   # (the bones between two others are half way)
                if side + helper in body.of:
                    turns[body.of[side + helper]] = Rotation.from_matrix(np.stack([turns[body.of[side + above]], turns[body.of[side + below]]])).mean().as_matrix()
            place = arms.P[picture].copy()
            for helper, joint in (("ElbowHelper", "ForeArm"), ("WristHelper", "Hand")):
                if side + helper in body.of:
                    place[body.of[side + helper]] = place[body.of[side + joint]]
            points, ways = laid(worn, place, turns, rows)
            deep[number, one] = toon_ruler.deep(points, ways, np.arange(many), np.arange(many, len(rows)))
        arms.P, arms.T = keep[0].copy(), keep[1].copy()
        if (deep[number] <= LIES).all():
            break
    arms.changed = keep[2]
    out = []
    for row in deep.T:
        there = np.flatnonzero(row <= LIES)
        number = int(there[0]) if len(there) else len(OUT) - 1
        out.append(OUT[number] if not number or row[number - 1] <= row[number] or not len(there) else np.interp(LIES, (row[number], row[number - 1]), (OUT[number], OUT[number - 1])))
    # (It changes slowly, or an arm would shy off at each breath; and before it is needed: a few degrees too near the hand is in the hip.)
    return arms.even(np.interp(np.arange(len(wholly)), pictures, out, period=len(wholly) - 1 if arms.loop else None), APART / 2, True)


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


def elbows(arms, told):
    """Elbows that stand off sideways come down."""
    for side in SIDES:
        angle, sense, plain, line = swivel(arms, side)
        busy = np.maximum(touching(arms, side), held.holding(arms.worn, arms.W)[side])
        much = plain * (1 - busy) * (1 - rising(line[:, 1], *RAISED))
        # (Of an elbow that is over the line it cannot be said to which side it should come down: it stays.)
        far = np.degrees(np.where(angle < -np.pi / 2, angle + 2 * np.pi, angle))
        drop = np.radians(far - over(far, FREE, MOST)) * much * (1 - rising(far, *OVER))
        drop = arms.even(drop, 0.12)
        if np.degrees(drop).max() < 2:
            continue
        led(arms, side, arms.at(side + "Hand").copy(), sense * drop)
        told.setdefault("elbows", {})[side] = round(float(np.degrees(drop).max()))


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
    beside_the_face(arms, told)
    wrists(arms, told)
    hang(arms, measure, told)
    return arms.written(), told
