"""
The whole body answers what an arm does, and a hand shows what it means: what a recording of somebody slim with stiff gloves left out (numpy and scipy).

    from toon_answer import repaired
    clip, told = repaired(worn, clip, name)     # worn = toon_clear.Worn; the very same clip when there was nothing to do

or  python tools/toon_answer.py BODY.glb CLIPS.json OUT.json [NAME ...]

Nothing here knows the name of a movement; each is looked for in what the bones do:

    answers   an arm is raised and the rest stands like a post: chest and shoulder follow the arm by a few degrees (a hand that goes ahead takes its shoulder along, one that goes aside is turned to), the weight goes over to that leg, the
              other arm gives a little. What the trunk does already is not done twice. The feet stay, the head goes on looking where it looked.
    breath    the chest rises and falls, the shoulders with it; and who only stands shifts the weight slowly from one leg to the other.
    waves     a raised hand with the palm to others that goes to and fro: the forearm stands upright beside the head, hair and all, and swings to the sides and not into the eyes; the palm looks ahead, the hand comes a little after.
    points    one finger straight and the others less: these close, the thumb over them, the finger goes on the line of the forearm, the arm is opened.
    offers    an open palm held out at the height of the shoulder with a straight arm begs: the elbow comes to the waist.
    lowered   both hands beside the face say "hands up": who talks has them before the chest.
    loose     fingers of a hand in the air that stand like claws go back to an open hand that nobody holds stiff.
    swings    the arms of who walks go as far behind as ahead nearly, the elbow opens behind, the thumb looks ahead.

told: {word: what was done, in degrees or mm}.

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_free as free  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_held as held  # noqa: E402
import toon_rest as rest  # noqa: E402
import toon_seat as seat  # noqa: E402
from toon_moves import unit  # noqa: E402
from toon_rest import SIDES, UP, about, part_of, rising  # noqa: E402

ACROSS, AHEAD = np.array((1.0, 0, 0)), np.array((0, 0, 1.0))
OTHER = {"Left": "Right", "Right": "Left"}
# ---- the trunk. What an arm that is wholly raised asks for (degrees): the chest turned after it, its side of the chest lifted, and leant ahead; the collar bone; the pelvis listing over the leg that carries. And how far (shares of a leg) the hips go there.
TURN, LIFT, LEAN, COLLAR, LIST, OVER = 8.0, 2.6, 2.5, 5.0, 3.0, 0.034
# The other arm goes a little against it (degrees). Over so long (s) all that comes and goes, and so much later than the arm.
AGAINST, SLOW, LATER = 7.0, 0.5, 0.10
# From so much on (degrees the chest turns, shares of a leg the hips go) a recording does it by itself.
TURNS, GOES = 12.0, 0.05
# One after the other (s): what begins in the hips is in the chest and in the head so much later; and in a nod or a no so much later in the chest than in the head, and in the hips.
CHEST_AFTER, HEAD_AFTER, CHEST_THEN, HIPS_THEN = 0.09, 0.13, 0.07, 0.13
# The hips of who bows or turns on both feet: so much of the chest's turn and bow is theirs, and so far (m a radian) they go back under a bow.
WITH_TURN, WITH_BOW, GO_BACK = 0.25, 0.16, 0.13
# Who just stands does it in three ways: (how deep our breath is, on top of what was recorded, how far they go over to one leg and the other, how far they stay over one leg, and how far (degrees) the head looks about and lies over).
STANDING = {"idleBreathing": (0.7, 0.25, 0.0, 2.0, 0.0), "idleFemale": (0.9, 0.35, 1.7, 7.0, 4.5), "idle": (1.0, 1.25, 0.0, 14.0, 0.0)}
# A gesture that is over, and then somebody just stands: so long (s) after it the movement ends, if that is sooner by so much; what is left is done so much slower; and so long it takes to be where it began; a hand so near (m) to where it ends is there.
OVER_AFTER, SOONER, SLOWER, BACK_IN, STILL = 0.30, 0.35, 1.15, 0.45, 0.08
# A breath (s), how far the chest goes up with it and the collar bones (degrees); and how long (s) somebody stands on one leg and on the other, going over by so much (shares of a leg), when nothing else is done.
BREATH, RISES, COLLARS, WEIGHT, STANDS = 4.2, 1.5, 1.4, 8.5, 0.038
# The knee (degrees) is never straighter than this for it.
KNEE = 4.0
# ---- the knees of who stands still: so many degrees they are bent, the hips that much higher; a dip of more than the second (m) is meant and stays as deep, one of less than the first is none. The pelvis lists by so much (degrees) at the
# most for the leg that is bent more, and by this share of what would make both alike.
STRAIGHT_LEG, MEANT, LISTS_BY, ALIKE = 5.0, (0.014, 0.034), 3.0, 0.85
# ---- a hand that waves: how upright the forearm is at least, how much the palm shows, how far (degrees) it goes to and fro at least; where it swings (degrees aside of upright: the middle, and at most and least to each side), how far ahead it
# leans, how far (m) the hand keeps from hair and head, and the middle at the most.
RAISED, SHOWN, TO_AND_FRO = (0.35, 0.60), (0.15, 0.50), 14.0
MIDDLE, WIDE, LEANS, OFF, FAR = 14.0, (25.0, 32.0), 16.0, 0.05, 34.0
# ---- the elbow of a raised arm is lower than the shoulder by this share of the upper arm at least: level with it, arm and forearm make one even curve and the sleeve a shelf. An arm shown aside has its forearm so much steeper for it.
ELBOW_LOW, STEEPER = 0.48, 0.45
# ---- a hand that points. The index is straighter than the other fingers by so much (degrees, all joints of a finger together), and the arm held out; then the shape of the hand.
STRAIGHTER, POINTS = (22.0, 50.0), ((.0, .05, .04), (1.15, 1.45, .75), (1.22, 1.48, .78), (1.26, 1.46, .78), (.30, .80, .75), (.32, .40), .6)
OPENED, HIGHEST = 0.975, 6.0
# ---- an open hand that nobody holds stiff; fingers bent by more than `SHUT` (degrees) are a fist and mean something. So much of it is taken.
OPEN, SHUT, LOOSE = ((.22, .28, .15), (.23, .30, .16), (.25, .32, .16), (.27, .34, .17), (.60, .55, .15), (.06, .10), 1.0), 110.0, 0.9
# The hand that waves is flat and open, the fingers nearly straight: bent at their roots they are a claw from the front.
FLAT = ((.0, .04, .02), (.0, .05, .02), (.02, .07, .03), (.05, .10, .04), (.72, .62, .08), (.0, .04), .35)
# A hand in the air goes on where the forearm went, bent no farther than this (degrees).
STRAIGHT = 9.0
# And when all is done: less from the first on, never more than the second (`in_line`).
IN_THE_AIR = (4.0, 9.0)
# ---- a foot of who stands and talks that goes off by so much (m) and comes back to where it was (m): it stays there instead.
STRAYS, BACK_AT = (0.030, 0.22), 0.025
# ---- a hand held out with the palm up: the ways (up, ahead, out) of the upper arm and of the forearm; and of the forearm where one hand alone makes the offer (level: a collar bone that comes down afterwards lets it rise, and a steep one tips the hand back), and the hand itself, a flat one.
UPPER, FORE, FLAT_FORE = (-0.88, 0.30, 0.28), (0.30, 0.80, 0.48), (0.02, 0.84, 0.50)
GIVEN = ((.02, .06, .04), (.03, .09, .05), (.05, .12, .06), (.08, .15, .07), (.70, .60, .10), (.04, .08), .6)
# ---- both hands of who talks: how high (m over the shoulder) the knuckles go.
LOWER = {"Left": -0.07, "Right": -0.02}
# ---- both hands of who talks before the chest: no farther ahead than this (shares of the arm; not at all, wholly) but so far, so much lower (shares of the arm too), and so much of the way to palms that look at each other.
REACHES, NEARER, SINKS, FACES, CLEAR_OF = (0.52, 0.66), 0.54, 0.06, 0.7, 0.07
# And one hand leads: the other one is so much (shares of the arm) lower than it and nearer to the chest, and comes so much later (s). Both are lower than the shoulders by this share of the arm at least, and as far aside as each other, so many times the shoulder at least and at most: a hand that is nearer to the middle than its elbow hangs inwards from it, seen from before.
FOLLOWS, LOW_BY, WIDELY, IN_LINE = {"Left": (0.09, 0.03, 0.02), "Right": (0.0, 0.0, 0.0)}, 0.24, (1.6, 1.75), 0.9
OUTERMOST = 2.1
# The elbows are so much (radians) lower for it, and go down before the hands are there, for so long (s).
DROPS, ON_THE_WAY = 0.45, 1.1
# ---- an arm that does nothing all the while: how far (degrees) the upper arm is ahead of how it hangs and the elbow bent more, and how far both of them go to and fro, in so many seconds; and how the fingers hang: side by side, each hardly more bent than the one before it, or they are a rake from the front. No arm does it as the other does.
EASED = {"Left": (5.0, 2.5, 11.0, 5.0, 5.3), "Right": (-1.0, 2.0, 5.0, 4.0, 4.1)}
# When the other one goes up it gives way: the upper arm back, the forearm up (degrees), so much later (s); and as that one comes and goes it swings after.
GIVES, SWINGS, GIVES_LATE = (3.0, 6.0), (4.0, 4.0), 0.16
# ---- an arm that is held up is not held still: upper arm, forearm and hand, each after the one before it, go so far (degrees) to and fro, so slowly (s).
ALIVE, HOLDS = (1.3, 2.2, 3.6), 2.7
# The weight of who shows something goes a little to and fro too, by this share of `OVER`, so slowly (s).
STIRS, STIRRING = 0.38, 2.9
FOLDED = 24.0   # an elbow that is bent more than this (degrees) with nothing in the hand is let down
HANGING = {"Left": ((.24, .40, .22), (.27, .43, .24), (.30, .46, .25), (.33, .48, .26), (.34, .90, .24), (.12, .20), 1.0), "Right": ((.18, .34, .18), (.21, .37, .20), (.24, .40, .22), (.27, .42, .23), (.36, .90, .22), (.10, .18), 1.0)}
# ---- the arms of who walks (degrees): how far the upper arm goes ahead and behind at least, what the elbow is bent behind and ahead.
FRONT, BACK, ELBOW = 20.0, 15.0, (16.0, 42.0)
# Their stride, in shares of the recorded one (somebody slim with long legs made it).
STRIDE = 0.87
# Each ankle is so far (shares of a leg) from the line they walk along at least, or the foot that passes goes through the one that stands.
BESIDE = 0.12
# ---- a hand that waves: one sweep from side to side takes so long (s) at least, and it all lasts so long; the hand goes so much farther than the forearm, and so much (s) before it.
SWEEP, WAVES_ON, WRIST = 0.40, 3.0, (0.75, 0.04)
# An arm that hangs by hand of this module (`hangs_by`): the ways (degrees) of upper arm and forearm, ahead and out.
BY_SIDE = (4.0, 18.0), (18.0, 6.0)
# ---- whose arms do not talk: joy, fear, tears, a dance. What puts the hands of a talker before the chest, opens their fingers and keeps their chin down would undo just what these say.
ACTS = ("cheering", "victory", "excited", "jumpingJacks", "laughing", "sitLaughing", "crying", "terrified", "surprised", "yawn", "capoeiraGinga", "danceSambaPagode", "danceSalsaFemale", "danceHouse")
# Elbows so far (m) over the shoulders, not at all and wholly, are arms thrown up: joy too, whatever the movement is called.
THROWN = (0.00, 0.06)
# ---- a chin: no farther up (degrees) than to the second, and slower from the first on.
CHIN = (2.0, 7.0)
# ---- the arms of who comes to rest: how far (degrees) they swing out, how long (s) to and fro, how soon that is over (s).
SETTLES = (11.0, 1.05, 0.55)
# ---- who does something of ours with still legs: so far over (shares of a leg) to one leg and the other, in so many seconds, the pelvis listing by so many degrees.
GOES_OVER, IN, LISTS = 0.030, 4.0, 2.4


def angles(ahead, aside, up):
    return np.degrees(np.arctan2(ahead, up)), np.degrees(np.arctan2(aside, up))


class Whole(rest.Carried):
    """All the bones of a movement as they lie in the world, to be turned each by itself."""

    def __init__(self, worn, clip):
        super().__init__(worn, clip)
        if "speed" in clip:   # (a walk goes round, though its arms came back a little beside where they were)
            self.loop = bool(np.linalg.norm((self.P[0] - self.P[0, 0]) - (self.P[-1] - self.P[-1, 0]), axis=1).max() < 0.10)
        self.legs = {side: (self.body.long(side + "UpLeg", side + "Leg"), self.body.long(side + "Leg", side + "Foot")) for side in SIDES}
        self.leg = float(np.mean([sum(long) for long in self.legs.values()]))
        self.step = (self.times[-1] - self.times[0]) / max(len(self.times) - 1, 1)

    def soft(self, values, seconds):
        wide, values = seconds / self.step / 2.4, np.asarray(values, float)
        if not self.loop:
            return gaussian_filter1d(values, wide, axis=0, mode="nearest")
        values = gaussian_filter1d(values[:-1], wide, axis=0, mode="wrap")  # (its last picture is its first)
        return np.append(values, values[:1], axis=0)

    def late(self, values, seconds):
        return np.interp(self.times - seconds, self.times, values, period=self.times[-1] - self.times[0]) if self.loop else np.interp(self.times - seconds, self.times, values)

    def wave(self, seconds, turn=0.0):
        """Up and down in about so many seconds, a whole number of times."""
        long = self.times[-1] - self.times[0]
        return np.sin(2 * np.pi * (max(1, round(long / seconds)) * (self.times - self.times[0]) / long + turn))

    def bends(self, side, finger):
        """How far (degrees) a finger is bent, all its joints together, against the hand as it rests."""
        last = self.since(f"{side}Hand{finger}3")
        seen = np.swapaxes(self.since(side + "Hand"), 1, 2) @ last
        way = unit(self.body.at(f"{side}Hand{finger}3") - self.body.at(f"{side}Hand{finger}2"))
        return np.degrees(np.arccos(np.clip(np.einsum("i,tij,j->t", way, seen, way), -1, 1)))

    def moved(self, turns, go):
        """Some bones turned otherwise in the world (`turns`) and the hips gone by `go`: what hangs on them keeps how it lies if it is an arm, a foot or the head, and goes along if not."""
        body, old, new = self.body, self.T.copy(), self.T
        for row, name in enumerate(body.names):
            above = body.parent[row]
            if name in turns:
                new[:, row] = turns[name]
                self.changed.add(name)
            elif any(name.startswith(side + part) for side in SIDES for part in ("Arm", "ForeArm", "Hand", "Foot")) or name == "Head":
                self.changed.add(name)
            elif above >= 0:
                new[:, row] = new[:, above] @ np.swapaxes(old[:, above], 1, 2) @ old[:, row]
        self.P[:, 0] += go
        self.placed()

    def placed(self):
        body = self.body
        for row, above in enumerate(body.parent):
            if above >= 0:
                self.P[:, row] = self.P[:, above] + np.einsum("tij,j->ti", self.T[:, above], body.place[row] - body.place[above])

    def written(self):
        if not self.changed:
            return self.clip
        new, turns = held.written(self.body, self.clip, self.W, {name: self.since(name) for name in self.changed}), {}
        if "Hips" in self.changed:   # (it hangs on nothing)
            turns["Hips"] = held_keys(self.since("Hips") @ self.body.world[0])
        return {**new, "turns": {**new["turns"], **turns}, "hips": np.round(self.P[:, 0], 5).tolist()}


# ---- what the arms do

def raised(whole, side):
    """How much an arm is raised (0 to 1), and how far that is ahead and aside (the two together 1)."""
    way = unit(whole.at(side + "Hand") - whole.at(side + "Arm"))
    hangs = free.hanging(whole.P, whole.T, whole.body.of, side, whole.times, whole.loop, (0.70, 0.90))
    ahead, aside = (way * whole.front).sum(1), SIDES[side] * (way * whole.left).sum(1)
    flat = np.maximum(np.hypot(ahead, aside), 0.3)
    much = (1 - hangs) * (0.35 + 0.65 * rising(way[:, 1], -0.95, -0.05))
    return much, ahead / flat, aside / flat


def waving(whole, side):
    """How much a hand waves in each picture: up beside the head, the palm to others, to and fro."""
    fore, way = unit(whole.at(side + "Hand") - whole.at(side + "ForeArm")), palm(whole, side)
    face = unit(whole.since("Head")[:, :, 2] * (1, 0, 1))
    much = rising(fore[:, 1], *RAISED) * rising((way * face).sum(1), *SHOWN) * rising(whole.at(side + "HandMiddle1")[:, 1] - whole.at(side + "Arm")[:, 1], 0.02, 0.10)
    much = whole.even(whole.even(much, 0.5, True), 0.3)
    on = much > 0.5
    if on.sum() * whole.step < 0.4:
        return None
    if np.median(raised(whole, OTHER[side])[0][on]) > 0.4:  # (who has both hands up talks with them)
        return None
    swing = np.degrees(np.stack([(fore * whole.front).sum(1), (fore * whole.left).sum(1)], 1))
    off = swing - swing[on].mean(0)
    axis = np.linalg.svd(off[on], full_matrices=False)[2][0]
    swing = off @ (axis * np.sign(axis[1] * SIDES[side]) if abs(axis[1]) > 0.2 else axis)
    quick = np.abs(np.diff(whole.soft(swing, 0.08)[on], prepend=swing[on][0])) / whole.step
    return (much, swing) if np.ptp(np.percentile(swing[on], (5, 95))) > TO_AND_FRO and np.percentile(quick, 80) > 30 else None


def palm(whole, side):
    """The way a palm looks."""
    return whole.since(side + "Hand") @ whole.hands[side][:, 1]


def waves(whole, told, all_found):
    for side, sign in SIDES.items():
        found = all_found[side]
        if not found:
            continue
        much, swing = found
        on, body = much > 0.5, whole.body
        half = np.ptp(np.percentile(swing[on], (3, 97))) / 2
        swing = (swing - np.mean(np.percentile(swing[on], (3, 97)))) * np.clip(half, *WIDE) / max(half, 1e-6)
        swing = whole.soft(swing, 0.08)
        out = sign * whole.left
        # The elbow low and out, a little before the trunk; the forearm upright from it, as far aside as hair and head ask for.
        upper = unit(whole.at(side + "ForeArm") - whole.at(side + "Arm"))
        ahead, aside = (upper * whole.front).sum(1), (upper * out).sum(1)
        upper = unit(upper + (np.clip(whole.soft(ahead, 0.5), 0.02, 0.28) - ahead)[:, None] * whole.front + (np.maximum(aside, 0.62) - aside)[:, None] * out)
        upper = dropped(upper)
        elbow = whole.at(side + "Arm") + upper * body.long(side + "Arm", side + "ForeArm")
        long = body.long(side + "ForeArm", side + "HandMiddle3")
        crown = body.points[(body.strong == "Head") & np.isin(body.part, ("skin", "hair")) & (body.points[:, 1] > body.at("Head")[1])]
        wide = float(np.percentile(np.abs(crown[:, 0]), 99)) if len(crown) else 0.10
        room = ((elbow - whole.at("Head")) * out).sum(1)
        needs = np.degrees(np.arcsin(np.clip((wide + OFF + 0.03 - np.median(room[on])) / long, -0.5, 0.7)))
        middle = float(np.clip(needs + np.clip(half, *WIDE), MIDDLE, FAR))
        beside = np.radians(middle + swing)
        way = unit(np.cos(beside)[:, None] * UP + np.sin(beside)[:, None] * out + np.sin(np.radians(LEANS)) * whole.front)
        # (The wrist leads: the hand is there before the forearm, and goes farther.)
        after = np.radians(middle + swing + WRIST[0] * whole.late(swing, -WRIST[1]))
        along = unit(np.cos(after)[:, None] * UP + np.sin(after)[:, None] * out + 0.5 * np.sin(np.radians(LEANS)) * whole.front)
        new = rest.built(body, side, upper, way, along, -out)
        whole.put(side, *(part_of(whole.since(side + name), turns, much) for name, turns in zip(("Arm", "ForeArm", "Hand"), new)))
        shaped(whole, side, FLAT, much)
        told.setdefault("waves", {})[side] = [round(float(middle)), round(float(np.clip(half, *WIDE)))]
        whole.busy[side] = np.maximum(whole.busy[side], much)
        other = OTHER[side]
        if not all_found[other] and raised(whole, other)[0].max() < 0.75 and held.holding(whole.worn, whole.W)[other].max() < 0.5:
            hangs_by(whole, other, 1 - rest.touching(whole, other))   # (it was held bent before the belly, like a puppet's)
            told["waves"][other] = "hangs"


def dropped(upper):
    """The way of an upper arm with its elbow no higher than `ELBOW_LOW` says."""
    level = unit(upper * (1, 0, 1))
    down = np.minimum(upper[:, 1], -ELBOW_LOW)
    return level * np.sqrt(1 - down ** 2)[:, None] + down[:, None] * UP


def corners(whole, told):
    """An arm that shows something aside with the forearm going up: the elbow drops and the forearm stands steeper on it, so that there is an elbow to be seen; the hand lies as it lay."""
    for side, sign in SIDES.items():
        shoulder, elbow, wrist = (whole.at(side + name) for name in ("Arm", "ForeArm", "Hand"))
        upper, fore, out = unit(elbow - shoulder), unit(wrist - elbow), sign * whole.left
        much = rising(upper[:, 1], -ELBOW_LOW, -0.15) * rising(fore[:, 1], 0.05, 0.30) * rising((unit(wrist - shoulder) * out).sum(1), 0.5, 0.7) * (1 - whole.busy[side]) * (1 - rest.touching(whole, side))
        much = whole.even(whole.even(much, 0.3, True), 0.3)
        if (much > 0.6).sum() * whole.step < 0.3:
            continue
        hand = whole.since(side + "Hand")
        at = lambda name: whole.body.at(side + "Hand" + name)
        along, thumb = hand @ unit(at("Middle1") - whole.body.at(side + "Hand")), hand @ unit(at("Index1") - at("Pinky1"))
        new = rest.built(whole.body, side, dropped(upper), unit(fore + STEEPER * UP), along, thumb)
        whole.put(side, *(part_of(whole.since(side + name), turns, much) for name, turns in zip(("Arm", "ForeArm", "Hand"), new)))
        told.setdefault("corners", {})[side] = round(1000 * float((elbow[:, 1] - whole.at(side + "ForeArm")[:, 1]).max()))


def hangs_by(whole, side, much):
    """An arm let down at the side, whatever it did."""
    out = SIDES[side] * whole.left
    way = lambda a, o: unit(np.broadcast_to(-UP + np.tan(np.radians(a)) * whole.front + np.tan(np.radians(o)) * out, whole.front.shape))
    (one, far), (two, near) = BY_SIDE
    inward = np.radians(rest.INWARD + rest.palm_in(whole.worn, side))
    new = rest.built(whole.body, side, way(one, far), way(two, near), way(two + 3, near - 3), np.cos(inward) * whole.front - np.sin(inward) * out)
    whole.put(side, *(part_of(whole.since(side + name), turns, much) for name, turns in zip(("Arm", "ForeArm", "Hand"), new)))
    whole.bend(side, rest.mated(whole.worn, side, HANGING[side]), much)


def unhurried(worn, clip):
    """The movement of a hand that waves, slow enough to be seen and long enough to be meant: each sweep in `SWEEP` seconds at least; the very same clip where nobody waves, or nobody hurries. What goes round goes round some more times."""
    times = np.asarray(clip["times"], float)
    if len(times) < 10 or times[-1] - times[0] < 0.4 or "speed" in clip:
        return clip
    whole = Whole(worn, clip)
    if not whole.whole:
        return clip
    whole.hands = held.marks_of(worn)["hands"].hand
    found = [one for one in (waving(whole, side) for side in SIDES) if one]
    if not found:
        return shortened(whole, clip)
    swing = whole.soft(found[0][1], 0.06)
    swing = swing - (swing.max() + swing.min()) / 2
    # (How often it goes through its middle, by more than a trembling.)
    side_ = np.sign(np.where(np.abs(swing) > 0.25 * swing.max(), swing, 0))
    side_ = side_[side_ != 0]
    sweeps = int((np.diff(side_) != 0).sum()) + (whole.loop and len(side_) > 0 and side_[0] != side_[-1])
    long = times[-1] - times[0]
    slower = max(1.0, sweeps * SWEEP / long)
    again = max(1, int(np.ceil(WAVES_ON / (slower * long) - 0.2))) if whole.loop else 1
    if slower < 1.05 and again == 1:
        return clip
    _, own, hips = clear.laid_out(worn.body, clip, (len(times) - 1) / long)
    count = int(round(again * slower * long * clear.RATE)) + 1
    at = np.linspace(0, again * long, count) % long
    at[-1] = long if whole.loop else at[-1]
    at = np.where(np.arange(count) == count - 1, long, at)
    frames = np.linspace(0, long, len(own))
    turns = {bone: held_keys(Slerp(frames, Rotation.from_matrix(own[:, worn.body.of[bone]]))(at).as_matrix()) for bone in clip["turns"] if bone in worn.body.of}
    goes = np.stack([np.interp(at, frames, row) for row in np.asarray(hips, float).T], 1)
    kept_ = {key: value for key, value in clip.items() if key not in ("face", "times", "turns", "hips")}
    return {**kept_, "times": np.round(np.linspace(0, again * slower * long, count), 5).tolist(), "turns": turns, "hips": np.round(goes, 5).tolist()}


def shortened(whole, clip):
    """A gesture without the time in which nothing is done after it, and a little slower for it; its end goes over into what it ended in. The very same clip where the arms have something to do to the end, or nothing at all."""
    times, long = whole.times - whole.times[0], whole.times[-1] - whole.times[0]
    much = np.maximum(*(raised(whole, side)[0] for side in SIDES))
    acts = np.flatnonzero(much > 0.25)
    if not len(acts) or seat.sits(whole.worn, whole.P, whole.W).any() or much[-1] > 0.25:
        return clip
    hands = [whole.at(side + "Hand") - whole.at(side + "Arm") for side in SIDES]
    still = np.flatnonzero(np.maximum(*(np.linalg.norm(hand - np.median(hand[-4:], axis=0), axis=1) for hand in hands)) > STILL)
    ends = times[max(acts[-1], still[-1] if len(still) else 0)] + OVER_AFTER
    if long - ends < SOONER:
        return clip
    _, own, hips = clear.laid_out(whole.body, clip, (len(times) - 1) / long)
    count = int(round(SLOWER * ends * clear.RATE)) + 1
    at, frames = np.linspace(0, ends, count), np.linspace(0, long, len(own))
    back, goal = rising(at, ends - BACK_IN, ends), 0 if whole.loop else -1
    turns = {}
    for bone in clip["turns"]:
        if bone in whole.body.of:
            row = Slerp(frames, Rotation.from_matrix(own[:, whole.body.of[bone]]))(at).as_matrix()
            turns[bone] = held_keys(part_of(row, np.repeat(own[goal][None, whole.body.of[bone]], count, 0), back))
    goes = np.stack([np.interp(at, frames, row) for row in np.asarray(hips, float).T], 1)
    goes += back[:, None] * (np.asarray(hips, float)[goal] - goes)
    kept_ = {key: value for key, value in clip.items() if key not in ("face", "times", "turns", "hips")}
    return {**kept_, "times": np.round(np.linspace(0, SLOWER * ends, count), 5).tolist(), "turns": turns, "hips": np.round(goes, 5).tolist()}


def chins(whole, told):
    """A chin thrown up to the ceiling comes down: who talks looks at somebody."""
    ahead = whole.since("Head")[:, :, 2]
    up = np.degrees(np.arcsin(np.clip(ahead[:, 1], -1, 1)))
    down = whole.soft(np.maximum(up - rest.over(up, *CHIN), 0), 0.15)
    if down.max() < 2:
        return
    axis = unit(np.cross(UP, ahead))
    turn = lambda much: about_each(axis, np.radians(much * down))
    whole.moved({"Neck": turn(0.5) @ whole.since("Neck"), "Head": turn(1.0) @ whole.since("Head")}, np.zeros((len(down), 3)))
    told["chin"] = round(float(down.max()))


def strides(whole, told):
    """The steps of who walks, a little shorter than those of who was recorded; the hips as much higher as the legs then reach, and the floor as much slower."""
    joints = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy(), whole.at(side + "Foot").copy()) for side in SIDES}
    go, goal, rises = whole.front.mean(0), {}, []
    go = go / np.linalg.norm(go)
    middle = (joints["Left"][0] + joints["Right"][0]) / 2
    for side, (hip, _, _, _, foot) in joints.items():
        goal[side] = foot - (1 - STRIDE) * ((foot - middle) @ go)[:, None] * go
        aside = np.cross(UP, go) * SIDES[side]
        near = ((foot - middle.mean(0)) @ aside)[foot[:, 1] <= np.median(foot[:, 1])]
        goal[side] = goal[side] + max(0.0, BESIDE * whole.leg - float(np.median(near))) * aside
        was, now = foot - hip, goal[side] - hip
        rises.append(np.sqrt(np.maximum((was ** 2).sum(1) - (now[:, [0, 2]] ** 2).sum(1), 1e-6)) + now[:, 1])
    up = whole.soft(np.maximum(np.minimum(*rises), 0), 0.08)
    whole.moved({}, up[:, None] * UP)
    whole.changed.add("Hips")
    feet = {side: {name: whole.since(name).copy() for name in (side + "Foot", side + "ToeBase") if name in whole.body.of} for side in SIDES}
    for side, (hip, knee, thigh, shin, foot) in joints.items():
        legged(whole, side, hip, knee, thigh, shin, foot, goal[side])
        for name, turns in feet[side].items():
            whole.T[:, whole.body.of[name]] = turns
            whole.changed.add(name)
    whole.placed()
    told["stride"] = STRIDE


def shifts_weight(whole):
    """Hips that go slowly over to one leg and back while the feet stand; all above them goes along without being turned. Gives how far (m), picture by picture."""
    many, long = len(whole.times), whole.times[-1] - whole.times[0]
    u = (whole.times - whole.times[0]) / long
    # (A short one goes over once and comes back to where the others begin; a long one to both sides.)
    share = (whole.wave(IN) * (1 if whole.loop else rising(np.minimum(u, 1 - u) * long, 0, 0.5))) if long > 1.3 * IN else np.sin(np.pi * u) ** 2 * (0.8 + 0.35 * np.sin(2 * np.pi * long / STIRRING * u + 0.6))
    legs = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy(), whole.at(side + "Foot").copy()) for side in SIDES}
    top = whole.at("Spine2").copy()
    keep = {name: whole.since(name).copy() for name in ("Spine", "Spine1", "Spine2", "Neck") if name in whole.body.of}
    keep["Hips"] = about_each(whole.front, np.radians(LISTS * share)) @ whole.since("Hips")
    whole.moved(keep, (GOES_OVER * whole.leg * share)[:, None] * whole.left)
    most = {side: np.maximum(np.linalg.norm(legs[side][4] - legs[side][0], axis=1), sum(whole.legs[side]) * np.cos(np.radians(KNEE / 2))) for side in SIDES}
    far = {side: legs[side][4] - whole.at(side + "UpLeg") for side in SIDES}
    drop = np.max([-far[side][:, 1] - np.sqrt(np.maximum(most[side] ** 2 - (far[side][:, [0, 2]] ** 2).sum(1), 1e-6)) for side in SIDES] + [np.zeros(many)], axis=0)
    whole.P[:, 0] -= drop[:, None] * UP
    whole.changed.add("Hips")
    whole.placed()
    for side in SIDES:
        legged(whole, side, *legs[side])
    whole.placed()
    return whole.at("Spine2") - top


def settles(worn, clip, rests):
    """Who comes to rest is not at once a post: the arms swing out, each time less, the forearms after them. `rests`: how much of each picture is standing."""
    whole = Whole(worn, clip)
    if not whole.whole or rests[-1] < 0.99 or rests[0] > 0.5:
        return clip
    since = whole.times - np.interp(0.25, np.maximum.accumulate(rests), whole.times)
    fades = rising(since, 0.0, 0.25) * np.exp(-np.maximum(since, 0) / SETTLES[2]) * rising(whole.times[-1] - whole.times, 0.0, 0.3)
    for side, sign in SIDES.items():
        swing = lambda late: -sign * np.radians(SETTLES[0]) * fades * np.sin(2 * np.pi * (since - late) / SETTLES[1])
        by = lambda angle: about_each(whole.left, angle)
        whole.put(side, by(swing(0.0)) @ whole.since(side + "Arm"), by(1.5 * swing(0.10)) @ whole.since(side + "ForeArm"), by(1.9 * swing(0.16)) @ whole.since(side + "Hand"))
    whole.placed()
    return whole.written()


def upright(whole, told):
    """The knees of who stands on both feet nearly straight: the hips higher, and the pelvis a little over to the leg that had less to give. A dip that is meant stays. All above the hips goes along without being turned."""
    if seat.sits(whole.worn, whole.P, whole.W).any() or not seat_of_feet(whole):
        return None
    legs = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy(), whole.at(side + "Foot").copy()) for side in SIDES}
    wholly = {side: np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(STRAIGHT_LEG))) for side, (a, b) in whole.legs.items()}

    def room(side, hip):
        far = legs[side][4] - hip
        return np.sqrt(np.maximum(wholly[side] ** 2 - (far[:, [0, 2]] ** 2).sum(1), 1e-6)) + far[:, 1]
    ups = {side: room(side, legs[side][0]) for side in SIDES}
    ups = {side: np.maximum(up, 0) * (1 - rising(up, *MEANT)) for side, up in ups.items()}
    if max(up.max() for up in ups.values()) < 0.002:
        return None
    wide = np.linalg.norm(legs["Left"][0] - legs["Right"][0], axis=1)
    roll = whole.soft(np.clip(np.degrees(ALIKE * (ups["Left"] - ups["Right"]) / wide), -LISTS_BY, LISTS_BY), 0.3)
    top = whole.at("Spine2").copy()
    keep = {name: whole.since(name).copy() for name in ("Spine", "Spine1", "Spine2", "Neck") if name in whole.body.of}
    dips = np.maximum(np.maximum(*(room(side, legs[side][0]) for side in SIDES)), 0)
    whole.moved({**keep, "Hips": about_each(whole.front, np.radians(roll)) @ whole.since("Hips")}, np.zeros((len(roll), 3)))
    can = np.minimum(*(room(side, whole.at(side + "UpLeg")) for side in SIDES))
    up = whole.soft(can - np.maximum(dips, 0) * rising(dips, *MEANT), 0.06)
    whole.P += np.minimum(up, can + 0.001)[:, None, None] * UP
    whole.changed.add("Hips")
    whole.placed()
    for side in SIDES:
        legged(whole, side, *legs[side])
    whole.placed()
    told["upright"] = round(1000 * float(np.median(up)))
    return whole.at("Spine2") - top


def shaped(whole, side, shape, much):
    whole.bend(side, {name: turn[0] for name, turn in grip.digits(held.marks_of(whole.worn)["hands"], side, grip.flat(shape)).items()}, much)


def points(whole, told):
    for side in SIDES:
        bends = {finger: whole.bends(side, finger) for finger in grip.FINGERS}
        others = np.mean([bends[finger] for finger in ("Middle", "Ring", "Pinky")], axis=0)
        fore = whole.at(side + "Hand") - whole.at(side + "Arm")
        out = rising(np.linalg.norm(fore, axis=1) / sum(whole.body.arm[side]), 0.66, 0.82) * rising(unit(fore)[:, 1], -0.62, -0.35)
        much = rising(others - bends["Index"], *STRAIGHTER) * out * rising(-bends["Index"], -60, -30)
        held_ = whole.even(whole.even(much, 0.25), 0.1)
        if (held_ > 0.6).sum() * whole.step < 0.3:
            continue
        # One points from the moment the arm is out till it goes down, not only while the recorded fingers were at their best.
        much = np.clip(whole.even(held_ / held_.max(), 0.45, True), 0, 1) * np.maximum(out, held_ / held_.max())
        much = whole.even(np.clip(1.3 * much, 0, 1), 0.2)
        shoulder, wrist = whole.at(side + "Arm"), whole.at(side + "Hand").copy()
        way = unit(wrist - shoulder)
        size, full = np.linalg.norm(wrist - shoulder, axis=1), OPENED * sum(whole.body.arm[side])
        high = np.degrees(np.arcsin(np.clip(way[:, 1], -1, 1)))
        level = unit(way * (1, 0, 1))
        new = np.radians(np.where(high > HIGHEST, HIGHEST + 0.35 * (high - HIGHEST), high))
        goal = shoulder + (np.cos(new)[:, None] * level + np.sin(new)[:, None] * UP) * np.maximum(size, full)[:, None]
        rest.led(whole, side, wrist + much[:, None] * (goal - wrist), np.zeros(len(much)))
        fore = unit(whole.at(side + "Hand") - whole.at(side + "ForeArm"))
        finger = np.einsum("tij,j->ti", whole.since(side + "Hand"), unit(whole.body.at(side + "HandIndex2") - whole.body.at(side + "HandIndex1")))
        hand = rest.free_least(finger, fore) @ whole.since(side + "Hand")
        whole.put(side, whole.since(side + "Arm"), whole.since(side + "ForeArm"), part_of(whole.since(side + "Hand"), hand, much))
        shaped(whole, side, POINTS, much)
        told.setdefault("points", {})[side] = round(float(much.mean()), 2)
        whole.busy[side] = np.maximum(whole.busy[side], much)


def offers(whole, told):
    """A palm held out to the sky at the end of a straight arm."""
    for side, sign in SIDES.items():
        reach = sum(whole.body.arm[side])
        shoulder, wrist = whole.at(side + "Arm"), whole.at(side + "Hand").copy()
        go = wrist - shoulder
        ahead = (unit(go) * whole.front).sum(1)
        much = rising(palm(whole, side)[:, 1], 0.25, 0.60) * rising(np.linalg.norm(go, axis=1) / reach, 0.80, 0.92) * rising(-np.abs(go[:, 1]), -0.22, -0.12) * rising(ahead, 0.5, 0.75) * (1 - whole.busy[side])
        much = whole.even(whole.even(much, 0.35, True), 0.35)
        if (much > 0.6).sum() * whole.step < 0.3:
            continue
        out = sign * whole.left
        alone = np.median(raised(whole, OTHER[side])[0][much > 0.6]) < 0.4   # (who talks with both has them before the chest)
        upper, fore = (unit(way[0] * UP + way[1] * whole.front + way[2] * out) for way in (UPPER, FLAT_FORE if alone else FORE))
        # (The steps after it turn a palm inwards by so much as a level one is turned out here.)
        new = rest.built(whole.body, side, upper, fore, *((unit(fore - 0.04 * UP), unit(out - 0.45 * UP)) if alone else (unit(fore - 0.10 * UP), unit(out + 0.35 * UP))))
        whole.put(side, *(part_of(whole.since(side + name), turns, much) for name, turns in zip(("Arm", "ForeArm", "Hand"), new)))
        if alone:
            whole.offered[side] = much
        told.setdefault("offers", {})[side] = round(1000 * float(np.linalg.norm(whole.at(side + "Hand") - wrist, axis=1).max()))


def lowered(whole, told):
    """Both hands beside the face with nobody threatening: who talks has them before the chest, one a little lower than the other. (Arms wholly up are joy, and stay.)"""
    crown = whole.at("Head")[:, 1] + 0.16
    up = {side: whole.at(side + "HandMiddle1")[:, 1] - whole.at(side + "Arm")[:, 1] for side in SIDES}
    fore = {side: unit(whole.at(side + "Hand") - whole.at(side + "ForeArm"))[:, 1] for side in SIDES}
    joy = np.maximum(rising(np.maximum(whole.at("LeftHand")[:, 1], whole.at("RightHand")[:, 1]) - crown, -0.06, 0.02), thrown(whole))
    both = rising(np.minimum(up["Left"], up["Right"]), -0.06, 0.02) * rising(np.minimum(fore["Left"], fore["Right"]), 0.3, 0.6)
    for side, sign in SIDES.items():
        much = both * (1 - joy) * (1 - whole.busy[side]) * (1 - rest.touching(whole, side))
        much = whole.even(whole.even(much, 0.5, True), 0.4)
        if (much > 0.6).sum() * whole.step < 0.15:
            continue
        keep, kept_ = whole.at(side + "Hand").copy(), LOWER[side]
        fall = np.maximum(up[side] - kept_, 0) * much
        fall = whole.soft(fall, 0.25)
        if fall.max() < 0.01:
            continue
        rest.led(whole, side, keep - fall[:, None] * UP + 0.35 * fall[:, None] * whole.front, np.zeros(len(fall)))
        told.setdefault("lowered", {})[side] = round(1000 * float(fall.max()))


def thrown(whole):
    """How much (0 to 1) both arms are thrown up, and about that moment."""
    return whole.even(np.min([rising((whole.at(side + "ForeArm") - whole.at(side + "Arm"))[:, 1], *THROWN) for side in SIDES], axis=0), 0.5, True)


def nearer(whole, told):
    """Both arms held out long before the chest, as of one who walks asleep: who explains has the elbows by the waist and shows the palms to each other."""
    reach = {side: sum(whole.body.arm[side]) for side in SIDES}
    go = {side: whole.at(side + "Hand") - whole.at(side + "Arm") for side in SIDES}
    ahead = {side: (go[side] * whole.front).sum(1) / reach[side] for side in SIDES}
    both = np.min([rising(ahead[side], *REACHES) * rising(go[side][:, 1] / reach[side], -0.62, -0.42) * (1 - whole.busy[side]) for side in SIDES], axis=0) * (1 - thrown(whole))
    both = whole.even(whole.even(both, 0.35, True), 0.35)
    both = np.clip((both - 0.06) / 0.90, 0, 1)   # (an arm that hangs is wholly left alone, or what goes round does not)
    if (both > 0.6).sum() * whole.step < 0.15:
        return
    way = np.clip(whole.even(both, ON_THE_WAY, True), 0, 1)
    # (They say one thing, but level and side by side all the time they hold a box: one leads, the other follows, lower.)
    high = {side: whole.at(side + "Hand")[:, 1] for side in SIDES}
    level = np.minimum((high["Left"] + high["Right"]) / 2, (whole.at("LeftArm") + whole.at("RightArm"))[:, 1] / 2 - LOW_BY * reach["Left"])
    uneven = {side: whole.soft(both * (level - FOLLOWS[side][0] * reach[side] - high[side]), 0.12) for side in SIDES}
    middle = (whole.at("LeftArm") + whole.at("RightArm")) / 2
    aside = {side: sign * ((whole.at(side + "Hand") - middle) * whole.left).sum(1) for side, sign in SIDES.items()}
    wide = np.clip((aside["Left"] + aside["Right"]) / 2, *(much * abs(whole.body.at("LeftArm")[0]) for much in WIDELY))
    # (And hardly nearer than its own elbow, which a turned chest or a belly may have farther out than the other one.)
    elbow = {side: np.minimum(sign * ((whole.at(side + "ForeArm") - middle) * whole.left).sum(1), OUTERMOST * abs(whole.body.at("LeftArm")[0])) for side, sign in SIDES.items()}
    wides = {side: np.maximum(wide, elbow[side] - 0.06 * reach[side]) for side in SIDES}
    comes = {side: whole.soft(both * (wides[side] - aside[side]), 0.12) * sign for side, sign in SIDES.items()}
    for side, sign in SIDES.items():
        # (And no wrist nearer to a breast or a belly than `CLEAR_OF`.)
        height = whole.body.at("Hips")[1] + float(np.median((whole.at(side + "Hand") - whole.at("Hips"))[both > 0.6, 1]))
        target = max(NEARER * reach[side], min(whole.body.front(height) - whole.body.at(side + "Arm")[2] + CLEAR_OF, 0.78 * reach[side]))
        back = np.maximum(ahead[side] * reach[side] - target, -0.12) + FOLLOWS[side][1] * reach[side]
        path = whole.at(side + "Hand") - whole.at(side + "Arm")
        later = np.stack([whole.late(path[:, axis], FOLLOWS[side][2]) for axis in range(3)], 1) - path
        rest.led(whole, side, whole.at(side + "Hand") + both[:, None] * later - (both * back)[:, None] * whole.front + comes[side][:, None] * whole.left + (uneven[side] - both * SINKS * reach[side])[:, None] * UP, DROPS * way)
        fore, looks = unit(whole.at(side + "Hand") - whole.at(side + "ForeArm")), palm(whole, side)
        want = -sign * whole.left + 0.45 * UP
        flat = lambda way: unit(way - (way * fore).sum(1, keepdims=True) * fore)
        one, two = flat(looks), flat(want)
        angle = np.arctan2((np.cross(one, two) * fore).sum(1), (one * two).sum(1)) * FACES * both
        hand = Rotation.from_rotvec(fore * angle[:, None]).as_matrix() @ whole.since(side + "Hand")
        low = Rotation.from_rotvec(fore * (0.5 * angle)[:, None]).as_matrix() @ whole.since(side + "ForeArm")
        # (The hand in line with the forearm, near enough: on an arm that came lower it hung from the wrist.)
        ahead_ = unit(whole.at(side + "HandMiddle1") - whole.at(side + "Hand"))
        hand = part_of(np.repeat(np.eye(3)[None], len(both), 0), rest.free_least(ahead_, fore), IN_LINE * both) @ hand
        whole.put(side, whole.since(side + "Arm"), low, hand)
        told.setdefault("nearer", {})[side] = round(1000 * float((both * back).max()))


def in_line(worn, clip, name=""):
    """Hands in the air go on where their forearms go. What the arms did after the hand was given its way (they went round a belly, a breast) left it bent back from them or hanging down; one that waves, points, holds or lies on something stays."""
    times = np.asarray(clip["times"], float)
    if len(times) < 10 or times[-1] - times[0] < 0.4 or "speed" in clip:
        return clip, {}
    whole, told = Whole(worn, clip), {}
    if not whole.whole:
        return clip, {}
    whole.hands = held.marks_of(worn)["hands"].hand
    holds = held.holding(worn, whole.W)
    for side in SIDES:
        if waving(whole, side) is not None:
            continue
        fore, hand = unit(whole.at(side + "Hand") - whole.at(side + "ForeArm")), whole.since(side + "Hand")
        way = hand @ whole.hands[side][:, 0]
        bent = np.degrees(np.arccos(np.clip((way * fore).sum(1), -1, 1)))
        much = whole.even(rising(raised(whole, side)[0], 0.15, 0.45), 0.3) * (1 - np.clip(holds[side], 0, 1)) * (1 - np.clip(rest.touching(whole, side), 0, 1))
        less = whole.soft(much * np.maximum(bent - rest.over(bent, *IN_THE_AIR), 0), 0.12)
        if less.max() < 1.0:
            continue
        whole.put(side, whole.since(side + "Arm"), whole.since(side + "ForeArm"), part_of(hand, clear.least(way, fore) @ hand, less / np.maximum(bent, 1e-6)))
        told[side] = round(float(less.max()), 1)
    return (whole.written(), told) if told else (clip, {})


def at_ease(whole, told, much=1.0):
    """An arm that hangs all the time and does nothing: it hangs as arms do, not as the other one does, and drifts."""
    if seat.sits(whole.worn, whole.P, whole.W).any():
        return
    since, left = whole.times - whole.times[0], whole.times[-1] - whole.times
    comes = np.ones(len(since)) if whole.loop else rising(np.minimum(since, left), 0.0, 0.8)
    for side, (ahead, sways, bent, folds, slow) in EASED.items():
        hangs = free.hanging(whole.P, whole.T, whole.body.of, side, whole.times, whole.loop, (0.55, 0.75))
        if np.percentile(hangs, 5) < 0.5 or whole.busy[side].max() > 0.3:
            continue
        turn = 0.0 if side == "Left" else 0.3
        up = whole.soft(raised(whole, OTHER[side])[0], 0.25) * comes
        gives, swings_ = whole.late(up, GIVES_LATE), whole.late(up, GIVES_LATE) - whole.late(up, GIVES_LATE + 0.35)
        one = -np.radians(comes * much * (ahead + sways * whole.wave(slow, turn) - GIVES[0] * gives + SWINGS[0] * swings_))
        has = np.degrees(np.arccos(np.clip((unit(whole.at(side + "ForeArm") - whole.at(side + "Arm")) * unit(whole.at(side + "Hand") - whole.at(side + "ForeArm"))).sum(1), -1, 1)))
        more = bent * rising(-has, -40, -20) + folds * whole.wave(slow, turn - 0.12) - 0.8 * np.maximum(has - FOLDED, 0) + GIVES[1] * gives + SWINGS[1] * swings_
        two = one - np.radians(comes * much * more)
        by = lambda angle: Rotation.from_rotvec(whole.left * angle[:, None]).as_matrix()
        whole.put(side, by(one) @ whole.since(side + "Arm"), by(two) @ whole.since(side + "ForeArm"), by(two) @ whole.since(side + "Hand"))
        whole.bend(side, rest.mated(whole.worn, side, HANGING[side]), comes * (0.85 + 0.15 * whole.wave(slow, turn + 0.2)))
        told.setdefault("at ease", []).append(side)


def stays_alive(whole, told):
    """An arm that is held up in the air and shows something: it does not stand there like a post."""
    for side in SIDES:
        up = raised(whole, side)[0]
        if whole.busy[side].max() > 0.3 and "points" not in told or waving(whole, side) is not None or rest.touching(whole, side).max() > 0.5:
            continue
        much = whole.even(rising(up, 0.35, 0.65), 0.4)
        if (much > 0.6).sum() * whole.step < 0.5:
            continue
        turn = 0.15 if side == "Left" else 0.4
        new = {}
        for part, most, late in zip(("Arm", "ForeArm", "Hand"), ALIVE, (0.0, 0.10, 0.20)):
            high, aside = np.radians(most * much * whole.wave(HOLDS, turn - late)), np.radians(0.7 * most * much * whole.wave(1.5 * HOLDS, turn + 0.3 - late))
            new[part] = about_each(whole.left, high) @ about(UP, aside) @ whole.since(side + part)
        whole.put(side, new["Arm"], new["ForeArm"], new["Hand"])
        told.setdefault("alive", []).append(side)


def one_by_one(whole, told):
    """The trunk of who nods, says no or does something with the arms while the feet stand: not one block, but the chest after the head and the hips after the chest; the hips go back under a bow and turn a little with the chest. And a breath, in chest and collar bones."""
    if seat.sits(whole.worn, whole.P, whole.W).any() or not seat_of_feet(whole):
        return None
    many = len(whole.times)
    legs = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy(), whole.at(side + "Foot").copy()) for side in SIDES}
    chest, hands = whole.since("Spine2").copy(), {side: whole.at(side + "Hand").copy() for side in SIDES}
    flat, up = chest[:, :, 2], chest[:, :, 1]
    yaw = np.unwrap(np.arctan2(flat[:, 0], flat[:, 2]))
    bow = np.arctan2((up * whole.front).sum(1), up[:, 1])
    lies = {side: rest.touching(whole, side).max() > 0.5 for side in SIDES}
    early = lambda row, by: whole.late(row - row[0], by)
    # (What a hand lies on stays with the hand.)
    wait = 0.0 if any(lies.values()) or whole.clip.get("props") else CHEST_THEN
    yaws, bows = early(yaw, wait), early(bow, wait)
    hips = early(yaw, wait + HIPS_THEN - CHEST_THEN), early(bow, wait + HIPS_THEN - CHEST_THEN)
    air = whole.wave(BREATH, -0.25) if whole.times[-1] > 2.0 else np.zeros(many)
    comes = 1.0 if whole.loop else rising(np.minimum(whole.times - whole.times[0], whole.times[-1] - whole.times), 0, 0.5)
    air = air * comes * (0.4 if whole.clip.get("props") else 1.0)
    spin = lambda a, b: about(UP, a) @ about_each(whole.left, b)
    of_chest, of_hips = (yaws - (yaw - yaw[0]), bows - (bow - bow[0]) - np.radians(0.8 * RISES * air)), (WITH_TURN * hips[0], WITH_BOW * hips[1])
    new = {"Hips": spin(*of_hips) @ whole.since("Hips")}
    for name, part in (("Spine", 0.35), ("Spine1", 0.7), ("Spine2", 1.0)):
        if name in whole.body.of:
            new[name] = spin(part * of_chest[0] + (1 - part) * of_hips[0], part * of_chest[1] + (1 - part) * of_hips[1]) @ whole.since(name)
    new["Neck"] = spin(0.5 * of_chest[0], 0.5 * of_chest[1]) @ whole.since("Neck")
    turned = new["Spine2"] @ np.swapaxes(chest, 1, 2)
    for side, sign in SIDES.items():
        if side + "Shoulder" in whole.body.of:
            new[side + "Shoulder"] = about_each(whole.front, np.radians(sign * COLLARS * air)) @ turned @ whole.since(side + "Shoulder")
        if lies[side]:
            on = rest.touching(whole, side)
            for part in ("Arm", "ForeArm", "Hand"):
                new[side + part] = part_of(np.repeat(np.eye(3)[None], many, 0), turned, on) @ whole.since(side + part)
            moved = new[side + "Hand"] @ np.swapaxes(whole.since(side + "Hand"), 1, 2)
            new.update({name: moved @ whole.since(name) for name in whole.fingers[side]})
    whole.moved(new, -(GO_BACK * hips[1])[:, None] * whole.front)
    drop = np.zeros(many)
    for side in SIDES:
        far, most = legs[side][4] - whole.at(side + "UpLeg"), np.maximum(np.linalg.norm(legs[side][4] - legs[side][0], axis=1), sum(whole.legs[side]) * np.cos(np.radians(KNEE / 2)))
        drop = np.maximum(drop, -far[:, 1] - np.sqrt(np.maximum(most ** 2 - (far[:, [0, 2]] ** 2).sum(1), 1e-6)))
    whole.P[:, 0] -= drop[:, None] * UP
    whole.changed.add("Hips")
    whole.placed()
    for side in SIDES:
        legged(whole, side, *legs[side])
    whole.placed()
    told["one by one"] = round(1000 * float(np.abs(GO_BACK * hips[1]).max()))
    return {side: whole.at(side + "Hand") - hands[side] for side in SIDES}


def eased(worn, clip, much=1.0, shifts=False):
    """A movement of our own with the arm that does nothing at ease and at the side, and, with `shifts`, the weight going over slowly; what is held goes along. Gives it, and how far (m) chest and hands went (None: not at all)."""
    whole, told, went = Whole(worn, clip), {}, None
    if not whole.whole or len(whole.times) != len(clip["times"]):
        return clip, None
    whole.hands = held.marks_of(worn)["hands"].hand
    whole.busy = {side: np.zeros(len(whole.times)) for side in SIDES}
    takes = {side for thing in clip.get("props", {}).values() for _, _, hand in thing.get("held", ()) for side in SIDES if hand in (side.lower(), "both")}
    for side in takes:
        whole.busy[side][:] = 1
    gone = one_by_one(whole, told)
    if gone is not None:
        # (A thing goes with the hand that has it.)
        went = np.mean([gone[side] for side in takes] or [0 * gone["Left"]], axis=0)
    at_ease(whole, told, much)
    stays_alive(whole, told)
    if shifts and not seat.sits(worn, whole.P, whole.W).any() and seat_of_feet(whole):
        over_ = shifts_weight(whole)
        went = over_ if went is None else went + over_
    rose = upright(whole, told)
    went = went if rose is None else rose if went is None else went + rose
    clip = whole.written() if told or went is not None else clip
    if went is not None and clip.get("props"):
        clip = {**clip, "props": {name: carried(thing, went) for name, thing in clip["props"].items()}}
    return rest.beside(worn, clip, only=[side for side in SIDES if side not in takes])[0], went


def carried(thing, went):
    """A thing in a hand that goes along with the hand."""
    track = np.array(thing["track"], float)
    if not thing.get("held") and len(track) != len(went):
        return thing
    track[:, -7:-4] += went
    return {**thing, "track": np.round(track, 5).tolist()}


def loosened(whole, told, talks=True):
    """Fingers in the air. `talks`: the hands are those of somebody who talks."""
    holds = held.holding(whole.worn, whole.W)
    # (Two hands that talk before the chest are no fists, whatever the recorded fingers did on their way, and none for a moment before and after.)
    talk = np.min([rising(raised(whole, side)[0], 0.20, 0.40) * rising(whole.at(side + "Arm")[:, 1] - whole.at(side + "Hand")[:, 1], 0.0, 0.06) for side in SIDES], axis=0) * talks
    for side in SIDES:
        much, _, _ = raised(whole, side)
        bends = np.array([whole.bends(side, finger) for finger in grip.FINGERS])
        fist = (1 - whole.even(talk, 1.2, True)) * (rising(bends[1:].mean(0), SHUT - 30, SHUT) + rising(np.ptp(bends, axis=0), 60, 90))
        # (On the way up and down too, but not where the movement begins and ends: there it goes over into others.)
        ends = 1.0 if whole.loop else rising(np.minimum(whole.times - whole.times[0], whole.times[-1] - whole.times), 0.2, 0.8)
        much = np.maximum(rising(much, 0.15, 0.45), rising(much, 0.06, 0.28) * ends) * (1 - np.clip(whole.even(np.clip(fist, 0, 1), 0.4, True), 0, 1)) * (1 - holds[side]) * (1 - whole.busy[side]) * (1 - 0.5 * rest.touching(whole, side))
        much = whole.even(much, 0.3) * LOOSE
        if much.max() < 0.3:
            continue
        shaped(whole, side, OPEN, much)
        if side in whole.offered:
            shaped(whole, side, GIVEN, whole.offered[side])
        fore = unit(whole.at(side + "Hand") - whole.at(side + "ForeArm"))
        hand = whole.since(side + "Hand")
        way = hand @ whole.hands[side][:, 0]
        bent = np.degrees(np.arccos(np.clip((way * fore).sum(1), -1, 1)))
        less = np.minimum(much / LOOSE, 1) * np.maximum(bent - STRAIGHT, 0) / np.maximum(bent, 1e-6)
        whole.put(side, whole.since(side + "Arm"), whole.since(side + "ForeArm"), part_of(hand, clear.least(way, fore) @ hand, less))
        told.setdefault("loose", {})[side] = round(float(much.max()), 2)


# ---- the feet

def planted(whole, told):
    """A foot of who stands that slides off and back, or goes in a step too quick to be seen: it stands where it stood first."""
    off = {side: np.linalg.norm((whole.at(side + "Foot") - whole.at(side + "Foot")[0])[:, [0, 2]], axis=1) for side in SIDES}
    if seat.sits(whole.worn, whole.P, whole.W).any() or max(far.max() for far in off.values()) > STRAYS[1]:
        return
    was = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy()) for side in SIDES}
    feet = {side: whole.at(side + "Foot").copy() for side in SIDES}
    goes = {side: np.repeat(whole.at(side + "Foot")[:1], len(whole.times), 0) for side in SIDES if off[side].max() > STRAYS[0] and off[side][-1] < BACK_AT}
    if not goes:
        return
    stays = {side: goes.get(side, whole.at(side + "Foot")).copy() for side in SIDES}
    most = {side: sum(whole.legs[side]) * np.cos(np.radians(KNEE / 2)) for side in SIDES}
    short = np.zeros(len(whole.times))
    for side in goes:
        far = stays[side] - was[side][0]
        short = np.maximum(short, -far[:, 1] - np.sqrt(np.maximum(most[side] ** 2 - (far[:, [0, 2]] ** 2).sum(1), 1e-6)))
    wide = max(1, int(round(0.15 / whole.step)))
    drop = whole.soft(np.max([np.roll(short, k) if whole.loop else np.interp(whole.times + k * whole.step, whole.times, short) for k in range(-wide, wide + 1)], axis=0), 0.15)
    whole.P[:, 0] -= drop[:, None] * UP
    whole.changed.add("Hips")
    whole.placed()
    row = whole.body.of
    for side in SIDES:
        legged(whole, side, *was[side], feet[side], stays[side])
        names = [name for name in (side + "Foot", side + "ToeBase") if name in row]
        for name in names:
            if side in goes:
                whole.T[:, row[name]] = whole.T[:1, row[name]]
        whole.changed |= set(names)
    whole.placed()
    told["planted"] = {side: round(1000 * float(off[side].max())) for side in goes}


# ---- the trunk

def answers(whole, told):
    """Trunk, collar bones, weight and the other arm."""
    body, many = whole.body, len(whole.times)
    sits = bool(seat.sits(whole.worn, whole.P, whole.W).any())
    chest = whole.since("Spine2")
    yaw, acts, out = np.zeros(many), {}, {}
    for side, sign in SIDES.items():
        much, ahead, aside = raised(whole, side)
        acts[side] = whole.soft(much, SLOW)
        out[side] = much, ahead, aside
        # (Of the left arm ahead its shoulder comes along: the chest turns to the right.)
        yaw += sign * much * (aside - np.maximum(ahead, 0))
    yaw = np.clip(whole.soft(yaw, SLOW), -1, 1)
    lean = whole.soft(np.maximum(*(out[s][0] * np.maximum(out[s][1], 0) for s in SIDES)), SLOW)
    # What is there already.
    flat = chest[:, :, 2]
    does = np.degrees(np.ptp(np.unwrap(np.arctan2(flat[:, 0], flat[:, 2]))))
    feet = (whole.at("LeftFoot") + whole.at("RightFoot")) / 2
    goes = np.ptp(((whole.at("Hips") - feet) * whole.left).sum(1)) / whole.leg
    turns_, going = 1 - 0.7 * rising(does, 0.4 * TURNS, 2 * TURNS), 1 - 0.8 * rising(goes, 0.5 * GOES, 1.6 * GOES)
    still = float(np.ptp(whole.P[:, 0][:, [0, 2]], axis=0).max()) < 0.3
    stoops = np.degrees(np.arccos(np.clip(unit(whole.at("Neck") - whole.at("Hips"))[:, 1], -1, 1)))
    calm = still and not sits and seat_of_feet(whole) and stoops.max() < 40
    both = acts["Left"] - acts["Right"]
    idle = calm and max(out[s][0].max() for s in SIDES) < 0.35 and whole.times[-1] > 4
    weight = going * whole.late(np.clip(whole.soft(both, 0.3), -1, 1), LATER) * (OVER if calm else 0)
    if calm:
        weight = weight + STIRS * OVER * whole.wave(STIRRING, 0.1) * np.maximum(acts["Left"], acts["Right"])
    deep, over_, stays, looks, tilts = STANDING.get(getattr(whole, "name", ""), (1.0, 1.0, 0.0, 0.0, 0.0))
    if idle:
        weight = STANDS * (going * over_ * whole.wave(WEIGHT) - stays)
    air = (deep if idle else 1.0) * whole.wave(BREATH, -0.25) if whole.times[-1] > 2.0 else np.zeros(many)
    turn = (0.6 if sits else 1.0) * turns_ * TURN * yaw
    tip = (0.5 if sits else 1.0) * turns_ * LEAN * lean - RISES * air
    share = weight / max(OVER, 1e-9)
    roll = LIFT * turns_ * both - 0.7 * LIST * share
    if not idle and max(np.abs(turn).max(), np.abs(share).max() * LIST, np.abs(roll).max()) < 0.5 and not air.any():
        return
    spin = lambda a, b, c: about(UP, np.radians(a)) @ about_each(whole.left, np.radians(b)) @ about_each(whole.front, np.radians(c))
    new = {}
    if calm:
        new["Hips"] = spin(0.25 * turn, 0 * turn, LIST * share) @ whole.since("Hips")
    for name, part in (("Spine", 0.35), ("Spine1", 0.7), ("Spine2", 1.0)):
        if name in body.of:
            after = lambda row: whole.late(np.broadcast_to(row, many).astype(float), part * CHEST_AFTER)
            new[name] = spin(part * after(turn) + (1 - part) * 0.25 * turn * calm, part * after(tip), part * after(roll) + (1 - part) * LIST * share) @ whole.since(name)
    after = lambda row: whole.late(np.broadcast_to(row, many).astype(float), HEAD_AFTER)
    new["Neck"] = spin(0.5 * after(turn), 0.3 * after(tip), 0.4 * after(roll)) @ whole.since("Neck")
    if idle and (looks or tilts):
        about_ = looks * whole.wave(1.15 * WEIGHT, 0.1) * (1 if whole.loop else rising(np.minimum(whole.times - whole.times[0], whole.times[-1] - whole.times), 0, 1.0))
        new["Neck"] = spin(0.5 * about_, 0, 0.5 * tilts) @ new["Neck"]
        new["Head"] = spin(about_, 0, tilts) @ whole.since("Head")
    turned = new["Spine2"] @ np.swapaxes(chest, 1, 2)
    for side, sign in SIDES.items():
        if side + "Shoulder" in body.of:
            lift = COLLARS * air * (0.4 if sits else 1) + COLLAR * turns_ * acts[side]
            new[side + "Shoulder"] = about_each(whole.front, np.radians(sign * lift)) @ turned @ whole.since(side + "Shoulder")
        # A hand that lies on the chest goes with it; an arm that hangs gives way a little.
        on, much = rest.touching(whole, side), out[side][0]
        gives = AGAINST * turns_ * whole.late(acts[OTHER[side]], 0.15) * (1 - np.clip(1.6 * acts[side], 0, 1)) * (not sits)
        for part, bit in (("Arm", 1.0), ("ForeArm", 1.9), ("Hand", 1.9)):
            new[side + part] = part_of(np.repeat(np.eye(3)[None], many, 0), turned, on * rising(much, 0.1, 0.4)) @ about_each(whole.left, np.radians(-bit * gives)) @ whole.since(side + part)
        moved = new[side + "Hand"] @ np.swapaxes(whole.since(side + "Hand"), 1, 2)
        new.update({name: moved @ whole.since(name) for name in whole.fingers[side]})
    ankles = {side: whole.at(side + "Foot").copy() for side in SIDES}
    was = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy()) for side in SIDES}
    go = (weight * whole.leg)[:, None] * whole.left if calm else np.zeros((many, 3))
    whole.moved(new, go)
    if calm:
        down = []
        for side in SIDES:
            a, b = whole.legs[side]
            hip, knee, _, _ = was[side]
            most = np.maximum(np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(KNEE))), 0)
            far = ankles[side] - whole.at(side + "UpLeg")
            down.append(-far[:, 1] - np.sqrt(np.maximum(most ** 2 - (far[:, [0, 2]] ** 2).sum(1), 1e-6)))
        drop = np.maximum(np.maximum(*down), 0)
        whole.P[:, 0] -= drop[:, None] * UP
        whole.placed()
        for side in SIDES:
            legged(whole, side, *was[side], ankles[side])
        whole.placed()
    told["answers"] = dict(turn=round(float(np.abs(turn).max()), 1), weight=round(1000 * float(np.abs(go).max())), breath=bool(air.any()))


def about_each(axes, angle):
    return Rotation.from_rotvec(axes * np.broadcast_to(np.asarray(angle, float), len(axes))[:, None]).as_matrix()


def seat_of_feet(whole):
    """Whether both feet stand where they stand all the time."""
    return all(np.ptp(np.percentile(whole.at(side + "Foot"), (2, 98), axis=0), axis=0).max() < 0.03 for side in SIDES)


def legged(whole, side, hip, knee, thigh, shin, was, ankle=None):
    """A leg from where the hip is now to where the ankle was, or to `ankle`, the knee in the plane it had."""
    ankle = was if ankle is None else ankle
    a, b = whole.legs[side]
    now = whole.at(side + "UpLeg")
    goal = ankle - now
    far = np.clip(np.linalg.norm(goal, axis=1), abs(a - b) + 1e-4, 0.9998 * (a + b))
    bend = np.arccos(np.clip((far ** 2 - a * a - b * b) / (2 * a * b), -1, 1))
    first, second = unit(knee - hip), unit(was - knee)
    had = np.arccos(np.clip((first * second).sum(1), -1, 1))
    axis = np.cross(first, second)
    size = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.where(size > 0.03, axis / np.maximum(size, 1e-9), thigh @ ACROSS)
    more = about_each(axis, bend - had)
    line = first * a + np.einsum("tij,tj->ti", more, second) * b
    turn = clear.least(unit(line), unit(goal))
    row = whole.body.of
    whole.T[:, row[side + "UpLeg"]], whole.T[:, row[side + "Leg"]] = turn @ thigh, turn @ more @ shin
    whole.changed |= {side + "UpLeg", side + "Leg"}


# ---- who walks

def swings(whole, told):
    """The arms of who walks, to and fro as they went, as far behind as ahead nearly."""
    body = whole.body
    for side, sign in SIDES.items():
        hangs = free.hanging(whole.P, whole.T, body.of, side, whole.times, whole.loop, (0.45, 0.65))
        if np.percentile(hangs, 10) < 0.5:   # (it carries something, or talks)
            continue
        shoulder, elbow, wrist = (whole.at(side + name) for name in ("Arm", "ForeArm", "Hand"))
        ways = unit(elbow - shoulder), unit(wrist - elbow)
        out = sign * whole.left
        one, two = (angles((way * whole.front).sum(1), (way * out).sum(1), -way[:, 1]) for way in ways)
        whole_ = angles(((wrist - shoulder) * whole.front).sum(1), 0 * elbow[:, 0], (shoulder - wrist)[:, 1])[0]
        low, high = np.percentile(whole_, (3, 97))
        half = (high - low) / 2
        if half < 5:
            continue
        want = max(half, (FRONT + BACK) / 2)
        if whole.loop:
            whole_ = np.append(whole_[:-1], whole_[0])
        share = whole.soft((whole_ - (high + low) / 2) / half, 0.10)                        # from -1, behind, to 1
        # (About the hips, and not about shoulders that are carried behind them or before them.)
        carried_ = float(np.median(((shoulder - whole.at("Hips")) * whole.front).sum(1)))
        hand = (FRONT - BACK) / 2 - np.degrees(np.arctan2(carried_, sum(body.arm[side]))) + want * share
        bent = np.interp(share, (-1, 1), ELBOW)
        ahead = hand - 0.47 * bent
        aside, fore = (np.median(row[1]) + np.clip(whole.soft(row[1] - np.median(row[1]), 0.1), -4, 4) for row in (one, two))
        aside, fore = np.clip(aside, 6, 24), np.clip(fore, -6, 4)
        way = lambda a, o: unit(-UP + np.tan(np.radians(a))[:, None] * whole.front + np.tan(np.radians(o))[:, None] * out)
        inward = np.radians(rest.THUMB + rest.palm_in(whole.worn, side) + 30 * np.maximum(share, 0))[:, None]   # (a hand that comes ahead shows its back, and begs for nothing)
        new = rest.built(body, side, way(ahead, aside), way(ahead + bent, fore), way(ahead + bent + 4, fore - 4), np.cos(inward) * whole.front - np.sin(inward) * out)
        whole.put(side, *new)
        whole.bend(side, rest.mated(whole.worn, side, rest.LOOSE), np.ones(len(share)))
        told.setdefault("swings", {})[side] = [round(float(low)), round(float(high)), round(float(hand.min())), round(float(hand.max()))]


def repaired(worn, clip, name=""):
    """The movement with a body that answers, and what was done."""
    times = np.asarray(clip["times"], float)
    if len(times) < 10 or times[-1] - times[0] < 0.4:
        return clip, {}
    t, own, hips = clear.laid_out(worn.body, clip)
    clip = {**clip, "times": np.round(t, 5).tolist(), "turns": {bone: held_keys(own[:, worn.body.of[bone]]) if bone in worn.body.of else keys for bone, keys in clip["turns"].items()}, "hips": hips.tolist()} if len(t) != len(times) else clip
    whole, told = Whole(worn, clip), {}
    if not whole.whole:
        return clip, {}
    whole.name, whole.offered = name, {}
    whole.hands = held.marks_of(worn)["hands"].hand
    whole.busy = {side: np.zeros(len(whole.times)) for side in SIDES}
    if "speed" in clip:
        if np.linalg.norm(clip["speed"]) < 2.0:
            swings(whole, told)
            if whole.loop:
                strides(whole, told)
                clip = whole.clip = {**clip, "speed": (STRIDE * np.asarray(clip["speed"], float)).tolist()}
    else:
        talks = name not in ACTS
        found = {side: waving(whole, side) if talks else None for side in SIDES}
        planted(whole, told)
        if talks:
            chins(whole, told)
        answers(whole, told)
        if talks:
            waves(whole, told, found)
            points(whole, told)
            corners(whole, told)
            offers(whole, told)
            lowered(whole, told)
            nearer(whole, told)
        loosened(whole, told, talks)
        at_ease(whole, told)
        stays_alive(whole, told)
        upright(whole, told)
    return (whole.written(), told) if told else (clip, {})


def held_keys(own):
    from toon_windows import written
    return written(own)


def main(argv):
    glb, clips, out, *names = argv
    source, worn, done = json.loads(Path(clips).read_text(encoding="utf-8"))["clips"], clear.Worn.read(glb), {}
    for name in names or source:
        done[name], told = repaired(worn, source[name], name)
        print(f"  {name:22s}{json.dumps(told) if told else 'as it was'}", flush=True)
    Path(out).write_text(json.dumps({"clips": done}, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
