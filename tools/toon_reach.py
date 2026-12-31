"""A hand that meets something meets it on the body the clip is laid on, too (numpy alone).

    from toon_reach import measured, reached
    marks = measured(joints, points, strong, teeth)       # where the mouth is, and how far the trunk stands out (without it: by rule, from the joints)
    since = reached(theirs, ours, marks)                  # the turns of the bones of the arms that change: {bone: n x 3 x 3}; an empty one when no hand meets anything

`theirs` and `ours` each have `rest` ({bone: its place where the turns are counted from}, y up, the face to +z, the person's left at +x) and `since` ({bone: n x 3 x 3, how far it has turned in the world
since then}).

Laying a clip copies the turn of each bone. The hand is then right as seen from the shoulder, and only from there: with another neck, another head and other shoulders the one that drank stops at the
chin, and two that held one thing are apart. So it is looked where the hand was on the skeleton the clip was made for, in measures of that body, and it is brought to the same place of this one:

    the mouth      in the axes of the head: the grip, between the tips of thumb and forefinger, for there is the rim of what is drunk from. The palm stays beside and below it, and the nose is free
    the chest      its height between shoulders and hips, how far aside in shoulders, how far off the front of the body; only for a palm that looks at it
    other hand     between two palms that look at each other: they hold one thing

How near is told in hands (`hand`: from the wrist to the root of the middle finger). A skeleton says nothing of its skin, and a clip was often laid on it from another one before, with the same
fault: one recording has the hand a finger's breadth from the mouth of a small person and a hand and a half from that of a broad one. So what is nearer than the first number of `NEAR` met it, and has
the distance of who touches or holds (`HOLDS`); what is farther than the second did not, and stays exactly as it was laid; between the two one goes over into the other. All of it goes by the place of the
hand alone, which moves evenly, and so does what is put right (`eased`).

The arm is solved by its two bones, and the hand keeps the very turn it had in the world, and with it the way the palm looks, but for what a round cup allows (`ROLLS`). On a chest that slopes otherwise it tips along with it, so that it lies
there as flat as it did. The elbow stays on the side where it was as long as the wrist can do that. Where it cannot (`WRIST`) the elbow is lifted or lowered, as people do, and what is still too much
is taken from the turn of the hand, not from its place: left to `toon_limits`, which holds the wrist and not the palm, a cup went 8 cm away from the mouth.

Three things are more than a place, and there hand and fingers are led by what they do (`toon_held`): a cup one drinks from, a telephone between two hands, and a palm that lies on the chest for longer than `PASSES`.

License information: data/licenses/makehuman_license.txt
"""
from types import SimpleNamespace

import numpy as np

import toon_held

SIDES = {"Left": 1.0, "Right": -1.0}
ARM = ("Shoulder", "Arm", "ForeArm", "Hand", "HandMiddle1", "HandIndex1", "HandPinky1")
TRUNK = ("Hips", "Spine", "Spine1", "Spine2")
NEEDED = TRUNK + ("Neck", "Head", "HeadTop_End") + tuple(side + word for side in SIDES for word in ARM + ("UpLeg", "Leg"))
TURNS = tuple(name for name in NEEDED if name != "HeadTop_End" and "Hand" not in name or name.endswith("Hand"))
UP, AHEAD = np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))

# ---- when a hand meets something, in hands: (from here on it does, from there on it does not)
NEAR = {"mouth": (1.6, 2.7), "chest": (0.72, 1.15), "thigh": (1.1, 1.9), "hands": (2.1, 3.1)}
# How far the hand is then from what it meets, in hands: the grip from the lips (a rim is there), the middle of the palm from the other palm with a thing between them and from the chest with its own thickness. Of what was more than
# that a small share (`LOOSE`) is left, so that a hand that moves there still moves.
HOLDS = {"mouth": 0.35, "chest": 0.34, "hands": 0.78}
LOOSE = 0.15
PASSES = 0.35                   # seconds: a hand that is before the chest for less only goes by
CUP = 2.0                       # and two palms with a cup between them, the fingers of one of them round it
GRIP = (0.3, 0.45)              # where a hand grips when nothing is known of its fingers: from the root of the forefinger so far back to the wrist, and out of the palm (hands)
BELOW = 0.15                    # the grip is so far (hands) under the line on which the lips meet, for the lower lip carries the rim
BESIDE, ROLLS = 5.0, 45.0       # degrees: a hand does not hold a cup from above. It is rolled round the cup, which is round, till the back of the hand is so far below level, but never farther than the second
BOUND = 0.6                     # seconds: a hand that is on the chest so soon before or after is bound for it, and not for the mouth it passes
TIPS = 40.0                     # degrees: no hand tips farther than this with the chest
# How far a palm must look towards other palm or thigh (the cosine), and to the chest, which a hand with a cup passes with its side: (not at all, wholly).
LOOKS, LAID = (0.2, 0.5), (0.55, 0.8)
# One that brings something to the mouth has its side to it. A palm that looks away from it (the same cosine) greets somebody: (not at all, wholly).
GREETS = (-0.65, -0.3)
# Where the front of the trunk is chest, as shares of the way from the shoulders (0) to the hips (-1): (nothing, all, all, nothing).
CHEST = (-0.34, -0.20, 0.06, 0.20)
# Hands that hang hold nothing: how high they are, in the same shares (hanging, lifted).
LIFTED = (-0.95, -0.75)
# A thigh to rest a hand on lies (how much of it goes up or down: all, nothing), and the hand is on top of it (nothing, all).
LIES, ON_TOP = (0.55, 0.80), (0.2, 0.6)
MIDDLE = 0.9                    # where the middle of the palm is on the way from the wrist to the root of the middle finger
# How far a wrist bends (nothing is touched up to here, no farther than this), degrees as `toon_limits` tells them; far enough inside of what it lets pass that `toon_free` leaves the hand where it is.
WRIST = {"down": (42, 55), "up": (42, 55), "thumb": (16, 22), "little": (28, 35)}
SWINGS, EACH = np.radians(np.arange(-50, 51, 5)), 20.0   # how far the elbow may swing about the line from the shoulder to the hand (degrees), and what a radian of it costs
DEEP = 1000.0                   # and an elbow in the body costs ten degrees a centimetre
ROUNDS = 6                      # hand and arm are found in turn, so many times
STRAIGHT = 0.985                # an arm does not reach farther than so much of its length
EASED = 0.10                    # seconds: over so long is evened what changes the arms
SAME = 1e-4                     # metres: a hand that would go less than this stays

# ---- a body of which nothing is known but the joints: a grown person of middle build, as shares of its own measures
EYES_TO_LIPS = (-0.95, 0.32)    # from the middle of the eyes down and ahead, in distances between the eyes
HEAD_TO_LIPS = (-0.08, 0.46)    # the same from the joint of the head, in heads (from that joint to the crown)
# How far the front stands before the joints of the shoulders, in the middle: (height as in `CHEST`, share of the way from the shoulders to the hips).
FRONT = ((-1.0, 0.34), (-0.6, 0.35), (-0.3, 0.33), (-0.1, 0.26), (0.0, 0.21), (0.12, 0.13), (0.25, 0.06))
AROUND = 1.35                   # and round the sides it goes back like an egg: half as broad as the trunk is, in halves of the way between the shoulders
# Where the front of a body is looked at: heights as in `CHEST`, and halves of the way between the shoulders.
HIGH, ACROSS = np.linspace(-1.0, 0.2, 13), np.linspace(0, 1.05, 8)
THIGH = (0.20, 0.135)           # how thick a thigh is at the hip and over the knee, in its own lengths


def unit(way):
    way = np.asarray(way, float)
    return way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-12)


def rising(value, nothing, whole):
    """From 0 at `nothing` to 1 at `whole`, without a corner."""
    share = np.clip((np.asarray(value, float) - nothing) / (whole - nothing), 0, 1)
    return share * share * (3 - 2 * share)


def turned(turns, way):
    """`way` (3, or n x 3) by each of `turns` (n x 3 x 3)."""
    return np.einsum("tij,tj->ti", turns, np.broadcast_to(way, (len(turns), 3)))


def seen(turns, way):
    """The same, back into the axes that were turned."""
    return np.einsum("tji,tj->ti", turns, np.broadcast_to(way, (len(turns), 3)))


def least(one, other):
    """The smallest turns (n x 3 x 3) that take the ways `one` to the ways `other`."""
    one, other = unit(one), unit(other)
    axis, along = np.cross(one, other), np.clip((one * other).sum(axis=1), -1, 1)
    cross = np.zeros((len(axis), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    cross = cross - np.swapaxes(cross, 1, 2)
    return np.eye(3) + cross + cross @ cross / np.maximum(1 + along, 1e-6)[:, None, None]


def way_of(turns):
    """The axis of each turn, as long as the turn is (radians); of those a hand makes with a chest, none is near half a round."""
    axis = np.stack([turns[:, 2, 1] - turns[:, 1, 2], turns[:, 0, 2] - turns[:, 2, 0], turns[:, 1, 0] - turns[:, 0, 1]], axis=1) / 2
    much = np.linalg.norm(axis, axis=1, keepdims=True)
    return axis * np.arctan2(much, (np.trace(turns, axis1=1, axis2=2)[:, None] - 1) / 2) / np.maximum(much, 1e-9)


def turn_of(way):
    """The turn round each axis."""
    much = np.linalg.norm(way, axis=1)
    x, y, z = (way / np.maximum(much, 1e-9)[:, None]).T
    cross = np.zeros((len(way), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2], cross[:, 1, 0], cross[:, 2, 0], cross[:, 2, 1] = -z, y, -x, z, -y, x
    return np.eye(3) + np.sin(much)[:, None, None] * cross + (1 - np.cos(much))[:, None, None] * cross @ cross


# ---- the measures of a body

def measured(joints, points, strong, teeth):
    """What `reached` wants to know of a body beyond its joints, from its skin or clothes at rest: `points` (n x 3), the bone each hangs on most (`strong`, by name) and the points of its `teeth`."""
    points, strong = np.asarray(points, float), np.asarray(strong, object)
    high = np.asarray(teeth, float)[:, 1].mean()
    lips = points[(np.abs(points[:, 0]) < 0.012) & (points[:, 1] < high) & (points[:, 1] > high - 0.02) & (strong == "Head")]
    out = {"mouth": lips[lips[:, 2].argmax()] * (0, 1, 1)} if len(lips) else {}
    body = Measures(joints)
    trunk = points[np.isin(strong, TRUNK + ("Neck", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm"))]
    aside, high = np.abs(trunk[:, 0]) / body.aside, (trunk[:, 1] - body.shoulder[1]) / body.tall
    ahead = (trunk[:, 2] - body.shoulder[2]) / body.tall
    front = np.full((len(HIGH), len(ACROSS)), np.nan)
    for row, at in enumerate(HIGH):
        for column, share in enumerate(ACROSS):
            near = ahead[(np.abs(high - at) < 0.05) & (np.abs(aside - share) < 0.15)]
            if len(near):
                front[row, column] = near.max()
    if np.isfinite(front).mean() > 0.6:
        # (Where nothing is, over the shoulders or beside a slim waist, it is as at the nearest place there is something.)
        rows, columns = np.nonzero(np.isfinite(front))
        for row, column in np.argwhere(np.isnan(front)):
            nearest = np.argmin((rows - row) ** 2 + (columns - column) ** 2)
            front[row, column] = front[rows[nearest], columns[nearest]]
        out["front"] = front
    out["hands"] = toon_held.hands_of(joints, points, strong)
    return out


class Measures:
    """The places and lengths of a body at rest that a hand is measured by."""

    def __init__(self, rest, marks=None):
        self.rest, marks = rest, marks or {}
        head, crown = rest["Head"], rest["HeadTop_End"]
        if "mouth" in marks:
            self.mouth = np.asarray(marks["mouth"], float)
        elif "LeftEye" in rest and "RightEye" in rest:
            eyes = (rest["LeftEye"] + rest["RightEye"]) / 2
            apart = np.linalg.norm(rest["LeftEye"] - rest["RightEye"])
            self.mouth = eyes + apart * (EYES_TO_LIPS[0] * UP + EYES_TO_LIPS[1] * AHEAD)
        else:
            self.mouth = head + np.linalg.norm(crown - head) * (HEAD_TO_LIPS[0] * UP + HEAD_TO_LIPS[1] * AHEAD)
        self.head = np.linalg.norm(crown - self.mouth)
        self.shoulder = (rest["LeftArm"] + rest["RightArm"]) / 2
        self.aside = np.linalg.norm(rest["LeftArm"] - rest["RightArm"]) / 2
        self.tall = max(self.shoulder[1] - (rest["LeftUpLeg"][1] + rest["RightUpLeg"][1]) / 2, 1e-6)
        self.front = marks.get("front")
        if self.front is None:
            self.front = (np.interp(HIGH, *np.transpose(FRONT))[:, None] + 0.25) * np.sqrt(1 - (ACROSS / AROUND) ** 2) - 0.25
        self.hand = np.mean([np.linalg.norm(rest[side + "HandMiddle1"] - rest[side + "Hand"]) for side in SIDES])
        # The way out of the palm. (Seen from it the index of a left hand is on the one side, of a right one on the other.)
        self.palm = {side: unit(-way * np.cross(rest[side + "HandIndex1"] - rest[side + "Hand"], rest[side + "HandPinky1"] - rest[side + "Hand"])) for side, way in SIDES.items()}

    def surface(self, across, high):
        """How far ahead of the shoulders the front of the trunk is: `across` in halves of the way between the shoulders, `high` as in `CHEST`."""
        row, column = (np.clip((value - at[0]) / (at[1] - at[0]), 0, len(at) - 1.001) for value, at in ((high, HIGH), (np.abs(across), ACROSS)))
        one, two = row.astype(int), column.astype(int)
        down, aside = row - one, column - two
        mixed = lambda first: self.front[first, two] * (1 - aside) + self.front[first, two + 1] * aside
        return self.tall * (mixed(one) * (1 - down) + mixed(one + 1) * down)

    def outwards(self, across, high):
        """The way straight out of the front there."""
        slope = lambda aside, up: (self.surface(across + aside, high + up) - self.surface(across - aside, high - up)) / 0.2
        return unit(np.column_stack([-slope(0.1, 0) / self.aside, -slope(0, 0.1) / self.tall, np.ones(len(high))]))


class Posed:
    """A body in every picture: where its joints and palms are. The places are counted from the hips."""

    def __init__(self, one, marks=None):
        self.of, self.rest, self.since = Measures(one.rest, marks), one.rest, one.since
        many = len(next(iter(one.since.values())))
        self.at = {"Hips": np.zeros((many, 3))}
        way = lambda above, below: self.at[above] + turned(self.since[above], self.rest[below] - self.rest[above])
        for above, below in zip(TRUNK + ("Neck", "Head"), TRUNK[1:] + ("Neck", "Head")):
            self.at[below] = way(above, below)
        for side in SIDES:
            for above, below in (("Spine2", side + "Shoulder"), (side + "Shoulder", side + "Arm"), (side + "Arm", side + "ForeArm"), (side + "ForeArm", side + "Hand"), ("Hips", side + "UpLeg"), (side + "UpLeg", side + "Leg")):
                self.at[below] = way(above, below)

    def grip(self, side):
        """The middle of the palm."""
        return self.at[side + "Hand"] + turned(self.since[side + "Hand"], self.middle(side))

    def middle(self, side):
        return MIDDLE * (self.rest[side + "HandMiddle1"] - self.rest[side + "Hand"])

    def looks(self, side):
        return turned(self.since[side + "Hand"], self.of.palm[side])

    def between(self, side):
        """The grip: the middle between the tips of thumb and forefinger."""
        tips = []
        for finger in ("Thumb", "Index"):
            last, at = side + "Hand", self.at[side + "Hand"]
            for name in (f"{side}Hand{finger}{number}" for number in (1, 2, 3, 4)):
                if name in self.rest and last in self.since:
                    last, at = name, at + turned(self.since[last], self.rest[name] - self.rest[last])
            if last[-1] not in "34":
                fore, back = self.rest[side + "HandIndex1"] - self.rest[side + "Hand"], self.rest[side + "HandMiddle1"] - self.rest[side + "Hand"]
                return self.at[side + "Hand"] + turned(self.since[side + "Hand"], fore - GRIP[0] * back) + GRIP[1] * self.of.hand * self.looks(side)
            tips.append(at)
        return (tips[0] + tips[1]) / 2


def distance(far, what):
    """How far (hands) a palm is to be from what it meets, that was `far` from it."""
    return HOLDS[what] + LOOSE * np.maximum(far - HOLDS[what], 0)


# ---- what a hand meets: each gives how much it does (0 to 1), how far the hand has to go for it, and how it turns with it (`way_of`)

def at_mouth(their, our, side):
    turn, mine = their.since["Head"], our.since["Head"]
    there = seen(turn, their.between(side) - their.at["Head"]) - (their.of.mouth - their.rest["Head"])
    hands = there / their.of.hand
    far = np.linalg.norm(hands, axis=1)
    # Before the face: the grip at the lips, on the side it came from. Beside it or behind (a hand on the ear, in the hair) the same place of the head.
    hold = distance(far, "mouth")
    flat = hands[:, :2] * (hold / np.maximum(far, hold))[:, None]
    ahead = np.sqrt(np.maximum(hold ** 2 - (flat ** 2).sum(axis=1), 0.2 ** 2))
    before = rising(hands[:, 2], -0.8, -0.2)[:, None]
    place = before * np.column_stack([flat[:, 0], flat[:, 1] - BELOW, ahead]) * our.of.hand + (1 - before) * there * our.of.head / their.of.head
    # The palm looks along the thing it holds from beside: what looks down on it is rolled round it (round the way out of the face).
    looks = seen(turn, their.looks(side))
    beside, down = np.hypot(looks[:, 0], looks[:, 1]), -looks[:, 1]
    above = np.degrees(np.arctan2(down, np.maximum(-SIDES[side] * looks[:, 0], 0.15)))
    roll = np.radians(np.clip(above + BESIDE, 0, ROLLS)) * rising(beside, 0.3, 0.6) * before[:, 0]
    # (Told from the middle of the palm: from a grip that is at the lips there is no way to them.)
    palm = seen(turn, their.grip(side) - their.at["Head"]) - (their.of.mouth - their.rest["Head"])
    much = (1 - rising(far, *NEAR["mouth"])) * rising(-(looks * unit(palm)).sum(axis=1), *GREETS)
    go = our.at["Head"] + turned(mine, our.of.mouth - our.rest["Head"] + place) - our.between(side)
    return much, go, turned(mine, AHEAD) * (-SIDES[side] * roll)[:, None]


def at_chest(their, our, side):
    turn, mine = their.since["Spine2"], our.since["Spine2"]
    of, to = their.of, our.of
    there = seen(turn, their.grip(side) - their.at["Spine2"]) + their.rest["Spine2"] - of.shoulder
    across, high = there[:, 0] / of.aside, there[:, 1] / of.tall
    out, out_ = of.outwards(across, high), to.outwards(across, high)
    # (Straight off the front, not ahead: the upper chest slopes.)
    gap = (there[:, 2] - of.surface(across, high)) * out[:, 2] / of.hand
    much = (1 - rising(gap, *NEAR["chest"])) * rising(-(seen(turn, their.looks(side)) * out).sum(axis=1), *LAID) * rising(high, *CHEST[:2]) * (1 - rising(high, *CHEST[2:])) * (1 - rising(np.abs(across), 0.9, 1.2))
    place = to.shoulder + np.column_stack([across * to.aside, high * to.tall, to.surface(across, high)]) + out_ * (distance(gap, "chest") * to.hand)[:, None]
    return much, our.at["Spine2"] + turned(mine, place - our.rest["Spine2"]) - our.grip(side), way_of(mine @ least(out, out_) @ np.swapaxes(turn, 1, 2))


def on_a_thigh(their, side):
    """How much a hand rests on a thigh of who sits. It is not brought there: `toon_seat` does that, once somebody is seated. But it holds nothing with the other one."""
    found = np.zeros(len(their.at["Hips"]))
    for leg in SIDES:
        first = their.at[leg + "UpLeg"]
        whole = their.at[leg + "Leg"] - first
        long = np.linalg.norm(whole, axis=1)
        off = their.grip(side) - first
        along = (off * whole).sum(axis=1) / long ** 2
        away = off - along[:, None] * whole
        out = unit(away)
        gap = (np.linalg.norm(away, axis=1) - np.interp(along, (0, 1), THIGH) * long) / their.of.hand
        much = (1 - rising(gap, *NEAR["thigh"])) * rising(-(their.looks(side) * out).sum(axis=1), *LOOKS) * (1 - rising(np.abs(unit(whole)[:, 1]), *LIES)) * rising(out[:, 1], *ON_TOP)
        found = np.maximum(found, much * rising(along, -0.1, 0.15) * (1 - rising(along, 1.0, 1.25)))
    return found


def of_two(their, our):
    """How much the two palms hold one thing, and the way from the right one to the left as it is to be."""
    way = their.grip("Left") - their.grip("Right")
    far = np.linalg.norm(way, axis=1) / their.of.hand
    much = 1 - rising(far, *NEAR["hands"])
    for side, sign in SIDES.items():
        high = (their.grip(side) - their.at["Spine2"])[:, 1] + their.rest["Spine2"][1] - their.of.shoulder[1]
        much = much * rising(-sign * (their.looks(side) * unit(way)).sum(axis=1), *LOOKS) * rising(high / their.of.tall, *LIFTED)
    return much, unit(way) * (distance(far, "hands") * our.of.hand)[:, None]


# ---- the arms

def eased(rows, step, round_):
    """Evened over `EASED` seconds; a clip that goes round goes on at its other end."""
    wide = EASED / max(step, 1e-6)
    reach = min(int(np.ceil(3 * wide)), len(rows) - 1)
    if reach < 1:
        return rows
    share = np.exp(-0.5 * (np.arange(-reach, reach + 1) / wide) ** 2)
    if round_:
        long = np.concatenate([rows[-reach - 1:-1], rows, rows[1:reach + 1]])
    else:
        long = np.concatenate([np.repeat(rows[:1], reach, axis=0), rows, np.repeat(rows[-1:], reach, axis=0)])
    return np.stack([np.convolve(long[:, axis], share / share.sum(), "valid") for axis in range(rows.shape[1])], axis=1)


def bound(much, step, round_):
    """How much a hand comes to the chest within `BOUND` seconds, or comes from there."""
    far = min(int(round(BOUND / step)), len(much) - 1)
    long = np.concatenate([much[-far - 1:-1], much, much[1:far + 1]] if round_ and far else [np.full(far, much[0]), much, np.full(far, much[-1])])
    return eased(rising(np.lib.stride_tricks.sliding_window_view(long, 2 * far + 1).max(axis=1), 0.5, 0.9)[:, None], step, round_)[:, 0]


def solved(our, side, go, swing=0.0):
    """The turns of upper arm and forearm that take the wrist `go` (n x 3) farther. The elbow turns along with the way from the shoulder to the wrist, and `swing` (radians) about it."""
    arm, fore, hand = (our.at[side + word] for word in ("Arm", "ForeArm", "Hand"))
    upper, lower = (np.linalg.norm(our.rest[side + below] - our.rest[side + above]) for above, below in (("Arm", "ForeArm"), ("ForeArm", "Hand")))
    was, now = hand - arm, hand + go - arm
    far = np.linalg.norm(now, axis=1)
    # (An arm that was straighter than that already may stay so.)
    most = np.maximum(STRAIGHT * (upper + lower), np.linalg.norm(was, axis=1))
    far = np.clip(far, abs(upper - lower) + 0.02 * (upper + lower), most)
    way, carried = unit(now), least(was, now)
    # Where an arm is straight its elbow tells no side: there the back of the upper arm does.
    aside = fore - arm + 0.03 * upper * turned(our.since[side + "Arm"], -AHEAD)
    aside = turned(carried, aside)
    aside = unit(aside - (aside * way).sum(axis=1, keepdims=True) * way)
    swing = np.broadcast_to(swing, len(way))[:, None]
    aside = np.cos(swing) * aside + np.sin(swing) * np.cross(way, aside)
    along = (upper ** 2 + far ** 2 - lower ** 2) / (2 * far)
    elbow = arm + along[:, None] * way + np.sqrt(np.maximum(upper ** 2 - along ** 2, 0))[:, None] * aside
    first = least(fore - arm, elbow - arm) @ our.since[side + "Arm"]
    second = least(hand - fore, arm + far[:, None] * way - elbow) @ our.since[side + "ForeArm"]
    return first, second


def bent(our, side, fore, hand):
    """How a wrist is bent, as `toon_limits` tells it: [(towards the palm, towards the thumb)], degrees from a hand that goes straight on from the forearm, and the axes they are told in (n x 3 x 3; columns:
    the forearm, palm, thumb). It bends from a forearm that has turned already, so the axes turn along with the twist."""
    along, on = unit(our.rest[side + "HandMiddle1"] - our.rest[side + "Hand"]), unit(our.rest[side + "Hand"] - our.rest[side + "ForeArm"])
    palm = our.of.palm[side] - (our.of.palm[side] @ on) * on
    thumb = np.cross(on, unit(palm))
    thumb = thumb * np.sign(thumb @ (our.rest[side + "HandIndex1"] - our.rest[side + "HandPinky1"]))
    turns = np.swapaxes(fore, 1, 2) @ hand
    straight = turns @ least(along[None], on[None])[0].T
    # The part of a turn that goes round an axis, of the quaternion that tells it.
    round_ = np.stack([straight[:, 2, 1] - straight[:, 1, 2], straight[:, 0, 2] - straight[:, 2, 0], straight[:, 1, 0] - straight[:, 0, 1]], axis=1) @ on
    twist = 2 * np.arctan2(round_, 1 + np.trace(straight, axis1=1, axis2=2))
    axes = turn_of(twist[:, None] * on) @ np.column_stack([on, unit(palm), thumb])
    ahead, one, two = seen(axes, turned(turns, along)).T
    flat = np.hypot(one, two)
    far = np.degrees(np.arctan2(flat, ahead)) / np.maximum(flat, 1e-9)
    return np.column_stack([one * far, two * far]), axes


def in_range(now, was, much):
    """The same two numbers pressed into `WRIST`. Where they `was` farther than that anyway they may stay so, the less the more (`much`, 0 to 1) the arm is changed."""
    out = []
    for column, (more, less) in enumerate((("down", "up"), ("thumb", "little"))):
        value = now[:, column]
        for sign, name in ((1, more), (-1, less)):
            first, last = WRIST[name]
            had = np.maximum(sign * was[:, column], 0)
            from_ = np.maximum(first, had + much * (np.minimum(had, last) - had))
            room = np.maximum(last - from_, 1.0)
            over = np.maximum(sign * value - from_, 0)
            value = np.where(over > 0, sign * (from_ + room * (1 - np.exp(-over / room))), value)
        out.append(value)
    return np.column_stack(out)


def within(our, side, upper):
    """How deep (metres) the elbow is behind the front of the body, for turns of the upper arm that are tried."""
    elbow = our.at[side + "Arm"] + turned(upper, our.rest[side + "ForeArm"] - our.rest[side + "Arm"])
    there = seen(our.since["Spine2"], elbow - our.at["Spine2"]) + our.rest["Spine2"] - our.of.shoulder
    across, high = there[:, 0] / our.of.aside, there[:, 1] / our.of.tall
    return np.maximum(our.of.surface(across, high) + 0.4 * our.of.hand - there[:, 2], 0) * (1 - rising(np.abs(across), 0.75, 1.05)) * (1 - rising(high, 0, 0.2))


def arm_of(our, side, palm, tip, point):
    """Upper arm, forearm and hand (their turns) with a `point` of the hand (n x 3) `palm` (n x 3) farther and the hand tipped by `tip`, as far as a wrist can."""
    fore, was = our.since[side + "ForeArm"], our.since[side + "Hand"]
    middle = seen(was, point - our.at[side + "Hand"])
    laid = bent(our, side, fore, was)[0]
    wanted, much = tip @ was, rising(np.linalg.norm(palm, axis=1), 0, 0.04)
    # The swing of the elbow that spares the wrist: the mean of all of them, those that spare it most counting by far the most, so that it never jumps from one to another.
    wrist = palm - turned(wanted, middle) + turned(was, middle)
    cost = []
    for swing in SWINGS:
        upper, lower = solved(our, side, wrist, swing)
        now = bent(our, side, lower, wanted)[0]
        cost.append((np.abs(now - in_range(now, laid, much)) ** 2).sum(axis=1) + (EACH * swing) ** 2 + (DEEP * within(our, side, upper)) ** 2)
    share = np.exp(-(np.array(cost) - np.min(cost, axis=0)) / 30.0)
    swing = (share * SWINGS[:, None]).sum(axis=0) / share.sum(axis=0) * much
    hand, along = wanted, unit(our.rest[side + "HandMiddle1"] - our.rest[side + "Hand"])
    for _ in range(ROUNDS):
        first, second = solved(our, side, palm - turned(hand, middle) + turned(was, middle), swing)
        now, axes = bent(our, side, second, wanted)
        kept = np.radians(in_range(now, laid, much))
        far = np.linalg.norm(kept, axis=1)
        way = turned(axes, np.column_stack([np.cos(far), kept * np.sinc(far / np.pi)[:, None]]))
        hand = least(turned(wanted, along), turned(second, way)) @ wanted
    return first, second, hand


def reached(theirs, ours, marks=None, step=1 / 24, their_marks=None):
    """The turns of the arms of `ours` (see above) with every hand where it belongs; `step`: seconds from one picture to the next. Only what changes is given, and the hand and its fingers with it."""
    if not theirs.rest or any(name not in one.rest for one in (theirs, ours) for name in NEEDED) or any(name not in one.since for one in (theirs, ours) for name in TURNS):
        return {}
    their, our = Posed(theirs, their_marks), Posed(ours, marks)
    was = {side: our.grip(side) for side in SIDES}
    round_ = max(np.linalg.norm(their.grip(side)[0] - their.grip(side)[-1]) for side in SIDES) < 0.5 * their.of.hand
    go, tips, points, held, rests, cups, laid = {}, {}, {}, {}, 0.0, {}, {}
    hands = (marks or {}).get("hands") or toon_held.hands_of(ours.rest)
    for side in SIDES:
        chest, down, tip = at_chest(their, our, side)
        lips, up, roll = at_mouth(their, our, side)
        # (With the head bowed a hand on the chest is near the mouth as well, and on its way there nearer still: what it goes to is what it meets.)
        lips = lips * (1 - bound(chest, step, round_)) * (1 - chest)
        laid[side], cups[side] = chest, toon_held.drinking(their, side, lips, step, round_)
        tips[side] = tip * (chest * np.minimum(1, np.radians(TIPS) / np.maximum(np.linalg.norm(tip, axis=1), 1e-9)))[:, None] + lips[:, None] * roll
        go[side] = chest[:, None] * down + lips[:, None] * up
        points[side] = was[side] + eased(lips[:, None], step, round_) * (our.between(side) - was[side])
        rests = np.maximum(rests, on_a_thigh(their, side))
        held[side] = np.clip(chest + lips, 0, 1)
    both, way = of_two(their, our)
    both = both * (1 - rests)
    typed = toon_held.phoning(their, both, step, round_)
    holds = next((side for side in SIDES if cups[side]), None) if typed is None else None
    out = {} if typed is None else toon_held.phone_in(their, our, typed, hands, step, round_)
    if holds:
        # A hand with a cup in it is led by the cup alone, and the other one, when it comes to it, by that one: it is on the other side of the cup.
        out = toon_held.cup_in(their, our, holds, *cups[holds], hands, step, round_)
        there = Posed(SimpleNamespace(rest=ours.rest, since={**ours.since, **out}), marks).grip(holds)
        side, sign = ("Right", -1.0) if holds == "Left" else ("Left", 1.0)
        go[side] = go[side] + both[:, None] * (there + sign * unit(way) * CUP * our.of.hand - was[side] - go[side])
        both = np.zeros(len(both))
    more = both[:, None] * (way - (was["Left"] + go["Left"] - was["Right"] - go["Right"]))
    # The one that is held by nothing else goes the farther.
    free = {side: 1.05 - held[side] for side in SIDES}
    for side, sign in SIDES.items():
        go[side] = go[side] + sign * more * (free[side] / (free["Left"] + free["Right"]))[:, None]
    for side in SIDES if typed is None else ():
        if side == holds:
            continue
        for rows in toon_held.stretches(laid[side] > 0.05, round_):
            if (laid[side][rows] > 0.5).sum() * step < PASSES:       # (one that only goes by does not lie down)
                laid[side][rows] = 0
        if laid[side].max() > 0.6:
            across, high, _ = toon_held.seen_from_chest(their, their.grip(side))
            out |= toon_held.flat_on(their, our, side, eased(rising(laid[side], 0.3, 0.85)[:, None], step, round_)[:, 0], across, high, HOLDS["chest"] * our.of.hand, hands, step, round_)
            continue
        if np.abs(go[side]).max() < SAME:
            continue
        tip = turn_of(eased(tips[side], step, round_))
        out[side + "Arm"], out[side + "ForeArm"], hand = arm_of(our, side, eased(go[side], step, round_), tip, points[side])
        tip = hand @ np.swapaxes(our.since[side + "Hand"], 1, 2)
        out |= {bone: tip @ turns for bone, turns in our.since.items() if bone.startswith(side + "Hand")}
    return out


def relation(one, marks=None):
    """For who measures: {side: {"mouth", "chest", "hands": metres in every picture}} of a body, from the middle of the palm to the lips, to the front of the chest, to the other palm; "grip": from the grip to the lips,
    and "above": how much higher than the lips the palm is, in the axes of the head."""
    body, out = Posed(one, marks), {}
    for side, other in zip(SIDES, tuple(SIDES)[::-1]):
        there = seen(body.since["Spine2"], body.grip(side) - body.at["Spine2"]) + body.rest["Spine2"] - body.of.shoulder
        palm, grip = (seen(body.since["Head"], point - body.at["Head"]) - body.of.mouth + body.rest["Head"] for point in (body.grip(side), body.between(side)))
        out[side] = {"mouth": np.linalg.norm(palm, axis=1), "grip": np.linalg.norm(grip, axis=1), "above": palm[:, 1],
                     "chest": there[:, 2] - body.of.surface(there[:, 0] / body.of.aside, there[:, 1] / body.of.tall), "height": there[:, 1] / body.of.tall,
                     "hands": np.linalg.norm(body.grip(side) - body.grip(other), axis=1)}
    return out
