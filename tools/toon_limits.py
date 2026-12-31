"""No joint goes where a person's cannot (numpy and scipy).

    from toon_limits import repaired, measured
    clip, told = repaired(worn, clip, name)     # the very same movement when every joint was within its range
    measured(worn.body, clip)                   # {bone: degrees beyond the end of its range, at the worst picture}

or  python tools/toon_limits.py BODY.glb CLIPS.json OUT.json [names]

A clip is {"times", "turns": {bone: [[x, y, z, w]]}, "hips"} in the axes of the GLB (y up, the face to +z, the person's left at +x); it keeps its own times, and a turn that was right keeps its very numbers.

How a joint is told: the turn it has made since the body rests is a TWIST round its own bone and a SWING of that bone. The swing has a range to each of four ways, joined to an egg (elbow, knee: a hinge, with
a range along it and a small one across), the twist one to each side. Each range is two numbers: up to the first nothing is touched, from there on a turn is pressed together, more and more, and never
gets past the second. So a limb that swings past the edge slows down there and does not strike a wall: no jolt where a movement touches it (`pressed`).

What was taken from a joint is given to those that can take it, so that the movement still arrives where it was going:
    trunk, neck, head   what one of them cannot do the others do, as far as they can (`shared`); and a neck does not go one way while the head goes the other (`straightened`)
    elbow, knee         a forearm that bends sideways is really an upper arm that is turned wrongly: that one turns, and hand and forearm stay where they are (`hinged`)
    forearm             a hand turned farther than a forearm can turn lifts or lowers the elbow, as people do; the skin takes the turn in two halves, by the helper of the wrist (`helped`)
    shoulder, hip       hand and foot are brought back to their place with what elbow and knee have left (`brought_back`)

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from toon_moves import unit  # noqa: E402

SIDES = {"Left": 1.0, "Right": -1.0}
FINGERS = ("Index", "Middle", "Ring", "Pinky")
FRONT, UP = np.array((0.0, 0.0, 1.0)), np.array((0.0, 1.0, 0.0))
SAME = 1e-5  # radians: a turn that is this near to what it was is what it was

# The ranges, in degrees: (nothing is touched up to here, nobody gets past this). The first is what the books on the measuring of joints give for healthy grown people, in round figures (the lists of the American
# Academy of Orthopaedic Surgeons: elbow 0 to 150, forearm 80 each way, wrist 80 down and 70 up, 20 to the thumb and 30 to the little finger, hip 120 forward and 20 back, 45 out, 45 round, knee 0 to 135,
# ankle 20 up and 50 down, neck 45 to front, back and side and 60 round, trunk 80 forward, 25 back, 35 to the side and 45 round); the second what dancers and the hand of somebody else can still get out of
# the joint, some 10 to 20 more. Our skeleton has one bone where a body has several joints: the shoulder blade moves with the arm, so a shoulder goes farther than its ball alone; trunk (three bones) and
# neck (two) have each their part of the whole, and a little more, for they never all bend alike. Resting is the middle, but for shoulder and hip (`AIMS`).
RANGES = {
    # bone: ahead, back (or: up, down), out, in, and the twist to the inside and the outside
    "Spine": dict(ahead=(32, 45), back=(16, 24), out=(16, 24), inward=(16, 24), twist=((22, 30), (22, 30))),
    "Neck": dict(ahead=(30, 42), back=(28, 38), out=(26, 36), inward=(26, 36), twist=((40, 52), (40, 52))),
    "Head": dict(ahead=(30, 42), back=(28, 38), out=(26, 36), inward=(26, 36), twist=((40, 52), (40, 52))),
    # The collar bone: 40 up, 10 down, 25 ahead and back; its own roll is what tips the shoulder blade.
    "Shoulder": dict(ahead=(25, 38), back=(25, 38), up=(35, 48), down=(12, 22), twist=((35, 50), (35, 50))),
    # From an arm held out before the body and a little to the side: up till it stands beside the head, down and on behind the hip, in across the chest, out till it lies straight to the side and a little behind.
    # Twist: with the elbow bent, from the hand behind the back (to the inside) to the forearm thrown back (to the outside), counted from a forearm that points across the chest.
    "Arm": dict(up=(105, 125), down=(125, 142), out=(78, 96), inward=(80, 96), twist=((72, 95), (125, 145))),
    # Hinges: how far they bend, how far they go over straight, and across.
    "ForeArm": dict(bend=(145, 155), over=(4, 10), across=(10, 18), twist=((80, 95), (80, 95))),
    "Leg": dict(bend=(140, 155), over=(4, 10), across=(10, 18), twist=((25, 40), (25, 40))),
    # Palm wards (down), to the back of the hand (up), to the thumb and to the little finger. Its twist is that of the forearm, from the hand that has its thumb up: to the palm that looks down (`inside`) and up.
    "Hand": dict(down=(70, 82), up=(65, 78), thumb=(22, 32), little=(35, 45), twist=((80, 95), (85, 100))),
    # From a thigh that is lifted 40 degrees ahead: 120 ahead and 20 back of hanging.
    "UpLeg": dict(ahead=(82, 98), back=(62, 75), out=(50, 72), inward=(32, 45), twist=((45, 62), (50, 68))),
    "Foot": dict(up=(28, 38), down=(50, 65), out=(25, 38), inward=(25, 38), twist=((28, 40), (28, 40))),
    "ToeBase": dict(up=(60, 75), down=(35, 48), out=(10, 18), inward=(10, 18), twist=((10, 18), (10, 18))),
    # Fingers rest a little bent: the knuckle goes 90 to the palm and 30 back, the middle joint 100, the last 80; only the knuckle goes to the sides.
    "Finger1": dict(down=(85, 98), up=(38, 52), out=(22, 32), inward=(22, 32), twist=((20, 32), (20, 32))),
    "Finger2": dict(down=(100, 115), up=(25, 38), out=(10, 18), inward=(10, 18), twist=((15, 25), (15, 25))),
    "Finger3": dict(down=(80, 92), up=(30, 42), out=(10, 18), inward=(10, 18), twist=((15, 25), (15, 25))),
    "Thumb1": dict(down=(52, 66), up=(52, 66), out=(52, 66), inward=(52, 66), twist=((45, 65), (45, 65))),
    "Thumb2": dict(down=(60, 72), up=(40, 55), out=(40, 55), inward=(40, 55), twist=((30, 45), (30, 45))),
    "Thumb3": dict(down=(80, 92), up=(45, 58), out=(60, 75), inward=(60, 75), twist=((25, 38), (25, 38))),
}
# Where the bone points in the middle of its range, seen from who has it: [out, up, ahead]. Counted from there the far ends are the same distance away, and no way of telling a turn breaks down inside the range.
AIMS = {"Arm": (0.6, -0.1, 0.8), "UpLeg": (0.12, -0.77, 0.64)}
HELPERS = (("Shoulder", "Arm", "ShoulderHelper"), ("Arm", "ForeArm", "ElbowHelper"), ("ForeArm", "Hand", "WristHelper"))
TRUNK, NECK = ("Spine", "Spine1", "Spine2"), ("Neck", "Head")
AGAIN = 0.7       # a turn that was pressed before is let alone up to here between its two numbers
ROUNDS = 4        # how often the joints of a limb are gone through while its hand or foot is brought back
BACK = np.radians(12), np.radians(24)  # the turn that brings a hand or foot back, each time: the same up to the first, never more than the second
TURNS_OVER = np.radians(150)  # a turn past this one is about as near to its far side as to this
UNDER, ROUND_IT = np.radians((14, 28)), 0.10  # an elbow that comes bent backwards is bent forwards instead. Between the two it stays so far from straight (more when it goes quickly), for so many seconds about it
LEAP = 7  # so many pictures past an end by some angle are as bad as one leap by that angle
EVEN, EVENED = 0.06, 3  # seconds over which a change is made even, and how often that and the ranges take turns
# How much (degrees) neck and head may bend against each other, as `straightened` counts it: nothing is touched up to the first, and little is left past the second. With what of the rest both are turned back. And a hand whose
# wrist is so near (m) to the face goes with it, all the way and not at all.
AGAINST, TURNED_BACK, AT_FACE = (1, 2), 1.4, (0.20, 0.34)
SWIVEL = 35.0     # so far (degrees) an elbow is lifted or lowered for the sake of the forearm


def pressed(x, free, end):
    """A turn as far as its joint lets it: the same up to `free`, then ever less more, never past `end` (all above nought). Without a corner, and without a corner in how fast it goes."""
    free, end = np.asarray(free, float), np.asarray(end, float)
    room = np.maximum(end - free, 1e-9)
    return np.where(x > free, free + room * np.tanh((x - free) / room), x)


def both(x, low, high):
    """The same for a number that has a range to each side of nought: `low` is (free, end) below it."""
    return np.where(x < 0, -pressed(-x, *low), pressed(x, *high))


def over_the_top(angle, begins=TURNS_OVER):
    """The share that is left of a turn of so many radians to either side: all of it, but nothing at half a round, where left is right."""
    return np.clip((np.pi - np.abs(angle)) / (np.pi - begins), 0, 1)


def about(axis, angle):
    """Turns (n x 3 x 3) round one axis or a row of them, by radians."""
    return Rotation.from_rotvec(np.broadcast_to(axis, (len(angle), 3)) * np.asarray(angle, float)[:, None]).as_matrix()


def least(a, b):
    """The smallest turns that bring the ways `a` to the ways `b` (n x 3 each)."""
    axis = np.cross(a, b)
    size = np.linalg.norm(axis, axis=1)
    return Rotation.from_rotvec(axis / np.maximum(size, 1e-12)[:, None] * np.arctan2(size, (a * b).sum(axis=1))[:, None]).as_matrix()


def turned_round(turns, axis):
    """How far (radians) turns go round an axis, the rest of them left aside."""
    q = Rotation.from_matrix(turns).as_quat()
    return (2 * np.arctan2(q[:, :3] @ axis, q[:, 3]) + np.pi) % (2 * np.pi) - np.pi


def size_of(turns):
    return np.arccos(np.clip((np.trace(turns, axis1=1, axis2=2) - 1) / 2, -1, 1))


swapped = lambda turns: np.swapaxes(turns, -1, -2)


class Joint:
    """One joint of a body: its range, and the way from a turn to the numbers the range is told in and back. A turn is `D` (n x 3 x 3): what the bone has turned against the one above it since the body rests, in the axes
    of the body."""

    def __init__(self, body, bone, kind, end, side=1.0):
        self.bone, self.kind, self.row, self.above = bone, kind, body.of[bone], body.parent[body.of[bone]]
        self.hinge, self.range = kind in ("ForeArm", "Leg"), RANGES[kind]
        self.along = unit(end - body.at(bone))
        out = np.array((side, 0.0, 0.0))
        self.rest = 0.0  # what the twist is counted from
        if self.hinge:
            # Straight is the bone above gone on; it bends to where it is bent already as the body rests, and where that is next to nothing an elbow to the front and a knee to the back.
            self.middle = unit(body.at(bone) - body.place[self.above])
            way = self.along - (self.along @ self.middle) * self.middle
            first = way if np.linalg.norm(way) > 0.17 and kind == "ForeArm" else FRONT if kind == "ForeArm" else -FRONT
        elif kind == "Hand":
            self.middle = unit(body.at(bone) - body.place[self.above])
            first = body.hand[bone.removesuffix("Hand")][:, 1]                    # the way the palm looks
        elif kind in AIMS:
            self.middle, first = unit(np.array(AIMS[kind]) * (side, 1, 1)), UP if kind == "Arm" else FRONT
        else:
            self.middle = self.along
            first = body.hand[bone[:bone.index("Hand")]][:, 1] if kind[-1] in "123" and kind != "Spine" else FRONT if kind in ("Spine", "Neck", "Head", "Shoulder") else UP
        if kind == "Shoulder":
            out = UP
        elif kind == "Hand":
            out = body.at(f"{bone}Index1") - body.at(f"{bone}Pinky1")             # the side of the thumb
        elif kind[-1] in "123" and kind[:5] != "Spine":
            out = np.cross(self.middle, first)
        self.first = unit(first - (first @ self.middle) * self.middle)
        out = out - (out @ self.middle) * self.middle
        self.second = unit(out - (out @ self.first) * self.first)
        self.to_middle = least(self.along[None], self.middle[None])[0]
        # A twist to the inside is one below nought on both sides of the body: round a bone that points away from the trunk that is against the clock on the right.
        self.sign = -side
        if kind == "Hand":
            # From the hand with its thumb up, elbow bent: its palm looks along the hinge of the elbow, to the inside. That of the resting hand tells how far it is from there.
            elbow = body.at(bone) - body.place[self.above], body.place[self.above] - body.place[body.parent[self.above]]
            crease = elbow[0] - (elbow[0] @ unit(elbow[1])) * unit(elbow[1])
            crease = crease if np.linalg.norm(unit(elbow[0]) - unit(elbow[1])) > 0.17 else FRONT
            hinge = np.cross(elbow[1], crease)
            inside = unit(hinge - (hinge @ self.middle) * self.middle)
            inside = inside if inside[0] * side < 0 else -inside
            self.rest = np.arctan2(np.cross(inside, self.first) @ self.middle, inside @ self.first)
        elif kind == "Arm":
            # From the forearm that points across the chest: where the elbow bends to, brought to the middle of the range the shortest way.
            bends = Joint(body, bone.replace("Arm", "ForeArm"), "ForeArm", body.at(bone.replace("Arm", "Hand")), side).first
            bends, across = self.to_middle @ bends, -self.second
            self.rest = np.arctan2(np.cross(across, bends) @ self.middle, across @ bends)
        elif kind == "UpLeg":
            # From the leg that hangs straight, brought to the middle the shortest way.
            knee = Joint(body, bone.replace("UpLeg", "Leg"), "Leg", body.at(bone.replace("UpLeg", "Foot")), side).first
            hung = least(-UP[None], self.middle[None])[0] @ -FRONT
            knee = self.to_middle @ knee
            self.rest = np.arctan2(np.cross(hung, knee) @ self.middle, hung @ knee)

    def told(self, D):
        """The numbers (radians) of turns: along the first way, along the second, and the twist."""
        A = D @ self.to_middle.T
        twist = turned_round(A, self.middle)
        way = D @ self.along
        if self.kind == "Hand":  # it bends from a forearm that has turned already
            way = np.einsum("tji,tj->ti", about(self.middle, twist), way)
        straight, one, two = way @ self.middle, way @ self.first, way @ self.second
        if self.hinge:
            x, y = np.arctan2(one, straight), np.arcsin(np.clip(two, -1, 1))
        else:
            flat = np.hypot(one, two)
            far = np.arctan2(flat, straight) / np.maximum(flat, 1e-12)
            x, y = one * far, two * far
        return x, y, twist

    def made(self, x, y, twist):
        """The turns those numbers tell."""
        if self.hinge:
            way = (np.cos(y) * np.cos(x))[:, None] * self.middle + (np.cos(y) * np.sin(x))[:, None] * self.first + np.sin(y)[:, None] * self.second
        else:
            far = np.hypot(x, y)
            share = np.where(far > 1e-9, np.sin(far) / np.maximum(far, 1e-9), 1.0)
            way = np.cos(far)[:, None] * self.middle + (x * share)[:, None] * self.first + (y * share)[:, None] * self.second
        swing, twisted = least(np.broadcast_to(self.middle, way.shape), way), about(self.middle, twist)
        return (twisted @ swing if self.kind == "Hand" else swing @ twisted) @ self.to_middle

    def limits(self, again=False):
        """((below, above) along the first way, the same along the second, the same for the twist), each a pair in radians. `again`: for a turn that has been pressed
        once, so that it is not pressed a little more every time somebody looks: there the first number lies nearer to the second."""
        r = self.range
        names = {"ForeArm": ("over", "bend", "across", "across"), "Leg": ("over", "bend", "across", "across"), "Arm": ("down", "up", "inward", "out"), "Hand": ("up", "down", "little", "thumb"),
                 "Shoulder": ("back", "ahead", "down", "up")}.get(self.kind) or (("down", "up", "inward", "out") if "up" in r and self.kind[-1] not in "123" else ("up", "down", "inward", "out") if "down" in r else ("back", "ahead", "inward", "out"))
        edge = lambda pair: np.radians((pair[0] + again * AGAIN * (pair[1] - pair[0]), pair[1]))
        lim = [edge(r[name]) for name in names]
        return (lim[0], lim[1]), (lim[2], lim[3]), tuple(edge(pair) for pair in r["twist"])

    def held(self, x, y, twist, more=0.0, again=False):
        """The numbers as far as the joint goes. `more`: a twist that is there besides (the forearm's own, for the hand)."""
        first, second, _ = self.limits(again)
        if self.hinge:
            # (Across `hinged` has pressed it before.)
            folded = np.clip((-x - np.pi * 2 / 3) / (np.pi / 3), 0, 1)  # so far bent backwards that it is bent forwards all the way
            x, y = both(x, *first) * (1 - folded) + first[1][1] * folded, both(y, *self.limits(True)[1])
        else:
            # An egg: so many times its edge is the bone away from the middle. What is pressed is that number, so the way it leans to stays.
            low = [np.where(v < 0, pair[0][0], pair[1][0]) for v, pair in ((x, first), (y, second))]
            top = [np.where(v < 0, pair[0][1], pair[1][1]) for v, pair in ((x, first), (y, second))]
            far = np.hypot(x / low[0], y / low[1])
            end = np.hypot(x, y) / np.maximum(np.hypot(x / top[0], y / top[1]), 1e-12) * far / np.maximum(np.hypot(x, y), 1e-12)  # how many times the first edge the second one is, that way
            share = pressed(far, 1.0, np.maximum(end, 1.0 + 1e-6)) / np.maximum(far, 1e-12)
            share = share * over_the_top(np.hypot(x, y))
            x, y = np.where(far > 1, x * share, x), np.where(far > 1, y * share, y)
        return x, y, self.untwisted(twist, more, again)

    def turned(self, twist, more=0.0):
        """The twist as the range counts it: from the joint's middle, inwards below nought."""
        return self.sign * ((twist + more + self.rest + np.pi) % (2 * np.pi) - np.pi)

    def side(self, now, low, high):
        """The same twists (n, one after the other in time), each counted from the side it comes from: a joint that is turned past half a round and back again is held at the one end all the while and
        does not leap to the other one. Which side that is, is the way through all pictures on which it is least past its ends and leaps least."""
        if np.abs(now).max() < TURNS_OVER:
            return now
        every = now[:, None] + 2 * np.pi * np.array((-1, 0, 1))
        kept = both(every, low, high)
        cost, way = (every - kept) ** 2 / LEAP, np.zeros((len(now), 3), int)
        total = cost[0]
        for i in range(1, len(now)):
            step = total[:, None] + (kept[i][None] - kept[i - 1][:, None]) ** 2
            way[i] = step.argmin(axis=0)
            total = step.min(axis=0) + cost[i]
        at, out = int(total.argmin()), np.empty(len(now))
        for i in range(len(now) - 1, -1, -1):
            out[i] = every[i, at]
            at = way[i, at]
        return out

    def untwisted(self, twist, more=0.0, again=False):
        low, high = self.limits(again)[2]
        now = self.side(self.turned(twist, more), low, high)
        kept = both(now, low, high)
        return twist + self.sign * (kept - now)

    def limited(self, D, more=0.0, again=False):
        """The turns within the range, and which of them had to be changed."""
        was = self.told(D)
        now = self.held(*was, more, again)
        off = np.max([np.abs(a - b) for a, b in zip(was, now)], axis=0) > SAME
        out = D.copy()
        if off.any():
            out[off] = self.made(*(v[off] for v in now))
        return out, off

    def beyond(self, D, more=0.0):
        """How far (degrees) each turn is past the end of the range."""
        x, y, twist = self.told(D)
        first, second, (low, high) = self.limits()
        now = self.sign * ((twist + more + self.rest + np.pi) % (2 * np.pi) - np.pi)
        out = np.maximum(now - high[1], -low[1] - now)
        if self.hinge:
            out = np.max([out, x - first[1][1], -first[0][1] - x, np.abs(y) - second[1][1]], axis=0)
        else:
            top = [np.where(v < 0, pair[0][1], pair[1][1]) for v, pair in ((x, first), (y, second))]
            far = np.hypot(x / top[0], y / top[1])
            out = np.maximum(out, np.hypot(x, y) * (1 - 1 / np.maximum(far, 1e-9)))
        return np.degrees(np.maximum(out, 0.0))


def joints_of(body):
    """The joints of a body that have a range, by bone: those that are there."""
    if hasattr(body, "_limits"):
        return body._limits
    out, has = {}, body.of

    def add(bone, kind, end, side=1.0):
        if bone in has and body.parent[has[bone]] >= 0:
            end = next((body.at(name) for name in end if name in has), None)
            end = body.at(bone) + UP if end is None and kind in ("Spine", "Neck", "Head") else end
            if end is not None and np.linalg.norm(end - body.at(bone)) > 1e-4:
                out[bone] = Joint(body, bone, kind, end, side)

    for bone, end in (("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck")):
        add(bone, "Spine", (end,))
    add("Neck", "Neck", ("Head",))
    add("Head", "Head", ("HeadTop_End",))
    for s, side in SIDES.items():
        for word, end in (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "HandMiddle1"), ("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase"), ("ToeBase", "Toe_End")):
            add(s + word, word, (s + end,), side)
        for finger in (*FINGERS, "Thumb"):
            for number in (1, 2, 3):
                add(f"{s}Hand{finger}{number}", ("Thumb" if finger == "Thumb" else "Finger") + str(number), (f"{s}Hand{finger}{number + 1}",), side)
    body._limits = out
    return out


class Pose:
    """All pictures of a movement at once: each bone's own turn, from which places and ways follow."""

    def __init__(self, body, clip, again=False):
        self.body, self.many, self.again = body, len(clip["times"]), again
        self.own = np.repeat(body.turn[None], self.many, axis=0)
        for name, keys in clip["turns"].items():
            if name in body.of:
                self.own[:, body.of[name]] = Rotation.from_quat(np.asarray(keys, float)).as_matrix()
        self.hips = np.asarray(clip["hips"], float)
        self.times = np.asarray(clip["times"], float) - clip["times"][0]
        self.joints, self.soles = joints_of(body), {}

    def world(self, bone):
        """How a bone lies (n x 3 x 3)."""
        row, chain = self.body.of[bone], []
        while row >= 0:
            chain.append(row)
            row = self.body.parent[row]
        out = self.own[:, chain[-1]]
        for row in reversed(chain[:-1]):
            out = out @ self.own[:, row]
        return out

    def at(self, bone):
        """Where a bone begins (n x 3)."""
        chain, row = [], self.body.of[bone]
        while row >= 0:
            chain.append(row)
            row = self.body.parent[row]
        place, turn = self.hips.copy(), self.own[:, chain[-1]]
        for row in reversed(chain[:-1]):
            place, turn = place + turn @ self.body.local[row], turn @ self.own[:, row]
        return place

    def since(self, bone):
        """What a bone has turned against the one above since the body rests, in the axes of the body."""
        joint = self.joints[bone]
        return self.body.world[joint.above] @ self.own[:, joint.row] @ self.body.world[joint.row].T

    def put(self, bone, D):
        joint = self.joints[bone]
        self.own[:, joint.row] = self.body.world[joint.above].T @ D @ self.body.world[joint.row]

    def lie(self, bone, world):
        """Turns a bone so that it lies like this, whatever the one above does."""
        above = self.body.names[self.body.parent[self.body.of[bone]]]
        self.own[:, self.body.of[bone]] = swapped(self.world(above)) @ world

    def turn_all(self, bone, by):
        """Turns a bone, and all that hangs on it, by turns in the world."""
        self.lie(bone, by @ self.world(bone))

    def hold(self, bone, more=0.0, again=False):
        """The joint within its range; tells the pictures in which it was not."""
        D, off = self.joints[bone].limited(self.since(bone), more, again or self.again)
        if off.any():
            joint = self.joints[bone]
            self.own[off, joint.row] = self.body.world[joint.above].T @ D[off] @ self.body.world[joint.row]
        return off


def shared(pose, chain, wanted):
    """The bones of a chain within their ranges, and its last one lying as `wanted` as far as all of them together can do it: what one cannot the others take over."""
    chain = [bone for bone in chain if bone in pose.joints]
    if not chain:
        return
    off = np.any([pose.hold(bone) for bone in chain], axis=0)
    for _ in range(3 * off.any()):
        for bone in reversed(chain):
            left = wanted @ swapped(pose.world(chain[-1]))
            far = size_of(left)
            if far.max() < SAME:
                return
            pose.turn_all(bone, np.where((far > SAME)[:, None, None], Rotation.from_rotvec(Rotation.from_matrix(left).as_rotvec() * over_the_top(far, np.pi / 2)[:, None]).as_matrix(), np.eye(3)))
            pose.hold(bone, again=True)


def straightened(pose):
    """Neck and head do not bend against each other, and the head lies as it lay; gives how far it went by that (n x 3, metres). The recording of who sits bent and looks up has the neck go on ahead with the back and the head
    laid back on it by more than that: on our people, with less neck and more head, it hung before the chest on a nape bent like a pipe. Both are turned back by the same, up to where the neck goes about straight on; where
    they go the same way, or one alone, nothing is touched."""
    neck, head = NECK
    if neck not in pose.joints or head not in pose.joints:
        return np.zeros((pose.many, 3))
    lies, stood = pose.world(head), pose.at(head)
    first, then = (Rotation.from_matrix(pose.since(bone)).as_rotvec() for bone in NECK)
    one, other = (np.maximum(np.linalg.norm(turn, axis=1), 1e-9) for turn in (first, then))
    # (Half of what it is when both are the same, and all of the smaller when the other is much larger.)
    against = np.maximum(-(first * then).sum(axis=1), 0) / (one + other)
    free, end = np.radians(AGAINST)
    more = against - pressed(against, free + AGAIN * (end - free) if pose.again else free, end)
    some = more > SAME
    if not some.any():
        return np.zeros((pose.many, 3))
    own = pose.own.copy()
    pose.put(neck, Rotation.from_rotvec(first + then * (TURNED_BACK * more / other)[:, None]).as_matrix())
    pose.lie(head, lies)
    for bone in NECK:
        pose.own[~some, pose.body.of[bone]] = own[~some, pose.body.of[bone]]
    return pose.at(head) - stood


def hinged(pose, upper, lower, again=False):
    """Takes the sideways bend out of an elbow or a knee by turning the bone above it round itself: what comes after the joint stays where it is."""
    joint = pose.joints[lower]
    way = pose.since(lower) @ joint.along
    one, two = way @ joint.first, way @ joint.second
    across = np.arcsin(np.clip(two, -1, 1))
    kept = both(across, *joint.limits(again or pose.again)[1])
    flat = np.maximum(np.hypot(one, two), 1e-9)
    angle, now = np.arcsin(np.clip(two / flat, -1, 1)), np.arcsin(np.clip(np.sin(kept) / flat, -1, 1))
    # (One that is bent backwards is turned the same way, less the more it is: there is no picture at which the one becomes the other.)
    by = angle - now
    # (One that hardly bends has no side it bends to: there the turn fades out, and the joint is held straight.)
    by = by * np.clip((flat - 0.17) / 0.17, 0, 1)
    if np.abs(by).max() < SAME:
        return
    lies, above = pose.world(lower), pose.world(upper) @ pose.body.world[pose.body.of[upper]].T
    by = by * np.sign(np.cross(joint.first, joint.second) @ joint.middle)
    pose.turn_all(upper, above @ about(joint.middle, by) @ swapped(above))
    pose.lie(lower, lies)


def rounded(pose, lower):
    """How far (radians) an elbow or a knee stays from straight at each picture: nought, but about those where it changes between bent backwards and forwards."""
    x = pose.joints[lower].told(pose.since(lower))[0]
    if x.min() > -np.radians(1) or pose.many < 3:
        return np.zeros(pose.many)
    step = pose.times[-1] / (pose.many - 1)
    mode = "wrap" if size_of(swapped(pose.own[:1]) @ pose.own[-1:]).max() < 0.05 else "nearest"
    cut = slice(None, -1) if mode == "wrap" else slice(None)
    quick = np.clip(np.abs(np.gradient(x, step)) * ROUND_IT, *UNDER)
    here = quick * np.clip(-x / np.radians(4), 0, 1)
    wide = max(int(round(ROUND_IT / step)), 1)
    here = gaussian_filter1d(maximum_filter1d(here[cut], 2 * wide + 1, mode=mode), wide / 2, mode=mode)
    return np.append(here, here[0]) if mode == "wrap" else here


def brought_back(pose, upper, lower, end, goal, bent, least_bent=0.0):
    """Brings a hand or a foot back to its place (n x 3): elbow or knee bend as the distance asks for, then the whole limb turns there. `bent`: how far the elbow was bent, `least_bent`: see `rounded`."""
    joint, body = pose.joints[lower], pose.body
    start, middle, last = pose.at(upper), pose.at(lower), pose.at(end)
    long = np.linalg.norm(body.at(lower) - body.at(upper)), np.linalg.norm(body.at(end) - body.at(lower))
    far = np.linalg.norm(goal - start, axis=1)
    miss = np.linalg.norm(goal - last, axis=1)
    some = (miss > 1e-5) | (np.broadcast_to(least_bent, miss.shape) > 1e-5)
    if not some.any():
        return
    x, y, twist = joint.told(pose.since(lower))
    # The bend that has the end so far away as the goal is, kept to what the joint can do.
    want = np.pi - np.arccos(np.clip((long[0] ** 2 + long[1] ** 2 - far ** 2) / (2 * long[0] * long[1]), -1, 1))
    want = np.arccos(np.clip(np.cos(want) / np.maximum(np.cos(y), 1e-6), -1, 1))
    # (A limb that is nearly straight gains nothing by getting quite straight, but it snaps: it keeps most of the bend it had.)
    want = both(np.where(want < bent, bent - pressed(bent - want, 0.12 * bent, 0.3 * bent + 1e-6), want), *joint.limits(True)[0])
    want = np.hypot(want, least_bent)
    D = pose.since(lower)
    D[some] = joint.made(want[some], y[some], twist[some])
    pose.put(lower, D)
    by = Rotation.from_matrix(least(unit(pose.at(end) - start), unit(goal - start))).as_rotvec()
    # Of a limb that is folded up the end is so near the shoulder that a hand's breadth is half a turn: there the place matters less than that the limb lies still.
    folded = np.clip((far / sum(long) - 0.25) / 0.35, 0, 1)
    size = np.linalg.norm(by, axis=1)
    by = by * (folded ** 2 * (3 - 2 * folded) * pressed(size, *BACK) * over_the_top(size, np.pi / 2) / np.maximum(size, 1e-12) * some)[:, None]
    pose.turn_all(upper, Rotation.from_rotvec(by).as_matrix())


def in_time(pose, changes):
    """Changes (n x 3 x 3) made even over time: a joint that is stopped at its end only while it is past it starts and stops with a jerk, one that gives way a little before and after does not."""
    if pose.many < 5:
        return changes
    loop = max(size_of(swapped(pose.own[0]) @ pose.own[-1]).max(), size_of(swapped(changes[:1]) @ changes[-1:]).max()) < 0.1
    cut = slice(None, -1) if loop else slice(None)
    by = Rotation.from_matrix(changes[cut]).as_rotvec()
    # (Half a round to the left is half a round to the right: the way about that is nearer to the picture before.)
    size = np.linalg.norm(by, axis=1, keepdims=True)
    for i in np.flatnonzero((by[1:] * by[:-1]).sum(axis=1) < 0) + 1:
        if size[i, 0] > np.pi / 2:
            other = by[i] * (1 - 2 * np.pi / size[i, 0])
            by[i] = other if np.linalg.norm(other - by[i - 1]) < np.linalg.norm(by[i] - by[i - 1]) else by[i]
    by = gaussian_filter1d(by, EVEN * (pose.many - 1) / max(pose.times[-1], 1e-6), axis=0, mode="wrap" if loop else "nearest", truncate=3.0)
    out = Rotation.from_rotvec(by).as_matrix()
    return np.concatenate([out, out[:1]]) if loop else out


def limbs(pose, first):
    """The arms and legs of a movement whose trunk is as it shall be. `first`: {bone: (where it was, how it is to lie, how it lay)}."""
    for s in SIDES:
        for words in (("Arm", "ForeArm", "Hand"), ("UpLeg", "Leg", "Foot")):
            upper, lower, end = (s + word for word in words)
            if not all(bone in pose.joints for bone in (upper, lower, end)):
                continue
            goal, lay, lain = first[end]
            hand = words[2] == "Hand"
            own = lambda: turned_round(pose.since(lower) @ pose.joints[lower].to_middle.T, pose.joints[lower].middle) if hand else 0.0
            if hand and s + "Shoulder" in pose.joints:
                keeps = pose.world(upper)
                if pose.hold(s + "Shoulder").any():
                    pose.lie(upper, keeps)
            moved = np.linalg.norm(pose.at(end) - goal, axis=1) > 1e-5
            soft = rounded(pose, lower)
            swivelled, bent = np.zeros(pose.many), np.maximum(pose.joints[lower].told(pose.since(lower))[0], 0)
            for round_ in range(ROUNDS):
                was = pose.own[:, [pose.joints[bone].row for bone in (upper, lower, end)]].copy()
                hinged(pose, upper, lower, round_ > 0)
                pose.lie(end, lay) if round_ or moved.any() else None
                if hand:
                    # What the forearm cannot turn: the elbow goes round the line from shoulder to hand, up or down.
                    joint = pose.joints[end]
                    twist = joint.told(pose.since(end))[2]
                    over = twist - joint.untwisted(twist, own(), round_ > 0 or pose.again)
                    if np.abs(over).max() > SAME:
                        line = unit(pose.at(end) - pose.at(upper))
                        fore = unit(pose.at(end) - pose.at(lower))
                        by = both(swivelled + 0.7 * over * (line * fore).sum(axis=1), *np.radians(((SWIVEL * 0.6, SWIVEL),) * 2)) - swivelled
                        swivelled = swivelled + by
                        pose.turn_all(upper, about(line, by))
                pose.hold(upper, again=round_ > 0)
                pose.hold(lower, again=round_ > 0)
                brought_back(pose, upper, lower, end, goal, bent, soft)
                if np.abs(pose.own[:, [pose.joints[bone].row for bone in (upper, lower, end)]] - was).max() < SAME:
                    break
            pose.hold(upper, again=True)
            pose.hold(lower, again=True)
            pose.lie(end, lay)
            pose.hold(end, own())
            if not hand and size_of(swapped(lain) @ pose.world(end)).max() > SAME:
                # A sole that lies otherwise than it did stands on another edge: the leg gives way until that edge is where the lowest one was.
                stood = lowest(pose, end, goal, lain)
                for _ in range(3):
                    now = pose.world(end)
                    brought_back(pose, upper, lower, end, goal + np.outer(stood - lowest(pose, end, goal, now), (0, 1.0, 0)), bent, soft)
                    pose.lie(end, now)
                    pose.hold(end)


def lowest(pose, foot, place, lies):
    """The height of the lowest point of a shoe (without the toes, which bend) that is at `place` and lies as told."""
    body = pose.body
    if foot not in pose.soles:
        pose.soles[foot] = body.points[body.strong == foot] - body.at(foot)
    points = pose.soles[foot]
    if not len(points):
        return place[:, 1]
    since = lies @ body.world[body.of[foot]].T
    return place[:, 1] + (since[:, 1] @ points.T).min(axis=1)


def helped(body, turns, bones=None):
    """Puts into `turns` ({bone: n x 4}) what the helpers of shoulder, elbow and wrist do: half of the turn of their joint, so that the skin there does not fold or wring. `bones`: only for these joints."""
    out = dict(turns)
    for s in SIDES:
        for _, below, helper in HELPERS:
            below, helper = s + below, s + helper
            if helper not in body.of or below not in turns or helper not in turns or bones is not None and below not in bones:
                continue
            first, keys = Rotation.from_matrix(body.turn[body.of[below]]), np.asarray(turns[below], float)
            half = (first.inv() * Rotation.from_quat(keys)).as_rotvec() / 2
            out[helper] = (Rotation.from_matrix(body.turn[body.of[helper]]) * Rotation.from_rotvec(half)).as_quat()
    return out


def within(pose, wanted, ends):
    """Every joint of a movement within its range. `wanted`: {bone: how chest and head are to lie}, `ends`: as `limbs` takes them."""
    if TRUNK[-1] in wanted:
        shared(pose, TRUNK, wanted[TRUNK[-1]])
    if NECK[-1] in wanted:
        head = wanted[NECK[-1]]
        shared(pose, NECK, head)
        # What neck and head cannot do together the trunk does.
        if size_of(head @ swapped(pose.world(NECK[-1]))).max() > SAME:
            shared(pose, TRUNK + NECK, head)
    limbs(pose, ends)
    for bone, joint in pose.joints.items():
        if joint.kind[-1] in "123" and joint.kind != "Spine" or joint.kind == "ToeBase":
            pose.hold(bone)


def repaired(worn, clip, name="", again=False):
    """The movement with every joint within its range (the very same one if they were), and what was done: {"joints": {bone: degrees it was past the end, at the worst}, "pictures": how many were touched,
    "moved": mm a hand or foot is off its place at the most}. `again`: the movement has been here before."""
    body = getattr(worn, "body", worn)
    before = measured(body, clip)
    pose = Pose(body, clip, again)
    was = pose.own.copy()
    ends = {s + word: (pose.at(s + word), pose.world(s + word)) for s in SIDES for word in ("Hand", "Foot") if s + word in body.of}
    wanted = {bone: pose.world(bone) for bone in (TRUNK[-1], NECK[-1]) if bone in body.of}
    went = straightened(pose)
    if np.abs(went).max(initial=0.0) > SAME:
        face = pose.at(NECK[-1]) - went + pose.world(NECK[-1]) @ swapped(body.world[body.of[NECK[-1]]]) @ (0, 0.04, 0.08)
        for bone in [bone for bone in ends if bone.endswith("Hand")]:
            place, lay = ends[bone]
            near = np.clip((AT_FACE[1] - np.linalg.norm(place - face, axis=1)) / (AT_FACE[1] - AT_FACE[0]), 0, 1)
            ends[bone] = place + (near * near * (3 - 2 * near))[:, None] * went, lay
    # (That goes over softly by itself: what is evened in time below is only what the ranges changed.)
    softly = pose.own.copy()
    within(pose, wanted, {bone: (place, lay, lay) for bone, (place, lay) in ends.items()})
    for _ in range(EVENED):
        if np.abs(pose.own - softly).max() < SAME:
            break
        # The same changes, even in time; and from there once more, which now has little left to do.
        ways = {bone: in_time(pose, pose.world(bone) @ swapped(lay)) @ lay for bone, (_, lay) in ends.items()}
        rows = np.flatnonzero(np.abs(pose.own - softly).max(axis=(0, 2, 3)) > SAME)
        own = pose.own.copy()
        for row in rows:
            own[:, row] = softly[:, row] @ in_time(pose, swapped(softly[:, row]) @ pose.own[:, row])
        pose.own, pose.again = own, True
        within(pose, {bone: pose.world(bone) for bone in wanted}, {bone: (place, ways[bone], lay) for bone, (place, lay) in ends.items()})
    turns, touched, changed = dict(clip["turns"]), np.zeros(pose.many, bool), set()
    for bone, joint in pose.joints.items():
        far = size_of(swapped(was[:, joint.row]) @ pose.own[:, joint.row])
        off = np.linalg.norm(was[:, joint.row] - pose.own[:, joint.row], axis=(1, 2)) > 10 * SAME
        if not off.any() or bone not in turns and far.max() < 10 * SAME:
            continue
        keys = np.array(turns[bone], float) if bone in turns else np.repeat(Rotation.from_matrix(body.turn[joint.row]).as_quat()[None], pose.many, axis=0)
        new = Rotation.from_matrix(pose.own[off, joint.row]).as_quat()
        keys[off] = np.where((new * keys[off]).sum(axis=1, keepdims=True) < 0, -new, new)
        turns[bone], touched = keys.tolist(), touched | off
        changed.add(bone)
    if not changed:
        return clip, {"joints": {}, "pictures": 0, "moved": 0.0}
    turns = {bone: keys if isinstance(keys, list) else np.asarray(keys).tolist() for bone, keys in helped(body, turns, changed).items()}
    moved = max(float(np.linalg.norm(pose.at(bone) - place, axis=1).max()) for bone, (place, _) in ends.items()) if ends else 0.0
    return {**clip, "turns": turns}, {"joints": before, "pictures": int(touched.sum()), "moved": round(1000 * moved, 1)}


def kept(worn, clip, name=""):
    """The same after other steps have worked on a movement that was within its ranges: only what they took too far."""
    return repaired(worn, clip, name, True)


def measured(body, clip):
    """{bone: how far (degrees) it goes past the end of its range at the worst picture}: only those that do."""
    pose, out = Pose(body, clip), {}
    for bone, joint in pose.joints.items():
        more = 0.0
        if joint.kind == "Hand" and joint.bone.replace("Hand", "ForeArm") in pose.joints:
            fore = pose.joints[joint.bone.replace("Hand", "ForeArm")]
            more = turned_round(pose.since(fore.bone) @ fore.to_middle.T, fore.middle)
        worst = float(joint.beyond(pose.since(bone), more).max(initial=0.0))
        if worst > 0.05:
            out[bone] = round(worst, 1)
    return out


def main(argv):
    from toon_moves import Body

    glb, clips, out, *names = argv
    body, told = Body.read(glb), json.loads(Path(clips).read_text())
    for name in names or list(told["clips"]):
        told["clips"][name], done = repaired(body, told["clips"][name], name)
        if done["pictures"]:
            print(f"{name:24s} {done['pictures']:4d} pictures, hands and feet off by {done['moved']} mm at most; past the end: {done['joints']}")
    Path(out).write_text(json.dumps(told))


if __name__ == "__main__":
    main(sys.argv[1:])
