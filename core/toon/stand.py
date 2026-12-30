"""
    License information: data/licenses/makehuman_license.txt

    How somebody stands who is looked at: straight, the weight on both feet, the arms easy, one side like the other, the head level. So the people of Rio stand on the
    photographs they are compared with (`stand` in `tools/toon_photo.py`, which needs Blender; the numbers are the same). On the first picture of idle the weight is on one leg and
    the head aside: there one can compare neither two people nor the two sides of one.

    The arms go with the slider that opens them, and they hang as far out as hips and clothes ask for (`Stand.room`): nobody holds their hands inside their own shirt. That rule
    is the photographs' too (`in_the_clothes` there).

    What the numbers do not say (the back, the neck, the shoulders, the bend of the wrists) is as on that first picture, evened out between the two sides.
"""
import math
from types import SimpleNamespace

import cv2
import numpy as np

# `apart`: each knee and each ankle from the middle, in metres; `toes` turn out; `upper` and `fore`: the arm above and below the elbow, against straight down: (aside, forward); `palm`: how
# far the edge of the hand with the thumb turns in from straight ahead; `curl`: the three joints of each finger; `thumb`: how far it stands off the first finger. All but the first in degrees.
STANDS = {"male": SimpleNamespace(apart=(0.070, 0.078), toes=4, upper=(13.0, -5.0), fore=(9.0, 16.0), palm=45, curl=(5, 20, 12), thumb=20),
          "female": SimpleNamespace(apart=(0.047, 0.057), toes=3, upper=(6.6, -5.0), fore=(12.0, 16.0), palm=45, curl=(5, 18, 12), thumb=20)}
# How many degrees farther out than that the arms may hang to be beside hips or a wide hem, and the air between them then, in metres.
AWAY, AIR = 28.0, 0.004
SIDES = {"Left": 1, "Right": -1}
NEEDED = ("Hips", *(side + part for side in SIDES for part in ("UpLeg", "Leg", "Foot", "Arm", "ForeArm", "Hand", "HandIndex1", "HandPinky1")))


def about(axis, degrees):
    """The turn round an axis, against the clock for who sees it come towards them."""
    return cv2.Rodrigues(np.asarray(axis, float) * math.radians(degrees) / np.linalg.norm(axis))[0]


def between(one, other):
    """The shortest turn that takes the one way to the other."""
    one, other = one / np.linalg.norm(one), other / np.linalg.norm(other)
    axis, along = np.cross(one, other), float(one @ other)
    far = np.linalg.norm(axis)
    return np.eye(3) if far < 1e-9 else cv2.Rodrigues(axis / far * math.atan2(far, along))[0]


class Stand:
    """For one figure. What does not hang on its sliders is worked out once: how idle turns each joint against the one before it."""

    def __init__(self, figure):
        bones, self.figure = figure.bones, figure
        self.names, self.parent = bones.names, bones.parent
        self.number = {name: index for index, name in enumerate(self.names)}
        self.order = [int(index) for level in bones.levels for index in level]
        turns = bones.turns_of(figure.clip("idle").at(0.0))
        twins = [self.number.get(name.replace("Left", "Right") if "Left" in name else name.replace("Right", "Left"), index) for index, name in enumerate(self.names)]
        # An axis seen in a mirror that stands between left and right: what goes to the side keeps its sign, for the turn is the other way round.
        self.even = [cv2.Rodrigues((turn + np.array((1, -1, -1)) * turns[twin]) / 2)[0] for turn, twin in zip(turns, twins)]
        # What was asked last, and the answers (with the arms as they are told, and with room for the hips): a hand that pulls a nose moves no joint, and is not to wait for them.
        self.answers, self.around = [], None

    @classmethod
    def of(cls, figure):
        """None for who has not all the joints, or no idle: they stand as the file says."""
        return cls(figure) if figure.bones and "idle" in figure.clips and all(name in figure.bones.names for name in NEEDED) else None

    def _around(self):
        """The numbers of the points of each forearm with its hand, and of what they could stand in: trunk, legs and what is worn there."""
        whole = self.figure.whole
        if self.around is None or self.around[0] is not whole.points:
            # All that hangs on a joint, by who hangs on whom: there are helpers of other names in an arm (at the wrist, for one).
            below = {name: {self.number[side + name] for side in SIDES} for name in ("Arm", "ForeArm")}
            for index in self.order:
                for found in below.values():
                    if self.parent[index] in found:
                        found.add(index)
            share = lambda name: (whole.weights * np.isin(whole.bones, list(below[name]))).sum(axis=1)
            on_arms, lower, left = share("Arm"), share("ForeArm") > 0.5, whole.points[:, 0] > 0
            # From the shoulders down to where the longest finger can be, with a hand's breadth more for who gets longer arms.
            rest = self.figure.bones.at_rest
            long = max(np.linalg.norm(rest[self.number["LeftForeArm"]] - rest[self.number["LeftArm"]]) + np.linalg.norm(rest[self.number["LeftHand"]] - rest[self.number["LeftForeArm"]]), 0.1)
            high, low = rest[self.number["LeftArm"], 2] - 0.05, rest[self.number["LeftArm"], 2] - long - 0.32
            self.around = whole.points, {"Left": np.flatnonzero(lower & left), "Right": np.flatnonzero(lower & ~left)}, np.flatnonzero((on_arms < 0.5) & (whole.points[:, 2] < high) & (whole.points[:, 2] > low))
        return self.around[1:]

    def crowds(self, step, much=0.0003):
        """Whether a slider with that way (n x 3) moves the hands or what they hang beside."""
        lower, rest = self._around()
        return any(np.abs(step[some]).max(initial=0.0) > much for some in (rest, *lower.values()))

    def room(self, how, points, joints=None, stride=1.0):
        """How many degrees farther out the arms have to hang for forearms and hands to be beside the hips and what is worn over them, the figure's `points` being where the sliders
        have them. Looked at in slices of a centimetre, each arm turned about its shoulder until no slice is inside; both hang alike."""
        lower, rest = self._around()
        bones, place = self.matrices(how, joints, stride), self.figure.bones.at_rest if joints is None else joints
        whole, wide = self.figure.whole, 0.0
        if not len(rest) or not all(map(len, lower.values())):
            return 0.0
        def now(some):
            of, shares, here, out = whole.bones[some], whole.weights[some], points[some], np.zeros((len(some), 3), np.float32)
            for corner in range(of.shape[1]):
                there = np.flatnonzero(shares[:, corner])
                turn = bones[of[there, corner]]
                out[there] += shares[there, corner, None] * (np.einsum("vab,vb->va", turn[:, :3, :3], here[there]) + turn[:, :3, 3])
            return out
        body, arms = now(rest), {side: now(some) for side, some in lower.items()}
        at = lambda name: bones[self.number[name], :3, :3] @ place[self.number[name]] + bones[self.number[name], :3, 3]
        for _ in range(4):
            need = 0.0
            for side, sign in SIDES.items():
                x, _, z = at(side + "Arm")
                off, turn = arms[side][:, [0, 2]] - (x, z), math.radians(wide)
                # Out and down from the shoulder, turned on by what is known by now.
                out, down = sign * off[:, 0], -off[:, 1]
                out, down = out * math.cos(turn) + down * math.sin(turn), down * math.cos(turn) - out * math.sin(turn)
                last = int(max(down.max(initial=0.0), 0.11) * 100) + 2
                slot = np.clip((down * 100).astype(int), 0, last - 1)
                inner, front, behind = np.full(last, np.inf), np.full(last, np.inf), np.full(last, -np.inf)
                np.minimum.at(inner, slot, out)
                np.minimum.at(front, slot, arms[side][:, 1])
                np.maximum.at(behind, slot, arms[side][:, 1])
                under = ((z - body[:, 2]) * 100).astype(int)
                mine = (under >= 10) & (under < last) & (sign * body[:, 0] > 0)
                under, there = under[mine], body[mine]
                mine = (there[:, 1] > front[under] - 0.01) & (there[:, 1] < behind[under] + 0.01)
                outer = np.full(last, -np.inf)
                np.maximum.at(outer, under[mine], sign * (there[mine, 0] - x))
                gap = outer + AIR - inner
                if np.isfinite(gap).any():
                    need = max(need, float(np.degrees(np.where(np.isfinite(gap), gap, 0) / (np.arange(last) + 0.5) * 100)[10:].max(initial=0.0)))
            if need < 0.1 or wide >= AWAY:
                break
            wide = min(wide + need, AWAY)
        return wide

    def matrices(self, how, joints=None, stride=1.0, wide=0.0):
        """One a joint, as `Figure.pose` gives them; `joints` are their places under the sliders, `wide` how many degrees farther out the arms hang than `how` says."""
        place = np.array(self.figure.bones.at_rest if joints is None else joints, float)
        for asked, answer in self.answers:
            if asked[0] is how and asked[1:3] == (stride, wide) and np.array_equal(asked[3], place):
                return answer
        lying = np.asarray(self.figure.bones.at_rest, float)
        at = lambda name: place[self.number[name]]
        now = [None] * len(place)
        for index in self.order:
            name, before = self.names[index], self.parent[index]
            turned = (now[before] if before >= 0 else np.eye(3)) @ self.even[index]
            side = next((side for side in SIDES if name.startswith(side)), "")
            part, sign = name[len(side):], SIDES.get(side, 0)
            now[index] = turned
            if name == "Head":
                now[index] = np.eye(3)
            elif part in ("UpLeg", "Leg"):
                way = at(side + {"UpLeg": "Leg", "Leg": "Foot"}[part]) - at(name)
                (knee, ankle), long = how.apart, np.linalg.norm(way)
                rest, aside = way / long, sign * (knee - sign * at(name)[0] if part == "UpLeg" else ankle - knee) / long
                lean = math.sqrt((1 - aside ** 2) / (1 - rest[0] ** 2))
                now[index] = between(rest, np.array((aside, rest[1] * lean, rest[2] * lean)))
            elif part == "Foot":
                now[index] = about((0, 0, 1), sign * how.toes)
            elif part in ("Arm", "ForeArm"):
                angles = how.upper if part == "Arm" else how.fore
                way = np.array((sign * math.tan(math.radians(angles[0] + wide)), -math.tan(math.radians(angles[1])), -1.0))
                way /= np.linalg.norm(way)
                # What a slider turned the arm by it is turned by here too.
                child, mine = self.number[side + {"Arm": "ForeArm", "ForeArm": "Hand"}[part]], index
                way = between(lying[child] - lying[mine], place[child] - place[mine]) @ way
                now[index] = between(turned @ (at(side + {"Arm": "ForeArm", "ForeArm": "Hand"}[part]) - at(name)), way) @ turned
                if part == "ForeArm":
                    # And round itself, till the palm looks where it should.
                    edge = now[index] @ self.even[self.number[side + "Hand"]] @ (at(side + "HandIndex1") - at(side + "HandPinky1"))
                    palm = np.array((-sign * math.sin(math.radians(how.palm)), -math.cos(math.radians(how.palm)), 0.0))
                    now[index] = between(edge - way * (edge @ way), palm - way * (palm @ way)) @ now[index]
            elif part == "HandThumb1":
                # From the first finger to the way the fingers go is ahead about this axis, on the right hand as on the left: the other way opens it.
                hand = now[self.number[side + "Hand"]]
                middle = side + ("HandMiddle1" if side + "HandMiddle1" in self.number else "HandIndex1")
                flat = np.cross(hand @ (at(side + "HandIndex1") - at(side + "HandPinky1")), hand @ (at(middle) - at(side + "Hand")))
                now[index] = about(flat, -how.thumb) @ turned
            elif part.startswith("Hand") and part[-1] in "123" and "Thumb" not in part:
                edge = now[self.number[side + "Hand"]] @ (at(side + "HandIndex1") - at(side + "HandPinky1"))
                now[index] = about(edge, -sign * how.curl[int(part[-1]) - 1]) @ turned
        now, there = np.array(now), place.copy()
        for index in self.order:
            before = self.parent[index]
            if before >= 0:
                there[index] = there[before] + now[before] @ (place[index] - place[before])
        # The hips so far back and so high that the ankles are as far above the floor as in idle.
        idle, feet = self.figure.pose("idle", 0.0, place, stride), [self.number[side + "Foot"] for side in SIDES]
        seen = lambda index: idle[index, :3, :3] @ place[index] + idle[index, :3, 3]
        hips = self.number["Hips"]
        there += (0.0, seen(hips)[1] - there[hips][1], np.mean([seen(foot)[2] for foot in feet]) - np.mean([there[foot][2] for foot in feet]))
        out = np.zeros((len(place), 4, 4), np.float32)
        out[:, :3, :3], out[:, 3, 3] = now, 1
        out[:, :3, 3] = there - np.einsum("jab,jb->ja", now, place)
        self.answers = [((how, stride, wide, place), out), *self.answers[:1]]
        return out
