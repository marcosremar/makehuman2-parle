"""How good a movement is on a dressed person, measured (numpy and scipy).

    from toon_ruler import Ruler, total
    marks = Ruler(worn).marks(clip)      # {what: (value, mark from 0 to 10)}
    total(marks)                         # the mean of the marks, never more than two over the worst of them

What is looked at, all of it on the points of skin and cloth and at 30 pictures a second:

    body      an arm or hand in the trunk, a hand in the face (mm, at the worst moment)            legs     a leg in the other, a hand in a leg (mm)
    hands     a hand in the other one (mm)                                                          floor    a sole under the floor (mm)
    slide     a foot that stands and wanders (cm a second); from a walk on the spot the speed of the floor is taken away
    jolt      how suddenly hands, feet, head and hips change their speed from one picture to the next (m/s2)
    round     how far the body is from where it began, where the movement ends (cm); one that ends elsewhere has none
    tremble   a joint that turns there, back and there again within a seventh of a second (degrees a picture)
    flip      a turn from one picture to the next that is far more than those beside it (degrees)
    joints    past what a person's joints do (degrees): wrist, knee, neck and trunk

and with the movement as it was recorded beside it (`strayed`), for a hand that is free of everything can still be anywhere:

    led       how far a hand is from where the recording had it, seen from the chest (mm)
    mirror    left and right that did the same and do it no longer: how much farther apart than they were (mm); a movement whose sides never were alike has none

A clip is {"times", "turns", "hips"} as everywhere (`toon_clear`).

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
from toon_moves import unit  # noqa: E402

SIDES = ("Left", "Right")
# (value, mark): between two of them it goes straight.
MARKS = {
    "body": ((3, 10), (8, 9), (15, 7.5), (30, 5), (60, 1), (90, 0)), "legs": ((5, 10), (12, 9), (25, 7), (50, 3), (80, 0)), "hands": ((5, 10), (10, 9), (20, 7), (40, 3), (60, 0)),
    "floor": ((8, 10), (15, 9), (30, 7), (60, 3), (100, 0)), "slide": ((6, 10), (12, 9), (25, 7), (50, 4), (100, 0)), "jolt": ((60, 10), (90, 9), (150, 7), (300, 3), (500, 0)),
    "round": ((1.5, 10), (3, 9), (6, 7), (12, 3), (20, 0)), "tremble": ((1, 10), (2, 9), (4, 7), (9, 3), (15, 0)), "flip": ((4, 10), (7, 9), (14, 7), (30, 3), (60, 0)),
    "led": ((140, 10), (220, 9), (320, 7), (500, 3), (700, 0)), "mirror": ((40, 10), (80, 9), (150, 7), (300, 3), (500, 0)),
    "joints": ((2, 10), (8, 9), (18, 7), (40, 3), (70, 0)),
}
RATE = 30
ENDS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head", "Hips")
STANDS_ON, SLOW = 0.03, 0.15   # a foot that is no higher (m) over its lowest and rises no faster (m/s) stands
ALIKE = 0.13                   # a movement in which the hands are never farther (m) from each other's mirror image does the same on both sides
WALKS = 0.25                   # from this speed of the floor (m/s) on a movement walks on the spot


def mark(what, value):
    values, marks = zip(*MARKS[what])
    return round(float(np.interp(value, values, marks)), 1)


def total(marks):
    given = [one for _, one in marks.values()]
    return round(min(sum(given) / len(given), min(given) + 2), 1)


class Motion:
    """A movement on a body, picture by picture: `P` where each bone begins, `W` how it lies."""

    def __init__(self, body, clip):
        self.body = body
        self.times, self.own, self.hips = clear.laid_out(body, clip)
        self.P, self.W = clear.walk(body, self.own, self.hips)
        self.length = float(self.times[-1])
        self.step = self.length / max(len(self.times) - 1, 1) or 1 / RATE
        self.many = len(self.times)

    def at(self, bone, place=None):
        """Where a bone, or a place that hangs on it (as the body rests), is in each picture."""
        row = self.body.of[bone]
        if place is None:
            return self.P[:, row]
        return self.P[:, row] + self.W[:, row] @ (self.body.world[row].T @ (place - self.body.place[row]))

    def since(self, bone):
        """What a bone has turned since the body rests."""
        row = self.body.of[bone]
        return self.W[:, row] @ self.body.world[row].T


def deep(points, ways, wall, part):
    """How deep (mm) the points `part` lie behind the points `wall`: the mean of the few that are deepest."""
    if not len(wall) or not len(part):
        return 0.0
    far, near = cKDTree(points[wall]).query(points[part], distance_upper_bound=0.10)
    there = np.isfinite(far)
    gap = points[wall][near[there]] - points[part][there]
    along = (gap * ways[wall][near[there]]).sum(axis=1)
    found = np.where(along > 0.6 * far[there], along, 0.0)
    return 1000 * float(np.sort(found)[-max(len(part) // 60, 3):].mean()) if len(found) > 3 else 0.0


def stances(motion, soles):
    """The stretches in which heel or ball of a foot stands: [(side, end, first picture, last)], and the speeds over the floor (m/s, n x 2) in each."""
    out = []
    for side, ends in soles.items():
        places = np.stack([motion.at(bone, place) for bone, place in ends])
        speed = np.diff(places, axis=1) / motion.step
        height = places[:, 1:, 1]
        for end in range(len(ends)):
            stands = (height[end] < max(np.percentile(places[end, :, 1], 8), 0) + STANDS_ON) & (np.abs(speed[end, :, 1]) < SLOW)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], stands.astype(int), [0]])))
            for first, last in zip(edges[::2], edges[1::2]):
                if last - first >= 5:
                    out.append(((side, end, int(first), int(last)), speed[end, first + 1:last - 1][:, [0, 2]]))
    return out


def floor_speed(found):
    """The way the floor goes under who walks on the spot (m/s, across and ahead): nought for who stands."""
    if not found:
        return np.zeros(2)
    middle = np.median(np.concatenate([speed for _, speed in found]), axis=0)
    return middle if np.linalg.norm(middle) > WALKS else np.zeros(2)


class Ruler:
    """Measures the movements of one person (`toon_clear.Worn`)."""

    def __init__(self, worn):
        body = self.body = worn.body
        self.worn = worn
        self.count = len(worn.points)
        names = np.array(body.names, object)
        whole = worn.order, worn.weights
        self.strong = whole[0][np.arange(self.count), whole[1].argmax(axis=1)]
        strong = names[self.strong]
        share = lambda test: (np.array([test(name) for name in body.names])[whole[0]] * whole[1]).sum(axis=1)
        points, normals = body.points, body.normals
        self.normals = normals
        some = lambda rows, most: rows[::max(len(rows) // most, 1)]
        trunk = np.flatnonzero(share(lambda name: "Hips" in name or "Spine" in name or "Leg" in name) > 0.6)
        self.sets = {"trunk": trunk[self.outside(trunk)], "face": np.flatnonzero((body.part == "skin") & (strong == "Head"))}
        self.soles = {}
        for side in SIDES:
            elbow, shoulder = body.at(side + "ForeArm"), body.at(side + "Arm")
            along = (points - elbow) @ (shoulder - elbow) / ((shoulder - elbow) @ (shoulder - elbow))
            lower = share(lambda name: name.startswith(side) and ("ForeArm" in name or "Hand" in name)) > 0.5
            upper = (share(lambda name: name.startswith(side) and "Arm" in name) > 0.9) & (along < 0.5)
            self.sets["arm" + side] = some(np.flatnonzero(lower | upper), 900)
            self.sets["hand" + side] = some(np.flatnonzero(share(lambda name: name.startswith(side) and "Hand" in name) > 0.5), 600)
            leg = np.flatnonzero(np.isin(strong, [side + "UpLeg", side + "Leg"]))
            hip, ankle = body.at(side + "UpLeg")[1], body.at(side + "Foot")[1]
            leg = leg[points[leg][:, 1] - hip < -0.22 * (hip - ankle)]
            self.sets["leg" + side] = some(leg[self.outside(leg)], 3000)
            foot = np.flatnonzero(np.isin(strong, [side + "Foot", side + "ToeBase"]))
            self.sets["foot" + side] = foot
            if len(foot):
                low = foot[points[foot][:, 1] < points[foot][:, 1].min() + 0.015]
                order = np.argsort(points[low][:, 2])
                self.soles[side] = [(names[np.bincount(self.strong[end]).argmax()], points[end].mean(axis=0)) for end in (low[order[:12]], low[order[-12:]])]

    def outside(self, rows):
        """Which of these points of trunk and legs look away from the bone inside: the lining of a garment does not."""
        body = self.body
        names = [body.names[row] for row in self.strong[rows]]
        after = {f"{side}{one}": f"{side}{two}" for side in SIDES for one, two in (("UpLeg", "Leg"), ("Leg", "Foot"))}
        ends = {name: (body.at(name), body.at(after[name])) if name in after else (body.at("Hips"), body.at("Neck")) for name in set(names)}
        first, last = (np.array([ends[name][end] for name in names], float).reshape(-1, 3) for end in (0, 1))
        along = last - first
        share = np.clip(((body.points[rows] - first) * along).sum(axis=1) / np.maximum((along ** 2).sum(axis=1), 1e-9), 0, 1)
        away = body.points[rows] - first - share[:, None] * along
        return (away * body.normals[rows]).sum(axis=1) > -0.2 * np.linalg.norm(away, axis=1)

    def posed(self, motion, picture):
        """The points in a picture, and the way out of the surface at each."""
        turns = np.einsum("bij,bkj->bik", motion.W[picture], self.body.world)
        ways = np.einsum("vij,vj->vi", turns[self.strong], self.normals)
        return self.worn.posed(motion.P, motion.W, picture), ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9)

    def marks(self, clip, recorded=None):
        """{what: (value, mark)} of a movement. `recorded`: the same before anything was done to it."""
        motion = clip if isinstance(clip, Motion) else Motion(self.body, clip)
        told = {**self.touching(motion), **self.sliding(motion), **moving(motion), **turning(motion), "joints": self.joints(motion)}
        if recorded is not None:
            told.update(strayed(recorded if isinstance(recorded, Motion) else Motion(self.body, recorded), motion))
        return {what: (round(float(told[what]), 1), mark(what, told[what])) for what in MARKS if what in told}

    def touching(self, motion):
        sets, out = self.sets, dict(body=0.0, legs=0.0, hands=0.0, floor=0.0)
        for picture in np.unique(np.linspace(0, motion.many - 1, int(np.clip(motion.length * 4, 20, 48))).astype(int)):
            points, ways = self.posed(motion, picture)
            for side, other in zip(SIDES, SIDES[::-1]):
                here = lambda wall, part: deep(points, ways, sets[wall], sets[part])
                out["body"] = max(out["body"], here("trunk", "arm" + side), here("face", "hand" + side))
                out["legs"] = max(out["legs"], here("leg" + side, "leg" + other), here("leg" + side, "hand" + side), here("leg" + side, "hand" + other))
                out["hands"] = max(out["hands"], here("hand" + side, "hand" + other))
                if len(sets["foot" + side]):
                    out["floor"] = max(out["floor"], -1000 * float(np.percentile(points[sets["foot" + side]][:, 1], 1)))
        return out

    def sliding(self, motion):
        found = stances(motion, self.soles)
        if not found:
            return {}
        floor = floor_speed(found)
        speed = np.array([np.linalg.norm((one - floor).mean(axis=0)) for _, one in found])
        long, order = np.array([len(one) for _, one in found], float), np.argsort(speed)
        # Of all the time that feet stand the worst seventh is let go.
        return {"slide": 100 * float(speed[order][np.searchsorted(np.cumsum(long[order]), 0.85 * long.sum())])}

    def joints(self, motion):
        body, bad = self.body, 0.0
        for side in SIDES:
            if side + "Hand" not in body.of:
                continue
            fore, hand = motion.since(side + "ForeArm"), motion.since(side + "Hand")
            axis = unit(body.at(side + "Hand") - body.at(side + "ForeArm"))
            turn = np.swapaxes(fore, 1, 2) @ hand
            q = Rotation.from_matrix(turn).as_quat()
            twist = (np.degrees(2 * np.arctan2(q[:, :3] @ axis, q[:, 3])) + 180) % 360 - 180
            bend = np.degrees(np.arccos(np.clip(np.einsum("i,tij,j->t", axis, turn, axis), -1, 1)))
            thigh, shin = motion.since(side + "UpLeg"), motion.since(side + "Leg")
            up, low = unit(body.at(side + "Leg") - body.at(side + "UpLeg")), unit(body.at(side + "Foot") - body.at(side + "Leg"))
            way = np.einsum("tji,tjk,k->ti", thigh, shin, low)
            over = np.degrees(np.arctan2(way[:, 2], way @ up)) - 6
            bad = max(bad, float(np.abs(twist).max()) - 90, float(bend.max()) - 85, float(over.max()))
        for bone, above, most in (("Head", "Spine2", 85), ("Neck", "Spine2", 60), ("Spine2", "Hips", 75)):
            if bone in body.of and above in body.of:
                turn = np.swapaxes(motion.since(above), 1, 2) @ motion.since(bone)
                bad = max(bad, float(np.degrees(np.arccos(np.clip((np.trace(turn, axis1=1, axis2=2) - 1) / 2, -1, 1))).max()) - most)
        return bad


def moving(motion):
    """Jolts, and whether it goes round."""
    jolt = 0.0
    ends = [bone for bone in ENDS if bone in motion.body.of]
    if motion.many > 2:
        for bone in ends:
            pull = np.linalg.norm(np.diff(motion.at(bone), 2, axis=0), axis=1) / motion.step ** 2
            jolt = max(jolt, float((pull - median_filter(pull, 9, mode="nearest")).max()))
    out = {"jolt": jolt}
    gone = apart(motion)
    if gone < 20:
        out["round"] = gone
    return out


def from_the_chest(motion):
    """Where the hands are, seen from the chest: {side: n x 3}, the x of the right one turned over, so that hands that do the same are at one place."""
    body, out = motion.body, {}
    lies, middle = motion.since("Spine2"), (motion.at("LeftArm") + motion.at("RightArm")) / 2
    for side, sign in zip(SIDES, (1, -1)):
        out[side] = np.einsum("tji,tj->ti", lies, motion.at(side + "Hand") - middle) * (sign, 1, 1)
    return out


def strayed(recorded, motion):
    """What a movement has lost of the one it was made from: a hand led away, sides that were alike and are not. (A picture in twenty may be worse: there a flip was taken out.)"""
    if any(bone not in motion.body.of for bone in ("Spine2", "LeftHand", "RightHand", "LeftArm", "RightArm")):
        return {}
    was, now = from_the_chest(recorded), from_the_chest(motion)
    # A movement that has got other times is looked at at the same shares of its length.
    share = np.linspace(0, 1, recorded.many)
    now = {side: np.stack([np.interp(share, np.linspace(0, 1, motion.many), places[:, axis]) for axis in range(3)], axis=1) for side, places in now.items()}
    worst = lambda far: 1000 * float(np.percentile(far, 95))
    out = {"led": max(worst(np.linalg.norm(now[side] - was[side], axis=1)) for side in SIDES)}
    before, after = (np.linalg.norm(places["Left"] - places["Right"], axis=1) for places in (was, now))
    if np.percentile(before, 95) < ALIKE:
        out["mirror"] = max(worst(after - before), 0.0)
    return out


def apart(motion):
    """How far (cm) hands, feet, head and hips are at the end from where they began."""
    return 100 * max(float(np.linalg.norm(motion.at(bone)[-1] - motion.at(bone)[0])) for bone in ENDS if bone in motion.body.of)


def turning(motion):
    """Trembling and flips, of each joint against the one above."""
    body, tremble, flip = motion.body, 0.0, 0.0
    if motion.many < 7:
        return {"tremble": 0.0, "flip": 0.0}
    for bone, above in zip(body.names, body.parent):
        if above < 0 or "Helper" in bone or any(word in bone for word in ("Eye", "Jaw", "Thumb", "Index", "Middle", "Ring", "Pinky")):
            continue
        own = Rotation.from_matrix(motion.own[:, body.of[bone]])
        turn = np.degrees((own[:-1].inv() * own[1:]).as_rotvec())
        size = np.linalg.norm(turn, axis=1)
        beside = np.pad(size, 1, mode="edge")
        flip = max(flip, float((size - np.maximum(beside[:-2], beside[2:])).max()))
        last = len(turn)
        for one in np.flatnonzero(size > tremble):
            for two in range(one + 1, min(one + 4, last - 1)):
                if size[two] <= tremble or turn[one] @ turn[two] >= -0.5 * size[one] * size[two]:
                    continue
                for three in range(two + 1, min(one + 5, last)):
                    if size[three] > tremble and turn[two] @ turn[three] < -0.5 * size[two] * size[three]:
                        tremble = max(tremble, float(min(size[one], size[two], size[three])))
    return {"tremble": tremble, "flip": flip}
