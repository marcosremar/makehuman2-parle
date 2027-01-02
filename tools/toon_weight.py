"""
Who does something with an arm or the head stands on legs, and not on a post: the last touch of a movement whose feet stay where they are (numpy and scipy).

    from toon_weight import carried
    clip, told = carried(worn, clip, name)      # worn = toon_clear.Worn; the very same clip when there was nothing to do

or  python tools/toon_weight.py BODY.glb CLIPS.json OUT.json [NAME ...]

It comes after all that straightens knees and lays arms at the side, for that would take it away again:

    weight    the hips go over to one leg by a centimetre or two where they did not, the pelvis gives on the other side and the knee there bends; the leg that carries stays as straight as it was, the feet stay
    leads     the hips turn a little to what an arm does, and do so before the chest; a head that turns takes the chest along after it
    free      an arm that hangs while the rest does something gives in the elbow and sways after the hips
    opens     of who talks with both hands, is glad or goes through papers the foot with nothing to carry turns out on its heel, the knee over it (the ankle stays where everybody has it)
    fingers   those of a hand that hangs or lies open and close a little, left and right each in its own time

What is held, or lies on the body, keeps its place under the hand: then the chest goes along and is not turned. "went" in `told`: how far (m) the chest and both hands went, picture by picture.

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_answer as answer  # noqa: E402
import toon_free as free  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_held as held  # noqa: E402
import toon_rest as rest  # noqa: E402
import toon_seat as seat  # noqa: E402
from toon_answer import OTHER, SIDES, UP, about_each  # noqa: E402
from toon_moves import unit  # noqa: E402
from toon_rest import about, part_of, rising  # noqa: E402

# The hips go to and fro by so much (m) at least, and from so far off the middle of their way (m, not at all and wholly) one leg carries and the other one has nothing to do.
GOES, CARRIES = 0.024, (0.002, 0.011)
# Who does it again and again goes over about so often (s).
OFTEN = 3.6
# Who is all in it stands so as well: they go over by so much (m), and both feet open to the side, the one that carries and the one that does not so far (degrees), the knees with them, and the pelvis may list more.
ALIVE = ("talkConversation", "talkHandsForward", "talkArmSide", "happyGesture", "officePapers")
GOES_ALIVE, OPEN_FEET, LISTS_ALIVE, STRAIGHT = 0.060, (7.0, 24.0), 8.5, 6.0
# So far (degrees) the knee that has nothing to carry bends, and the pelvis lists no more than this for it.
GIVES, LISTS = 25.0, 6.0
# The hips turn so far (degrees) to what an arm does, so much sooner (s) than it is done; and this share of what a head turns, the chest that of it, so much later than the head (s) and no more than the last (degrees).
TURNS, SOONER, HIPS_OF, CHEST_OF, AFTER, AT_MOST = 4.0, 0.14, 0.10, 0.20, 0.10, 6.0
# The arm that hangs: the upper arm and the forearm ahead (degrees) while the other one is up, and to and fro with the hips, so much later (s).
LETS, SWAYS, LATE = (3.0, 14.0), (2.0, 4.5), 0.22
# An arm goes out by so much of what the hip under it came out.
ROOM = 1.3
# A hand with nothing to do, as open and as shut as it gets, how long (s) each takes for it, and how much later one finger is than the one before it (s); and a finger of a hand that lies lifts by so much (degrees).
OPENS = ((.10, .20, .10), (.13, .24, .13), (.17, .28, .15), (.20, .30, .16), (.40, .88, .24), (.06, .10), .7)
SHUTS = ((.32, .52, .28), (.38, .60, .33), (.44, .68, .37), (.48, .72, .40), (.30, .92, .24), (.18, .30), 1.0)
TAKES, ONE_BY_ONE, TAPS = {"Left": (3.4, .10), "Right": (2.5, .55)}, .07, 7.0
SOFT = 0.35


def goes_over(whole, acts, ends, goes=GOES):
    """How far (m) to the left the hips should go beyond what they do, picture by picture."""
    feet = (whole.at("LeftFoot") + whole.at("RightFoot")) / 2
    there = ((whole.at("Hips") - feet) * whole.left).sum(1)
    lacks = max(goes - float(np.ptp(there)), 0.0)
    if lacks < 0.002:
        return np.zeros(len(there))
    both = whole.soft(acts["Left"] - acts["Right"], SOFT)
    own = there - there[0]
    if np.ptp(both) > 0.3:
        shape = both / np.abs(both).max()
    elif np.ptp(own) > 0.006:
        shape = own / np.abs(own).max()
    else:
        shape = whole.wave(OFTEN, -0.04)
    shape = whole.soft(shape, SOFT) * ends
    return lacks * shape / max(float(np.ptp(shape)), 1e-6)


def stands_on(whole, go, yaw, ends, opens=None):
    """The hips gone by `go` (m to the left) and turned by `yaw` (radians), and the leg that does not carry bent. `opens`: how far (degrees) the foot that carries is turned out, and the other one. All above the hips goes along without being turned."""
    legs = {side: (whole.at(side + "UpLeg").copy(), whole.at(side + "Leg").copy(), whole.since(side + "UpLeg").copy(), whole.since(side + "Leg").copy(), whole.at(side + "Foot").copy()) for side in SIDES}
    long = {side: np.linalg.norm(legs[side][4] - legs[side][0], axis=1) for side in SIDES}
    feet = (legs["Left"][4] + legs["Right"][4]) / 2
    there = ((whole.at("Hips") - feet) * whole.left).sum(1) + go
    middle = (there.max() + there.min()) / 2 if whole.loop else there[0]
    middle = np.clip(middle, there.min() + 0.3 * np.ptp(there), there.max() - 0.3 * np.ptp(there))
    wide = np.linalg.norm(legs["Left"][0] - legs["Right"][0], axis=1)
    # (What a leg is shorter by when its knee bends so far, and how far the pelvis lists for that.)
    roll, out, carries = np.zeros(len(go)), {}, {}
    for side, sign in SIDES.items():
        a, b = whole.legs[side]
        free_ = whole.soft(rising(-sign * (there - middle), *CARRIES) * ends, SOFT)
        carries[OTHER[side]] = free_
        out[side] = sign * np.radians(opens[0] + (opens[1] - opens[0]) * whole.soft(free_, 0.2)) * ends if opens else 0
        lacks = np.maximum(long[side] - np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(GIVES))), 0)
        roll += sign * np.clip(free_ * np.degrees(lacks / wide), 0, LISTS_ALIVE if opens else LISTS)
    # (The left side is the one that goes down when the pelvis turns to the left about the way ahead.)
    roll = -whole.soft(roll, 0.2) * ends
    keep = {name: whole.since(name).copy() for name in ("Spine", "Spine1", "Spine2", "Neck") if name in whole.body.of}
    whole.moved({**keep, "Hips": about(UP, yaw) @ about_each(whole.front, np.radians(roll)) @ whole.since("Hips")}, go[:, None] * whole.left)
    # The leg that carries is as long as it was: so high the hips are.
    ups = []
    for side in SIDES:
        far = legs[side][4] - whole.at(side + "UpLeg")
        high = long[side]
        if opens:   # (and who is all in it stands straight on it, but for a knee that is bent on purpose)
            a, b = whole.legs[side]
            had = np.degrees(np.arccos(np.clip((high ** 2 - a * a - b * b) / (2 * a * b), -1, 1)))
            straight = np.maximum(high, np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(STRAIGHT))))
            high = high + (straight - high) * whole.soft(carries[side] * rising(-had, -40.0, -24.0), 0.2) * ends
        ups.append(np.sqrt(np.maximum(high ** 2 - (far[:, [0, 2]] ** 2).sum(1), 1e-6)) + far[:, 1])
    whole.P += np.minimum(*ups)[:, None, None] * UP
    whole.changed.add("Hips")
    whole.placed()
    for side in SIDES:
        answer.legged(whole, side, *legs[side])
        if opens:
            opened(whole, side, legs[side][4], out[side])
    whole.placed()
    return float(np.abs(roll).max())


def opened(whole, side, ankle, turn):
    """A foot turned (radians) about the upright through its ankle, and the knee as far round the line from hip to ankle."""
    spin = about_each(unit(ankle - whole.at(side + "UpLeg")), -turn)   # (that line points down)
    for name, by in ((side + "UpLeg", spin), (side + "Leg", spin), (side + "Foot", about(UP, turn)), (side + "ToeBase", about(UP, turn))):
        if name in whole.body.of:
            whole.T[:, whole.body.of[name]] = by @ whole.since(name)
            whole.changed.add(name)


def turns_after(whole, yaw, hangs):
    """The chest turned by `yaw` (radians) under a head that goes on looking where it looked; an arm that hangs goes round with it, one that is up shows what it showed."""
    new = {name: about(UP, part * yaw) @ whole.since(name) for name, part in (("Spine", .35), ("Spine1", .7), ("Spine2", 1.0), ("Neck", .5)) if name in whole.body.of}
    for side in SIDES:
        new[side + "Shoulder"] = about(UP, yaw) @ whole.since(side + "Shoulder")
        spin = about(UP, yaw * hangs[side])
        for name in (side + "Arm", side + "ForeArm", side + "Hand", *whole.fingers[side]):
            if name in whole.body.of:
                new[name] = spin @ whole.since(name)
    whole.moved(new, np.zeros((len(yaw), 3)))


def beside_it(whole):
    """How far (m) each hip is out from under its shoulder."""
    return {side: sign * ((whole.at(side + "UpLeg") - whole.at(side + "Arm")) * whole.left).sum(1) for side, sign in SIDES.items()}


def lets_go(whole, acts, sway, hangs, still, was):
    """The arm that hangs while the other one, or the head, is at it. `was`: how the hips were beside it (`beside_it`): where one came out to the hand, the arm makes room."""
    done, now = [], beside_it(whole)
    for side, sign in SIDES.items():
        if still[side] or hangs[side].max() < 0.5:
            continue
        wide = sign * ROOM * hangs[side] * np.maximum(now[side] - was[side], 0) / sum(whole.body.arm[side])
        away = about_each(whole.front, wide)
        whole.put(side, *(away @ whole.since(side + part) for part in ("Arm", "ForeArm", "Hand")))
        if hangs[side].min() < 0.5:
            continue
        up = whole.late(whole.soft(acts[OTHER[side]], SOFT), LATE)
        up = up - up.min()
        to, fore = (np.radians(hangs[side] * (let * up + sways * sign * whole.late(sway, LATE + more))) for let, sways, more in zip(LETS, SWAYS, (0.0, 0.08)))
        # (Never farther back than it hung: there is the seat.)
        fore = np.maximum(fore, to)
        one, two = about_each(whole.left, -to), about_each(whole.left, -fore)
        whole.put(side, one @ whole.since(side + "Arm"), two @ whole.since(side + "ForeArm"), two @ whole.since(side + "Hand"))
        done.append(side)
    return done


def plays(whole, hangs, still, lies):
    """Fingers that are never quite the same twice."""
    done, last = [], np.arange(len(whole.times))
    for side in SIDES:
        seconds, turn = TAKES[side]
        if still[side]:
            continue
        hand = whole.since(side + "Hand")
        if hangs[side].max() > 0.5:
            wide, shut = (grip.digits(held.marks_of(whole.worn)["hands"], side, grip.flat(shape)) for shape in (OPENS, SHUTS))
            for name in whole.fingers[side]:
                finger = next((number for number, word in enumerate(("Thumb",) + tuple(grip.FINGERS)) if word in name), 0)
                wave = whole.late(0.7 * whole.wave(seconds, turn) + 0.3 * whole.wave(0.6 * seconds, 1.7 * turn), ONE_BY_ONE * finger)
                one, two = (shape.get(name, shape.get(name[:-1] + "3"))[0] for shape in (wide, shut))
                goal = part_of(np.repeat(one[None], len(last), 0), np.repeat(two[None], len(last), 0), 0.5 + 0.5 * wave)
                whole.T[:, whole.body.of[name]] = part_of(whole.since(name), hand @ goal, hangs[side])
                whole.changed.add(name)
            done.append(side)
        elif lies[side]:
            for number, finger in enumerate(grip.FINGERS[:3]):
                # (One after the other, and for a moment only.)
                lift = np.radians(TAPS) * np.clip(whole.wave(1.5 * seconds, turn - 0.11 * number), 0, 1) ** 2
                names = [name for name in whole.fingers[side] if finger in name]
                along = unit(whole.at(f"{side}Hand{finger}2") - whole.at(f"{side}Hand{finger}1"))
                axis = unit(np.cross(along, hand @ whole.hands[side][:, 1]))
                for name in names:
                    whole.T[:, whole.body.of[name]] = about_each(-axis, lift) @ whole.since(name)
                    whole.changed.add(name)
            done.append(side)
    whole.placed()
    return done


def carried(worn, clip, name=""):
    """The movement of somebody who stands on two legs, and what was done."""
    times = np.asarray(clip["times"], float)
    if name in answer.ACTS or len(times) < 10 or times[-1] - times[0] < 0.8 or "speed" in clip or "rests" in clip:   # (who dances or weeps has a weight of their own)
        return clip, {}
    whole, told = answer.Whole(worn, clip), {}
    if not whole.whole or len(whole.times) != len(times):
        return clip, {}
    whole.hands = held.marks_of(worn)["hands"].hand
    holds, props = held.holding(worn, whole.W), clip.get("props", {})
    takes = {side for thing in props.values() for _, _, hand in thing.get("held", ()) for side in SIDES if hand in (side.lower(), "both")}
    still = {side: side in takes or bool(np.max(holds[side]) > 0.5) for side in SIDES}
    hangs = {side: whole.even(free.hanging(whole.P, whole.T, whole.body.of, side, whole.times, whole.loop, (0.55, 0.75)), 0.3) for side in SIDES}
    sits = bool(seat.sits(worn, whole.P, whole.W).any())
    if sits or not answer.seat_of_feet(whole):
        # (The arm of who sits points down too, but its hand lies on the thigh: shut there, it would go into it.)
        fingers = plays(whole, {side: row * (not sits) for side, row in hangs.items()}, still, {side: sits for side in SIDES})
        return (whole.written(), {"fingers": fingers}) if fingers else (clip, {})
    top = whole.at("Spine2").copy()
    acts = {side: whole.soft(answer.raised(whole, side)[0], 0.2) * (side not in takes) for side in SIDES}
    busy = max(float(np.ptp(row)) for row in acts.values()) > 0.3
    face, chest = (np.unwrap(np.arctan2(row[:, 0, 2], row[:, 2, 2])) for row in (whole.since("Head"), whole.since("Spine2")))
    looks = whole.soft(face - chest, 0.15)
    looks = looks - looks[0]
    # A gesture begins and ends as everybody stands; who goes on and on does not.
    left = np.minimum(times - times[0], times[-1] - times)
    ends = np.ones(len(times)) if whole.loop and not busy and (takes or times[-1] > 5) else whole.soft(rising(left, 0.12, 0.75), 0.1)
    lies = any(rest.touching(whole, side).max() > 0.5 for side in SIDES)
    if not (takes or lies) and np.ptp(looks) > np.radians(6):
        along = CHEST_OF * ends * whole.late(looks, AFTER)
        along = along * min(1.0, np.radians(AT_MOST) / max(float(np.abs(along).max()), 1e-6))
        turns_after(whole, along, hangs)
        told["takes along"] = round(float(np.degrees(np.ptp(along))), 1)
    alive = name in ALIVE
    go = goes_over(whole, acts, ends, GOES_ALIVE if alive else GOES)
    feet = (whole.at("LeftFoot") + whole.at("RightFoot")) / 2
    sway = ((whole.at("Hips") - feet) * whole.left).sum(1) + go
    sway = np.clip((sway - sway[0]) / (GOES / 2), -1, 1)
    to = acts["Right"] - acts["Left"]   # (to the side of the arm that is up the other shoulder turns: the chest looks to the left of a right hand that goes ahead)
    yaw = np.radians(TURNS) * whole.soft(np.where(np.abs(to) > 1e-6, to, 0), SOFT) + HIPS_OF * looks
    yaw = yaw + np.radians(0.4 * TURNS) * whole.late(sway, 0.1) * (np.ptp(yaw) < np.radians(1.5))
    was = beside_it(whole)
    told["lists"] = round(stands_on(whole, go, ends * whole.late(yaw - yaw[0], -SOONER), ends, OPEN_FEET if alive else None), 1)
    told["goes"] = round(1000 * float(np.ptp(go)))
    told["free"] = lets_go(whole, acts, sway * ends, hangs, still, was)
    told["fingers"] = plays(whole, hangs, still, {side: False for side in SIDES})
    clip = whole.written()
    if props:   # (what is held, or lies between both hands, goes along; the chest was only carried, not turned)
        went = whole.at("Spine2") - top
        told["went"] = went.round(5).tolist()
        clip = {**clip, "props": {thing: answer.carried(one, went) for thing, one in props.items()}}
    return clip, told


def main(argv):
    import toon_clear
    glb, source, out, *names = argv
    worn, clips = toon_clear.Worn.read(glb), json.loads(Path(source).read_text(encoding="utf-8"))["clips"]
    for name in names or list(clips):
        clips[name], told = carried(worn, clips[name], name)
        print(f"  {name:24s}{ {word: what for word, what in told.items() if word != 'went'} }")
    Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=lambda one: one.tolist()), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
