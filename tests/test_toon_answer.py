"""The body answers the arm, hands wave, point and hang as people's do (`tools/toon_answer.py`), on the made-up person of `test_toon_clear.py`; the movements are made here: `python tests/test_toon_answer.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_answer as A  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_motion  # noqa: E402
import toon_rest as R  # noqa: E402
from test_toon_free import OF, WORN, clip_of, places  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import unit  # noqa: E402

BODY = WORN.body
AHEAD, UP, OUT = np.array((0.0, 0, 1)), np.array((0.0, 1, 0)), np.array((1.0, 0, 0))
DOWN = (.15, -1, 0), (.12, -1, .2), (.12, -1, .2), AHEAD
STIFF = ((.1, .1, .1),) * 4 + ((.6, .5, .1), (0, .1), .3)
LOOP = lambda t: np.sin(np.pi * t / 4) ** 2  # noqa: E731


def moved(left=lambda t: DOWN, right=lambda t: DOWN, seconds=4.0, shape=STIFF, **more):
    """Who stands while the arms point these ways: (upper arm, forearm, hand, thumb), each told for the left one."""
    clip = clip_of(seconds)
    times = np.array(clip["times"])
    arms = R.Carried(WORN, clip)
    for side, sign, tell in (("Left", 1, left), ("Right", -1, right)):
        rows = [np.array([np.broadcast_to(way, 3) for way in ways], float) * (sign, 1, 1) for ways in zip(*(tell(t) for t in times))]
        arms.put(side, *R.built(BODY, side, *(A.unit(row) for row in rows)))
        arms.bend(side, {name: turn[0] for name, turn in grip.digits(A.held.marks_of(WORN)["hands"], side, grip.flat(shape)).items()}, np.ones(len(times)))
    return {**arms.written(), **more}


def between(one, two, u):
    return tuple(A.unit((1 - u) * A.unit(np.asarray(a, float)) + u * A.unit(np.asarray(b, float))) for a, b in zip(one, two))


def at(clip, bone):
    return places(clip)[0][:, OF[bone]]


def since(clip, bone):
    return places(clip)[1][:, OF[bone]] @ BODY.world[OF[bone]].T


def test_it_is_a_step_of_the_movements_between_standing_and_the_arms():
    names = [name for name, _ in toon_motion.STEPS]
    assert names.index("stand") < names.index("answer") < names.index("arms")


def test_the_trunk_follows_a_hand_and_the_feet_stay():
    out = (.1, -.1, 1), (.1, 0, 1), (.1, 0, 1), (0, 1, 0)
    clip = moved(right=lambda t: between(DOWN, out, LOOP(t)))
    new, told = A.repaired(WORN, clip)
    chest = since(new, "Spine2")[:, :, 2]
    yaw = np.degrees(np.arctan2(chest[:, 0], chest[:, 2]))
    middle = len(yaw) // 2
    assert 3 < yaw[middle] < 12 and abs(yaw[0]) < 2, yaw[::10].round(1)          # the right shoulder comes ahead: the chest turns to the left
    assert np.abs(np.diff(yaw, 2)).max() < .25, "softly"
    hips = at(new, "Hips")[:, 0] - at(clip, "Hips")[:, 0]
    assert -.06 < hips[middle] < -.008, "the weight goes over to the leg of that arm"
    for side in A.SIDES:
        for bone in ("Foot", "ToeBase"):
            if side + bone in OF:
                assert np.linalg.norm(at(new, side + bone) - at(clip, side + bone), axis=1).max() < .001, (side, bone)
    assert np.abs(since(new, "Head") - since(clip, "Head")).max() < .001, "the head looks where it looked"
    assert told["answers"]["turn"] > 3


def test_who_only_stands_breathes_and_shifts_the_weight_and_goes_round():
    clip = moved(seconds=8.0)
    new, _ = A.repaired(WORN, clip)
    hips = at(new, "Hips")[:, 0]
    assert .03 < np.ptp(hips) < .10, np.ptp(hips)
    lifts = since(new, "LeftShoulder") if "LeftShoulder" in OF else since(new, "Spine2")
    assert np.ptp(lifts[:, 1, 0]) > .03 or np.ptp(lifts[:, 1, 2]) > .03
    P, _ = places(new)
    assert np.linalg.norm(P[0] - P[-1], axis=1).max() < .002


def test_a_foot_that_slides_off_and_back_stays():
    clip = moved(seconds=3.0)
    turns = dict(clip["turns"])
    many = len(clip["times"])
    off = np.radians(8) * np.sin(np.pi * np.linspace(0, 1, many)) ** 2
    row = OF["LeftUpLeg"]
    above = BODY.world[BODY.parent[row]]
    turns["LeftUpLeg"] = A.held_keys(np.swapaxes(np.repeat(above[None], many, 0), 1, 2) @ A.about(AHEAD, off) @ BODY.world[row])
    clip = {**clip, "turns": turns}
    was = at(clip, "LeftFoot")
    assert np.ptp(was[:, 0]) > .05, "it slides"
    new, told = A.repaired(WORN, clip)
    assert list(told["planted"]) == ["Left"]
    for side in A.SIDES:
        assert np.linalg.norm(at(new, side + "Foot") - at(clip, side + "Foot")[0], axis=1).max() < .003, side


def waves(t):
    """The forearm falls to and fro before the face, as a salute."""
    fall = .5 + .45 * np.sin(2 * np.pi * 1.5 * t)
    fore = (-.25 * fall, 1, .9 * fall)
    return (.45, -.35, .6), fore, fore, (-1, 0, .2)


def test_a_hand_that_waves_stands_upright_beside_the_head_and_swings_aside():
    clip = moved(right=waves)
    new, told = A.repaired(WORN, clip)
    assert told["waves"]
    fore = A.unit(at(new, "RightHand") - at(new, "RightForeArm"))
    ahead, aside = np.degrees(np.arcsin(fore[:, 2])), np.degrees(np.arctan2(-fore[:, 0], fore[:, 1]))
    assert ahead.max() < 16 and np.ptp(ahead) < 8, "it does not fall forward"
    assert np.ptp(np.percentile(aside, (5, 95))) > 22 and aside.min() > -12
    tips = at(new, "RightHandMiddle1")
    assert (-tips[:, 0]).min() > .11, "clear of the head"
    palm = since(new, "RightHand") @ A.held.marks_of(WORN)["hands"].hand["Right"][:, 1]
    assert palm[:, 2].min() > .75, "and the palm looks ahead"


def test_the_elbow_of_a_raised_arm_is_lower_than_the_shoulder():
    beside = lambda t: between(DOWN, ((1, -.05, .2), (.85, .5, .2), (.85, .5, .2), (-.5, .85, 0)), np.interp(t, [0, 1, 3, 4], [0, 1, 1, 0]))
    for clip, step in ((moved(right=waves), "waves"), (moved(right=beside), "corners")):
        new, told = A.repaired(WORN, clip)
        assert "Right" in told[step], (step, told)
        up = lambda c, low, high: A.unit(at(c, high) - at(c, low))[:, 1][len(c["times"]) // 2]
        assert up(new, "RightArm", "RightForeArm") < -.4 and up(new, "RightForeArm", "RightHand") > .5, (step, up(new, "RightArm", "RightForeArm"), up(new, "RightForeArm", "RightHand"))


def test_who_talks_with_both_hands_does_not_wave():
    _, told = A.repaired(WORN, moved(left=waves, right=waves))
    assert "waves" not in told


def test_a_hand_that_points_closes_the_other_fingers():
    claw = ((.05, .10, .05), (.5, .6, .3), (.5, .7, .3), (.6, .7, .3), (.5, .6, .1), (.1, .1), .3)
    out = (.1, .15, .9), (-.1, .55, .9), (-.1, .9, .7), (-1, 0, .2)
    clip = moved(right=lambda t: between(DOWN, out, min(1, 2 * LOOP(t))), shape=claw)
    new, told = A.repaired(WORN, clip)
    assert told["points"]
    whole = A.Whole(WORN, new)
    middle = len(whole.times) // 2
    bends = {finger: whole.bends("Right", finger)[middle] for finger in grip.FINGERS}
    assert bends["Index"] < 20 and min(bends[finger] for finger in ("Middle", "Ring", "Pinky")) > 120, bends
    index = since(new, "RightHand")[middle] @ A.unit(BODY.at("RightHandIndex2") - BODY.at("RightHandIndex1")) if "RightHandIndex2" in OF else None
    arm = A.unit(at(new, "RightHand") - at(new, "RightArm"))[middle]
    assert index is None or index @ arm > np.cos(np.radians(22)), "the finger goes on the line of the arm"
    assert np.linalg.norm(at(new, "RightHand") - at(new, "RightArm"), axis=1)[middle] > .95 * sum(BODY.arm["Right"])


def test_the_free_arm_answers_and_the_held_one_is_no_post():
    out = (.9, -.05, .35), (.6, .6, .35), (.6, .7, .3), (0, .3, .9)
    clip = moved(right=lambda t: between(DOWN, out, LOOP(t)))
    new, told = A.repaired(WORN, clip)
    assert told.get("alive") == ["Right"] and "Left" in told["at ease"], told
    free = at(new, "LeftHand") - at(new, "LeftArm")
    assert .02 < np.linalg.norm(np.ptp(free, axis=0)) < .20, np.ptp(free, axis=0)
    hips = at(new, "Hips")
    assert .004 < np.ptp(hips[:, 0]) < .06, np.ptp(hips[:, 0])
    pull = np.linalg.norm(np.diff(free, 2, axis=0), axis=1)
    assert pull.max() < .004, "calmly"


def test_both_arms_held_far_ahead_come_to_the_waist_with_the_palms_to_each_other():
    out = (.1, -.25, 1), (.05, .05, 1), (.05, .05, 1), (-1, 0, 0)
    clip = moved(*[lambda t: between(DOWN, out, LOOP(t))] * 2)
    new, told = A.repaired(WORN, clip)
    assert set(told["nearer"]) == {"Left", "Right"}, told
    middle = len(new["times"]) // 2
    far = lambda one: (at(one, "LeftHand") - at(one, "LeftArm"))[middle, 2]  # noqa: E731
    assert far(new) < .8 * far(clip), (far(clip), far(new))
    assert at(new, "LeftForeArm")[middle, 1] < at(clip, "LeftForeArm")[middle, 1], "the elbow goes down"
    assert .03 < (at(new, "RightHand") - at(new, "LeftHand"))[middle, 1] < .15, "one hand leads, the other follows lower: level they hold a box"


def test_a_hand_in_the_air_goes_on_where_its_forearm_goes():
    """After the arms have gone round a belly or a breast: a wrist bent back, and one that hangs."""
    low = ((.25, -1, .1), (.1, .1, 1))
    for tilt in (.55, -.55):
        bent = (*low, (.1, .1 + tilt, 1), (-1, .1, .2))
        clip = moved(right=lambda t: between(DOWN, bent, LOOP(t)))
        new, told = A.in_line(WORN, clip)
        i = len(new["times"]) // 2
        way = lambda c: unit((at(c, "RightHandMiddle1") - at(c, "RightHand"))[i])  # noqa: E731
        fore = lambda c: unit((at(c, "RightHand") - at(c, "RightForeArm"))[i])  # noqa: E731
        was, now = (np.degrees(np.arccos(way(c) @ fore(c))) for c in (clip, new))
        assert was > 22 and now < 14, (was, now)
        assert list(told) == ["Right"] and np.abs(at(new, "RightHand") - at(clip, "RightHand")).max() < .002
    still = moved()
    assert A.in_line(WORN, still)[0] is still, "an arm that hangs is left alone"


def test_hands_that_talk_are_one_open_hand_with_the_fingers_together():
    bends = np.array(A.OPEN[:4]).sum(1)
    assert np.degrees(np.ptp(bends)) < 10 and A.OPEN[6] == 1.0, "a rake, or a claw"


def test_arms_that_do_nothing_hang_each_in_its_own_way_and_drift():
    clip = moved()
    new, _ = A.eased(WORN, clip)
    left, right = (at(new, side + "Hand") - at(new, side + "Arm") for side in ("Left", "Right"))
    middle = slice(len(left) // 4, -len(left) // 4)
    assert np.abs(left[middle, 2] - right[middle, 2]).mean() > .01
    assert .001 < np.ptp(left[middle, 2]) < .08, "slowly and little"
    assert np.abs(np.diff(left, 2, axis=0)).max() < .001
    assert np.linalg.norm(at(new, "Head") - at(clip, "Head"), axis=1).max() < .015, "it only breathes"
    kept = A.RISES, A.COLLARS
    A.RISES = A.COLLARS = 0.0
    try:
        still, _ = A.eased(WORN, clip)
    finally:
        A.RISES, A.COLLARS = kept
    assert np.allclose(at(still, "Head"), at(clip, "Head")), "and without the breath the head stays where it is"


def test_one_who_waves_in_a_hurry_waves_slower_and_longer_and_the_other_arm_hangs():
    bent = (.3, -1, .2), (-.2, -.8, .8), (-.2, -1, .5), (0, 1, 1)
    quick = moved(left=lambda t: bent, right=lambda t: waves(2 * t), seconds=1.0)
    slow = A.unhurried(WORN, quick)
    long = slow["times"][-1]
    assert long > 1.6 * quick["times"][-1], long
    assert len(slow["hips"]) == len(slow["times"]) == len(slow["turns"]["RightArm"])
    assert A.unhurried(WORN, slow) is slow, "once is enough"
    new, told = A.repaired(WORN, slow)
    assert told["waves"]["Left"] == "hangs", told
    down = unit(at(new, "LeftHand") - at(new, "LeftArm"))[:, 1]
    assert np.median(down) < -.9
    still = moved()
    assert A.unhurried(WORN, still) is still


def test_a_chin_is_not_thrown_up():
    clip = clip_of(4, Head=lambda t: (-np.radians(30) * LOOP(t), 0, 0))
    up = lambda one: np.degrees(np.arcsin(since(one, "Head")[:, 1, 2])).max()  # noqa: E731
    new, told = A.repaired(WORN, clip)
    assert up(clip) > 25 and up(new) < 11, (up(clip), up(new))


def test_the_weight_of_who_stands_goes_over_while_the_feet_stand_and_what_is_held_goes_along():
    clip = moved()
    track = np.concatenate([at(clip, "RightHand"), np.tile([0, 0, 0, 1.0], (len(clip["times"]), 1))], 1)
    clip["props"] = {"cup": {"track": track.tolist(), "held": [[0, 4, "right"]]}}
    new, went = A.eased(WORN, clip, shifts=True)
    assert .015 < np.ptp(at(new, "Hips")[:, 0]) < .08
    for side in ("Left", "Right"):
        assert np.linalg.norm(at(new, side + "Foot") - at(clip, side + "Foot"), axis=1).max() < .004, side
    off = np.linalg.norm(np.array(new["props"]["cup"]["track"])[:, :3] - at(new, "RightHand"), axis=1)
    assert off.max() < .002, "the cup stays in the hand"
    assert np.abs(since(new, "RightHand") - since(clip, "RightHand")).max() < 1e-3, "and nobody spills"


def test_the_breath_of_who_stands_is_seen_and_no_more_than_that():
    for new in (A.eased(WORN, moved(seconds=8.4))[0], A.repaired(WORN, moved(seconds=8.4), "idleFemale")[0]):
        breast = at(new, "Spine2") + since(new, "Spine2") @ [0, .05, .16] - at(new, "Hips")
        rises = np.percentile(breast[:, 1], 97) - np.percentile(breast[:, 1], 3)
        assert .003 < rises < .018, rises


def test_a_trunk_is_no_block_the_chest_comes_before_the_hips():
    clip = clip_of(3, **{name: lambda t: (np.radians(12) * np.exp(-((t - 1.5) / .25) ** 2), 0, 0) for name in ("Spine2",)})
    new, _ = A.eased(WORN, clip)
    down = lambda one, bone: -since(one, bone)[:, 1, 2]  # noqa: E731
    first, chest, hips = (int(np.argmax(np.abs(row - row[0]))) for row in (down(clip, "Spine2"), down(new, "Spine2"), down(new, "Hips")))
    assert first < chest < hips <= first + 6, (first, chest, hips)
    assert np.linalg.norm(at(new, "LeftFoot") - at(clip, "LeftFoot"), axis=1).max() < .004


def test_the_three_who_just_stand_are_not_the_same():
    new = {name: A.repaired(WORN, moved(seconds=8.0), name)[0] for name in ("idle", "idleBreathing", "idleFemale")}
    hips = {name: at(one, "Hips")[:, 0] for name, one in new.items()}
    assert np.ptp(hips["idle"]) > 2 * np.ptp(hips["idleBreathing"]), "one goes from leg to leg"
    assert abs(np.median(hips["idleFemale"]) - np.median(hips["idleBreathing"])) > .03, "one stays over one leg"
    looks = {name: np.ptp(since(one, "Head")[:, 0, 2]) for name, one in new.items()}
    assert looks["idle"] > .25 > looks["idleBreathing"], looks


def test_a_gesture_that_is_over_early_ends_sooner_and_one_that_is_not_stays():
    out = (.1, -.1, 1), (.1, 0, 1), (.1, 0, 1), (0, 1, 0)
    clip = moved(right=lambda t: between(DOWN, out, np.sin(np.pi * min(t, 2) / 2) ** 2), seconds=4.0)
    new = A.unhurried(WORN, clip)
    assert new["times"][-1] < 3.3 and len(new["hips"]) == len(new["times"]) == len(new["turns"]["RightArm"]), new["times"][-1]
    assert np.abs(at(new, "RightHand")[-1] - at(clip, "RightHand")[-1]).max() < .02
    assert A.unhurried(WORN, new) is new, "once is enough"
    busy = moved(right=lambda t: between(DOWN, out, LOOP(t)))
    assert A.unhurried(WORN, busy) is busy


def test_an_open_palm_comes_to_the_waist():
    begs = (.05, -.05, 1), (.05, .05, 1), (.05, .05, 1), (1, .1, 0)
    clip = moved(right=lambda t: between(DOWN, begs, min(1, 2 * LOOP(t))))
    new, told = A.repaired(WORN, clip)
    middle = len(clip["times"]) // 2
    assert told["offers"]
    assert at(new, "RightForeArm")[middle, 1] < at(new, "RightArm")[middle, 1] - .6 * BODY.arm["Right"][0], "the elbow is low"
    palm = since(new, "RightHand") @ A.held.marks_of(WORN)["hands"].hand["Right"][:, 1]
    assert palm[middle, 1] > .6, "and the palm still looks up"


def test_one_hand_alone_offers_a_level_flat_palm():
    begs = (.05, -.05, 1), (.05, .05, 1), (.05, .05, 1), (1, .1, 0)
    clip = moved(right=lambda t: between(DOWN, begs, min(1, 2 * LOOP(t))))
    new, told = A.repaired(WORN, clip)
    middle = len(clip["times"]) // 2
    hand = since(new, "RightHand") @ A.held.marks_of(WORN)["hands"].hand["Right"]
    assert hand[middle, 1, 1] > .8, "the palm looks up"
    assert abs(hand[middle, 1, 0]) < .35, "and the hand is not tipped back"
    assert abs(unit(at(new, "RightHand") - at(new, "RightForeArm"))[middle, 1]) < .3, "nor is the forearm steep"
    whole = A.Whole(WORN, new)
    assert max(whole.bends("Right", finger)[middle] for finger in grip.FINGERS) < 25, "and no finger curls"


def test_who_talks_does_not_hold_the_hands_up():
    up = (.4, -.6, .5), (.1, 1, .3), (.1, 1, .3), (-.3, 0, -1)
    clip = moved(left=lambda t: between(DOWN, up, min(1, 2 * LOOP(t))), right=lambda t: between(DOWN, up, min(1, 2 * LOOP(t))))
    new, told = A.repaired(WORN, clip)
    middle, high = len(clip["times"]) // 2, {}
    for side in A.SIDES:
        high[side] = (at(new, side + "HandMiddle1") - at(new, side + "Arm"))[middle, 1]
        assert high[side] < (at(clip, side + "HandMiddle1") - at(clip, side + "Arm"))[middle, 1] - .03, side
    assert abs(high["Left"] - high["Right"]) > .02, "and one is not the mirror of the other"


def test_arms_thrown_up_are_joy_and_stay():
    """A chin thrown up with them, and short arms, left the fists under the crown: taken for the hands of who talks, they came down before the belly."""
    up, fist = ((.35, .45, .6), (.15, 1, .1), (.15, 1, .1), (-.3, 0, -1)), ((1.3, 1.5, .8),) * 4 + ((.3, .8, .75), (.3, .4), .6)
    thrown = {"left": lambda t: between(DOWN, up, min(1, 2 * LOOP(t))), "right": lambda t: between(DOWN, up, min(1, 2 * LOOP(t))), "shape": fist}
    clip = moved(**thrown)
    middle = len(clip["times"]) // 2
    for name in ("", "cheering"):
        new, told = A.repaired(WORN, clip, name)
        assert not {"lowered", "nearer", "waves"} & set(told), (name, told)
        for side in A.SIDES:
            assert np.linalg.norm((at(new, side + "Hand") - at(clip, side + "Hand"))[middle]) < .05, (name, side)


def test_who_does_not_talk_keeps_the_fists_and_the_chin():
    before, fist = ((.3, -1, .2), (-.1, .2, 1), (-.1, .2, 1), (0, 1, 0)), ((1.3, 1.5, .8),) * 4 + ((.3, .8, .75), (.3, .4), .6)
    clip = moved(left=lambda t: between(DOWN, before, LOOP(t)), right=lambda t: between(DOWN, before, LOOP(t)), shape=fist)
    assert "loose" in A.repaired(WORN, clip, "talking")[1] and "loose" not in A.repaired(WORN, clip, "excited")[1]
    back = clip_of(4, Head=lambda t: (-np.radians(30) * LOOP(t), 0, 0))
    assert "chin" in A.repaired(WORN, back)[1] and "chin" not in A.repaired(WORN, back, "laughing")[1]


def test_the_arms_of_who_walks_go_behind_the_body_too():
    def swing(t, late):
        a = np.radians(18 + 9 * np.sin(2 * np.pi * (t + late)))           # never behind
        way = lambda a: (.15, -np.cos(a), np.sin(a))
        return way(a), way(a + .2), way(a + .2), AHEAD
    clip = moved(left=lambda t: swing(t, 0), right=lambda t: swing(t, .5), seconds=1.0, speed=[0, 0, 1.2])
    new, told = A.repaired(WORN, clip)
    assert set(told) == {"swings", "stride"} and set(told["swings"]) == set(A.SIDES), told
    for side in A.SIDES:
        way = at(new, side + "Hand") - at(new, side + "Arm")
        far = np.degrees(np.arctan2(way[:, 2], -way[:, 1]))
        assert far.min() < -14 and 12 < far.max() < 30, (side, far.min(), far.max())
    P, _ = places(new)
    assert np.linalg.norm(P[0] - P[-1], axis=1).max() < .002, "and it goes round"


def test_the_steps_of_who_walks_get_shorter_and_the_floor_slower():
    leg = lambda k: lambda t: (np.radians(22) * np.sin(2 * np.pi * (t + k)), 0, 0)  # noqa: E731
    clip = {**clip_of(1, LeftUpLeg=leg(0), RightUpLeg=leg(.5)), "speed": [0, 0, 1.2]}
    new, told = A.repaired(WORN, clip)
    assert abs(new["speed"][2] - 1.2 * told["stride"]) < 1e-6
    long = lambda one: np.ptp(at(one, "LeftFoot")[:, 2])  # noqa: E731
    assert abs(long(new) / long(clip) - told["stride"]) < .03, (long(new), long(clip))
    assert np.abs(at(new, "LeftFoot")[:, 1] - at(clip, "LeftFoot")[:, 1]).max() < .004, "no foot leaves the floor for it"


def test_who_stands_has_the_knees_nearly_straight_and_a_dip_that_is_meant_stays():
    def stands(down):
        clip = clip_of(3.0)
        whole = A.Whole(WORN, clip)
        legs = {s: [whole.at(s + "UpLeg").copy(), whole.at(s + "Leg").copy(), whole.since(s + "UpLeg").copy(), whole.since(s + "Leg").copy(), whole.at(s + "Foot").copy()] for s in A.SIDES}
        whole.P += (-down(whole.times))[:, None, None] * UP
        whole.changed.add("Hips")
        for s in A.SIDES:
            A.legged(whole, s, *legs[s])
        whole.placed()
        return whole
    def knees(whole):
        return np.max([np.degrees(np.arccos(np.clip((unit(whole.at(s + "Leg") - whole.at(s + "UpLeg")) * unit(whole.at(s + "Foot") - whole.at(s + "Leg"))).sum(1), -1, 1))) for s in A.SIDES], axis=0)
    some = stands(lambda t: .010 + 0 * t)
    feet, before = some.at("LeftFoot").copy(), knees(some)
    A.upright(some, {})
    assert before.min() > 12 and knees(some).max() < 8, (before.min(), knees(some).max())
    assert np.linalg.norm(some.at("LeftFoot") - feet, axis=1).max() < .002
    deep = stands(lambda t: .010 + .06 * np.sin(np.pi * t / 3) ** 2)
    low = knees(deep).max()
    A.upright(deep, {})
    assert abs(knees(deep).max() - low) < 4, "who bends the knees for something goes on doing it"


def test_the_feet_of_who_walks_do_not_go_through_each_other():
    leg = lambda k: lambda t: (np.radians(22) * np.sin(2 * np.pi * (t + k)), 0, 0)  # noqa: E731
    new, _ = A.repaired(WORN, {**clip_of(1, LeftUpLeg=leg(0), RightUpLeg=leg(.5)), "speed": [0, 0, 1.2]})
    assert (at(new, "LeftFoot") - at(new, "RightFoot"))[:, 0].min() > .15


if __name__ == "__main__":
    run_all(globals(), "the answers of the body")
