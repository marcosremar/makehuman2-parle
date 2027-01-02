"""Who does something stands on two legs, with an arm and fingers that are never quite still (`tools/toon_weight.py`), on the made-up person of `test_toon_clear.py`: `python tests/test_toon_weight.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_faces  # noqa: E402
import toon_motion  # noqa: E402
import toon_weight as W  # noqa: E402
from test_toon_answer import BODY, DOWN, LOOP, at, between, moved, since  # noqa: E402
from test_toon_free import WORN  # noqa: E402
from toon_answer import held_keys  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import unit  # noqa: E402
from toon_rest import about  # noqa: E402

SIDES, UP = ("Left", "Right"), np.array((0.0, 1, 0))
OUT = (.1, -.5, 1), (.1, 0, 1), (.1, 0, 1), (0, 1, 0)


def gesture():
    return moved(right=lambda t: between(DOWN, OUT, LOOP(t)))


def looking(far=35):
    """A head that turns far to the left and comes back."""
    clip = moved()
    spin = np.radians(far) * LOOP(np.asarray(clip["times"]))
    head, neck = BODY.of["Head"], BODY.of["Neck"]
    own = np.repeat((BODY.world[neck].T @ BODY.world[head])[None], len(spin), 0)
    own = BODY.world[neck].T @ about(UP, spin) @ BODY.world[neck] @ own
    return {**clip, "turns": {**clip["turns"], "Head": held_keys(own)}}


def bends(clip):
    """How far (degrees) each knee is bent."""
    return {side: np.degrees(np.arccos(np.clip((unit(at(clip, side + "Leg") - at(clip, side + "UpLeg")) * unit(at(clip, side + "Foot") - at(clip, side + "Leg"))).sum(1), -1, 1))) for side in SIDES}


def yaw(clip, bone):
    way = since(clip, bone)[:, :, 2]
    return np.degrees(np.arctan2(way[:, 0], way[:, 2]))


def test_it_comes_after_all_that_straightens_knees_and_lays_arms():
    names = [name for name, _ in toon_motion.STEPS]
    assert max(names.index(one) for one in ("stand", "answer", "side", "hands")) < names.index("weight") < len(names) - 1


def test_one_knee_gives_the_other_carries_and_the_feet_stay():
    clip = gesture()
    new, told = W.carried(WORN, clip)
    was, now = bends(clip), bends(new)
    more = {side: (now[side] - was[side]) for side in SIDES}
    free = max(SIDES, key=lambda side: more[side].max())
    other = "Left" if free == "Right" else "Right"
    i = int(more[free].argmax())
    assert 8 < more[free][i] < 25 and more[other][i] < 2, (free, more[free].max(), more[other][i])
    for side in SIDES:
        assert np.abs(at(new, side + "Foot") - at(clip, side + "Foot")).max() < .002, side
    hips = at(new, "Hips")
    assert .015 < np.ptp(hips[:, 0]) < .045 and np.linalg.norm(np.diff(hips, 2, axis=0), axis=1).max() < .002, "calmly"
    assert np.degrees(np.arccos(np.clip((np.trace(since(new, "Head") @ np.swapaxes(since(clip, "Head"), 1, 2), axis1=1, axis2=2) - 1) / 2, -1, 1))).max() < .5, "the head looks where it looked"


def test_a_gesture_begins_and_ends_as_everybody_stands():
    clip = gesture()
    new, _ = W.carried(WORN, clip)
    for end in (0, -1):
        for bone in ("Hips", "LeftLeg", "RightLeg", "Head", "RightHand"):
            assert np.linalg.norm(at(new, bone)[end] - at(clip, bone)[end]) < .012, (bone, end)


def test_the_hips_turn_before_the_arm_is_up():
    new, _ = W.carried(WORN, gesture())
    hips, up = np.abs(yaw(new, "Hips")), at(new, "RightHand")[:, 1] - at(new, "RightArm")[:, 1]
    assert 1.5 < hips.max() < 6, hips.max()
    half = lambda row: int(np.argmax(row - row[0] > np.ptp(row) / 2))
    assert half(hips) <= half(up), (half(hips), half(up))


def test_a_head_that_turns_takes_the_chest_along_after_it_and_eyes_go_first():
    clip = looking()
    new, _ = W.carried(WORN, clip)
    chest, head = yaw(new, "Spine2"), yaw(new, "Head")
    assert 3 < chest.max() < 8 and abs(head.max() - yaw(clip, "Head").max()) < 1
    half = lambda row: int(np.argmax(row > row.max() / 2))
    assert half(chest) > half(head)
    face = toon_faces.given(BODY, new)["face"]
    eyes = np.asarray(face["eyeLookOutLeft"])
    assert eyes.argmax() < head.argmax() and eyes.max() > .1, (eyes.argmax(), head.argmax(), eyes.max())


def test_the_free_arm_gives_and_no_finger_stays_as_it_was():
    clip = gesture()
    new, told = W.carried(WORN, clip)
    assert told["free"] == ["Left"]
    fore = lambda c: unit(at(c, "LeftHand") - at(c, "LeftForeArm"))
    assert 5 < np.degrees(np.arccos((fore(new) * fore(clip)).sum(1).clip(-1, 1))).max() < 25
    curl = lambda side, finger: np.degrees(np.arccos(np.clip((since(new, side + "Hand")[:, :, 1] * since(new, f"{side}Hand{finger}2")[:, :, 1]).sum(1), -1, 1)))
    left, right = (curl(side, "Middle") for side in SIDES)
    assert np.ptp(left) > 8 and np.abs(np.corrcoef(left, right)[0, 1]) < .9, (np.ptp(left), np.corrcoef(left, right)[0, 1])
    assert np.abs(np.diff(left)).max() < 3, "and none of them in a hurry"


def test_who_is_all_in_it_stands_straight_on_one_leg_and_opens_the_other_foot():
    clip = gesture()
    plain, new = W.carried(WORN, clip)[0], W.carried(WORN, clip, "talkConversation")[0]
    assert np.ptp(at(new, "Hips")[:, 0]) > 1.5 * np.ptp(at(plain, "Hips")[:, 0])
    knees, feet = bends(new), {side: yaw(new, side + "Foot") * sign for side, sign in (("Left", 1), ("Right", -1))}
    free = max(SIDES, key=lambda side: feet[side].max())
    other = "Left" if free == "Right" else "Right"
    i = int(feet[free].argmax())
    assert feet[free][i] > 18 and 3 < feet[other][i] < 12, (feet[free][i], feet[other][i])
    assert knees[free][i] > knees[other][i] + 8, (knees[free][i], knees[other][i])
    for side in SIDES:
        assert np.abs(at(new, side + "Foot") - at(clip, side + "Foot")).max() < .002 and abs(feet[side][[0, -1]]).max() < 1.5, side
        assert np.abs(since(new, side + "Foot")[:, 1, 1] - since(clip, side + "Foot")[:, 1, 1]).max() < 1e-3, "the sole stays flat"
    assert np.abs(yaw(plain, "LeftFoot")).max() < .5, "only who is named turns a foot"


def test_what_is_held_goes_along_and_who_walks_is_left_alone():
    clip = gesture()
    many = len(clip["times"])
    hand = at(clip, "RightHand")
    track = np.concatenate([hand, np.tile((0, 0, 0, 1.0), (many, 1))], 1).tolist()
    clip["props"] = {"cup": {"track": track, "held": [[0, 4, "right"]]}}
    new, told = W.carried(WORN, clip)
    assert np.linalg.norm(np.asarray(new["props"]["cup"]["track"])[:, :3] - at(new, "RightHand"), axis=1).max() < .001
    walk = {**gesture(), "speed": [0, 0, 1.2]}
    assert W.carried(WORN, walk)[0] is walk


def test_no_blink_falls_on_the_strongest_pose():
    clip, _ = W.carried(WORN, moved(right=lambda t: between(DOWN, OUT, np.clip(3 * np.sin(np.pi * t / 6) ** 2, 0, 1)), seconds=6.0))
    face = toon_faces.given(BODY, clip)["face"]
    shut, t = np.asarray(face["eyeBlinkLeft"]), np.asarray(clip["times"])
    strong = np.sin(np.pi * t / 6) ** 2 > .4
    assert shut[~strong].max() > .8 and shut[strong].max() < .3, (shut[strong].max(), t[shut.argmax()])


if __name__ == "__main__":
    run_all(globals(), "who stands on two legs")
