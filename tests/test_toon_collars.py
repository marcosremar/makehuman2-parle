"""The collar bones go up with the arm and no farther (`tools/toon_collars.py`), on the made-up person of `test_toon_clear.py`; the movements are made here: `python tests/test_toon_collars.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_collars as C  # noqa: E402
import toon_limits as limits  # noqa: E402
from test_toon_answer import AHEAD, BODY, DOWN, LOOP, at, between, moved, since  # noqa: E402
from test_toon_free import OF, WORN  # noqa: E402
from toon_dressed import run_all  # noqa: E402

ASKS = (.5, -.8, .5), (.2, .3, 1), (.2, .3, 1), (0, 1, 0)
HIGH = (.25, 1, .15), (.1, 1, .1), (.1, 1, .1), AHEAD


def shrugged(clip, most, sides=C.SIDES):
    """The same movement with the collar bones of these sides lifted by as much as `most` degrees on the way, as the recordings do, the arm going along."""
    pose = limits.Pose(BODY, clip)
    times = np.array(clip["times"])
    turns = dict(clip["turns"])
    for side in sides:
        sign = 1 if side == "Left" else -1
        by = limits.Rotation.from_rotvec(np.radians(most) * sign * LOOP(times)[:, None] * (0, 0, 1)).as_matrix()
        pose.turn_all(side + "Shoulder", by)
        turns[side + "Shoulder"] = limits.Rotation.from_matrix(pose.own[:, OF[side + "Shoulder"]]).as_quat().tolist()
    return {**clip, "turns": turns}


def led(clip, most, sides=C.SIDES):
    """The same movement with the collar bones of these sides so many degrees ahead (less than nought: back) all the while."""
    pose, turns = limits.Pose(BODY, clip), dict(clip["turns"])
    for side in sides:
        by = limits.Rotation.from_rotvec(np.radians(-most if side == "Left" else most) * np.ones(len(clip["times"]))[:, None] * (0, 1, 0)).as_matrix()
        pose.turn_all(side + "Shoulder", by)
        turns[side + "Shoulder"] = limits.Rotation.from_matrix(pose.own[:, OF[side + "Shoulder"]]).as_quat().tolist()
    return {**clip, "turns": turns}


def ahead(clip, side):
    """Degrees that a collar bone is ahead of how the body is made."""
    pose = limits.Pose(BODY, clip)
    _, _, way, chest = C.measured(pose, side)
    return np.degrees(C.turned_ahead(pose, side, way, chest)[0])


def up(clip, side):
    """Degrees that a collar bone is up, and its upper arm lifted from hanging."""
    return [np.degrees(turn) for turn in C.measured(limits.Pose(BODY, clip), side)[:2]]


def test_the_shoulders_of_who_just_stands_come_down_and_go_on_breathing():
    clip = shrugged(moved(), 2.5)
    pose = limits.Pose(BODY, clip)
    for side, sign in (("Left", 1), ("Right", -1)):
        pose.turn_all(side + "Shoulder", limits.Rotation.from_rotvec(np.tile([0, 0, np.radians(7) * sign], (pose.many, 1))).as_matrix())
        clip["turns"][side + "Shoulder"] = limits.Rotation.from_matrix(pose.own[:, OF[side + "Shoulder"]]).as_quat().tolist()
    new, told = C.repaired(WORN, clip)
    for side in C.SIDES:
        (was, _), (now, _) = up(clip, side), up(new, side)
        assert was.mean() - now.mean() > 3 and np.ptp(now) > 1.8, (was.mean(), now.mean(), np.ptp(now))


def test_a_collar_bone_comes_down_to_what_its_arm_asks_for_and_the_hand_stays():
    clip = shrugged(moved(left=lambda t: between(DOWN, ASKS, LOOP(t)), right=lambda t: between(DOWN, ASKS, LOOP(t))), 30)
    new, told = C.repaired(WORN, clip)
    for side in C.SIDES:
        (was, _), (now, lifted) = up(clip, side), up(new, side)
        assert was.max() > 27, "the recording shrugs"
        assert (now < np.interp(lifted, C.LIFTED, C.FREE) + C.MORE + .5).all(), (side, now[::10].round(1), lifted[::10].round())
        assert np.linalg.norm(at(new, side + "Hand") - at(clip, side + "Hand"), axis=1).max() < .003, (side, told)
        assert np.abs(since(new, side + "Hand") - since(clip, side + "Hand")).max() < .001, "the hand lies as it lay"
        assert np.abs(np.diff(now, 2)).max() < 1.5 * np.abs(np.diff(was, 2)).max() + .1, "softly"
        assert told[side]["down"] > 15 and told[side]["hand"] < 3
    assert abs(told["Left"]["down"] - told["Right"]["down"]) < .5, "both sides alike"
    for bone in ("Head", "Spine2", "Hips"):
        assert np.abs(since(new, bone) - since(clip, bone)).max() < 1e-6, bone


def test_an_arm_held_high_keeps_more_of_it():
    low = C.repaired(WORN, shrugged(moved(left=lambda t: between(DOWN, ASKS, LOOP(t))), 18, ("Left",)))[0]
    high = C.repaired(WORN, shrugged(moved(left=lambda t: between(DOWN, HIGH, LOOP(t))), 18, ("Left",)))[0]
    middle = len(low["times"]) // 2
    assert up(high, "Left")[0][middle] > up(low, "Left")[0][middle] + 6, "straight up the shoulder goes along"


def test_a_shoulder_rises_under_an_arm_held_high():
    """A hand that waved hung on a shoulder that lay still, and the sleeve met the trunk in a square corner."""
    clip = moved(left=lambda t: between(DOWN, HIGH, LOOP(t)))
    new, told = C.repaired(WORN, clip)
    (was, _), (now, lifted) = up(clip, "Left"), up(new, "Left")
    top = lifted.argmax()
    assert lifted[top] > 110 and was[top] < 5 and now[top] > 15, (lifted[top], was[top], now[top])
    assert (now < np.interp(lifted, C.LIFTED, C.FREE) + C.MORE + .5).all() and np.abs(now[lifted < 40]).max() < 1, "an arm that hangs asks for nothing"
    assert np.linalg.norm(at(new, "LeftHand") - at(clip, "LeftHand"), axis=1).max() < .003 and told["Left"]["up"] > 10
    assert np.abs(np.diff(now, 2)).max() < 1.2 * np.abs(np.diff(lifted, 2)).max(), "softly, as the arm goes"


def test_who_does_not_shrug_is_left_alone():
    clip = moved(left=lambda t: between(DOWN, ASKS, LOOP(t)))
    new, told = C.repaired(WORN, clip)
    assert new is clip and told == {}
    one = C.repaired(WORN, shrugged(clip, 30, ("Left",)))[0]
    assert np.abs(since(one, "RightShoulder") - since(clip, "RightShoulder")).max() < 1e-6, "the other side has nothing to do with it"
    again, told = C.repaired(WORN, one)
    assert max([side["down"] for side in told.values()], default=0) < 3, "once is enough"


def test_no_shoulder_hangs_behind_the_chest_and_none_is_rounded_ahead():
    """The arm of one that waved was held behind the chest, its sleeve swallowed by the bust; and a man stood with a hump, both shoulders rolled ahead."""
    for most, ends in ((-30, (16, 16)), (25, (13, 8))):
        for clip, end in zip((led(moved(left=lambda t: between(DOWN, ASKS, LOOP(t))), most), led(moved(), most)), ends):
            new, told = C.repaired(WORN, clip)
            for side in C.SIDES:
                was, now = ahead(clip, side), ahead(new, side)
                assert (np.sign(most) * was).min() > abs(most) - 2, (side, was[::10].round())
                assert 0 < (np.sign(most) * now).max() < end, (most, side, now[::10].round(1))
                assert np.linalg.norm(at(new, side + "Hand") - at(clip, side + "Hand"), axis=1).max() < .016, (side, told)
                assert told[side]["back" if most > 0 else "ahead"] > 10
    clip = led(moved(), 3)
    assert C.repaired(WORN, clip)[0] is clip, "a little of it everybody has"


if __name__ == "__main__":
    run_all(globals(), "the collar bones")
