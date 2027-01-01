"""
    License information: data/licenses/makehuman_license.txt

    Tests of what hands hold and what they lie on in a movement laid on another body (tools/toon_held.py). Skeletons and movements are those of `test_toon_reach.py` or made up here; no clip of the game is read.
    No Blender: python tests/test_toon_held.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_held as held  # noqa: E402
import toon_reach as reach  # noqa: E402
from test_toon_reach import HANGS, INWARDS, MADE_FOR, MANY, OTHER, SIDES, STEP, laid, posed  # noqa: E402

UP = np.array((0.0, 1.0, 0.0))
FRONT = reach.Measures(MADE_FOR)
# (Whoever holds a cup or a telephone has the thumb up: the palm looks to the middle.)
WAITS = np.array((-0.10, FRONT.shoulder[1] - 0.5 * FRONT.tall, 0.30))


def nodding(theirs, down):
    """The face turned down by so many degrees (n)."""
    theirs.since["Head"] = grip.Rotation.from_rotvec(np.radians(np.asarray(down, float))[:, None] * (1.0, 0, 0)).as_matrix()
    return theirs


def sips(back=22.0, drops=False, waits=WAITS):
    """A hand waits before the body with the thumb up, goes to the lips once while the head goes back by so much, and waits again; or (`drops`) comes from the thigh and goes there again."""
    time = np.linspace(0, 1, MANY)
    share = reach.rising(time, 0.20, 0.45) * (1 - reach.rising(time, 0.60, 0.85))
    lips = FRONT.mouth + (-0.035, -0.02, 0.05)
    right = (1 - share)[:, None] * (HANGS["Right"] if drops else waits) + share[:, None] * lips
    return nodding(posed(MADE_FOR, {"Right": right, "Left": HANGS["Left"]}, INWARDS), -back * share), share


def cup_of(one, side="Right"):
    """Where the cup is that this hand holds: its middle and its axis."""
    body = held.hands_of(one.rest)
    hold = held.gripped(body, side, "cup")
    hand = one.since[side + "Hand"] @ body.hand[side]
    return reach.Posed(one).at[side + "Hand"] + hand @ hold.at, hand @ hold.turn[:, 1]


def types(apart=0.09, down=25.0):
    """Both hands before the belly, palms to each other, thumbs up, the face bent over them; one goes to and fro a little."""
    time = np.linspace(0, 1, MANY)
    middle = np.array((0, FRONT.shoulder[1] - 0.45 * FRONT.tall, 0.30))
    places = {side: middle + (way * apart / 2, 0, 0) + 0.006 * np.sin(8 * np.pi * time + way)[:, None] * UP for side, way in SIDES.items()}
    return nodding(posed(MADE_FOR, places, INWARDS), np.full(MANY, down))


def test_a_cup_stands_upright_till_it_is_at_the_lips():
    theirs, share = sips()
    _, right, changed = laid(theirs)
    assert {name[:5] for name in changed} == {"Right"}, "the other hand has no part in it"
    place, axis = cup_of(right)
    leans = np.degrees(np.arccos(np.clip(axis @ UP, -1, 1)))
    assert leans[share < 0.02].max() < 6, leans.round()
    assert 25 < leans[share > 0.98].min() and leans.max() < 80, leans.round()
    # Its rim on the lips, and there alone.
    one = reach.Posed(right)
    mouth = one.at["Head"] + np.einsum("tij,j->ti", right.since["Head"], one.of.mouth - OTHER["Head"])
    ahead = right.since["Head"][:, :, 2]
    low = held.unit(-(ahead - (ahead * axis).sum(1, keepdims=True) * axis))
    rim = place + axis * grip.GLASS[2] / 2 + low * grip.GLASS[1]
    off = np.linalg.norm(rim - mouth, axis=1)
    assert off[share > 0.98].max() < 0.02 and off[share < 0.02].min() > 0.12, off.round(3)
    # It goes there and back without a jerk.
    jerk = lambda way: np.linalg.norm(np.diff(way, 2, axis=0), axis=1).max()
    assert jerk(place) < 2.6 * jerk(reach.Posed(theirs).grip("Right")) + 0.0015, jerk(place)


def test_fingers_are_round_a_cup_and_under_a_telephone():
    """The cup stood on the ball of the thumb and the fingers were straight and spread over nothing; and those under a telephone bent back."""
    from test_toon_clear import WORN
    body = held.marks_of(WORN)["hands"]
    assert body.whole
    for side in SIDES:
        hold = held.gripped(body, side, "cup")
        bends = hold.shape[:12].reshape(4, 3).sum(1)
        assert bends.min() > 0.45 and bends[1:3].min() > 0.8, (side, np.round(hold.shape[:12], 2))
        assert (hold.shape[:12] > 0.05).all() and hold.told["touch"] >= 4 and hold.told["poke"] < 9, (side, hold.told)
        hold = held.gripped(body, side, "phone")
        assert hold.shape[:12].min() > -0.05 and "Thumb" in hold.told["who"] and hold.told["touch"] >= 3 and hold.told["poke"] < 1.5, (side, np.round(hold.shape[:12], 2), hold.told)


def test_a_cup_waits_about_as_high_as_the_elbow():
    """Lower down no wrist holds it upright: with the hand a hand's breadth lower the forearm went down and the cup leaned by forty degrees."""
    theirs, share = sips(waits=WAITS - (0, 0.34 * FRONT.tall, 0))
    copied, right, _ = laid(theirs)
    slope = lambda one: np.degrees(np.arcsin(held.unit(reach.Posed(one).at["RightHand"] - reach.Posed(one).at["RightForeArm"])[share < 0.02, 1]))
    assert slope(copied).max() < -15 and slope(right).min() > -20, (slope(copied).round(), slope(right).round())


def test_who_only_brings_the_hand_to_the_mouth_has_no_cup_in_it():
    """One coughs: the head does not go back; one blows a kiss: the hand comes from the thigh and drops."""
    told = lambda theirs, lips: held.drinking(reach.Posed(theirs), "Right", lips, STEP)
    for other in (dict(back=0), dict(back=-15), dict(drops=True)):
        assert told(*sips(**other)) is None, other
    much, lips = told(*sips())
    assert much.min() > 0.9 and lips.max() > 0.9


def test_two_hands_hold_one_telephone():
    _, right, changed = laid(types())
    assert {name[:4] for name in changed} == {"Left", "Righ"}
    one, body = reach.Posed(right), held.hands_of(OTHER)
    calm = slice(8, -8)
    seen = {}
    for side, way in SIDES.items():
        hold = held.gripped(body, side, "phone")
        hand = right.since[side + "Hand"] @ body.hand[side]
        seen[side] = one.at[side + "Hand"] + hand @ hold.at, hand @ hold.turn
        assert (hand[calm, 1, 1] > 0.3).all(), "a palm that does not look up"
        assert (one.at[side + "ForeArm"][calm, 1] < one.at[side + "Hand"][calm, 1]).all(), "an elbow above its hand"
        assert (np.abs(one.at[side + "ForeArm"][calm, 0]) < 0.33).all(), "elbows held out"
    # Told by either hand it is the same thing in the same place.
    assert np.linalg.norm(seen["Left"][0] - seen["Right"][0], axis=1)[calm].max() < 0.01
    assert np.abs(seen["Left"][1] - seen["Right"][1])[calm].max() < 0.1
    # Its screen looks to the eyes.
    eyes = held.unit(one.at["Head"] - seen["Left"][0])
    assert ((seen["Left"][1][:, :, 1] * eyes).sum(1)[calm] > 0.7).all()


def test_who_claps_or_looks_ahead_has_no_telephone():
    assert held.phoning(reach.Posed(types(down=0.0)), np.ones(MANY), STEP) is None
    short = np.zeros(MANY)
    short[20:35] = 1
    assert held.phoning(reach.Posed(types()), short, STEP) is None
    assert held.phoning(reach.Posed(types()), np.ones(MANY), STEP).min() > 0.9


def test_a_palm_on_the_chest_lies_along_it():
    """The recording has it on edge: a palm that looks half across."""
    chest = np.array((-0.02, FRONT.shoulder[1] - 0.25 * FRONT.tall, FRONT.surface(np.array([-0.1]), np.array([-0.25]))[0] + 0.03))
    theirs = posed(MADE_FOR, {"Right": chest, "Left": HANGS["Left"]}, {"Right": (0.6, 0.1, -1.0), "Left": INWARDS["Left"]})
    copied, right, changed = laid(theirs)
    assert {name[:5] for name in changed} == {"Right"}, "the other arm hangs on"
    one = reach.Posed(right)
    across, high, gap = held.seen_from_chest(one, one.grip("Right"))
    ways = [np.einsum("tij,tj->ti", other.since["Spine2"], one.of.outwards(across, high)) for other in (copied, right)]
    was, now = ((reach.Posed(other).looks("Right") * -way).sum(1).min() for other, way in zip((copied, right), ways))
    assert was < 0.93 and now > 0.985, (was, now)
    assert gap.max() < 0.06, gap


def test_a_bone_led_to_another_place_goes_there_in_one_way():
    """Beside a half turn the shorter way round changes from one picture to the next; the arm must not."""
    angle = np.radians(np.linspace(170, 190, 41))
    first, line = np.broadcast_to(np.eye(3), (41, 3, 3)), np.array((1.0, 0, 0))
    second = held.about(np.array((0, 0, 1.0)), np.full(41, 0.4)) @ held.about(np.broadcast_to(line, (41, 3)), angle)
    jumps = lambda one: np.abs(np.diff(one, axis=0)).max()
    assert jumps(held.between(first, second, np.full(41, 0.5))) > 0.5
    half = held.led(first, second, line, np.full(41, 0.5))
    assert jumps(half) < 0.02 and np.allclose(held.led(first, second, line, np.ones(41)), second) and np.allclose(held.led(first, second, line, np.zeros(41)), first)


def test_what_is_so_at_the_end_of_a_loop_goes_on_at_its_beginning():
    on = np.array([1, 1, 0, 0, 1, 0, 1], bool)
    assert [list(rows) for rows in held.stretches(on, True)] == [[6, 0, 1], [4]] and [list(rows) for rows in held.stretches(on)] == [[0, 1], [4], [6]]
    assert not held.stretches(np.zeros(4, bool), True) and len(held.stretches(np.ones(4, bool), True)[0]) == 4


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and test.__module__ == "__main__":
            test()
            print("ok", name[5:], flush=True)
