"""
    License information: data/licenses/makehuman_license.txt

    Tests of a hand that meets something on the body a clip is laid on, too (tools/toon_reach.py). Skeletons and movements are made up here; no clip of the game is read.
    No Blender: python tests/test_toon_reach.py
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_reach as reach  # noqa: E402
import toon_start as start  # noqa: E402

STEP, MANY = 1 / 30, 61
MIDDLE = MANY // 2
SIDES = reach.SIDES


def skeleton(arm=0.28, fore=0.24, wide=0.16, neck=0.14, head=0.18, chest=0.20):
    """A person who stands with the arms straight out and the palms down."""
    out = {"Hips": (0, 0.95, 0), "Spine": (0, 1.00, 0), "Spine1": (0, 1.10, 0), "Spine2": (0, 1.20, 0)}
    high = 1.20 + chest
    out |= {"Neck": (0, high + 0.05, -0.02), "Head": (0, high + 0.05 + neck / 2, 0), "HeadTop_End": (0, high + 0.05 + neck / 2 + head, 0)}
    for side, way in SIDES.items():
        wrist = wide + arm + fore
        # A hand about a glass: the tips of thumb and forefinger are before the palm.
        out |= {f"{side}Hand{finger}{number}": (way * (wrist + along * number), high - 0.017 * number, ahead) for finger, along, ahead in (("Thumb", 0.028, 0.05), ("Index", 0.040, 0.025)) for number in (2, 3)}
        out |= {side + "HandThumb1": (way * (wrist + 0.028), high - 0.017, 0.05)}
        out |= {side + "Shoulder": (way * 0.03, high, 0), side + "Arm": (way * wide, high, 0), side + "ForeArm": (way * (wide + arm), high, 0), side + "Hand": (way * wrist, high, 0),
                side + "HandMiddle1": (way * (wrist + 0.09), high, 0), side + "HandIndex1": (way * (wrist + 0.09), high, 0.025), side + "HandPinky1": (way * (wrist + 0.08), high, -0.025),
                side + "UpLeg": (way * 0.09, 0.93, 0), side + "Leg": (way * 0.09, 0.50, 0), side + "Foot": (way * 0.09, 0.08, 0)}
    return {name: np.array(place, float) for name, place in out.items()}


# The one the movement was made for, and one with a longer neck, a larger head, broader shoulders and shorter arms.
MADE_FOR, OTHER = skeleton(), skeleton(arm=0.23, fore=0.21, wide=0.19, neck=0.28, head=0.24, chest=0.22)


def posed(rest, places, looks, sitting=False, many=MANY):
    """A movement in which the middle of each palm is at `places[side]` (n x 3 or 3, from the root of the body) and the palm looks along `looks[side]`, the elbows down and out."""
    since = {name: np.broadcast_to(np.eye(3), (many, 3, 3)).copy() for name in rest if name != "HeadTop_End"}
    for side, way in SIDES.items():
        goal, look = np.broadcast_to(places[side], (many, 3)), np.broadcast_to(looks[side], (many, 3))
        shoulder = rest[side + "Arm"]
        upper, lower = np.linalg.norm(rest[side + "ForeArm"] - shoulder), np.linalg.norm(rest[side + "Hand"] - rest[side + "ForeArm"])
        long = reach.MIDDLE * np.linalg.norm(rest[side + "HandMiddle1"] - rest[side + "Hand"])
        # The fingers go on from the forearm as far as the way the palm looks lets them.
        ahead = reach.unit(goal - shoulder)
        for _ in range(12):
            fingers = reach.unit(ahead - (ahead * reach.unit(look)).sum(axis=1, keepdims=True) * reach.unit(look))
            line = goal - long * fingers - shoulder
            far = np.linalg.norm(line, axis=1)
            assert (far < upper + lower).all(), "the made-up movement is out of reach"
            along = (upper ** 2 + far ** 2 - lower ** 2) / (2 * far)
            down = np.array((0.7 * way, -1.0, -0.1))
            down = reach.unit(down - (reach.unit(line) @ down)[:, None] * reach.unit(line))
            elbow = along[:, None] * reach.unit(line) + np.sqrt(upper ** 2 - along ** 2)[:, None] * down
            ahead = reach.unit(line - elbow)
        out = np.broadcast_to((way, 0.0, 0.0), (many, 3))
        since[side + "Arm"], since[side + "ForeArm"] = reach.least(out, elbow), reach.least(out, line - elbow)
        was = np.column_stack([(way, 0, 0), (0, -1, 0), np.cross((way, 0, 0), (0, -1, 0))])
        now = np.stack([fingers, reach.unit(look), np.cross(fingers, reach.unit(look))], axis=2)
        for bone in (name for name in rest if name.startswith(side + "Hand")):
            since[bone] = now @ was.T
        if sitting:
            since[side + "UpLeg"] = np.broadcast_to(reach.turn_of(np.array([(-np.pi / 2, 0, 0)])), (many, 3, 3))
    return SimpleNamespace(rest=rest, since=since)


def there_and_back(one, other):
    """From one place to another and back, evenly."""
    share = (0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, MANY)))[:, None]
    return (1 - share) * np.asarray(one, float) + share * np.asarray(other, float)


HANGS = {side: np.array((way * 0.24, 0.98, 0.10)) for side, way in SIDES.items()}
INWARDS = {side: np.array((-way, 0.0, 0.0)) for side, way in SIDES.items()}


def laid(theirs, rest=OTHER):
    """(with the turns copied, with the hands put right, the turns that changed)."""
    copied = SimpleNamespace(rest=rest, since={name: turns.copy() for name, turns in theirs.since.items()})
    changed = reach.reached(theirs, copied, step=STEP)
    return copied, SimpleNamespace(rest=rest, since={**copied.since, **changed}), changed


def drinks(rest=MADE_FOR, looks=(0.9, 0.0, 0.3)):
    """The grip comes to the lips, a finger's breadth before them, and goes again."""
    rim = reach.Measures(rest).mouth + (0, -0.01, 0.03)
    place = rim + (-0.04, -0.01, 0.04)
    for _ in range(8):
        theirs = posed(rest, {"Right": there_and_back(HANGS["Right"], place), "Left": HANGS["Left"]}, {"Right": looks, "Left": INWARDS["Left"]})
        place = place + rim - rest["Hips"] - reach.Posed(theirs).between("Right")[MIDDLE]
    return theirs


def even(theirs, right, much=2.6):
    """No hand goes in jerks: from picture to picture its way changes little more than in the movement itself."""
    for side in SIDES:
        jerk = lambda one: np.linalg.norm(np.diff(reach.Posed(one).grip(side), 2, axis=0), axis=1).max()
        assert jerk(right) < much * jerk(theirs) + 0.0015, (side, jerk(right), jerk(theirs))


def test_the_hand_that_drinks_comes_to_the_mouth():
    theirs = drinks()
    copied, right, _ = laid(theirs)
    was, now, lips = (reach.relation(one)["Right"]["grip"][MIDDLE] for one in (copied, right, theirs))
    assert was > lips + 0.025, "the bodies are too alike to tell anything"
    assert now < 0.05 and abs(now - lips) < 0.02, (lips, was, now)
    even(theirs, right)


def test_the_palm_of_who_drinks_stays_below_the_nose():
    """What is gripped is at the lips, not the palm: one that held the cup from above comes beside it."""
    theirs = drinks(looks=(0.7, -0.7, 0.1))
    copied, right, _ = laid(theirs)
    had, now = (reach.relation(one)["Right"] for one in (theirs, right))
    assert had["above"][MIDDLE] > 0.02, "the hand was not above it"
    assert now["above"][MIDDLE] < 0.0 and now["grip"][MIDDLE] < 0.06, (had["above"][MIDDLE], now["above"][MIDDLE], now["grip"][MIDDLE])
    even(theirs, right)


def test_a_hand_on_its_way_to_the_chest_is_not_claimed_by_the_mouth():
    of = reach.Measures(MADE_FOR)
    chest = np.array((-0.02, of.shoulder[1] - 0.08 * of.tall, of.surface(np.array([-0.1]), np.array([-0.08]))[0] + 0.03))
    chin = of.mouth + (-0.03, -0.06, 0.10)
    share = reach.rising(np.arange(MANY), 0, 16)[:, None], reach.rising(np.arange(MANY), 16, 30)[:, None]
    way = HANGS["Right"] + share[0] * (chin - HANGS["Right"]) + share[1] * (chest - chin)
    theirs = posed(MADE_FOR, {"Right": way, "Left": HANGS["Left"]}, {"Right": (0.1, -0.3, -1.0), "Left": INWARDS["Left"]})
    copied, right, _ = laid(theirs)
    assert reach.at_mouth(reach.Posed(theirs), reach.Posed(copied), "Right")[0][12:20].max() > 0.5, "the hand does not pass the mouth"
    was, now = (reach.relation(one)["Right"]["mouth"][8:24].min() for one in (copied, right))
    assert now > was - 0.01, (was, now)


def test_a_hand_that_only_hangs_or_stands_in_the_air_stays_as_it_was():
    for place in (HANGS["Right"], (-0.45, 1.35, 0.25), (-0.25, 1.15, 0.38)):
        theirs = posed(MADE_FOR, {"Right": place, "Left": HANGS["Left"]}, INWARDS)
        assert laid(theirs)[2] == {}, place
    # The hand that hangs while the other drinks is not touched either.
    assert {name[:5] for name in laid(drinks())[2]} == {"Right"}


def test_who_waves_beside_the_head_is_not_drawn_into_the_face():
    lips = reach.Measures(MADE_FOR).mouth
    for place in (lips + (-0.12, 0.08, 0.10), lips + (-0.20, 0.10, 0.12)):
        theirs = posed(MADE_FOR, {"Right": place, "Left": HANGS["Left"]}, {"Right": (0.0, 0.0, 1.0), "Left": INWARDS["Left"]})
        copied, right, _ = laid(theirs)
        assert np.linalg.norm(reach.Posed(right).grip("Right") - reach.Posed(copied).grip("Right"), axis=1).max() < 0.01, place


def test_a_hand_on_the_chest_lies_on_the_chest():
    of = reach.Measures(MADE_FOR)
    high = -0.08
    place = np.array((-0.02, of.shoulder[1] + high * of.tall, of.surface(np.array([-0.1]), np.array([high]))[0] + 0.03))
    theirs = posed(MADE_FOR, {"Right": there_and_back(HANGS["Right"], place), "Left": HANGS["Left"]}, {"Right": (0.1, -0.3, -1.0), "Left": INWARDS["Left"]})
    copied, right, _ = laid(theirs)
    was, now = reach.relation(copied)["Right"], reach.relation(right)["Right"]
    assert abs(was["chest"][MIDDLE] - 0.03) > 0.02 or abs(was["height"][MIDDLE] - high) > 0.05, "the bodies are too alike to tell anything"
    assert 0.02 < now["chest"][MIDDLE] < 0.05 and abs(now["height"][MIDDLE] - high) < 0.03, (now["chest"][MIDDLE], now["height"][MIDDLE])
    even(theirs, right)
    # And as flat, on a front that slopes otherwise.
    ours = reach.Measures(OTHER)
    slopes = lambda one, body: reach.seen(one.since["Spine2"], reach.Posed(one).looks("Right"))[MIDDLE] @ body.outwards(np.array([-0.1]), np.array([high]))[0]
    assert slopes(right, ours) < -0.85 and abs(slopes(right, ours) - slopes(theirs, of)) < 0.12
    # A hand with a cup goes past it with its side to it, and is not laid there.
    passing = posed(MADE_FOR, {"Right": place + (0, 0, 0.02), "Left": HANGS["Left"]}, {"Right": (1.0, 0.1, 0.1), "Left": INWARDS["Left"]})
    assert reach.at_chest(reach.Posed(theirs), reach.Posed(copied), "Right")[0].max() == 1 and reach.at_chest(reach.Posed(passing), reach.Posed(copied), "Right")[0].max() == 0


def test_two_hands_hold_one_thing():
    apart = lambda one: reach.relation(one)["Left"]["hands"]
    for far in (0.10, 0.17):
        theirs = posed(MADE_FOR, {side: there_and_back(HANGS[side], (way * far / 2, 1.18, 0.30)) for side, way in SIDES.items()}, INWARDS)
        copied, right, _ = laid(theirs)
        assert abs(apart(copied)[MIDDLE] - far) > 0.015, "the bodies are too alike to tell anything"
        assert 0.06 < apart(right)[MIDDLE] < 0.10, (far, apart(copied)[MIDDLE], apart(right)[MIDDLE])
        even(theirs, right)
    # Two that show how long a thing was hold nothing, nor do two that hang beside each other.
    wide = posed(MADE_FOR, {side: (way * 0.16, 1.18, 0.30) for side, way in SIDES.items()}, INWARDS)
    low = posed(MADE_FOR, {side: (way * 0.07, 0.94, 0.20) for side, way in SIDES.items()}, INWARDS)
    assert laid(wide)[2] == {} and laid(low)[2] == {}


def test_hands_in_the_lap_hold_nothing():
    high = MADE_FOR["LeftUpLeg"][1] + 0.10
    theirs = posed(MADE_FOR, {side: (way * 0.07, high, 0.24) for side, way in SIDES.items()}, {side: (-0.6 * way, -0.8, 0.0) for side, way in SIDES.items()}, sitting=True)
    assert laid(theirs)[2] == {}
    # The same hands over nothing do hold something.
    for name in ("LeftUpLeg", "RightUpLeg"):
        theirs.since[name] = np.broadcast_to(np.eye(3), (MANY, 3, 3))
    assert laid(theirs)[2]


def test_the_wrist_is_not_bent_farther_than_a_wrist_bends():
    theirs = drinks()
    copied, right, changed = laid(theirs)
    of = reach.Posed(copied)
    had = reach.bent(of, "Right", copied.since["RightForeArm"], copied.since["RightHand"])[0]
    bends = reach.bent(of, "Right", changed["RightForeArm"], changed["RightHand"])[0]
    most = np.array([reach.WRIST["down"][1], reach.WRIST["thumb"][1]]), np.array([reach.WRIST["up"][1], reach.WRIST["little"][1]])
    # (Where the arm hardly moves the hand stays as it was.)
    some = np.linalg.norm(reach.Posed(right).grip("Right") - of.grip("Right"), axis=1) > 0.045
    assert some.any() and (bends[some] < most[0] + 2).all() and (bends[some] > -most[1] - 2).all(), (bends[some].max(axis=0), bends[some].min(axis=0), had[some].max(axis=0))
    # The bones keep their lengths, and the elbow stays outside of the hand.
    now = reach.Posed(right).at
    for above, below in (("Arm", "ForeArm"), ("ForeArm", "Hand")):
        assert np.allclose(np.linalg.norm(now["Right" + below] - now["Right" + above], axis=1), np.linalg.norm(OTHER["Right" + below] - OTHER["Right" + above]), atol=1e-9)
    assert now["RightForeArm"][MIDDLE, 0] < now["RightHand"][MIDDLE, 0]


def test_a_wrist_is_told_as_it_bends_after_the_forearm_has_turned():
    one = posed(OTHER, HANGS, INWARDS)
    of, still = reach.Posed(one), np.broadcast_to(np.eye(3), (3, 3, 3))
    turn = lambda axis, degrees: reach.turn_of(np.radians(degrees) * np.array([axis] * 3, float))
    # (The right arm goes to -x, the palm looks down: a turn about z lifts or lowers the hand.)
    for twist in (0, 60, -70):
        now = reach.bent(of, "Right", still, turn((-1, 0, 0), twist) @ turn((0, 0, 1), 40))[0]
        assert np.allclose(now, (40, 0), atol=0.01), (twist, now)


def test_on_the_same_body_little_changes_and_without_places_nothing():
    theirs = drinks()
    copied, right, _ = laid(theirs, MADE_FOR)
    # (On its way to the mouth the hand is there a little sooner, that is all.)
    off = np.linalg.norm(reach.Posed(right).grip("Right") - reach.Posed(copied).grip("Right"), axis=1)
    assert off[MIDDLE] < 0.03 and off.max() < 0.09, off
    assert reach.reached(SimpleNamespace(rest=None, since=theirs.since), copied) == {}
    without = SimpleNamespace(rest={name: place for name, place in MADE_FOR.items() if name != "RightHandIndex1"}, since=theirs.since)
    assert reach.reached(without, copied) == {}


def test_what_is_measured_of_a_body():
    joints = start.joints_of(start.shaped("male", True))
    points = start.shaped("male", True)
    strong = np.array(start.NAMES, object)[start.weights_of(points, joints)[:start.SKIN].argmax(axis=1)]
    teeth = points[start.LOWER[0]:start.UPPER[1]]
    marks = reach.measured(joints, points[:start.SKIN], strong, teeth)
    skin = points[:start.SKIN]
    head = skin[strong == "Head"]
    assert head[:, 1].min() < marks["mouth"][1] < joints["HeadTop_End"][1] - 0.10 and 0 < head[:, 2].max() - marks["mouth"][2] < 0.05
    assert marks["front"].shape == (len(reach.HIGH), len(reach.ACROSS))
    of = reach.Measures(joints, marks)
    ahead = of.shoulder[2] + of.surface(np.zeros(1), np.array([-0.3]))[0]
    near = skin[(np.abs(skin[:, 0]) < 0.03) & (np.abs(skin[:, 1] - of.shoulder[1] + 0.3 * of.tall) < 0.02)]
    assert abs(ahead - near[:, 2].max()) < 0.015, (ahead, near[:, 2].max())


def test_a_clip_that_is_laid_keeps_it_too():
    """The whole way: a file as the game has them, read and laid by `toon_start`."""
    long = skeleton(arm=0.36, fore=0.32)
    theirs = drinks(long)
    parent = {**start.PARENT}
    names = [name for name in start.NAMES if name in long]
    local = {name: long[name] - long[parent[name]] if parent[name] else long[name] for name in names}
    times = (np.arange(MANY) * STEP).tolist()
    tracks = [{"name": "Hips.position", "times": [0.0, times[-1]], "values": [*local["Hips"], *local["Hips"]]}]
    for name in names:
        if name in theirs.since:
            own = np.swapaxes(theirs.since[parent[name]], 1, 2) @ theirs.since[name] if parent[name] else theirs.since[name]
            tracks.append({"name": f"{name}.quaternion", "times": times, "values": start.quaternion_of(own).ravel().tolist()})
    told = {"clip": {"name": "drinks", "duration": times[-1], "tracks": tracks}, "bindRotations": [[name, [0, 0, 0, 1], [0, 0, 0, 1]] for name in names],
            "bindPositions": [[name, local[name].tolist()] for name in names]}
    path = Path(tempfile.mkdtemp(prefix="toon-reach-")) / "drinks.clip.json"
    path.write_text(json.dumps(told), encoding="utf-8")
    clip = start.read_clip(path)
    assert all(np.allclose(clip.rest[name], long[name]) for name in names)
    joints = start.joints_of(start.shaped("male", True))
    for name in start.NAMES:
        if name not in clip.since and not name.endswith("Helper"):
            clip.since[name] = clip.since[start.PARENT[name]]
    clip.lay = {name: clip.lay.get(name, np.array((0.0, 1.0, 0.0))) for name in start.NAMES}
    rest, straight = start.rest_of(joints)
    far = []
    for known in (clip.rest, None):
        clip.rest = known
        laid_ = {(bone, path_): values for bone, path_, _, values, _ in start.on_skeleton(clip, joints, rest, straight, [("LeftFoot", joints["LeftFoot"])])}
        world = {}
        for name, above in start.TREE:
            own = start.turn_of(laid_[name, "rotation"])
            own = own if len(own) == len(clip.times) else np.broadcast_to(own[0], (len(clip.times), 3, 3))
            world[name] = world[above] @ own if above else own
        one = SimpleNamespace(rest=joints, since={name: turns @ rest[name].T for name, turns in world.items()})
        far.append(reach.relation(one)["Right"]["mouth"].min())
    assert far[0] < 0.10 and far[1] > far[0] + 0.02, far


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
