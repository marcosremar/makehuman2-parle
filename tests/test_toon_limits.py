"""No joint goes where a person's cannot, and what is within its range stays the very same: `python tests/test_toon_limits.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as S  # noqa: E402
import toon_limits as L  # noqa: E402
import toon_moves as M  # noqa: E402
from toon_dressed import run_all  # noqa: E402

RATE = 30


def with_helpers():
    """The made-up person of `test_toon_moves` with what our skeleton has besides: the ends of head and toes, and the helpers of shoulder, elbow and wrist, which lie where their joints are."""
    b = S.BODY
    names, parent, local = list(b.names), list(b.parent), list(b.local)

    def hang(name, above, place):
        parent.append(names.index(above))
        names.append(name)
        local.append(np.array(place, float))
    hang("HeadTop_End", "Head", (0, .16, 0))
    for side, x in (("Left", 1), ("Right", -1)):
        hang(side + "Toe_End", side + "ToeBase", (0, -.005, .05))
        for above, below, helper in L.HELPERS:
            hang(side + helper, side + above, b.local[b.of[side + below]])
    body = M.Body(names, parent, np.array(local), np.tile(np.eye(3), (len(names), 1, 1)), b.points, b.strong, b.part)
    body.normals, body.shared, body.shares, body.sharers = b.normals, b.shared, b.shares, list(b.names)
    return body


BODY = with_helpers()


def still(seconds=2.0, body=BODY):
    """A person who stands as the bones lie: every bone has its keys."""
    many = int(seconds * RATE) + 1
    keys = [Rotation.from_matrix(turn).as_quat().tolist() for turn in body.turn]
    return {"times": (np.arange(many) / RATE).tolist(), "turns": {name: [key] * many for name, key in zip(body.names, keys)}, "hips": [body.at("Hips").tolist()] * many}


def turned(clip, bone, axis, degrees):
    """The same with one bone turned round an axis of the body, by so many degrees at each picture (or by one number)."""
    many = len(clip["times"])
    row = BODY.of[bone]
    above = BODY.world[BODY.parent[row]]
    by = Rotation.from_rotvec(np.radians(np.broadcast_to(degrees, (many,)))[:, None] * M.unit(np.array(axis, float))).as_matrix()
    old = Rotation.from_quat(clip["turns"][bone]).as_matrix()
    return {**clip, "turns": {**clip["turns"], bone: Rotation.from_matrix(above.T @ by @ above @ old).as_quat().tolist()}}


def comes_and_goes(top, many=61):
    """From nought to `top` and back, as people move."""
    return top * np.sin(np.linspace(0, np.pi, many)) ** 2


ELBOW = np.cross(BODY.at("LeftForeArm") - BODY.at("LeftArm"), (0, 0, 1))  # to bend it to the front


def test_what_is_within_its_range_is_the_very_same():
    clip = turned(turned(turned(still(), "LeftForeArm", ELBOW, comes_and_goes(110)), "Head", (0, 1, 0), comes_and_goes(35)), "RightUpLeg", (1, 0, 0), comes_and_goes(-60))
    assert L.measured(BODY, clip) == {}
    new, told = L.repaired(BODY, clip, "calm")
    assert new is clip and told["pictures"] == 0


def test_the_pressing_has_no_corner_and_no_way_past_the_end():
    x = np.linspace(0, 200, 20001)
    y = L.pressed(x, 60, 80)
    assert (y[x <= 60] == x[x <= 60]).all() and y.max() <= 80 and (np.diff(y) >= 0).all()
    assert np.abs(np.diff(y, 2)).max() < 1e-4 * 0.1, "nor does its speed change at once"
    assert np.allclose(L.both(np.array([-200.0, -5, 5, 200]), (10, 20), (60, 80)), [-20, -5, 5, 80], atol=1e-3)


def test_the_numbers_of_a_joint_tell_its_turn():
    rng = np.random.default_rng(5)
    for bone, joint in L.joints_of(BODY).items():
        first, second, _ = joint.limits()
        x, y, twist = rng.uniform(-first[0][0], first[1][0], 40), rng.uniform(-second[0][0], second[1][0], 40), rng.uniform(-.4, .4, 40)
        x, y = (x, y) if joint.hinge else (x * .7, y * .7)
        back = joint.told(joint.made(x, y, twist))
        assert np.allclose(back, (x, y, twist), atol=1e-6), bone


def test_the_two_sides_are_mirrored():
    for word in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "Shoulder"):
        one, two = (L.joints_of(BODY)[side + word] for side in ("Left", "Right"))
        flip = np.diag((-1.0, 1, 1))
        D = Rotation.from_rotvec([[.3, -.4, .2], [-.6, .1, .5]]).as_matrix()
        left, right = one.told(D), two.told(flip @ D @ flip)
        assert np.allclose(left[:2], right[:2], atol=1e-9) and np.allclose(left[2] * one.sign + one.sign * one.rest, right[2] * two.sign + two.sign * two.rest, atol=1e-9), word


def test_every_joint_is_brought_back():
    cases = dict(Head=((0, 1, 0), 140), Spine1=((1, 0, 0), 70), LeftHand=((0, 0, 1), 130), RightLeg=((1, 0, 0), -40), LeftFoot=((1, 0, 0), -80), RightToeBase=((1, 0, 0), 80), LeftHandIndex2=((0, 1, 0), 90), LeftArm=((0, 1, 0), 110))
    for bone, (axis, far) in cases.items():
        clip = turned(still(), bone, axis, comes_and_goes(far))
        assert L.measured(BODY, clip).get(bone, 0) > 3, bone
        new, told = L.repaired(BODY, clip, bone)
        assert L.measured(BODY, new) == {} and told["joints"][bone] > 3 and told["pictures"], bone
        # The ends of the movement were right: there it is the very same.
        assert all(new["turns"][name][0] == clip["turns"][name][0] and new["turns"][name][-1] == clip["turns"][name][-1] for name in clip["turns"] if "Helper" not in name), bone


def test_a_limit_makes_no_jolt():
    pull = lambda clip, bone: np.linalg.norm(np.diff(L.Pose(BODY, clip).at(bone), 2, axis=0), axis=1).max() * RATE ** 2
    for bone, axis, far, end in (("LeftArm", (0, 1, 0), 125, "LeftHand"), ("Head", (0, 1, 0), 130, "HeadTop_End"), ("RightUpLeg", (0, 0, 1), -95, "RightFoot"), ("LeftHand", (0, 0, 1), 130, "LeftHandMiddle1")):
        clip = turned(still(), bone, axis, comes_and_goes(far))
        new, _ = L.repaired(BODY, clip)
        assert pull(new, end) < 1.6 * pull(clip, end) + 8, (bone, pull(clip, end), pull(new, end))


def corner(clip, bone):
    """The hardest corner in how a bone turns: degrees from one picture to the next, against the picture after it."""
    q = Rotation.from_quat(np.array(clip["turns"][bone]))
    return np.linalg.norm(np.degrees((q[:-2].inv() * q[1:-1]).as_rotvec() - (q[1:-1].inv() * q[2:]).as_rotvec()), axis=1).max()


def test_nothing_switches_from_one_picture_to_the_next():
    """Joints far past their ends, where two ways back are equally near or a joint is stopped at once."""
    t = np.linspace(0, 2, 61)
    folded = turned(still(), "LeftForeArm", ELBOW, 20)
    cases = {
        "an elbow bent backwards and forwards again": turned(folded, "LeftForeArm", ELBOW, comes_and_goes(-70)),
        "the same with a sideways bend": turned(turned(folded, "LeftForeArm", ELBOW, comes_and_goes(-60)), "LeftForeArm", (0, 1, 0), 20),
        "an arm that goes where no arm goes": turned(still(), "LeftArm", (0, 1, 0), 150 * np.sin(np.pi * t / 2) ** 2),
        "a hand bent to and fro": turned(still(), "LeftHand", (0, 0, 1), 105 * np.sin(np.pi * t)),
        "a head turned round": turned(still(), "Head", (0, 1, 0), 170 * np.sin(np.pi * t / 2) ** 2),
        "a hand turned over": turned(still(), "LeftHand", (1, 0, 0), 175 * np.sin(np.pi * t)),
    }
    for what, clip in cases.items():
        new, told = L.repaired(BODY, clip)
        assert told["joints"], what
        for bone in ("LeftArm", "LeftForeArm", "LeftHand", "Neck", "Head", "Spine2"):
            assert corner(new, bone) < 3.5, (what, bone, corner(new, bone), corner(clip, bone))
        assert all(far < 1 for far in L.measured(BODY, new).values()), (what, L.measured(BODY, new))


def test_an_elbow_that_bends_sideways_is_an_arm_that_is_turned():
    clip = turned(turned(still(), "LeftForeArm", ELBOW, 70), "LeftForeArm", BODY.at("LeftForeArm") - BODY.at("LeftArm"), 40)
    was, before = L.Pose(BODY, clip), L.measured(BODY, clip)
    assert before["LeftForeArm"] > 10
    new, told = L.repaired(BODY, clip)
    now = L.Pose(BODY, new)
    assert L.measured(BODY, new) == {} and told["moved"] < 1
    for bone in ("LeftForeArm", "LeftHand", "LeftHandMiddle1"):
        assert np.linalg.norm(now.at(bone) - was.at(bone), axis=1).max() < 3e-3, bone


def test_a_hand_turned_too_far_lifts_the_elbow_and_stays_where_it_is():
    fore = BODY.at("LeftHand") - BODY.at("LeftForeArm")
    bent = turned(still(), "LeftForeArm", ELBOW, 80)
    clip = turned(bent, "LeftHand", fore, comes_and_goes(-125))
    assert L.measured(BODY, clip)["LeftHand"] > 15
    new, told = L.repaired(BODY, clip)
    was, now = L.Pose(BODY, clip), L.Pose(BODY, new)
    assert L.measured(BODY, new) == {} and told["moved"] < 5
    assert np.linalg.norm(now.at("LeftForeArm") - was.at("LeftForeArm"), axis=1).max() > .02, "the elbow took a part of it"
    kept = np.degrees(L.size_of(now.world("LeftHand") @ np.swapaxes(was.world("LeftHand"), 1, 2)).max())
    alone = L.measured(BODY, clip)["LeftHand"]
    assert kept < alone + 15 - 5, (kept, alone)


def test_neck_and_trunk_share_a_turn():
    clip = turned(still(), "Neck", (0, 1, 0), comes_and_goes(75))
    new, _ = L.repaired(BODY, clip)
    was, now = L.Pose(BODY, clip), L.Pose(BODY, new)
    assert L.measured(BODY, new) == {}
    assert np.degrees(L.size_of(now.world("Head") @ np.swapaxes(was.world("Head"), 1, 2))).max() < 1, "the head looks where it looked"
    clip = turned(turned(still(), "Neck", (0, 1, 0), comes_and_goes(60)), "Head", (0, 1, 0), comes_and_goes(60))
    new, told = L.repaired(BODY, clip)
    was, now = L.Pose(BODY, clip), L.Pose(BODY, new)
    assert np.degrees(L.size_of(now.world("Spine2"))).max() > 5, "what neck and head cannot do the trunk does"
    assert np.degrees(L.size_of(now.world("Head") @ np.swapaxes(was.world("Head"), 1, 2))).max() < 4
    assert told["moved"] < 40, "and the hands do not go with it"


def test_a_neck_does_not_go_against_the_head():
    """Who sits bent and looks up did it all with the uppermost joint, 28 degrees back, while the neck went on ahead by 13: now the neck goes nearly straight on, the head looks where it looked and hangs less far ahead, and
    a hand at the face goes with it. A head that nods or turns alone, or with the neck, is let alone."""
    clip = turned(turned(still(), "Neck", (1, 0, 0), comes_and_goes(13)), "Head", (1, 0, 0), comes_and_goes(-28))
    # The left hand beside the mouth all the time, the right one hanging.
    high, face = 30, BODY.at("Head") + (0.08, 0.0, 0.16)
    arm = L.Pose(BODY, turned(turned(clip, "LeftArm", (0, 0, 1), 20), "LeftForeArm", ELBOW, 60))
    for _ in range(60):
        L.brought_back(arm, "LeftArm", "LeftForeArm", "LeftHand", np.repeat(face[None], arm.many, axis=0), np.zeros(arm.many))
    clip = {**clip, "turns": {**clip["turns"], **{bone: Rotation.from_matrix(arm.own[:, BODY.of[bone]]).as_quat().tolist() for bone in ("LeftArm", "LeftForeArm")}}}
    was = L.Pose(BODY, clip)
    new, _ = L.repaired(BODY, clip)
    now = L.Pose(BODY, new)
    ahead = lambda pose, bone: np.degrees(Rotation.from_matrix(pose.since(bone)).as_rotvec()[high, 0])
    went = now.at("Head") - was.at("Head")
    assert ahead(was, "Neck") > 12.9 and 0 < ahead(now, "Neck") < 5 and -20 < ahead(now, "Head") < -15, (ahead(now, "Neck"), ahead(now, "Head"))
    assert np.degrees(L.size_of(now.world("Head") @ np.swapaxes(was.world("Head"), 1, 2))).max() < 0.5, "the head looks where it looked"
    assert went[high, 2] < -0.008, went[high]
    print("    the head goes", went[high].round(3), "the hand", (now.at("LeftHand") - was.at("LeftHand"))[high].round(3), "off the head at rest", np.linalg.norm(was.at("LeftHand")[high] - was.at("Head")[high]).round(3))
    assert np.linalg.norm((now.at("LeftHand") - was.at("LeftHand") - went)[high]) < 0.006, "the hand at the face goes with it"
    assert np.linalg.norm(now.at("RightHand") - was.at("RightHand"), axis=1).max() < 0.002
    for calm in (turned(still(), "Head", (1, 0, 0), comes_and_goes(-25)), turned(turned(still(), "Neck", (0, 1, 0), comes_and_goes(20)), "Head", (0, 1, 0), comes_and_goes(30))):
        assert L.repaired(BODY, calm)[0] is calm


def test_a_shoulder_past_its_range_keeps_the_hand_near():
    clip = turned(turned(still(), "LeftForeArm", ELBOW, 60), "LeftArm", (0, 1, 0), comes_and_goes(115))
    assert L.measured(BODY, clip)["LeftArm"] > 2
    new, told = L.repaired(BODY, clip)
    alone = L.Pose(BODY, clip)
    alone.hold("LeftArm")
    was = L.Pose(BODY, clip).at("LeftHand")
    assert L.measured(BODY, new) == {} and told["moved"] < .6 * 1000 * np.linalg.norm(alone.at("LeftHand") - was, axis=1).max(), told


def test_once_repaired_it_is_let_alone():
    clip = turned(turned(still(), "Head", (0, 1, 0), comes_and_goes(140)), "LeftArm", (0, 1, 0), comes_and_goes(95))
    new, _ = L.repaired(BODY, clip)
    more, told = L.kept(BODY, new)
    was, now = L.Pose(BODY, new), L.Pose(BODY, more)
    assert np.degrees(L.size_of(np.swapaxes(was.own.reshape(-1, 3, 3), 1, 2) @ now.own.reshape(-1, 3, 3))).max() < 3, told


def test_the_helpers_turn_half_of_their_joint():
    clip = turned(still(), "LeftHand", BODY.at("LeftHand") - BODY.at("LeftForeArm"), 60)
    out = L.helped(BODY, clip["turns"])
    angle = lambda keys: np.degrees(Rotation.from_quat(keys).magnitude())
    assert np.allclose(angle(out["LeftWristHelper"]), 30) and np.allclose(angle(out["RightWristHelper"]), 0) and out["LeftHand"] is clip["turns"]["LeftHand"]
    new, _ = L.repaired(BODY, turned(still(), "LeftHand", BODY.at("LeftHand") - BODY.at("LeftForeArm"), comes_and_goes(130)))
    assert np.allclose(angle(new["turns"]["LeftWristHelper"]), angle(new["turns"]["LeftHand"]) / 2, atol=.01)


if __name__ == "__main__":
    run_all(globals(), "limits")
