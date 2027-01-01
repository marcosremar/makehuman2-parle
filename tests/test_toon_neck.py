"""
    License information: data/licenses/makehuman_license.txt

    Tests of how the skin hangs at the root of the neck (tools/toon_neck.py), on the whole man and woman. They need no character of the cast and no Blender: python tests/test_toon_neck.py
"""
import functools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_neck  # noqa: E402
import toon_shoulders  # noqa: E402
import toon_start  # noqa: E402
import toon_whole  # noqa: E402

SEXES = ("male", "female")
# How far (degrees) the line of a nape turns at one point at the most, and how much of the head it loses in a length of the neck.
CORNER, STEEP = 42, 1.5


def greatest(weights, sides, bone):
    """The greatest change of a bone's share from one end of a side to the other."""
    return np.abs(np.diff(weights[sides, bone], axis=1)).max()


def test_no_step_at_the_root_of_the_neck():
    """From one point to the next the share of an upper arm changes little where a fifth and more is the neck's, and so does that of the head where it begins."""
    sides = toon_whole.edges_of(toon_whole.base_mesh().triangles)
    for sex in SEXES:
        one = toon_whole.whole_one(sex)
        at, now = one.bones.index, toon_neck.rooted(one.weights, one.bones)
        neck = sides[one.weights[sides][:, :, at("Neck")].min(axis=1) > 0.2]
        low = neck[one.weights[neck][:, :, at("Head")].max(axis=1) < 0.2]
        for bone, some, before, after in (("LeftArm", neck, 0.10, 0.06), ("RightArm", neck, 0.10, 0.06), ("Head", low, 0.15, 0.03)):
            had, has = greatest(one.weights, some, at(bone)), greatest(now, some, at(bone))
            assert had > before, f"{sex}, {bone}: no step to take away, {had:.3f}"
            assert has < after, f"{sex}, {bone}: a step of {has:.3f}"


def test_the_rest_hangs_as_it_did():
    """What the neck has no share in stays, the arms and the face above all; nothing is lost, and no point gets a fifth bone."""
    for sex in SEXES:
        one = toon_whole.whole_one(sex)
        now = toon_neck.rooted(one.weights, one.bones)
        free = one.weights[:, one.bones.index("Neck")] == 0
        assert free.sum() > 0.8 * len(free) and (now[free] == one.weights[free]).all(), sex
        assert np.allclose(now.sum(axis=1), 1) and (now >= 0).all() and ((now > 0).sum(axis=1) <= 4).all(), sex


def test_no_fifth_bone():
    """A point that hangs on chest, neck, head and an upper arm gets the shoulder for a part of the arm: the least of the five goes, and the others hold all of it."""
    bones = ["Spine2", "Neck", "Head", "LeftArm", "LeftShoulder", "RightArm", "RightShoulder"]
    now = toon_neck.rooted(np.array([(0.35, 0.25, 0.15, 0.25, 0, 0, 0)]), bones)[0]
    assert (now > 0).sum() == 4 and abs(now.sum() - 1) < 1e-9 and now[4] > 0.1, now


# Our own people, whose nape is short: a stout man, a slim one and a woman with a large head.
PEOPLE = {"tiao": "male", "bruno": "male", "rosa": "female"}


@functools.lru_cache(maxsize=None)
def ours(name):
    """The bare skin of somebody of ours as it hangs when it is dressed, and the line down the middle of the nape: (points, faces, weights, joints, those of the line from the top)."""
    points = toon_start.shaped(PEOPLE[name], variant=name)
    joints, faces = toon_start.upright(toon_start.joints_of(points), PEOPLE[name], name), toon_start.triangles_of("body")[0]
    hang, points = toon_start.hang_of(points, joints, PEOPLE[name], name)[:toon_start.SKIN], points[:toon_start.SKIN]
    bones = list(toon_start.NAMES)
    hang = toon_neck.rooted(hang, bones, toon_neck.torn(points, faces, hang[:, bones.index("Head")]))
    used = np.zeros(len(points), bool)
    used[faces] = True
    long = joints["Head"][1] - joints["Neck"][1]
    line = np.flatnonzero(used & (np.abs(points[:, 0]) < 0.004) & (points[:, 2] < joints["Neck"][2] - 0.004) & (points[:, 1] > joints["Neck"][1] - 0.8 * long) & (points[:, 1] < joints["Head"][1] + 0.8 * long))
    return points, faces, hang, joints, line[np.argsort(-points[line, 1])]


def bent(one, neck, head):
    """The points with neck and head turned ahead by so many degrees against the chest."""
    points, _, weights, joints, _ = one
    first, then = (toon_shoulders.about((1, 0, 0), angle) for angle in (neck, head))
    share = lambda bone: weights[:, [toon_start.NUMBER[bone]]]
    at = first @ (joints["Head"] - joints["Neck"]) + joints["Neck"]
    return (points + share("Neck") * ((points - joints["Neck"]) @ first.T + joints["Neck"] - points) + share("Head") * ((points - joints["Head"]) @ then.T + at - points))


def test_no_ledge_behind_a_skull():
    """Down the middle of the nape the line turns by little from one point to the next, however neck and head lie. The head was taken from what hung on it by less than half, and the whole bend came onto three
    centimetres: with the head laid back a square ledge stood out over the collar, a corner of 44 to 74 degrees."""
    for name in PEOPLE:
        one = ours(name)
        for neck, head in ((2, -25), (13, -15), (-20, -40), (25, 50)):
            line = bent(one, neck, head)[one[4]][:, [2, 1]]
            way = np.unwrap(np.arctan2(*np.diff(line, axis=0).T[::-1]))
            corner = np.degrees(np.abs(np.diff(way))).max()
            print(f"    {name}, neck {neck}, head {head}: a corner of {corner:.0f} degrees")
            assert corner < CORNER, (name, neck, head, corner)


def test_the_nape_goes_over_by_degrees():
    """No point has less of the head than the one above it by much, on nobody of ours is the head taken from where it goes over softly, and the jaw stays the head's."""
    for name in PEOPLE:
        points, faces, weights, joints, line = ours(name)
        head = weights[:, toon_start.NUMBER["Head"]]
        steep = (np.abs(np.diff(head[line])) / np.linalg.norm(np.diff(points[line], axis=0), axis=1)).max() * (joints["Head"][1] - joints["Neck"][1])
        print(f"    {name}: at the steepest {steep:.2f} of the head in a length of the neck")
        assert steep < STEEP and not toon_neck.torn(points, faces, head).any(), (name, steep)
        assert ((weights > 0).sum(axis=1) <= 4).all() and np.allclose(weights.sum(axis=1), 1), name


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok {name} ({time.time() - start:.1f} s)")
