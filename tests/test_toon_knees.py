"""
    License information: data/licenses/makehuman_license.txt

    Tests of how the skin follows the bones behind the knee (tools/toon_knees.py), on people of the table as `toon_start` hangs them. No clip is read: the knee is bent here. No Blender: python tests/test_toon_knees.py
"""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_knees  # noqa: E402
import toon_shoulders  # noqa: E402
import toon_start  # noqa: E402

# A stout man, a slim one and a woman.
PEOPLE = {"tiao": "male", "bruno": "male", "marta": "female"}
NUMBER, SKIN = toon_start.NUMBER, toon_start.SKIN


@functools.lru_cache(maxsize=None)
def person(name):
    points = toon_start.shaped(PEOPLE[name], variant=name)
    joints = toon_start.upright(toon_start.joints_of(points), PEOPLE[name], name)
    faces = toon_start.triangles_of("body")[0]
    own = np.zeros(SKIN, bool)
    own[faces] = True
    return SimpleNamespace(points=points[:SKIN], faces=faces, weights=toon_start.skin_hung(points, joints)[:SKIN], joints=joints, own=own)


def shin(one, side="Left"):
    return one.weights[:, [NUMBER[side + word] for word in ("Leg", "Foot", "ToeBase", "Toe_End")]].sum(axis=1)


def bent(one, degrees):
    """The skin with the left knee so far bent."""
    knee, turn = one.joints["LeftLeg"], toon_shoulders.about((1, 0, 0), degrees)
    return one.points + shin(one)[:, None] * ((one.points - knee) @ (turn - np.eye(3)).T)


def behind(one):
    """The strip down the middle of the back of the left leg: (its points, how far down from the knee, how thick the leg is there; metres)."""
    knee, way = toon_knees.lying(one.joints, "Left")
    away = one.points - knee
    down = away @ way
    beside = away - down[:, None] * way
    far = np.linalg.norm(beside, axis=1)
    leg = one.own & (one.points[:, 0] > 0.01)
    wide = np.median(far[leg & (np.abs(down) < 0.02) & (far < 0.12)])
    return np.flatnonzero(leg & (beside[:, 2] < -0.92 * far) & (np.abs(down) < 2.5 * wide) & (far < 2 * wide)), down, wide


def test_the_thigh_keeps_its_line():
    """However far the knee is bent, the back of the thigh stays where it is down to two thirds of a thickness of the leg over the joint: it was drawn in and up with the shin by up to half of that, and the thigh grew thin."""
    for name in PEOPLE:
        one = person(name)
        strip, down, wide = behind(one)
        over = strip[(down[strip] < -0.7 * wide) & (down[strip] > -2 * wide)]
        for degrees in (30, 60, 100):
            gone = np.linalg.norm(bent(one, degrees)[over] - one.points[over], axis=1).max() / wide
            print(f"    {name} {degrees}: the back of the thigh goes by {gone:.3f} of a thickness ({len(over)} points)")
            assert len(over) >= 4 and gone < 0.08, (name, degrees, gone)


def test_the_crease_keeps_its_flesh():
    """The crease of a bent knee lies no deeper behind the joint than told here (halves of the breadth of the knee, bent by 60 degrees): a fourteenth less each of them had, and between
    thigh and calf there was a hole."""
    least = {"tiao": 1.12, "bruno": 1.26, "marta": 1.18}
    for name in PEOPLE:
        one = person(name)
        strip, down, wide = behind(one)
        knee, near = one.joints["LeftLeg"], strip[np.abs(down[strip]) < 1.2 * wide]
        level = one.own & (np.abs(down) < 0.3 * wide) & (one.points[:, 0] > 0.01) & (np.linalg.norm(one.points - knee, axis=1) < 2 * wide)
        broad = np.ptp(one.points[level, 0]) / 2
        for degrees in (20, 40, 60):
            left = np.linalg.norm(bent(one, degrees)[near] - knee, axis=1).min() / broad
            print(f"    {name} {degrees}: from the joint to the crease {left:.2f} of half the breadth of the knee")
        assert left > least[name], (name, left)


def test_four_bones_and_the_front_as_it_was():
    """Whole shares of four bones at the most, and nothing new in front of the knee, on foot, hip and trunk."""
    for name in PEOPLE:
        one = person(name)
        points, joints = one.points, one.joints
        plain = np.zeros((SKIN, len(toon_start.NAMES)))
        plain[:, NUMBER["Hips"]] = 1
        low = toon_shoulders.eased((joints["LeftUpLeg"][1] - points[:, 1]) / (joints["LeftUpLeg"][1] - joints["LeftFoot"][1]))
        for side, sign in (("Left", 1), ("Right", -1)):
            leg = (sign * points[:, 0] > 0) & (points[:, 1] < joints["LeftUpLeg"][1] - 0.05) & (points[:, 1] > joints["LeftFoot"][1])
            plain[leg] = 0
            plain[leg, NUMBER[side + "UpLeg"]], plain[leg, NUMBER[side + "Leg"]] = 1 - low[leg], low[leg]
        new = toon_knees.hung(points, joints, plain, toon_start.NAMES)
        changed = (np.abs(new - plain) > 1e-9).any(axis=1)
        wide = behind(one)[2]
        far = np.min([np.linalg.norm(points - joints[side + "Leg"], axis=1) for side in ("Left", "Right")], axis=0)
        ahead = points[:, 2] - joints["LeftLeg"][2] > 0.5 * wide
        assert changed.any() and not changed[ahead].any() and far[changed].max() < 5.5 * wide, name
        assert np.allclose(new.sum(axis=1), 1) and new.min() >= 0, name
        assert np.allclose(one.weights.sum(axis=1), 1) and (one.weights[far < 2 * wide] > 0).sum(axis=1).max() <= 4, name


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
