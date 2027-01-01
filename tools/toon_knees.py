"""
    License information: data/licenses/makehuman_license.txt

    How the skin follows the bones at the knee of who comes from `toon_start`.

    Behind the knee MakeHuman's shares go over from the thigh to the shin with a long tail up the thigh. With the leg bent the lowest hand's breadth of the back of the thigh was drawn in and up with the shin: the thigh grew
    thin there, the crease lay deep, and the calf set in under it as a shelf with a corner. The skeleton has no helper at the knee, so a point hangs on the two bones alone, and with a long way from the one to the other the
    skin can only come nearer to the joint. So behind the way is shorter and its middle at the joint: the thigh keeps its line down to the crease, and the calf rises from there with all its flesh. (Shorter still, and a leg
    that is hardly bent has a notch there.)
    In front, over the cap, the shares stay as they were: there the skin is drawn out, and a long way keeps it round.

    Lengths go by how thick the leg is at the knee; no person is named. Cloth takes its shares from the skin under it. Numpy alone.
"""
import numpy as np

import toon_shoulders as shoulders

# How far to either side of the joint the skin goes over from the one bone to the other behind it (thicknesses of the leg, from its middle to the skin), and between where before and where behind the joint that begins.
BEHIND, SIDES = 1.0, (0.4, -0.6)
# So far from the joint, in the same measure, the shares are told here, and from there on they are what they were.
REACH = (3.0, 4.0)


def lying(joints, side):
    """The knee at rest: its joint and the way down the leg there, between that of the thigh and that of the shin."""
    hip, knee, foot = (np.asarray(joints[side + word]) for word in ("UpLeg", "Leg", "Foot"))
    way = (knee - hip) / np.linalg.norm(knee - hip) + (foot - knee) / np.linalg.norm(foot - knee)
    return knee, way / np.linalg.norm(way)


def hung(points, joints, weights, bones):
    """The `weights` (n x bones) of the skin with new ones round the knees. `points` in metres, y up and the face to +z; `joints` by name."""
    out, bones = np.array(weights, float), list(bones)
    for side, _ in shoulders.SIDES:
        above, below = bones.index(side + "UpLeg"), bones.index(side + "Leg")
        knee, way = lying(joints, side)
        both, away = out[:, above] + out[:, below], points - knee
        down = away @ way
        beside = np.linalg.norm(away - down[:, None] * way, axis=1)
        wide = np.median(beside[(both > 0.9) & (np.abs(down) < 0.1 * np.linalg.norm(joints[side + "Foot"] - knee))])
        turn = shoulders.eased((down / (BEHIND * wide) + 1) / 2)
        near = shoulders.eased((both - 0.8) / 0.2) * (1 - shoulders.eased((np.abs(down) / wide - REACH[0]) / (REACH[1] - REACH[0]))) * shoulders.eased((SIDES[0] - away[:, 2] / wide) / (SIDES[0] - SIDES[1]))
        out[:, below] += near * (both * turn - out[:, below])
        out[:, above] = both - out[:, below]
    return out
