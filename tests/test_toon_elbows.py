"""
    License information: data/licenses/makehuman_license.txt

    Tests of how the skin follows the bones at the elbows and at the roots of the thumbs (tools/toon_elbows.py), on people of the table as `toon_start` hangs them, and of the turns of the helpers in a movement
    (`toon_moves.solve`). No clip is read: the joints are turned here. No Blender: python tests/test_toon_elbows.py
"""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_elbows  # noqa: E402
import toon_figure  # noqa: E402
import toon_moves  # noqa: E402
import toon_shoulders  # noqa: E402
import toon_start  # noqa: E402
from test_toon_moves import somebody  # noqa: E402

# A stout man, a slim one and a woman.
PEOPLE = {"tiao": "male", "bruno": "male", "marta": "female"}
NUMBER, SIDE = toon_start.NUMBER, "Left"


@functools.lru_cache(maxsize=None)
def person(name):
    points = toon_start.shaped(PEOPLE[name], variant=name)
    joints = toon_start.upright(toon_start.joints_of(points), PEOPLE[name], name)
    return SimpleNamespace(points=points[:toon_start.SKIN], faces=toon_start.triangles_of("body")[0], weights=toon_start.skin_hung(points, joints)[:toon_start.SKIN], joints=joints)


def share(one, side, *words):
    return one.weights[:, [at for bone, at in NUMBER.items() if bone.startswith(tuple(side + word for word in words))]].sum(axis=1)


def bent(one, degrees, turned):
    """The skin with the left elbow so far bent and the forearm so far turned about itself."""
    joint, out = one.joints[SIDE + "ForeArm"], one.points.copy()
    for turn, much in zip(toon_elbows.bending(one.joints, SIDE, degrees, turned), (share(one, SIDE, "ElbowHelper"), share(one, SIDE, "ForeArm", "Hand", "WristHelper"))):
        out += much[:, None] * ((one.points - joint) @ (turn - np.eye(3)).T)
    return out


def edges_of(faces):
    return np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)


def round_the_elbow(one, far=2.0):
    """The faces round the left elbow, and how thick the arm is there."""
    wide = toon_elbows.thick(one.points, one.joints, SIDE)
    return one.faces[(np.linalg.norm(one.points[one.faces] - one.joints[SIDE + "ForeArm"], axis=2) < far * wide).all(axis=1)], wide


def test_the_forearm_takes_over_by_degrees():
    """From one ring of points to the next the skin goes over to the forearm little by little: all of the last half of it lay between two rings, a hard line round the elbow and a slit in its crook."""
    for name in PEOPLE:
        one = person(name)
        faces, wide = round_the_elbow(one, 3.0)
        turn, edges = share(one, SIDE, "ForeArm", "Hand", "WristHelper") + share(one, SIDE, "ElbowHelper") / 2, edges_of(faces)
        long = np.linalg.norm(one.points[edges[:, 0]] - one.points[edges[:, 1]], axis=1)
        steep = (np.abs(turn[edges[:, 0]] - turn[edges[:, 1]]) / np.maximum(long / wide, 0.2)).max()
        print(f"    {name}: {steep:.2f} of the turn over one thickness of the arm")
        assert steep < 1.0, (name, steep)


def test_the_skin_is_not_torn_or_wrung():
    """However far the arm is bent and the forearm turned about itself, no edge outside the crook is drawn out or folded over much, and the elbow keeps its flesh."""
    for name in PEOPLE:
        one = person(name)
        faces, wide = round_the_elbow(one)
        joint, upper, lower, _, _ = toon_elbows.lying(one.joints, SIDE)
        outer = faces[((one.points[faces] - joint) @ toon_elbows.unit(upper - lower) > 0).all(axis=1)]
        edges = edges_of(faces)
        long = lambda points: np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        for degrees, turned in ((20, -30), (60, -30), (90, -60), (120, -80), (140, -30)):
            now = bent(one, degrees, turned)
            way = lambda points: toon_start.unit(np.cross(points[outer[:, 1]] - points[outer[:, 0]], points[outer[:, 2]] - points[outer[:, 0]]))
            drawn = (long(now) / np.maximum(long(one.points), 0.1 * wide)).max()
            corner = lambda points: np.einsum("ni,ni->", points[outer[:, 0]] - joint, np.cross(points[outer[:, 1]] - joint, points[outer[:, 2]] - joint))
            full = corner(now) / corner(one.points)
            print(f"    {name} {degrees} {turned}: an edge {drawn:.2f} times as long, {full:.2f} of the flesh outside")
            assert drawn < 1.7 and 0.86 < full < 1.17, (name, degrees, turned, drawn, full)


def test_a_bent_arm_has_an_elbow():
    """Drawn by its girth alone an arm was a hose: bent there was no point at the elbow, and the wrist was as deep as it is wide. The form moves the skin of the arms and nothing else."""
    told = toon_figure.arms_formed
    for name in PEOPLE:
        one = person(name)
        toon_figure.arms_formed = lambda points, *_: points
        try:
            hose = toon_start.shaped.__wrapped__(PEOPLE[name], variant=name)
        finally:
            toon_figure.arms_formed = told
        moved = np.linalg.norm(one.points - hose[:toon_start.SKIN], axis=1)
        arms = sum(share(one, side, "Arm", "ForeArm", "Hand", "ElbowHelper", "WristHelper") for side in ("Left", "Right"))
        assert moved[arms < 0.5].max() < 1e-6 and moved.max() < 0.02, (name, moved.max())
        elbow, hand = one.joints[SIDE + "ForeArm"], one.joints[SIDE + "Hand"]
        unit = lambda way: way / np.linalg.norm(way)
        corners, wrists = [], []
        for points in (one.points, hose[:toon_start.SKIN]):
            this = SimpleNamespace(**{**vars(one), "points": points})
            turn = toon_elbows.bending(one.joints, SIDE, 90, 0)[1]
            upper, lower = unit(elbow - one.joints[SIDE + "Arm"]), turn @ unit(hand - elbow)
            near = np.linalg.norm(points - elbow, axis=1) < 2 * toon_elbows.thick(points, one.joints, SIDE)
            corners.append(((bent(this, 90, 0)[near] - elbow) @ unit(upper - lower)).max())
            along = unit(hand - elbow)
            down = (points - elbow) @ along / np.linalg.norm(hand - elbow)
            ring = points[(np.abs(down - 0.88) < 0.05) & (share(one, SIDE, "ForeArm", "Hand", "WristHelper") > 0.9)]
            broad = one.joints[SIDE + "HandIndex1"] - one.joints[SIDE + "HandPinky1"]
            broad = unit(broad - (broad @ along) * along)
            wrists.append(np.ptp(ring @ np.cross(broad, along)) / np.ptp(ring @ broad))
        print(f"    {name}: the corner {1000 * corners[0]:.0f} mm behind the joint, {1000 * corners[1]:.0f} before; the wrist {wrists[0]:.2f} as deep as wide, {wrists[1]:.2f} before")
        assert corners[0] > corners[1] + 0.003 and wrists[0] < 0.9 * wrists[1], (name, corners, wrists)


def test_the_root_of_the_thumb():
    """The hand goes over into the thumb by degrees: within one or two points it was, and a thumb that stood off tore a slit into the web."""
    for name in PEOPLE:
        one = person(name)
        joints, thumb = one.joints, share(one, SIDE, "HandThumb")
        along = joints[SIDE + "HandThumb2"]
        faces = one.faces[(np.linalg.norm(one.points[one.faces] - along, axis=2) < 1.5 * np.linalg.norm(joints[SIDE + "HandThumb3"] - along)).all(axis=1)]
        edges = edges_of(faces)
        long = np.linalg.norm(one.points[edges[:, 0]] - one.points[edges[:, 1]], axis=1)
        steep = (np.abs(thumb[edges[:, 0]] - thumb[edges[:, 1]]) / np.maximum(long, 0.002)).max() / 1000
        print(f"    {name}: {steep:.3f} of the thumb over one mm")
        assert steep < 0.06, (name, steep)


def test_four_bones_a_point_and_the_rest_as_it_was():
    """Whole shares of four bones at most, both sides alike, and nothing new away from elbows and thumbs."""
    for name in PEOPLE:
        one = person(name)
        points, faces, joints = one.points, one.faces, one.joints
        again = toon_elbows.webbed(points, faces, joints, toon_elbows.hung(points, faces, joints, one.weights, toon_start.NAMES))
        away = np.min([np.linalg.norm(points - joints[side + bone], axis=1) for side in ("Left", "Right") for bone in ("ForeArm", "HandThumb2")], axis=0) > toon_elbows.REACH[1] * round_the_elbow(one)[1]
        assert np.allclose(one.weights.sum(axis=1), 1) and one.weights.min() >= 0, name
        near = np.min([np.linalg.norm(points - joints[side + bone], axis=1) for side in ("Left", "Right") for bone in ("ForeArm", "HandThumb2")], axis=0) < 0.03
        assert near.sum() > 50 and (one.weights[near] > 0).sum(axis=1).max() <= 4, name
        assert np.array_equal(again[away], one.weights[away]) and away.mean() > 0.5, name
        turn = [share(one, side, "ForeArm", "Hand", "WristHelper") + share(one, side, "ElbowHelper") / 2 for side in ("Left", "Right")]
        here = np.flatnonzero(np.linalg.norm(points - joints["LeftForeArm"], axis=1) < 0.08)
        apart = np.linalg.norm(points[here][:, None] * (-1, 1, 1) - points[None], axis=2)
        other, met = apart.argmin(axis=1), apart.min(axis=1) < 5e-4
        assert met.mean() > 0.5 and np.abs(turn[0][here][met] - turn[1][other[met]]).max() < 0.03, (name, met.mean())


def test_a_movement_turns_the_helpers():
    """What `toon_moves.solve` writes has the helpers of shoulder, elbow and wrist half as far on as their joints: without a turn they stayed as they lie at rest, and the skin of a bent arm tore round them."""
    plain, limbs = somebody(), (("Shoulder", "Arm", "ShoulderHelper"), ("Arm", "ForeArm", "ElbowHelper"), ("ForeArm", "Hand", "WristHelper"))
    more = [(side + helper, plain.of[side + above], plain.of[side + below]) for side in ("Left", "Right") for above, below, helper in limbs]
    body = toon_moves.Body(plain.names + [name for name, _, _ in more], plain.parent + [above for _, above, _ in more], np.concatenate([plain.local, plain.local[[below for *_, below in more]]]),
                           np.concatenate([plain.turn, plain.turn[[below for *_, below in more]]]), plain.points, plain.strong, plain.part)
    turns, far = toon_moves.solve(body, 1.0, {})["turns"], 0
    for name, _, below in more:
        rest, whole, half = Rotation.from_matrix(body.turn[below]), Rotation.from_quat(turns[body.names[below]]), Rotation.from_quat(turns[name])
        assert ((rest.inv() * half) ** 2 * (rest.inv() * whole).inv()).magnitude().max() < 1e-3, name
        far = max(far, (rest.inv() * half).magnitude().max())
    assert far > 0.1, far


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
