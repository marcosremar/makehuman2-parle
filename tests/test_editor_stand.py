"""How somebody stands who is looked at (`core/toon/stand.py`): run with `python tests/test_editor_stand.py`."""
import ast
import math
from types import SimpleNamespace

import numpy as np

import editor_small
from editor_small import GLB

from core.toon import places as folders
from core.toon import stand
from core.toon.figure import TO_BLENDER, Figure, Skeleton

# A small skeleton with all the joints a stand needs, in Blender's axes, metres; the arms aside and a little down, as our people rest.
ONE_SIDE = {"UpLeg": (0.09, 0.0, 0.88), "Leg": (0.10, -0.01, 0.47), "Foot": (0.11, 0.02, 0.08), "Arm": (0.16, 0.02, 1.36), "ForeArm": (0.34, 0.03, 1.18), "Hand": (0.50, 0.0, 1.00),
            "HandIndex1": (0.57, -0.04, 0.93), "HandIndex2": (0.59, -0.045, 0.91), "HandPinky1": (0.56, 0.03, 0.92), "HandThumb1": (0.52, -0.04, 0.97)}
ABOVE = {"UpLeg": "Hips", "Leg": "UpLeg", "Foot": "Leg", "Arm": "Spine", "ForeArm": "Arm", "Hand": "ForeArm", "HandIndex1": "Hand", "HandIndex2": "HandIndex1", "HandPinky1": "Hand",
         "HandThumb1": "Hand"}
PLACES = {"Hips": (0.0, 0.0, 0.92), "Spine": (0.0, 0.01, 1.1), "Head": (0.0, 0.0, 1.5)}
PARENTS = {"Hips": None, "Spine": "Hips", "Head": "Spine"}
for side, sign in stand.SIDES.items():
    for part, (x, y, z) in ONE_SIDE.items():
        PLACES[side + part] = (sign * x, y, z)
        PARENTS[side + part] = ABOVE[part] if ABOVE[part] in PARENTS else side + ABOVE[part]


def somebody(seed=3, much=0.25):
    """A figure of joints alone that knows one clip, in which each of them is turned any way."""
    names, up = list(PLACES), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    nodes = [dict(name=f"rig:{name}", translation=(up @ (np.array(PLACES[name]) - (PLACES[PARENTS[name]] if PARENTS[name] else (0, 0, 0)))).tolist(),
                  children=[names.index(other) for other in names if PARENTS[other] == name]) for name in names]
    bones = Skeleton(dict(nodes=nodes, skins=[dict(joints=list(range(len(names))))]), b"", PLACES)
    axes = np.random.default_rng(seed).normal(size=(len(names), 3))
    angles = much * np.random.default_rng(seed + 1).uniform(-1, 1, len(names))
    turns = np.c_[np.sin(angles / 2)[:, None] * axes / np.linalg.norm(axes, axis=1, keepdims=True), np.cos(angles / 2)]
    slides = bones.rest[1].copy()
    slides[0] += (0.03, -0.01, 0.02)
    moved = turns, slides, bones.rest[2]
    return SimpleNamespace(bones=bones, clips=["idle"], clip=lambda name: SimpleNamespace(at=lambda time: moved),
                           pose=lambda clip, time=0.0, joints=None, stride=1.0: bones.matrices(moved, joints, stride))


def places(figure, matrices, joints=None):
    at = np.asarray(figure.bones.at_rest if joints is None else joints, float)
    now = np.einsum("jab,jb->ja", matrices[:, :3, :3], at) + matrices[:, :3, 3]
    return dict(zip(figure.bones.names, now))


def test_the_joints_hang_together():
    """What the small skeleton says is where its joints lie: else the rest of this file would prove nothing."""
    figure = somebody()
    assert np.abs(figure.bones.lying[:, :3, 3] @ TO_BLENDER[:3, :3].T - figure.bones.at_rest).max() < 1e-9
    moved = figure.pose("idle")
    assert np.abs(moved[:, :3, :3] @ moved[:, :3, :3].transpose(0, 2, 1) - np.eye(3)).max() < 1e-5


def test_straight_and_the_same_on_both_sides():
    figure = somebody()
    here = stand.Stand.of(figure)
    for how in stand.STANDS.values():
        matrices = here.matrices(how)
        assert matrices.shape == (len(PLACES), 4, 4) and matrices.dtype == np.float32
        assert np.abs(matrices[:, :3, :3] @ matrices[:, :3, :3].transpose(0, 2, 1) - np.eye(3)).max() < 1e-5, "nothing is made larger or smaller"
        now = places(figure, matrices)
        for part in ONE_SIDE:
            assert np.abs(now["Left" + part] - now["Right" + part] * (-1, 1, 1)).max() < 1e-5, part
        # Nothing comes apart: every joint is as far from the one before it as at rest.
        for name, before in PARENTS.items():
            if before:
                assert abs(np.linalg.norm(now[name] - now[before]) - math.dist(PLACES[name], PLACES[before])) < 1e-5, name
        assert np.abs(np.subtract((now["LeftLeg"][0], now["LeftFoot"][0]), how.apart)).max() < 1e-4, (now["LeftLeg"], now["LeftFoot"])
        for part, end, angles in (("Arm", "ForeArm", how.upper), ("ForeArm", "Hand", how.fore)):
            way = now["Left" + end] - now["Left" + part]
            told = math.degrees(math.atan2(way[0], -way[2])), math.degrees(math.atan2(-way[1], -way[2]))
            assert np.abs(np.subtract(told, angles)).max() < 0.01, (part, told, angles)
        head = matrices[figure.bones.names.index("Head")]
        assert np.abs(head[:3, :3] - np.eye(3)).max() < 1e-6, "the head is level"


def test_the_feet_stand_as_high_as_in_idle():
    figure = somebody()
    now, idle = places(figure, stand.Stand.of(figure).matrices(stand.STANDS["male"])), places(figure, figure.pose("idle"))
    high = lambda found: (found["LeftFoot"][2] + found["RightFoot"][2]) / 2
    assert abs(high(now) - high(idle)) < 1e-5 and abs(now["Hips"][0]) < 1e-6 and abs(now["Hips"][1] - idle["Hips"][1]) < 1e-5


def test_longer_legs_stand_as_straight():
    figure = somebody()
    joints = figure.bones.at_rest * (1.2, 1.0, 1.1)
    now = places(figure, stand.Stand.of(figure).matrices(stand.STANDS["female"], joints, 1.1), joints)
    assert abs(now["RightFoot"][0] + stand.STANDS["female"].apart[1]) < 1e-4 and abs(now["LeftFoot"][1] - now["RightFoot"][1]) < 1e-6


def dressed(half):
    """The small skeleton with skin on forearms and hands, some of it held by a helper at the wrist, and a skirt so wide (half of it, metres) round the hips."""
    figure = somebody()
    names, points, joints = figure.bones.names, [], []
    for side, sign in stand.SIDES.items():
        elbow, wrist, tip = (np.array(PLACES[side + part]) for part in ("ForeArm", "Hand", "HandIndex1"))
        for start, end, joint in ((elbow, wrist, "ForeArm"), (wrist, tip, "HandThumb1")):
            for share in np.linspace(0, 1, 30):
                for off in ((0.02, 0, 0), (-0.02, 0, 0), (0, 0.02, 0), (0, -0.02, 0)):
                    points.append(start + share * (end - start) + off)
                    joints.append(names.index(side + joint))
    arms = len(points)
    for height in np.arange(0.5, 1.05, 0.01):
        for turn in np.linspace(0, 2 * math.pi, 120, endpoint=False):
            points.append((half * math.sin(turn), 0.15 * math.cos(turn), height))
            joints.append(names.index("Hips"))
    points = np.array(points, np.float32)
    figure.whole = SimpleNamespace(points=points, bones=np.repeat(np.array(joints)[:, None], 4, axis=1), weights=np.tile(np.array([1, 0, 0, 0], np.float32), (len(points), 1)))
    return figure, arms


def inside(figure, arms, matrices, points):
    """How deep a hand or a forearm is in what hangs from the hips (metres; less than nothing: so far beside it), straight aside, at its height."""
    of = matrices[figure.whole.bones[:, 0]]
    now, sign = np.einsum("vab,vb->va", of[:, :3, :3], points) + of[:, :3, 3], np.sign(figure.whole.points[:, 0])
    deep = [np.max((sign * now[:, 0])[arms:][np.abs(now[arms:, 2] - at[2]) < 0.01], initial=-1.0) - side * at[0] for at, side in zip(now[:arms], sign[:arms])]
    return max(deep)


def test_no_hand_hangs_in_the_hips():
    """The arms go as far aside as hips and hem ask for and no farther, alike on both sides; so they do when a slider makes the hips broader; and beside narrow hips they hang as told."""
    how = stand.STANDS["female"]
    figure, arms = dressed(0.10)
    assert stand.Stand.of(figure).room(how, figure.whole.points) == 0.0
    figure, arms = dressed(0.24)
    here, points = stand.Stand.of(figure), figure.whole.points
    wide = here.room(how, points)
    told, now = (inside(figure, arms, here.matrices(how, None, 1.0, much), points) for much in (0.0, wide))
    assert told > 0.02 and 3 < wide < stand.AWAY and -0.02 < now < 0.002, (told, wide, now)
    at = places(figure, here.matrices(how, None, 1.0, wide))
    assert np.abs(at["LeftHand"] - at["RightHand"] * (-1, 1, 1)).max() < 1e-5
    broader = points * np.where(np.arange(len(points)) < arms, 1.0, 1.15)[:, None].astype(np.float32) ** (1, 0, 0)
    more = here.room(how, broader)
    assert more > wide + 1 and inside(figure, arms, here.matrices(how, None, 1.0, more), broader) < 0.002, (wide, more)
    step = np.zeros_like(points)
    assert not here.crowds(step)
    step[arms:, 0] = 0.01
    assert here.crowds(step), "hips that grow move the hands"


def test_the_arms_go_with_the_slider_that_opens_them():
    figure = somebody()
    here, how, joints = stand.Stand.of(figure), stand.STANDS["male"], figure.bones.at_rest.copy()
    for side, sign in stand.SIDES.items():
        around = np.array(PLACES[side + "Arm"])
        for index, name in enumerate(figure.bones.names):
            if name.startswith(side) and any(part in name for part in ("ForeArm", "Hand")):
                joints[index] = around + stand.about((0, -1, 0), sign * 10) @ (joints[index] - around)
    aside = lambda now: math.degrees(math.atan2(*(now["LeftForeArm"] - now["LeftArm"])[[0, 2]] * (1, -1)))
    before, after = aside(places(figure, here.matrices(how))), aside(places(figure, here.matrices(how, joints), joints))
    assert abs(after - before - 10) < 0.3, (before, after)


def test_the_same_question_is_answered_once():
    """While a nose is pulled no joint moves: nothing is worked out anew. Another place of one joint, another stand or another stride is another question."""
    figure = somebody()
    here, how, joints = stand.Stand.of(figure), stand.STANDS["male"], figure.bones.at_rest.copy()
    first = here.matrices(how, joints)
    assert here.matrices(how, joints.copy()) is first and here.matrices(how) is first
    joints[3] += (0.0, 0.0, 0.01)
    other = here.matrices(how, joints)
    assert other is not first and np.abs(other - first).max() > 1e-3
    assert here.matrices(stand.STANDS["female"], joints) is not other
    # Whoever goes on writing into the joints they asked with does not change what was asked.
    joints[3] += (0.0, 0.0, 0.01)
    assert np.abs(here.matrices(stand.STANDS["female"], joints) - here.matrices(stand.STANDS["female"], joints - 0.0)).max() == 0


def test_who_lacks_a_joint_stands_as_in_idle():
    figure = Figure.read(GLB)
    assert stand.Stand.of(figure) is None and np.array_equal(figure.pose("stand"), figure.pose("idle"))


def test_the_numbers_are_those_of_the_photographs():
    """`tools/toon_photo.py` runs in Blender alone; its people and those on the screen are to stand alike."""
    path = folders.tools() / "toon_photo.py"
    told = next((line.value for line in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(line, ast.Assign) and getattr(line.targets[0], "id", "") == "STANDS"),
                None) if path.is_file() else None
    if told is None:
        return
    for sex, one in zip(told.keys, told.values):
        words = {word.arg: ast.literal_eval(word.value) for word in one.keywords}
        for word, value in vars(stand.STANDS[sex.value]).items():
            assert words.get(word, value) == value, (sex.value, word, words.get(word), value)


if __name__ == "__main__":
    editor_small.run(globals())
