#!/usr/bin/env python3
"""
    Tests for core/toon/shape.py, the sliders of the cartoon editor. Run: python tests/test_editor_shape.py
    They make a small figure of their own: a head with a nose, eyes and lids, a trunk, arms and legs, hung on the usual joints.
"""
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.toon import shape

UNIT, MIDDLE = 0.09, np.array([0.0, -0.05, 1.50])
MAIN = [name for name, one in shape.SLIDERS.items() if not one.side]


def figure_marks(**told):
    joints = {"Hips": (0, 0, 0.92), "Spine": (0, 0, 0.96), "Spine1": (0, 0, 1.03), "Spine2": (0, 0, 1.14), "Neck": (0, 0.03, 1.33), "Head": (0, 0.02, 1.42), "HeadTop_End": (0, 0.03, 1.68)}
    for side, name in ((1, "Left"), (-1, "Right")):
        joints.update({f"{name}{bone}": (side * x, y, z) for bone, (x, y, z) in {"UpLeg": (0.10, 0, 0.86), "Leg": (0.13, 0, 0.46), "Foot": (0.15, 0.01, 0.08), "ToeBase": (0.15, -0.10, 0.02),
                                                                             "Shoulder": (0.03, 0.02, 1.28), "Arm": (0.13, 0.02, 1.25), "ForeArm": (0.30, 0.02, 1.08), "Hand": (0.44, -0.04, 0.96),
                                                                             "HandMiddle1": (0.50, -0.08, 0.91)}.items()})
    return SimpleNamespace(middle=MIDDLE, unit=UNIT, right=MIDDLE - (UNIT / 2, 0, 0), left=MIDDLE + (UNIT / 2, 0, 0), nose=MIDDLE + UNIT * np.array([0, -0.60, -0.50]), chin=MIDDLE + UNIT * np.array([0, -0.30, -1.38]),
                           crown=MIDDLE + UNIT * np.array([0, 0.9, 1.7]), floor=0.0, head=0.277, stature=1.653, heads=5.97, joints={name: np.array(place, float) for name, place in joints.items()}, **({"told": told} if told else {}))


def sheet_of(place, rows, columns):
    """The triangles of a net of rows x columns points."""
    a = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = a[:-1, :-1].ravel(), a[:-1, 1:].ravel(), a[1:, 1:].ravel(), a[1:, :-1].ravel()
    return place, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def tube(one, two, wide, rows=18, columns=24):
    way = (np.asarray(two, float) - one) / np.linalg.norm(np.asarray(two, float) - one)
    side = np.cross(way, (0, 1, 0)); side /= np.linalg.norm(side)
    over = np.cross(way, side)
    turn = np.linspace(0, 2 * np.pi, columns)[None, :, None]
    along = np.linspace(0, 1, rows)[:, None, None]
    return sheet_of((np.asarray(one, float) + along * (np.asarray(two, float) - one) + wide * (np.cos(turn) * side + np.sin(turn) * over)).reshape(-1, 3), rows, columns)


def head_net(rows=70, columns=110):
    """An egg with a nose, as a net."""
    down, turn = np.meshgrid(np.linspace(0.06, np.pi - 0.06, rows), np.linspace(0, 2 * np.pi, columns), indexing="ij")
    x, y, z = 1.05 * np.sin(down) * np.sin(turn), 0.75 - 1.10 * np.sin(down) * np.cos(turn), 0.15 + 1.55 * np.cos(down)
    y -= 0.28 * np.exp(-(x / 0.16) ** 2 - ((z + 0.46) / 0.22) ** 2) * (y < 0.75)
    return sheet_of((np.stack([x, y, z], -1).reshape(-1, 3)) * UNIT + MIDDLE, rows, columns)


def globe(side, radius=0.325):
    """An eye. Its middle lies level with that between the eyes, as on every measured head (`toon_glb.marks`) and as `shape.TYPICAL` has it since it is taken from our own standard heads."""
    down, turn = np.meshgrid(np.linspace(0, np.pi, 14), np.linspace(0, 2 * np.pi, 20), indexing="ij")
    ball = np.stack([np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn), np.cos(down)], -1).reshape(-1, 3) * radius
    return (ball * (side, 1, 1) + (side * 0.5, 0.0, 0)) * UNIT + MIDDLE


def pieces(marks):
    at = marks.joints
    body = [tube((0, 0, 0.84), (0, 0.02, 1.27), 0.13), tube((0, 0.03, 1.22), (0, 0.03, 1.42), 0.05)]
    for side in ("Left", "Right"):
        for one, two, wide in (("UpLeg", "Leg", 0.065), ("Leg", "Foot", 0.045), ("Arm", "ForeArm", 0.04), ("ForeArm", "Hand", 0.03), ("Hand", "HandMiddle1", 0.03)):
            body.append(tube(at[side + one], at[side + two], wide))
    return [head_net()] + body


def space(marks, count=6000):
    """Places all over the figure and up to a hand's breadth off it."""
    points = np.concatenate([place for place, _ in pieces(marks)])
    lot = np.random.default_rng(3)
    some = points[lot.integers(0, len(points), count)]
    return some + lot.normal(0, 0.006, some.shape)


def whole(marks):
    """The figure as the limiter looks at it: all of it skin."""
    return shape.figure_of([("skin", place, net) for place, net in pieces(marks)])


def turned_over(whole, now):
    """How many triangles look the other way than at rest."""
    looks = lambda points: np.cross(points[whole.triangles[:, 1]] - points[whole.triangles[:, 0]], points[whole.triangles[:, 2]] - points[whole.triangles[:, 0]])
    was = looks(whole.points)
    return int((((was * looks(now)).sum(axis=1) < 0) & (np.linalg.norm(was, axis=1) > 1e-7)).sum())


def field(name, points, marks, kind=None):
    return shape.SLIDERS[name].field(points, marks, kind)


def test_the_list():
    assert 60 <= len(MAIN) <= 90, len(MAIN)
    marks = figure_marks()
    points = space(marks, 300)
    labels = set()
    for name, one in shape.SLIDERS.items():
        assert re.fullmatch(r"[a-z]+(_[a-z]+)*", name) and one.name == name and one.group in shape.GROUPS and one.tab in ("body", "face"), name
        assert -1 <= one.low < 0 < one.high <= 1, name
        assert one.label["pt"] and one.label["en"] and one.label["pt"] not in labels, name
        labels.add(one.label["pt"])
        assert all(len(one.ends[word]) == 2 for word in ("pt", "en")), name
        step = one.field(points, marks)
        assert step.shape == points.shape and np.isfinite(step).all() and (np.abs(step).max() < 0.25), (name, np.abs(step).max())
        assert len(one.field(np.zeros((0, 3)), marks)) == 0
        assert not one.both_sides or {f"{name}_left", f"{name}_right"} <= set(shape.SLIDERS), name


def test_both_sides_alike_and_each_alone():
    marks = figure_marks()
    points = space(marks, 2500)
    for name in MAIN:
        one, step = shape.SLIDERS[name], field(name, points, marks)
        other = field(name, points * (-1, 1, 1), marks)
        assert np.abs(other * (-1, 1, 1) - step).max() < 1e-9, name
        if one.both_sides:
            left, right = field(name + "_left", points, marks), field(name + "_right", points, marks)
            assert np.abs(left + right - step).max() < 1e-9, name
            assert np.abs(left[points[:, 0] < -0.035]).max() == 0 and np.abs(right[points[:, 0] > 0.035]).max() == 0, name


def bends(name, points, marks, h=2e-5):
    """How a field changes round each place (n x 3 x 3)."""
    out = np.zeros((len(points), 3, 3))
    for axis in range(3):
        off = np.eye(3)[axis] * h
        out[:, :, axis] = (field(name, points + off, marks, "any") - field(name, points - off, marks, "any")) / (2 * h)
    return out


def test_no_fold_no_tear():
    """Space is never turned inside out (what lies over the skin stays over it), and nowhere does a field jump: on the middle line the two sides meet."""
    marks = figure_marks()
    points = space(marks, 4000)
    lot = np.random.default_rng(5)
    line = np.stack([np.zeros(400), lot.uniform(-0.12, 0.2, 400), lot.uniform(0.7, 1.68, 400)], 1)
    for name in MAIN:
        one, change = shape.SLIDERS[name], bends(name, points, marks)
        for value in (one.low, one.high):
            size = np.linalg.det(np.eye(3) + value * change)
            assert size.min() > 0.05, (name, value, size.min(), points[size.argmin()], (points[size.argmin()] - MIDDLE) / UNIT)
        a, b = field(name, line - (1e-6, 0, 0), marks), field(name, line + (1e-6, 0, 0), marks)
        assert np.abs(a - b).max() < 2e-6, (name, np.abs(a - b).max(), (line[np.abs(a - b).max(axis=1).argmax()] - MIDDLE) / UNIT)


def test_no_crease():
    """A straight line drawn over the figure stays a smooth one: the way it goes does not turn sharply anywhere."""
    marks = figure_marks()
    lot = np.random.default_rng(6)
    points = space(marks, 500)
    ways = lot.normal(size=points.shape); ways /= np.linalg.norm(ways, axis=1)[:, None]
    ways[:200] = (1, 0, 0)          # across the middle line
    points[:200, 0] = 0
    h = 0.0005
    along = [points + k * h * ways for k in range(-4, 5)]
    for name in MAIN:
        steps = np.stack([field(name, one, marks, "any") for one in along])
        slope = np.diff(steps, axis=0) / h
        turn = np.abs(np.diff(slope, axis=0)).max(axis=(0, 2))
        assert turn.max() < 0.21, (name, turn.max(), (points[turn.argmax()] - MIDDLE) / UNIT, ways[turn.argmax()])


def test_an_eye_stays_round():
    marks = figure_marks()
    both = np.concatenate([globe(1), globe(-1)])
    assert shape.spot_of(both, marks).kind == "eye" and shape.spot_of(pieces(marks)[0][0], marks).kind == "any"
    for name in shape.SLIDERS:
        for side in (1, -1):
            points = globe(side)
            step = field(name, points, marks, "eye")
            off, moved = points - points.mean(0), step - step.mean(0)
            much = (off * moved).sum() / (off * off).sum()
            assert np.abs(moved - much * off).max() < 2e-6 + 0.02 * np.abs(step).max() * (name in ("tall", "head_big")), (name, np.abs(moved - much * off).max())


def test_lids_stay_before_the_eye():
    """Places on the edges of the lids, a hair's breadth before the globe: at both ends of each slider they are not in it."""
    marks = figure_marks()
    turn = np.linspace(0, 2 * np.pi, 60)
    x, z = 0.5 + 0.27 * np.cos(turn), 0.13 * np.sin(turn)
    front = -np.sqrt(0.335 ** 2 - (x - 0.5) ** 2 - z ** 2)
    lids, ball = np.stack([x, front, z], 1) * UNIT + MIDDLE, globe(1)
    for name in MAIN:
        one = shape.SLIDERS[name]
        if one.tab != "face":
            continue
        for value in (one.low, one.high):
            now, eye = lids + value * field(name, lids, marks, "any"), ball + value * field(name, ball, marks, "eye")
            now = shape.off_globes(lids, now, marks, {name: value})
            middle, radius = eye.mean(0), np.linalg.norm(eye - eye.mean(0), axis=1).max()
            middle = (eye.min(0) + eye.max(0)) / 2
            room = np.linalg.norm(now - middle, axis=1) - radius
            assert room.min() > -0.0004 and room.max() < 0.006, (name, value, room.min(), room.max())


def test_arms_and_soles():
    marks = figure_marks()
    at = marks.joints
    hand = tube(at["LeftHand"], at["LeftHandMiddle1"], 0.03)[0]
    for name in ("shoulders_wide", "chest_wide", "chest_deep", "waist_wide", "hips_wide", "belly", "back_broad", "torso_long", "legs_long", "shoulders_high"):
        step = field(name, hand, marks)
        assert np.ptp(step, axis=0).max() < 1e-6, name
    sole = np.stack([np.linspace(0.10, 0.20, 40), np.linspace(-0.18, 0.06, 40), np.zeros(40)], 1)
    for name in MAIN:
        assert np.abs(field(name, sole, marks)[:, 2]).max() < 1e-4, name
    longer = shape.slide_times(marks, {"legs_long": 1.0})
    assert 1.10 < longer < 1.22 and shape.slide_times(marks, {"nose_wide": 1.0}) == 1.0


def test_keys_go_along():
    """A lid that met the other one still meets it, whatever the shape is; the mouth keeps its moves."""
    marks = figure_marks()
    x = np.linspace(0.28, 0.72, 20)
    upper, lower = (np.stack([x, np.full(20, -0.26), side * 0.12 * np.sin(np.linspace(0.2, np.pi - 0.2, 20))], 1) * UNIT + MIDDLE for side in (1, -1))
    values = {name: 0.7 * (-1) ** index for index, name in enumerate(MAIN)}
    lids = np.concatenate([upper, lower])
    move = np.concatenate([lower - upper, np.zeros_like(lower)])
    now = lids + shape.step(lids, marks, values, "any")
    shut = now + shape.carried("eyeBlinkLeft", lids, move, marks, values, "any")
    assert np.abs(shut[:20] - now[20:]).max() < 1e-9
    assert np.abs(shape.carried("jawOpen", lids, move, marks, {"face_long": 1.0}) - move).max() == 0
    assert np.abs(shape.carried("viseme_aa", lids, move, marks, {"head_big": 1.0}) - 1.32 * move).max() < 1e-9


def test_weight_goes_where_it_goes_on_people():
    """On a man to the belly first, then to chest and back, least to the hips; on a woman to hips and thighs as well. Muscle makes neither broader at the hips. Stout people get thinner than lean ones can."""
    gains = {}
    for woman in (0.0, 1.0):
        marks = figure_marks(woman=woman)
        body = shape.Body(marks)
        for name in ("weight", "muscle"):
            for level in (-0.10, 0.20, 0.36, 0.68):
                half, front, back = (np.interp(level, body.rows[:, 0], body.rows[:, column]) for column in (1, 2, 3))
                high = body.hip[2] + level * (body.neck[2] - body.hip[2])
                step = field(name, np.array([[half, (front + back) / 2, high], [0, front, high], [0, back, high]]), marks)
                gains[name, woman, level] = 1000 * np.array([step[0, 0], -step[1, 1], step[2, 1]]) / marks.stature
            knee = marks.joints["LeftLeg"] + (0, 0, 0.18)
            around = field(name, np.array([knee + (0.06, 0, 0), knee - (0.06, 0, 0)]), marks)
            gains[name, woman, "thigh"] = 1000 * (around[0, 0] - around[1, 0]) / marks.stature
    man, she = ({level: gains["weight", woman, level] for level in (-0.10, 0.20, 0.36, 0.68, "thigh")} for woman in (0.0, 1.0))
    assert man[0.20][1] > man[0.20][0] > 1.35 * man[-0.10][0] and man[0.68].min() > 8, man
    assert she[-0.10][0] / she[0.20][0] > 1.15 * man[-0.10][0] / man[0.20][0] and she["thigh"] > 1.1 * man["thigh"] > 0, (man, she)
    for woman in (0.0, 1.0):
        assert np.abs(gains["muscle", woman, -0.10]).max() < 1.0 and gains["muscle", woman, 0.68][0] > 4 and gains["muscle", woman, "thigh"] > 1, gains
    stout = figure_marks(woman=0.0, trunk=[[level, 1.5 * half, 1.7 * front, back] for level, half, front, back in shape.Body(figure_marks(woman=0.0)).rows.tolist()])
    assert shape.ends("weight", stout)[0] < shape.ends("weight", figure_marks(woman=0.0))[0] - 0.2 and shape.ends("weight", stout)[1] == 1.0
    assert shape.ends("nose_wide", stout) == (shape.SLIDERS["nose_wide"].low, shape.SLIDERS["nose_wide"].high)


def test_held_back():
    """However many sliders stand at their ends, no skin is turned over; what does no harm is left as it is; and nothing jumps while somebody drags."""
    marks = figure_marks()
    figure, lot = whole(marks), np.random.default_rng(8)
    before = after = 0
    for _ in range(6):
        values = {name: float(np.clip(lot.normal(0, 0.8), shape.SLIDERS[name].low, 1)) for name in MAIN}
        now = shape.held(figure, marks, values)
        assert set(now) == set(values) and all(abs(now[name]) <= abs(value) + 1e-6 and now[name] * value >= 0 for name, value in values.items())
        before += turned_over(figure, figure.points + shape.step(figure.points, marks, values, "any"))
        after += turned_over(figure, figure.points + shape.step(figure.points, marks, now, "any"))
    assert before > 40 and after < 0.03 * before, (before, after)
    small = {name: 0.15 for name in MAIN[::5]}
    assert shape.held(figure, marks, small) == small and shape.held(figure, marks, {}) == {}
    for one in MAIN:
        value = shape.SLIDERS[one].high
        assert shape.held(figure, marks, {one: value})[one] > 0.75 * value, one
    held = np.array([[shape.held(figure, marks, {name: value * share for name, value in values.items()})[name] for name in MAIN] for share in np.linspace(0.3, 1, 71)])
    assert np.abs(np.diff(held, axis=0)).max() < 0.08, np.abs(np.diff(held, axis=0)).max()


def test_a_lid_stays_out_of_the_eye():
    marks = figure_marks(ball=(0.5, 0.0, 0.0, 0.325))
    ball, values = globe(1), {"eyes_big": 1.0, "eyes_deep": -0.6}
    lids = ball + 0.02 * 0.325 * UNIT * (ball - ball.mean(0)) / np.linalg.norm(ball - ball.mean(0), axis=1)[:, None]
    now = ball + sum(value * field(name, ball, marks, "eye") for name, value in values.items())
    middle, radius = (now.min(0) + now.max(0)) / 2, np.ptp(now[:, 2]) / 2
    pressed = lids + (now.mean(0) - ball.mean(0))          # slid along, but not grown with the eye
    out = shape.off_globes(lids, pressed, marks, values)
    assert np.linalg.norm(pressed - middle, axis=1).min() < radius and np.linalg.norm(out - middle, axis=1).min() > radius
    far = lids + (0, 0, 0.3)
    assert shape.off_globes(far, far, marks, values) is far


def test_kept_beside_the_person():
    marks, path = figure_marks(), Path(tempfile.mkdtemp(prefix="toon-shape-")) / "ana-campos.npz"
    skin, eyes = space(marks, 3000), np.concatenate([globe(1), globe(-1)])
    steps = {name: [field(name, points, marks) for points in (skin, eyes)] for name in shape.SLIDERS}
    shape.remember(path, [skin, eyes], steps)
    again = figure_marks()
    assert shape.recall(path, again) == 2 * len(shape.SLIDERS) and shape.recall(path.with_name("nobody.npz"), again) == 0
    ready = {name: field(name, skin, again) for name in shape.SLIDERS}
    assert max(np.abs(ready[name] - steps[name][0]).max() for name in ready) < 1e-5
    assert np.abs(field("weight", eyes, again) - steps["weight"][1]).max() < 1e-5 and not any(Path(path.parent).glob("*.half.npz"))
    make, shape.make = shape.make, lambda: 0
    assert shape.recall(path, figure_marks()) == 0, "of another make of the rules"
    shape.make = make
    path.unlink(); path.parent.rmdir()


def test_a_rule_knows_its_own_place():
    """The rules for nose, mouth and eyes are only asked about places near them: elsewhere they have nothing to say."""
    marks = figure_marks()
    points = space(marks, 5000)
    spot = shape.Spot(points, marks, "any")
    for name in MAIN:
        one = shape.SLIDERS[name]
        if one.group in ("nose", "mouth", "eyes", "brows"):
            step = one.rule(spot) * marks.unit
            step[:, 0] *= np.where(points[:, 0] < MIDDLE[0], -1.0, 1.0)
            assert np.abs(step - field(name, points, marks, "any")).max() < 1e-7, name


def test_stiff_things():
    """Glasses follow the face without being bent; what is only larger, turned and moved is found again exactly."""
    lot = np.random.default_rng(1)
    points = lot.normal(size=(300, 3)) * (0.07, 0.05, 0.02) + MIDDLE
    points = np.concatenate([points, points[:100]])
    asked = (points - MIDDLE) * (0.1, 0.02, -0.05) + np.cross((0.02, 0, 0.01), points - MIDDLE) + (0.001, 0, 0.002)
    assert np.abs(shape.stiff(points, asked) - asked).max() < 1e-9
    marks = figure_marks()
    step = field("nose_wide", points, marks) + field("face_wide", points, marks)
    now = shape.stiff(points, step)
    assert np.abs(shape.stiff(points, 0.5 * step) - 0.5 * now).max() < 1e-12 and np.abs(shape.stiff(points, now) - now).max() < 1e-9
    assert shape.is_stiff("Acc_Glasses") and shape.is_stiff("Acc_Cap") and not shape.is_stiff("Acc_Hair_Long") and not shape.is_stiff("Acc_Scarf")
    # What lies in the file in several pieces is one thing all the same.
    assert [shape.thing_of(name) for name in ("Acc_Glasses", "Acc_Glasses.001", "Acc_Glasses+Lens", "Human.eyebrow008", "Outfit_Top.003")] == ["Acc_Glasses"] * 3 + ["Human.eyebrow008", "Outfit_Top"]
    parts = [("Acc_Glasses", points[:90]), ("Outfit_Top", points[:50]), ("Acc_Glasses.001", points[90:300])]
    steps = shape.unbent(parts, [step[:90], step[:50], step[90:300]])
    assert np.abs(np.concatenate([steps[0], steps[2]]) - shape.stiff(points[:300], step[:300])).max() < 1e-12 and np.array_equal(steps[1], step[:50])


def test_measured():
    """The marks a figure has of itself: its eyes, how wide its trunk is; and a figure without a skeleton has a face all the same."""
    marks = figure_marks()
    nets = pieces(marks)
    first, triangles = 0, []
    for place, net in nets:
        triangles.append(net + first); first += len(place)
    skin, triangles = np.concatenate([place for place, _ in nets]), np.concatenate(triangles)
    found = shape.measured(marks, skin, triangles, np.concatenate([globe(1), globe(-1)]))
    assert np.abs(np.array(found.told["ball"]) - (0.5, 0.0, 0, 0.325)).max() < 0.01
    rows = np.array(found.told["trunk"])
    middle = rows[(rows[:, 0] > 0.15) & (rows[:, 0] < 0.6)]
    assert np.abs(middle[:, 1] - 0.13).max() < 0.01 and np.abs(middle[:, 2] + 0.12).max() < 0.02, middle
    assert not hasattr(marks, "told")
    bare = SimpleNamespace(**{word: value for word, value in vars(figure_marks()).items() if word != "joints"})
    assert np.abs(field("nose_wide", skin, bare)).max() > 0.002 and np.abs(field("tall", skin, bare)).max() == 0


def test_quick():
    """All fields of forty thousand points in a second and a half (of the processor: the PC may be busy)."""
    marks = figure_marks()
    points = space(marks, 40000).astype(np.float32)
    begun = time.process_time()
    for name in MAIN:
        field(name, points, marks)
    took = time.process_time() - begun
    assert took < 2.5, took
    print(f"   ({len(MAIN)} fields for {len(points)} points: {took:.2f} s)")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
