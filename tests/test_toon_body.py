"""The shape of the body and the face (`tools/toon_body.py`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_body.py`.

First the rules, which are numpy alone, on places whose answer is known: a push that has no corner and is the same on both sides, an
eye that is not touched, a nose, a mouth and a chin that come to their levels, lips that stay shut, no two people with one face, a neck
that is slimmer between the jaw and the shoulders and nowhere else, a slit in the skin and a hole that is none, a hem over a shoe, a
hand that comes out of the body by the least turn; and on people made of tubes, a figure that is read as it was made and drawn to what
the table says, in which nobody becomes somebody else. The shape of a build is tried on tables made up here, ovals and plain
barrels, and the real one (`toon_shape`), which not everybody has, is only looked through where it is there: a leg that goes on
under wide shorts is no bottle, a hip has no ledge, a pearl stays on the skin. Then the whole step on the small character of
`toon_small`, without a table and with one: the stature kept, the head bigger, the shoulders narrower, everything worn and every
shape key along, a slit in the neck shut, legs that come together under feet that stay flat, arms that hang, a hand that a clip lays
inside the chest taken out of it, and nothing of the fork left changed behind it."""
import importlib.util
import sys
import tempfile
import types
from pathlib import Path

import bpy  # noqa: F401  (toon_tests runs in Blender what loads it)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import parle_build  # noqa: E402
import parle_polish  # noqa: E402
import parle_style  # noqa: E402
import toon_barelegs  # noqa: E402
import toon_body  # noqa: E402
import toon_glb  # noqa: E402
import toon_pilot  # noqa: E402

# What follows is tried without the table of the builds, whether it is there or not; the tests of the builds bring their own.
sys.modules["toon_shape"] = sys.modules["toon_shape_rio"] = None
FOLDER = Path(tempfile.mkdtemp(prefix="toon-body-"))


def whole_skeleton():
    """The skeleton of the small character with the bones it goes without: the builder of the fork measures a trunk by the two of the spine and
    sets a sole on the floor by the toes."""
    bones = {}
    for name, (parent, place, turn) in toon_small.BONES.items():
        bones[name] = ("Spine2" if parent == "Spine" else parent, place, turn)
        if name == "Spine":
            bones.update({"Spine1": ("Spine", (0, 0, 1.20), (5, 0, 0)), "Spine2": ("Spine1", (0, 0, 1.30), (0, 0, 0))})
        if name.endswith("Foot"):
            bones[name[:-4] + "ToeBase"] = name, (place[0], -0.10, 0.02), (90, 0, 0)
    return bones


toon_small.BONES = whole_skeleton()
SOURCE = toon_small.write(FOLDER / "cast-small.glb")


def beside_itself(far=0.005):
    """That character with its hips so far (metres) beside the middle, as some of the cast have them."""
    parent, place, turn = toon_small.BONES["Hips"]
    toon_small.BONES["Hips"] = parent, (place[0] + far, *place[1:]), turn
    try:
        return toon_small.write(FOLDER / "cast-aside.glb")
    finally:
        toon_small.BONES["Hips"] = parent, place, turn
UNIT = 0.08
MIDDLE = np.array([0.0, -0.10, 1.50])
# Where the lips of the two made-up faces meet, under the eyes.
MOUTHS = {"female": -0.91, "male": -1.04}


def marks(nose=-0.55, chin=-1.45):
    """The landmarks of a made-up face: its eyes 8 cm apart, the tip of the nose and the chin so many eye distances under them."""
    at = types.SimpleNamespace(middle=MIDDLE, unit=UNIT, nose=MIDDLE + UNIT * np.array([0, -0.5, nose]), chin=MIDDLE + UNIT * np.array([0, -0.3, chin]))
    at.right, at.left = MIDDLE - (UNIT / 2, 0, 0), MIDDLE + (UNIT / 2, 0, 0)
    return at


def cloud(count=6000):
    """Places all over a head and its neck, the same on both sides."""
    half = np.random.default_rng(5).uniform((0, -0.6, -2.6), (1.4, 2.0, 1.6), (count, 3))
    return MIDDLE + UNIT * np.concatenate([half, half * (-1, 1, 1)])


def test_a_push_has_no_corner():
    at = np.linspace(-0.5, 1.5, 2001)
    for curve in (toon_body.smooth, lambda t: toon_body.bump(np.abs(t)), toon_body.spline((0.0, 0.3, 1.0), (1.0, 0.8, 1.1))):
        values = curve(at)
        bend = np.abs(np.diff(values, 2)).max() / (at[1] - at[0]) ** 2
        assert bend < 25, f"a corner: the curve bends by {bend:.0f}"
    assert np.allclose(toon_body.bump(np.array([0.0, 1.0, 3.0])), (1, 0, 0))
    curve = toon_body.spline((1.0, 0.0, 0.3), (1.1, 1.0, 0.8))
    assert np.allclose(curve([-1, 0, 0.3, 1, 9]), (1, 1, 0.8, 1.1, 1.1)), "through its places in any order, and level past the ends"


def test_a_stroke_is_done_on_both_sides():
    local = np.array([(0.5, 0, 0), (-0.5, 0, 0), (0.5, 0, 0.9), (0, 0, 0)], float)
    out = toon_body.stroke(local, (0.5, 0, 0), (0.4, 0.4, 0.4), (0.1, -0.2, 0.3))
    assert np.allclose(out, [(0.1, -0.2, 0.3), (-0.1, -0.2, 0.3), (0, 0, 0), (0, 0, 0)])
    assert np.allclose(toon_body.stroke(local, (0, 0, 0), (0.4, 0.4, 0.4), (0, -0.2, 0))[3], (0, -0.2, 0)), "one on the middle line is done once"


def test_the_face_keeps_the_eyes_and_its_two_sides():
    points = cloud()
    count = len(points) // 2
    for kind, (sex, at, table, mouth) in faces().items():
        moved = toon_body.face_field(at, sex, table, mouth)(points) - points
        assert np.allclose(moved[:count], moved[count:] * (-1, 1, 1), atol=1e-12), f"{kind}: one side is not the other"
        turn = np.linspace(0, 2 * np.pi, 40)
        for side in (at.right, at.left):
            lid = side + UNIT * np.stack([0.95 * toon_body.LIDS[0] * np.cos(turn), np.full(40, -0.1), 0.95 * toon_body.LIDS[1] * np.sin(turn)], axis=1)
            far = np.linalg.norm(toon_body.face_field(at, sex, table, mouth)(lid) - lid, axis=1).max()
            assert far < 1e-6, f"{kind}: the edge of a lid went {1000 * far:.2f} mm"
        assert np.linalg.norm(moved, axis=1).max() < 0.45 * UNIT, f"{kind}: a place of the face went {np.linalg.norm(moved, axis=1).max() / UNIT:.2f} eye distances"


def test_the_nose_and_the_chin_come_to_their_levels():
    for nose, chin in ((-0.55, -1.45), (-0.50, -1.30)):
        at = marks(nose, chin)
        local = np.array([(0, -0.5, nose), (0, -0.3, chin), (0, 0.2, chin - toon_body.THROAT), (0, -0.2, 0.0), (0, 1.8, chin)], float)
        up = toon_body.levels_shift(local, nose, chin, {"nose": -0.43, "chin": -1.22})
        assert np.allclose(up, (-0.43 - nose, -1.22 - chin, 0, 0, 0), atol=0.012), up.round(3)
        stay = toon_body.levels_shift(local, nose, chin, {"nose": None, "chin": -1.64})
        assert abs(stay[0]) < 0.01 and abs(stay[1] - (-1.64 - chin)) < 1e-9, "a level that is not given is left where it was"
        mouth = nose + 0.4 * (chin - nose)
        local[2, 2] = mouth
        up = toon_body.levels_shift(local, nose, chin, {"nose": None, "mouth": mouth + 0.06, "chin": chin + 0.08}, mouth)
        assert np.allclose(up[:3], (0, 0.08, 0.06), atol=0.012), f"the mouth goes to its own level: {up.round(3)}"


def test_a_face_goes_part_of_the_way():
    points = cloud()
    for kind, table in toon_body.FACE.items():
        had, to = table["had"], table["levels"]
        at = marks(had["nose"], had["chin"])
        gone = lambda own: toon_body.face_field(at, kind, own, had["mouth"])(points) - points
        whole, half = (toon_body.own_face(table, at, had["mouth"], way) for way in (1.0, 0.5))
        assert np.allclose(gone(whole), gone(None)), f"{kind}: the one the table was made on gets what it says"
        assert all(half["levels"][name] is None if to[name] is None else np.isclose(half["levels"][name], (had[name] + to[name]) / 2) for name in to), half["levels"]
        assert 0.4 < np.linalg.norm(gone(half), axis=1).mean() / np.linalg.norm(gone(whole), axis=1).mean() < 0.6, f"{kind}: half of the way"
        longer = toon_body.own_face(table, marks(had["nose"], had["chin"] - 0.2), had["mouth"], 1.0)["levels"]["chin"]
        assert to["chin"] - 0.15 < longer < to["chin"] - 0.05, f"{kind}: a longer face is still the longer one"
    assert toon_body.who_is("nobody", True)["way"] < toon_body.who_is("nobody")["way"] < toon_body.WHO["lucia"]["way"] == toon_body.WHO["carlos"]["way"] == 1.0


NAMED = [*toon_body.WHO, *(f"carioca-m{n}" for n in range(12, 17)), *(f"carioca-h{n}" for n in ("05", 19, 20, 21, 22, 24))]  # the cast, those with no entry too


def faces():
    """Everybody in the cast, those too of whom the step knows no more than the name, on the one face the base has for each sex:
    {name: (kind, landmarks, table, the level of the mouth)}."""
    found = {}
    for name in NAMED:
        kind, who = toon_pilot.sex_of(name), toon_body.who_is(name, name in toon_pilot.OLD)
        table, at = toon_body.FACE[kind], marks(toon_body.FACE[kind]["had"]["nose"], toon_body.FACE[kind]["had"]["chin"])
        mouth = table["had"]["mouth"]
        found[name] = kind, at, toon_body.with_own(toon_body.own_face(table, at, mouth, who["way"]), who, toon_body.AGE[kind], toon_body.FEATURES[kind]), mouth
    return found


def test_everybody_is_somebody():
    points = cloud()
    gone = {name: toon_body.face_field(at, kind, table, mouth)(points) - points for name, (kind, at, table, mouth) in faces().items()}
    for name, other in ((a, b) for a in gone for b in gone if a < b and toon_pilot.sex_of(a) == toon_pilot.sex_of(b)):
        apart = np.linalg.norm(gone[name] - gone[other], axis=1)[points[:, 1] < MIDDLE[1] + 0.5 * UNIT].max() / UNIT
        assert apart > 0.05, f"{name} and {other} are {apart:.3f} eye distances apart at the most: one face for two"
    # What is one's own comes whole on top of the part of the way to the table: levels and pushes added, sizes multiplied.
    kind, at, table, mouth = faces()["dona-rosa"]
    who, plain = toon_body.WHO["dona-rosa"], toon_body.own_face(toon_body.FACE[kind], at, mouth, toon_body.WHO["dona-rosa"]["way"])
    assert np.isclose(table["levels"]["chin"], plain["levels"]["chin"] + who["levels"]["chin"]) and table["levels"]["mouth"] is None
    assert np.isclose(table["nose"]["tall"], plain["nose"]["tall"] * who["nose"]["tall"]) and np.isclose(table["nose"]["ridge"], plain["nose"]["ridge"] + who["nose"]["ridge"])
    assert table["lips"]["half"] == plain["lips"]["half"] and len(table["strokes"]) == len(plain["strokes"]) + len(toon_body.AGE[kind]) + len(who["strokes"])
    young = toon_body.with_own(plain, {}, toon_body.AGE[kind], toon_body.FEATURES[kind])
    assert np.allclose(toon_body.face_field(at, kind, young, mouth)(points), toon_body.face_field(at, kind, plain, mouth)(points)), "nothing of one's own, nothing changed"


def mouth(line=-1.04, wide=0.36):
    """The skin round a shut mouth, in eye distances, and the same with the jaw down: two lips that touch on `line`, and the lining behind
    them, that goes down with the lower one."""
    side, over = (grid.ravel() for grid in np.meshgrid(np.linspace(-0.6, 0.6, 61), np.concatenate([-np.linspace(0, 0.4, 41), np.linspace(0, 0.4, 41)])))
    lower = np.repeat(np.concatenate([np.ones(41, bool), np.zeros(41, bool)]), 61)
    front = np.column_stack([side, -0.39 + 0.3 * side ** 2, line + over])
    inside = np.column_stack([side, -0.05 + 0.6 * side ** 2, line + 0.1 + over])
    rest, down = np.concatenate([front, inside]), np.concatenate([lower, np.ones(len(side), bool)])
    drop = 0.16 * down * toon_body.bump(rest[:, 0] / (wide + 0.24))
    return rest, rest - np.column_stack([np.zeros(len(rest)), np.zeros(len(rest)), drop]), len(front)


def test_the_line_of_the_lips():
    for line in (-0.91, -1.04):
        rest, opened, _ = mouth(line)
        assert abs(toon_body.mouth_line(rest, opened) - line) < 0.012, toon_body.mouth_line(rest, opened)
    assert toon_body.mouth_line(rest, rest) is None and toon_body.mouth_line(rest + (0, 0, 9), opened) is None, "a mouth that does not open has no line"


def test_the_lips():
    how = {"half": 0.36, "wide": 0.9, "full": 1.4, "out": 0.03, "corner": 0.04}
    rest, _, skin = mouth()
    moved = toon_body.lips_shape(rest, -1.04, **how)
    lips, row = rest[:skin], lambda over: np.flatnonzero((np.abs(rest[:skin, 2] + 1.04 - over) < 1e-9) & (np.abs(rest[:skin, 0]) < 1e-9))
    assert np.ptp(moved[row(0.0)], axis=0).max() < 1e-12, "the two lips go as one where they touch"
    assert moved[row(0.06)[0], 2] > 0.015 and moved[row(-0.06)[0], 2] < -0.015 and moved[row(0.06)[0], 1] < -0.01, "both have more body"
    corner = np.argmin(np.linalg.norm(lips - (0.36, -0.39 + 0.3 * 0.36 ** 2, -1.04), axis=1))
    assert moved[corner, 2] > 0.03 and -0.05 < moved[corner, 0] < -0.01, "the corners go up, and in"
    assert np.allclose(moved[skin:, 1:], 0), "what stands behind the lips is neither taller nor further out"
    assert np.allclose(toon_body.lips_shape(rest, -1.04, 0.36, 1, 1, 0, 0), 0)
    meet = np.flatnonzero((np.abs(lips[:, 2] + 1.04) < 1e-9) & (lips[:, 0] >= 0) & (lips[:, 0] < 0.37))
    assert np.diff(moved[meet[np.argsort(lips[meet, 0])], 2]).min() > -1e-9, "their line goes up along one bow, all the way to the corner"
    steps = np.diff((lips + moved[:skin])[np.abs(lips[:, 0]) < 1e-9][:, 2].reshape(2, -1) * ((-1,), (1,)), axis=1)
    assert steps.min() > 0, "no part of a lip goes over another"


def test_the_field_does_not_fold():
    """Two places one over the other stay so: the change of a small step keeps its side, all over the head."""
    at, points = marks(-0.53, -1.37), cloud()
    for kind, (sex, place, table, mouth) in faces().items():
        field, step = toon_body.face_field(place, sex, table, mouth), 1e-5
        turn = np.stack([(field(points + step * axis) - field(points)) / step for axis in np.eye(3)], axis=2)
        least = np.linalg.det(turn).min()
        assert least > 0.12, f"{kind}: a place is squeezed to {least:.2f} of its room"
        assert min(turn[:, axis, axis].min() for axis in range(3)) > 0.15, f"{kind}: a step turned back on itself"
    assert at.unit == UNIT


def test_the_nose():
    at = marks(-0.62, -1.68)
    tip = (at.nose - at.middle) / at.unit
    line = np.stack([np.zeros(80), np.full(80, tip[1]), np.linspace(-0.9, 0.0, 80)], axis=1)
    wedge = toon_body.nose_shape(line, tip, 1, 1, 1, 0, -0.12, 0)
    furthest = line[np.argmin(wedge[:, 1]), 2]
    assert abs(furthest - tip[2]) < 0.03 and np.all(np.diff(wedge[line[:, 2] > tip[2], 1]) > -1e-9), "a wedge goes out more and more, down to the tip"
    assert np.allclose(toon_body.nose_shape(line, tip, 1, 1, 1, 0, 0, 0), 0), "a nose given its own size and no push stays as it was"
    wings = tip + np.array([(0.15, 0.1, 0.0), (-0.15, 0.1, 0.0)])
    assert np.ptp((wings + toon_body.nose_shape(wings, tip, 0.8, 1, 1, 0, 0, 0))[:, 0]) < 0.3 * 0.9, "a narrower one is narrower at the wings"


def test_where_the_skin_is_evened():
    at, points = marks(), cloud()
    count = len(points) // 2
    for kind, table in toon_body.FACE.items():
        weight = toon_body.even_weight(points, at, table["even"])
        assert np.allclose(weight[:count], weight[count:]) and 0 <= weight.min() and 0.3 < weight.max() <= 1, kind
        local = (points - at.middle) / at.unit
        middle, chin = np.abs(local[:, 0]) < 0.10, local[:, 2] < -1.12
        assert not weight[middle & ~chin].any(), f"{kind}: the middle of the nose and of the lips stay"
        assert (weight[middle & chin].max() > 0.1) == (kind == "male"), "under the mouth the folds from the jaw to the chin melt, on him who has them"
    beside = np.array([(0.5 + times * toon_body.LIDS[0], 0.1, 0.0) for times in (0.98, 1.4, 1.8)]) * at.unit + at.middle
    near, far = (toon_body.even_weight(beside, at, (("there", (0.95, 0.1, 0.0), (0.8, 0.8, 0.8), 1.0, room),)) for room in (1.12, 2.1))
    assert near[0] == far[0] == 0, "the edge of a lid is never evened"
    assert near[1] > 0.9 and far[1] < 0.4 < far[2], "and the skin beside it as near to it as the place says"


def neck(chin, wide=0.65, deep=0.6):
    """A straight neck under the jaw, opening to the shoulders, in eye distances."""
    height, around = np.meshgrid(np.linspace(chin - 1.4, chin + 0.2, 60), np.linspace(0, 2 * np.pi, 48, endpoint=False))
    open_ = 1 + 1.2 * toon_body.smooth((chin - 0.75 - height) / 0.5)
    return np.stack([wide * open_ * np.cos(around), 0.75 + deep * open_ * np.sin(around), height], axis=-1).reshape(-1, 3)


def test_a_slimmer_neck():
    at = marks()
    chin = (at.chin - at.middle)[2] / at.unit
    local = neck(chin)
    skin = at.middle + at.unit * local
    middle, wide, deep = toon_body.neck_rings(local, np.array([0, -0.3, chin]))
    assert abs(wide - 0.65) < 0.02 and abs(deep - 0.6) < 0.03 and abs(middle(chin - 0.2) - 0.75) < 0.03, (wide, deep, middle(chin - 0.2))
    after = (toon_body.neck_field(at, skin, 0.76)(skin) - at.middle) / at.unit
    width = lambda points, level: np.abs(points[np.abs(local[:, 2] - level) < 0.02, 0]).max()
    ring = local[np.argmin(np.abs(local[:, 2] - (chin - 0.35))), 2]
    assert abs(width(after, ring) / width(local, ring) - 0.76) < 0.08, width(after, ring) / width(local, ring)
    low = local[:, 2] < chin - toon_body.NECK_LOW[1]
    assert np.allclose(after[low], local[low], atol=1e-9), "the shoulders stay"
    # The edge of a jaw: from the chin up and back to the ears, on both sides.
    back = np.linspace(-0.3, 1.0, 30)
    jaw = np.concatenate([np.stack([side * np.minimum(0.2 + back + 0.3, 0.9), back, chin + 0.02 + toon_body.SLANT * (back + 0.3)], axis=1) for side in (1, -1)])
    jaw = at.middle + at.unit * jaw
    assert np.allclose(toon_body.neck_field(at, skin, 0.76)(jaw), jaw, atol=1e-6), "so does the edge of the jaw"
    assert np.allclose(after[:, 2], local[:, 2], atol=1e-9), "a neck is not made longer or shorter"
    assert toon_body.neck_rings(local[:4], np.array([0, -0.3, chin])) is None and np.allclose(toon_body.neck_field(at, skin[:4], 0.76)(skin), skin), "a neck a collar hides is left alone"


def test_the_head_for_a_height():
    for stature, head, above, under, neck, heads, share in ((1.7, 0.24, 0.17, -0.07, 0.09, 6.5, 0.05), (1.8, 0.23, 0.16, -0.07, 0.08, 7.2, 0.06), (1.6, 0.26, 0.17, -0.09, 0.07, 6.5, 0.05)):
        times, lift = toon_body.head_times(stature, head, above, under, neck, heads, share)
        tall = stature + (times - 1) * above + lift
        assert abs(tall / (times * head) - heads) < 1e-9 and abs(neck + (times - 1) * under + lift - share * tall) < 1e-9
    # A chin further down makes the head smaller and the neck longer, and the rest of the body as it was.
    (one, up), (two, further) = (toon_body.head_times(1.7, 0.24 + more, 0.17, -0.07 - more, 0.09 - more, 6.5, 0.05) for more in (0, 0.01))
    assert two < one and further > up and abs((0.24 * one - 0.25 * two)) < 1e-9


def test_a_lent_name_comes_back():
    module = types.SimpleNamespace(HEAD=1, NECK=2)
    try:
        with toon_body.lent(module, HEAD=5):
            assert (module.HEAD, module.NECK) == (5, 2)
            raise KeyError("in the middle")
    except KeyError:
        pass
    assert (module.HEAD, module.NECK) == (1, 2), "given back though the work failed"


def test_the_tables_are_whole():
    assert set(toon_body.FACE) == set(toon_body.BUILD) == set(toon_body.FIGURE) == set(toon_body.HANG) == {"female", "male"}
    levels = {part: [[row[0] for row in table[part]] for table in toon_body.FIGURE.values()] for part in ("trunk", "leg", "trousers", "arm")}
    for part, (hers, his) in levels.items():
        assert hers == his == sorted(set(hers)), f"{part}: a figure is read at the same levels for all"
    assert levels["leg"] == levels["trousers"], "a leg may be read in trousers"
    for sex, table in toon_body.FIGURE.items():
        for part in levels:
            for level, *sizes in table[part]:
                assert all(15 < size < 230 for size in sizes) and all(0.6 < gets / had < 1.25 for had, gets in (sizes[:2], sizes[2:])), f"{sex} {part} {level}"
    bare = toon_body.FIGURE["male"]["bare"]
    assert {row[0] for row in bare} <= set(levels["trunk"][1]) and all(0.9 < gets / had < 1.25 for _, *sizes in bare for had, gets in (sizes[:2], sizes[2:])), "a trunk is read in a shirt or without"


# ---- the figure

def tube(line, wide, deep, rows=60, around=32):
    """A tube along a line of places, so many wide and deep at each: (points, triangles)."""
    line, share = np.asarray(line, float), lambda values: np.interp(np.linspace(0, 1, rows), np.linspace(0, 1, len(values)), values)
    middle, along = np.stack([share(line[:, axis]) for axis in range(3)], axis=1), (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
    front = np.array([0, 1.0, 0]) - along * along[1]
    front /= np.linalg.norm(front)
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    ring = share(wide)[:, None, None] / 2 * np.cos(turn)[:, None] * np.cross(front, along) + share(deep)[:, None, None] / 2 * np.sin(turn)[:, None] * front
    one = np.arange((rows - 1) * around).reshape(rows - 1, around)
    two = np.roll(one, -1, axis=1)
    return (middle[:, None] + ring).reshape(-1, 3), np.concatenate([np.stack([one, two, two + around], axis=2).reshape(-1, 3), np.stack([one, two + around, one + around], axis=2).reshape(-1, 3)])


def standing(sex="female", plump=1.0, skirt=False, shirt=True):
    """A made-up person of tubes, 1.6 m tall, as wide and as deep at each level as the table says the one of the pilot was, `plump` times; a man
    without a `shirt` as the "bare" of the table has it."""
    table, unit = toon_body.FIGURE[sex], 1.6 / 1000
    joints = {"Hips": (0, 0, 0.90), "Spine": (0, 0, 1.0), "Spine1": (0, 0, 1.1), "Spine2": (0, 0, 1.2), "Neck": (0, 0, 1.32), "Head": (0, 0, 1.38)}
    half = table["shoulders"][0] * unit / 2
    for side, sign in (("Left", 1), ("Right", -1)):
        joints.update({side + "UpLeg": (0.085 * sign, 0, 0.86), side + "Leg": (0.12 * sign, 0, 0.47), side + "Foot": (0.15 * sign, 0.01, 0.08), side + "ToeBase": (0.16 * sign, -0.12, 0.02),
                       side + "Shoulder": (0.03 * sign, 0, 1.25), side + "Arm": (half * sign, 0, 1.25), side + "ForeArm": ((half + 0.17) * sign, 0, 1.05), side + "Hand": ((half + 0.31) * sign, 0, 0.88),
                       side + "HandMiddle1": ((half + 0.36) * sign, 0, 0.82)})
    joints = {name: np.array(place, float) for name, place in joints.items()}
    levels, parts = toon_body.Levels(joints, 1.6), []
    size = lambda rows, at, column: np.interp(at, rows[:, 0], rows[:, column]) * unit * plump
    trunk, leg, arm = (np.array(table[part]) for part in ("trunk", "leg", "arm"))
    if not shirt:
        trunk = np.concatenate([trunk[trunk[:, 0] < 0.2], table["bare"]])
    at = np.linspace(-0.15, 0.96, 60)
    parts.append(("trunk", *tube([(0, 0, levels.hip + level * (levels.neck - levels.hip)) for level in at], size(trunk, at, 1), size(trunk, at, 3))))
    for side in toon_body.SIDES:
        at = np.linspace(0.172, 1.96, 60)
        parts.append(("leg", *tube(levels.leg_place(side, at), size(leg, at, 1), size(leg, at, 3))))
        for fore in (False, True):
            rows = arm[(arm[:, 0] > 1) == fore]
            start, axes, long = levels.limb(side, fore)
            at = np.linspace(rows[0, 0] - 0.1, rows[-1, 0] + 0.05, 40) - fore
            parts.append((side, *tube(start + (at * long)[:, None] * axes[2], size(rows, at + fore, 1), size(rows, at + fore, 3))))
        parts.append((side, *tube([joints[side + "Hand"], joints[side + "Hand"] + 3 * (joints[side + "HandMiddle1"] - joints[side + "Hand"])], [0.03, 0.02], [0.06, 0.05])))
    if skirt:
        heights = np.linspace(0.90, 0.55, 40)
        parts.append(("skirt", *tube(np.stack([0 * heights, 0 * heights, heights], axis=1), np.linspace(0.34, 0.50, 40), np.linspace(0.24, 0.40, 40))))
    start = np.cumsum([0] + [len(points) for _, points, _ in parts])
    whose = np.repeat([name for name, _, _ in parts], np.diff(start))
    return SimpleBody(joints, levels, table, np.concatenate([points for _, points, _ in parts]), np.concatenate([faces + first for (_, _, faces), first in zip(parts, start)]), whose, shirt)


class SimpleBody:
    def __init__(self, joints, levels, table, points, faces, whose, shirt=True):
        self.joints, self.levels, self.table, self.points, self.faces, self.whose, self.shirt = joints, levels, table, points, faces, whose, shirt
        self.arms, self.head = {side: (whose == side).astype(float) for side in toon_body.SIDES}, np.zeros(len(points))

    def read(self, points=None):
        skin = (self.whose != "skirt") & ~(self.shirt & (self.whose == "trunk"))
        return toon_body.read_figure(self.points if points is None else points, self.faces, skin, self.arms, self.head, self.levels, self.whose == "skirt")

    def drawn(self, way=1.0, lift=0.0, keep=0.0, stand=None, limbs=1.0):
        return toon_body.drawn_figure(self.read(), self.levels, self.table, way, lift, keep, stand, limbs)


def sizes(seen, unit):
    """What was read, as the table has it: {(part, level): (how wide, how deep)}, thousandths of the stature."""
    return {(part, level): (2 * found[2] / unit, 2 * found[3] / unit) for part, rows in seen.items() for level, found in rows.items()}


def test_a_figure_is_read():
    for sex in ("female", "male"):
        body = standing(sex)
        found = sizes(body.read(), 1.6 / 1000)
        for part in ("trunk", "leg", "arm"):
            for level, wide, _, deep, _ in body.table[part]:
                assert np.allclose(found[part, level], (wide, deep), rtol=0.05), f"{sex} {part} {level}: {found[part, level]} is not {wide, deep}"


def test_the_two_of_the_pilot_get_what_the_table_says():
    for sex in ("female", "male"):
        body = standing(sex)
        move, places = body.drawn()
        points = move(body.points, body.arms, body.head)
        after = SimpleBody(places, toon_body.Levels(places, 1.6), body.table, points, body.faces, body.whose)
        found = sizes(after.read(), 1.6 / 1000)
        for part, slack in (("trunk", 0.06), ("leg", 0.08), ("arm", 0.10)):
            for level, _, wide, _, deep in body.table[part]:
                if (part, level) in found and level < 1.8:
                    assert np.allclose(found[part, level], (wide, deep), rtol=slack), f"{sex} {part} {level}: {np.round(found[part, level])} is not {wide, deep}"
        across = np.linalg.norm(places["LeftArm"] - places["RightArm"]) * 1000 / 1.6
        assert abs(across - body.table["shoulders"][1]) < 1.5, f"{sex}: the shoulders are {across:.0f} apart"
        long = lambda joints, at: np.linalg.norm(at[body.whose == "Left"] - joints["LeftHand"], axis=1)[-200:].max()
        assert abs(long(places, points) / long(body.joints, body.points) - body.table["hand"][0]) < 0.02, f"{sex}: the hand is not as long as it was to be"
        assert abs(points[:, 2].min() - body.points[:, 2].min()) < 1e-3, "nothing goes under the feet"
        assert np.allclose(places["LeftFoot"], body.joints["LeftFoot"]) and np.allclose(places["LeftUpLeg"], body.joints["LeftUpLeg"]), "a leg keeps its ends"


def test_a_man_without_a_shirt():
    """He has the waist and the flat belly already that a shirt hides, and gets less of what makes them."""
    body = standing("male", shirt=False)
    seen = body.read()["trunk"]
    assert all(seen[row[0]][4] for row in body.table["bare"]) and not any(row[4] for row in standing("male").read()["trunk"].values()), "whether a shirt is on is not seen"
    found = sizes_after(body)
    # The lowest is half in the trousers and the highest goes with the shoulders.
    for level, _, wide, _, deep in body.table["bare"][1:-1]:
        assert np.allclose(found["trunk", level], (wide, deep), rtol=0.06), f"{level}: {np.round(found['trunk', level])} is not {wide, deep}"
    line = [found["trunk", level][0] for level, *_ in body.table["bare"][:-1]]
    assert np.abs(np.diff(line, 2)).max() < 14, "the flank of a man is one line"


def test_a_bare_chest():
    """Two breasts with an edge under each come down on a plain barrel, with a low swell each, and nothing else goes anywhere."""
    levels, unit = standing("male").levels, 1.6 / 1000
    across, level = (grid.ravel() for grid in np.meshgrid(np.linspace(-150, 150, 61), np.linspace(0.2, 1.05, 60)))
    number = np.arange(60 * 61).reshape(60, 61)
    edges = np.concatenate([np.stack([one.ravel(), two.ravel()], axis=1) for one, two in ((number[:, 1:], number[:, :-1]), (number[1:], number[:-1]))])

    def front(high, over=0.0):
        """The front of a trunk as an ellipse, with two breasts that stand out so far and stop at once at their lower edge, or hang over it."""
        out = sum(high * toon_body.bump(np.hypot(across - side, 280 * (level - 0.65)) / 42) * (level > 0.58) for side in (-52, 52))
        points = np.stack([across, -70 * np.sqrt(np.maximum(1 - (across / 155) ** 2, 0)) - out, np.zeros(len(across))], axis=1) * unit
        points[:, 2] = levels.hip + (level - over * out / max(high, 1)) * (levels.neck - levels.hip)
        return points
    points, none, as_it_is = front(55), np.zeros(len(across)), lambda some, weight: some
    new, weight, ahead = toon_body.flat_chest(points, levels, none, as_it_is)
    swell, tall = toon_body.CHEST_SWELL[0], toon_body.CHEST_SWELL[3]
    stands = lambda some: (front(0) - some)[:, 1] / unit
    assert abs(stands(new).max() - swell) < 5 < 45 < stands(points).max(), f"{stands(points).max():.0f} before, {stands(new).max():.0f} after, for a swell of {swell}"
    assert 40 < ahead / unit < 65 and np.allclose(new[:, [0, 2]], points[:, [0, 2]]), f"{ahead / unit:.0f}"
    steep = lambda some: np.abs(np.diff(stands(some).reshape(60, 61), axis=0)).max()
    assert steep(new) < 3 < 15 < steep(points), f"the edge is gone: {steep(points):.1f} in one row, then {steep(new):.1f}"
    best = level[np.argmax(stands(new))]
    assert tall[0] < best < tall[2], f"the swell is on the chest: {best:.2f}"
    first, _, _, last = toon_body.CHEST_LEVELS
    out = (level < first) | (level > last)
    assert np.allclose(new[out], points[out]) and (weight[out] == 0).all() and (weight >= 0).all() and weight.max() <= 1, "only the chest"
    assert np.allclose(new[:, 1], new.reshape(60, 61, 3)[:, ::-1].reshape(-1, 3)[:, 1], atol=1.5 * unit), "both halves alike"
    flat = toon_body.flat_chest(front(0), levels, none, as_it_is)[0] - front(0)
    assert np.abs(flat).max() < (swell + 5) * unit, f"a flat one gets the swell alone: {np.abs(flat).max() / unit:.1f}"
    assert np.allclose(toon_body.flat_chest(points, levels, none + 1, as_it_is)[0], points), "an arm is no chest"
    # One that hangs over its edge is spread, so that nothing is left folded on the barrel.
    folds = lambda some: (np.diff(some[:, 2].reshape(60, 61), axis=0) <= 0).sum()
    rounds, much = toon_body.CHEST_EVEN
    hangs = front(55, 0.05)
    laid = toon_body.flat_chest(hangs, levels, none, lambda some, weight: parle_style.relaxed(some, edges, much * weight, rounds))[0]
    assert folds(hangs) > 10 and folds(laid) == 0, f"{folds(hangs)} folds, then {folds(laid)}"


def test_no_folds_where_bones_meet():
    """A skin whose points follow a bone by shares that jump goes one way after it, without the folds, and as far as it went; and the shares
    themselves are evened out where two bones meet, and nowhere else."""
    wide, tall = 41, 60
    number = np.arange(wide * tall).reshape(tall, wide)
    edges = np.concatenate([np.stack([one.ravel(), two.ravel()], axis=1) for one, two in ((number[:, 1:], number[:, :-1]), (number[1:], number[:-1]))])
    height = np.repeat(np.arange(tall) - 30.0, wide)
    jumps = np.random.default_rng(3).uniform(-0.25, 0.25, wide * tall)
    share = np.clip(toon_body.smooth((height + 8) / 16) + jumps * (np.abs(height) < 8), 0, 1)
    step = share[:, None] * np.array((0, 0.010, 0.012)) + (0.003, 0, 0)
    smoothed = lambda values, weight, rounds: parle_style.relaxed(values, edges, weight, rounds)
    new = toon_body.step_evened(step, [share], smoothed)
    rough = lambda some: np.abs(np.diff(some.reshape(tall, wide, 3), axis=1)).max()
    assert rough(new) < 0.45 * rough(step), f"{1000 * rough(step):.1f} mm from one point to the next, then {1000 * rough(new):.1f}"
    far = np.abs(height) > 16
    assert np.abs(new - step)[far].max() < 1e-4, f"nothing where a bone has the skin alone: {1000 * np.abs(new - step)[far].max():.2f} mm"
    assert np.allclose(new.mean(axis=0), step.mean(axis=0), atol=2e-4) and np.allclose(new[:, 0], 0.003), "as far as it went"
    both = np.stack([share, 1 - share], axis=1)
    even = smoothed(both, toon_body.PULLS_MUCH * toon_body.meeting([share], smoothed), toon_body.PULLS_ROUNDS)
    jump = lambda some: np.abs(np.diff(some.reshape(tall, wide, 2), axis=1)).max()
    assert jump(even) < 0.25 * jump(both), f"from one point to the next the share changed by {jump(both):.2f}, now {jump(even):.2f}"
    assert np.allclose(even.sum(axis=1), 1) and np.abs(even - both)[far].max() < 0.01, f"{np.abs(even - both)[far].max():.3f} where a bone has the skin alone"
    # Where a place lies on a face, by the three corners.
    chance = np.random.default_rng(5)
    corners, parts = chance.uniform(size=(50, 3, 3)), chance.dirichlet(np.ones(3), 50)
    assert np.allclose(toon_body.on_the_face((corners * parts[:, :, None]).sum(axis=1), corners), parts, atol=1e-6)


def test_they_stand_up():
    """Trunk and shoulders go back over the hips and the knee goes under them, joints and flesh alike; hips and feet stay."""
    unit = 1.6 / 1000
    for sex in ("female", "male"):
        body = standing(sex)
        table, lean = body.table, dict(body.table["lean"])
        body.table = {**table, "skull": 0}
        to_back = lambda **how: {name: (place - body.joints[name])[1] / unit for name, place in body.drawn(**how)[1].items()}
        whole, some = to_back(), to_back(stand=0.6)
        assert abs(whole["Neck"] - lean[1.0]) < 0.5 and abs(whole["Head"] - lean[1.25]) < 1e-6 and abs(whole["LeftLeg"] - table["knee"]) < 1e-6, f"{sex}: {whole}"
        assert all(abs(whole[name]) < 2 for name in ("Hips", "LeftUpLeg", "LeftFoot")), f"{sex}: hips and feet stay where they are"
        assert whole["LeftArm"] >= table["back"] + min(lean[0.70], lean[0.82]) - 0.5 and abs(whole["LeftHand"] - whole["LeftArm"]) < 0.5, f"{sex}: the arm goes with its shoulder"
        assert all(abs(some[name] - 0.6 * whole[name]) < 0.05 for name in ("Neck", "Head", "Spine2", "LeftArm", "LeftHand", "LeftLeg")), "an old one stands up part of the way"
        # The flesh goes along: down the middle of the trunk and of a leg, with no step in it.
        none = {side: np.zeros(400) for side in toon_body.SIDES}
        trunk = np.stack([np.zeros(400), np.zeros(400), np.linspace(body.levels.hip, body.levels.neck, 400)], axis=1)
        level = np.linspace(0, 1.95, 400)
        leg = body.levels.leg_place("Left", level)
        # What the size of trunk and leg does to that line is there without it, too.
        up, bent = body.drawn()[0], body.drawn(stand=0.0)[0]
        flesh = [(up(line, none, np.zeros(400)) - bent(line, none, np.zeros(400)))[:, 1] / unit for line in (trunk, leg)]
        assert abs(flesh[0][-1] - whole["Neck"]) < 0.5 and abs(flesh[1][np.argmin(np.abs(level - 1))] - whole["LeftLeg"]) < 1 and abs(flesh[1][-1]) < 1, f"{sex}: the flesh stays with its bones"
        steps = [np.abs(np.diff(way) / np.diff(line[:, 2] / unit)).max() for way, line in zip(flesh, (trunk, leg))]
        assert max(steps) < 0.35, f"{sex}: from the side a line leans {np.round(steps, 2)} of its height"


def test_the_head_sits_on_its_joint():
    """The flesh of a head goes back on a joint that stays, the neck goes over to it without a step, and a collar only where it has to."""
    unit = 1.6 / 1000
    for sex in ("female", "male"):
        body = standing(sex)
        skull, neck, head = body.table["skull"], body.joints["Neck"], body.joints["Head"]
        line = np.stack([np.zeros(400), np.full(400, neck[1] + 32 * unit), np.linspace(neck[2] - 60 * unit, head[2] + 40 * unit, 400)], axis=1)
        none = {side: np.zeros(400) for side in toon_body.SIDES}
        def back(way=1.0, follows=0.0, **more):
            """How much further than without it the places of a line go."""
            with_it = body.drawn(stand=way)[0](line, none, np.full(400, follows), **more)
            with toon_body.lent(body, table={**body.table, "skull": 0}):
                return (with_it - body.drawn(stand=way)[0](line, none, np.full(400, follows), **more))[:, 1] / unit
        level = (line[:, 2] - neck[2]) / unit
        assert np.allclose(back(follows=1.0), skull) and np.allclose(back(0.6, 1.0), 0.75 * skull), "a head goes back whole, that of an old one three quarters of it"
        way, rise = back(), toon_body.NECK_RISE * 32
        assert way[level < rise - toon_body.NECK_ROOT].max() < 1e-6 and np.allclose(way[(line[:, 2] - head[2]) / unit > rise], skull) and (np.diff(way) > -1e-9).all(), "nothing under the nape, all of it at the head"
        assert (np.diff(way) / np.diff(level)).max() < 0.65, f"{sex}: a step in the nape"
        # The nape of the cast goes in over the bone that stands out at its root: the back goes up to it in one line, with no shelf there.
        level_line, line[:, 1] = line[:, 1].copy(), neck[1] + np.interp(level, (-40, -20, 0, 10, 18, 29, 41, 55, 64), (40, 38, 35, 32, 28, 20, 12, 15, 26)) * unit
        nape = (line[:, 1] - neck[1]) / unit + back()
        shelf = nape[(level > -5) & (level < 30)].max() - nape[level < -20].max()
        assert shelf < 2 and nape[(level > 30) & (level < 50)].min() > 20, f"{sex}: the root of the neck stands out {shelf:.1f}"
        line[:, 1] = level_line
        assert np.allclose(body.drawn()[1]["Head"][1] - head[1], body.table["lean"][-1][1] * unit), "the joint stays"
        # A collar behind the neck gives up the room it has, one that lies on it goes along, and so does the front of it.
        loose, tight = back(room=np.full(400, 0.05)), back(room=np.full(400, 0.003))
        assert np.abs(loose).max() < 0.8 and np.allclose(tight, way), f"{sex}: {np.abs(loose).max():.1f}"
        line[:, 1] = neck[1] - 32 * unit
        throat = back()
        assert throat[level < -toon_body.NECK_ROOT].max() < 1e-6 and np.allclose(throat[line[:, 2] > head[2]], skull) and (np.diff(throat) > -1e-9).all(), "the throat begins lower"
        assert np.allclose(back(room=np.full(400, 0.05)), throat), "in front it goes with the throat"


def test_no_knee_bends_the_wrong_way():
    """The straightest a knee gets in the clips of the cast is 2 degrees, where 5.4 (a man) and 7.1 (a woman) are at rest."""
    for sex, hip, knee, ankle, rest in (("female", (0, 0), (18, -248), (5, -498), 7.1), ("male", (0, 0), (17, -250), (10, -521), 5.4)):
        bend = lambda knee: np.degrees(np.arctan2(knee[0] - hip[0], hip[1] - knee[1]) + np.arctan2(knee[0] - ankle[0], knee[1] - ankle[1]))
        assert abs(bend(knee) - rest) < 0.3, f"{sex}: {bend(knee):.1f}"
        least = 2.0 - (bend(knee) - bend((knee[0] - toon_body.FIGURE[sex]["knee"], knee[1])))
        assert least > -2.2, f"{sex}: a knee bends {-least:.1f} degrees the wrong way"


def test_the_waist():
    """The waist of a woman is high and slim, that of a man under a chest that is much wider."""
    unit = 1.6 / 1000
    for sex, where, most in (("female", (0.41, 0.56), 0.60), ("male", (0.28, 0.42), 0.88)):
        found = sizes_after(standing(sex))
        wide = {level: found["trunk", level][0] for level, *_ in toon_body.FIGURE[sex]["trunk"]}
        waist = min((level for level in wide if 0.1 < level < 0.7), key=wide.get)
        chest, hips = np.mean([wide[0.64], wide[0.72]]), max(wide[level] for level in (0.0, 0.10))
        assert where[0] <= waist <= where[1] and wide[waist] < most * hips, f"{sex}: {wide[waist]:.0f} at {waist}, hips {hips:.0f}"
        assert wide[waist] < 0.88 * chest, f"{sex}: {wide[waist]:.0f} under a chest of {chest:.0f}"


def test_a_figure_has_two_equal_sides_and_no_fold():
    for sex in ("female", "male"):
        body = standing(sex)
        move, places = body.drawn()
        half = np.random.default_rng(3).uniform((0.0, -0.12, 0.06), (0.16, 0.12, 1.34), (4000, 3))
        still = np.zeros(4000)
        none = {side: still for side in toon_body.SIDES}
        one, other = move(half, none, still), move(half * (-1, 1, 1), none, still)
        assert np.allclose(one, other * (-1, 1, 1), atol=1e-6), f"{sex}: one side is not the other"
        assert all(np.allclose(places["Left" + name], places["Right" + name] * (-1, 1, 1), atol=1e-6) for name in ("Arm", "ForeArm", "Hand", "Foot", "ToeBase"))
        step = 1e-5
        turn = np.stack([(move(half + step * axis, none, still) - one) / step for axis in np.eye(3)], axis=2)
        assert np.linalg.det(turn).min() > 0.3, f"{sex}: a place is squeezed to {np.linalg.det(turn).min():.2f} of its room"
        top = body.joints["Head"] + np.random.default_rng(4).uniform(-0.1, 0.1, (50, 3)) + (0, 0, 0.1)
        assert np.ptp(move(top, {side: still[:50] for side in toon_body.SIDES}, np.ones(50)) - top, axis=0).max() < 1e-9, "a head goes whole"


def test_people_stay_different():
    had, gets = 100.0, 80.0
    assert abs(toon_body.gone(had, had, gets) - 0.8) < 1e-12 and toon_body.gone(had, had, gets, 0.0) == 1
    heavy, thin = 120 * toon_body.gone(120, had, gets), 90 * toon_body.gone(90, had, gets)
    assert thin < 80 < heavy and 1 < heavy / thin < 120 / 90, "nearer to each other, in the same order"
    assert 300 * toon_body.gone(300, had, gets) > 200, "nobody loses more than a third"
    old = 120 * toon_body.gone(120, had, gets, toon_body.OLD_WAY)
    assert heavy < old < 120, "an old one goes only part of the way"
    waist = lambda plump: sizes_after(standing(plump=plump))["trunk", 0.41][0]
    assert waist(1.0) < waist(1.15) - 3, "a heavy person stays heavier"


def test_a_build_is_kept():
    body = standing(plump=1.25)
    had, half, whole = sizes(body.read(), 1.6 / 1000), sizes_after(body, 0.5), sizes_after(body, 1.0)
    told = sizes_after(body)
    for place in (("trunk", 0.28), ("trunk", 0.56), ("leg", 0.35), ("arm", 0.55)):
        assert np.allclose(whole[place], had[place], rtol=0.02), f"{place}: who keeps all of it is as big round as before"
        assert all(abs(some - (one * other) ** 0.5) < 0.03 * some for some, one, other in zip(half[place], had[place], told[place])), f"{place}: half of it is half of the way"
    assert abs(whole["leg", 1.88][0] - told["leg", 1.88][0]) < 0.5, "an ankle is the one of the table"
    strong = sizes(body.read(body.drawn(limbs=1.1)[0](body.points, body.arms, body.head)), 1.6 / 1000)
    assert all(1.07 < strong[place][0] / told[place][0] < 1.13 for place in (("arm", 0.55), ("arm", 1.30), ("leg", 1.30))), "the strong have thicker arms and legs"
    assert abs(strong["trunk", 0.41][0] - told["trunk", 0.41][0]) < 0.5, "and the same trunk"


class Column:
    """A column of a mesh of Blender: `foreach_get` gives it whole."""
    def __init__(self, values):
        self.values = np.asarray(values)

    def __len__(self):
        return len(self.values)

    def foreach_get(self, _, into):
        into[:] = self.values.ravel()


class Ears:
    """A made-up head as a scene, for `ears`: two flat sides, on each a plate as the cast has for an ear, which stands off it all the way down
    and is folded, joined to it by a foot; on the map of the skin the ears are where those of the cast are. A ring hangs on each lobe, and there
    are the glasses of a person who wears them."""
    ROUND, RINGS = 48, np.linspace(0, 3.8, 39)

    def __init__(self, on_the_map=True):
        turn, ring = (grid.ravel() for grid in np.meshgrid(np.linspace(0, 2 * np.pi, self.ROUND, endpoint=False), self.RINGS))
        # Out to the rim (1), back under it to the foot (1.5), and away over the head.
        wide = np.interp(ring, (0, 1, 1.5, 3.8), (0, 1, 0.7, 3.2))
        out = np.interp(ring, (0, 1, 1.5, 3.8), (0.15, 0.19, 0, 0)) + 0.012 * np.cos(9 * ring) * (ring < 0.9)
        half = np.column_stack([1.0 + out, 1.25 + 0.15 * wide * np.cos(turn), -0.2 + 0.36 * wide * np.sin(turn)])
        row, column = (grid.ravel() for grid in np.meshgrid(np.arange(len(self.RINGS) - 1), np.arange(self.ROUND), indexing="ij"))
        at = lambda along, about: along * self.ROUND + about % self.ROUND
        faces = np.concatenate([np.column_stack([at(row, column), at(row + 1, column), at(row + 1, column + 1)]), np.column_stack([at(row, column), at(row + 1, column + 1), at(row, column + 1)])])
        flat = 0.021 * ring[:, None] * np.column_stack([np.cos(turn), np.sin(turn)])
        self.far, self.half, self.faces = ring, half, faces
        self.at = types.SimpleNamespace(middle=MIDDLE, unit=UNIT)
        uv = np.concatenate([np.array(middle) + flat for middle in toon_body.EARS]) if on_the_map else np.zeros((2 * len(half), 2))
        corners = np.concatenate([faces, faces + len(half)]).ravel()
        self.body = types.SimpleNamespace(data=types.SimpleNamespace(loops=Column(corners), uv_layers=types.SimpleNamespace(active=types.SimpleNamespace(data=Column(uv[corners])))))
        lobe = np.hypot(ring - 1, turn - 1.5 * np.pi).argmin()
        hoop = half[lobe] + 0.05 * np.random.default_rng(1).uniform(-1, 1, (12, 3)) - (0, 0, 0.05)
        arm = np.column_stack([np.full(20, 1.03), np.linspace(-0.4, 1.4, 20), np.full(20, 0.02)])
        both = lambda some: MIDDLE + UNIT * np.concatenate([some, some * (-1, 1, 1)])
        self.worn, self.skin, self.lobe = [types.SimpleNamespace(count=2 * len(some)) for some in (hoop, arm)], both(half), lobe
        self.had = {id(self.body): both(half), id(self.worn[0]): both(hoop), id(self.worn[1]): both(arm)}
        self.has, self.said = dict(self.had), []

    def marks(self):
        return self.at

    def points(self, obj):
        return self.has[id(obj)]

    def places(self, obj):
        return np.arange(len(self.points(obj)))

    def edges(self, obj):
        if obj is self.body:
            faces = np.concatenate([self.faces, self.faces + len(self.half)])
            return np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        half = obj.count // 2
        chain = np.column_stack([np.arange(half - 1), np.arange(1, half)])
        return np.concatenate([chain, chain + half])

    def move(self, obj, step):
        self.has[id(obj)] = self.points(obj) + step

    def say(self, *words):
        self.said.append(" ".join(str(word) for word in words))


def test_an_ear_is_a_wedge():
    head = Ears()
    toon_body.ears(head)
    left, right = np.split((head.points(head.body) - MIDDLE) / UNIT, 2)
    assert np.abs(left - right * (-1, 1, 1)).max() < 1e-9, "both sides alike"
    was, off = head.half, head.far > 2.05
    assert np.abs(left - was)[off].max() < 1e-9 and np.abs(left - was)[head.far > 1.5].max() < 0.03, "the head round it stays"
    # From the front: how far it stands out at each height, from the lobe to the top.
    ear = head.far < 1.5
    low, tall = left[ear, 2].min(), np.ptp(left[ear, 2])
    edges = np.array([edge for edge in head.edges(head.body) if (edge < len(was)).all() and ear[edge].all()])
    levels = np.linspace(0.01, 0.99, 50)
    line = np.nanmax(toon_body.crossed(left[:, 0] - 1, (left[:, 2] - low) / tall, edges, levels), axis=0)
    top = line.argmax()
    assert 0.7 < levels[top] < 0.95 and toon_body.EAR_LIMITS[0] - 0.02 < line[top] < toon_body.EAR_LIMITS[1] + 0.01, f"{line[top]:.3f} at {levels[top]:.2f}"
    assert (np.diff(line[:top]) > -0.004).all(), "from there it falls all the way down"
    assert line[levels < 0.06].max() < 0.045 and line[np.abs(levels - 0.5) < 0.02].mean() < 0.75 * line[top], f"at the lobe {line[levels < 0.06].max():.3f}"
    # Seen from the side it is where it was, but for its top, and no face has turned over.
    assert np.abs(left - was)[:, 1].max() < 0.03 and np.abs(left - was)[:, 2].max() < 0.07
    areas = lambda points: np.cross(*(points[head.faces[:, corner], 1:] - points[head.faces[:, 0], 1:] for corner in (1, 2)))
    had, has = areas(was), areas(left)
    assert (np.sign(had) == np.sign(has))[np.abs(had) > 1e-5].all(), "a face turned over"
    # What hangs on the lobe goes with it, as one; the arm of the glasses stays.
    ring, glasses = (head.points(obj) - head.had[id(obj)] for obj in head.worn)
    assert np.ptp(ring[:12], axis=0).max() < 1e-12 and np.abs(ring[0] - UNIT * (left - was)[head.lobe]).max() < 0.004 and ring[0][0] < -0.005
    assert np.abs(glasses).max() == 0 and "2 pieces" in head.said[-1], head.said
    alone = Ears(on_the_map=False)
    toon_body.ears(alone)
    assert np.abs(alone.points(alone.body) - alone.skin).max() == 0 and "left as they are" in alone.said[-1]


def test_a_calf_is_behind():
    """A leg gets thinner in front and at the outer side: the shin comes in and the calf stays."""
    for sex in ("female", "male"):
        body = standing(sex)
        unit, leg = 1.6 / 1000, body.whose == "leg"
        points = body.drawn(stand=0.0)[0](body.points, body.arms, body.head)
        level = body.levels.leg("Left", body.points[:, 2])
        near = leg & (body.points[:, 0] > 0) & (np.abs(level - 1.47) < 0.03)
        side = lambda at, axis, end: (getattr(at[near][:, axis], end)()) / unit
        front, back = side(points, 1, "min") - side(body.points, 1, "min"), side(points, 1, "max") - side(body.points, 1, "max")
        outer, inner = side(points, 0, "max") - side(body.points, 0, "max"), side(points, 0, "min") - side(body.points, 0, "min")
        assert front > 1 and abs(back) < 0.35 * front + 0.5, f"{sex}: the shin goes {front:.1f} to the back, the calf {-back:.1f} to the front"
        assert outer < -1 and abs(inner) < 0.5 * -outer + 0.5, f"{sex}: {outer:.1f} at the outer side, {inner:.1f} at the inner"


def sizes_after(body, keep=0.0):
    return sizes(body.read(body.drawn(keep=keep)[0](body.points, body.arms, body.head)), 1.6 / 1000)


def test_a_skirt():
    body = standing(skirt=True)
    skirt, legs = body.whose == "skirt", body.whose == "leg"
    of = lambda which: np.cumsum(which)[body.faces[which[body.faces].all(axis=1)]] - 1
    assert toon_body.is_skirt(body.points[skirt], of(skirt), body.levels) and not toon_body.is_skirt(body.points[legs], of(legs), body.levels), "a skirt goes over the middle, trousers do not"
    trunk = body.whose == "trunk"
    assert not toon_body.is_skirt(body.points[trunk], of(trunk), body.levels), "a shirt ends over the legs"
    bare, dressed = sizes(standing().read(), 1.6 / 1000), sizes(body.read(), 1.6 / 1000)
    assert np.allclose(bare["leg", 0.5], dressed["leg", 0.5]) and np.allclose(bare["trunk", -0.12], dressed["trunk", -0.12]), "and is no measure of the legs in it"
    move = body.drawn()[0]
    none = {side: np.zeros(skirt.sum()) for side in toon_body.SIDES}
    times = np.ptp(move(body.points[skirt], none, body.head[skirt], True)[-32:, 0]) / np.ptp(body.points[skirt][-32:, 0])
    hips = next(row for row in body.table["trunk"] if row[0] == toon_body.HIPS_AT)
    assert abs(times - hips[2] / hips[1]) < 0.02, "its hem goes with the widest level of the hips"
    # What the bodies of the cast have under a skirt stays in it.
    inside = lambda points, drawn: np.abs(points[:, 0]).max() < np.abs(drawn[:, 0]).max()
    assert inside(move(body.points[legs], {side: np.zeros(legs.sum()) for side in toon_body.SIDES}, body.head[legs]), move(body.points[skirt], none, body.head[skirt], True))


def test_how_near_the_legs_are():
    box = lambda *sides: np.array([(x, y, z, 1.0) for x in sides[0] for y in sides[1] for z in sides[2]])
    legs = {"Left": [("LeftFoot", box((0.05, 0.13), (-0.20, 0.05), (0.0, 0.08))), ("LeftLeg", box((-0.20, 0.10), (-0.05, 0.05), (0.20, 0.26)))],
            "Right": [("RightFoot", box((-0.13, -0.05), (-0.20, 0.05), (0.0, 0.08)))]}
    carried = {bone: np.tile(np.eye(4), (4, 1, 1)) for bone in ("LeftFoot", "LeftLeg", "RightFoot")}
    # Side by side, a step ahead and in, in each other, and as wide apart as at first with both turned out: the heels are the nearest then.
    carried["LeftFoot"][1, :2, 3], carried["LeftFoot"][2, 0, 3] = (-0.10, -0.40), -0.12
    for bone, sign in (("LeftFoot", 1), ("RightFoot", -1)):
        carried[bone][3, :3, :3] = toon_body.turned(toon_body.quaternions(np.array([[0, 0, 0.3 * sign]])))[0]
    heel = 2 * (0.05 * np.cos(0.3) - 0.05 * np.sin(0.3))
    assert np.allclose(toon_body.legs_gap(carried, legs), (0.10, 0.15, -0.02, heel), atol=1e-3), "the feet; what is over them at another height does not count"
    across = np.tile((1.0, 0.0), (4, 1))
    assert np.allclose(toon_body.legs_gap(carried, legs, across), (0.10, toon_body.LEG_ROOM_M, -0.02, heel), atol=1e-3), "in a gait a foot stays on its side of the line of the other"


def test_loose_cloth_gives_way():
    turn = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.stack([0.15 + 0.10 * np.cos(turn), 0.02 + 0.05 * np.sin(turn), np.full(64, 0.5), np.ones(64)], axis=1)
    less = toon_body.pressed(ring, 0.12, 0.12)
    assert np.allclose(np.ptp(less, axis=0), (0.12, 0.10, 0, 0), atol=1e-3) and np.allclose((less.min(axis=0) + less.max(axis=0))[:2] / 2, (0.15, 0.02), atol=1e-3), "narrower about its own middle, and no deeper"
    assert np.allclose(toon_body.pressed(ring, 0.25, 0.12), ring), "what is no wider stays"


def test_the_insides_of_the_thighs():
    random = np.random.default_rng(3)
    height = random.uniform(0.6, 0.9, 4000)
    deep = 0.016 * toon_body.bump((height - 0.72) / 0.08)
    off = random.uniform(-1, 1, 4000) * 0.05 + 0.05 - deep
    out = toon_body.drawn_aside(off, height)
    assert (off + out).min() > -1e-3 and off.min() < -0.014, f"{1000 * (off + out).min():.1f} mm past the middle"
    assert out[off > toon_body.BETWEEN_M].max(initial=0.0) == 0 and out[(height > 0.86) | (height < 0.62)].max() < 0.002, "what is further out, higher or lower stays"
    assert out.min() >= 0 and out.max() < 0.018
    row = np.linspace(-0.015, 0.06, 200)
    gone = row + toon_body.drawn_aside(np.append(row, -0.015), np.full(201, 0.72))[:200]
    assert (np.diff(gone) > 0.15 * np.diff(row)).all(), "and the places of a height stay in their order"


def test_the_legs_move_in():
    """Somebody who sways over two feet that stand, one under the body and one well out: the feet stand on, nearer, at one height."""
    sway = np.linspace(-0.04, 0.04, 9)
    worlds, down = {}, np.array([0.0, 0.0, -1.0])
    ankles = {"Left": np.array([0.19, 0.02, 0.10]), "Right": np.array([-0.07, 0.0, 0.10])}
    bones = lambda places, turns: np.concatenate([np.concatenate([turns, places[:, :, None]], axis=2), np.tile((0.0, 0.0, 0.0, 1.0), (len(places), 1, 1))], axis=1)
    for side, sign in (("Left", 1), ("Right", -1)):
        hip = np.column_stack([sign * 0.09 + sway, 0.01 * np.cos(9 * sway), np.full(9, 0.90)])
        way = ankles[side] - hip
        front = np.cross(way, (1.0, 0.0, 0.0))
        front *= (np.sqrt(0.42 ** 2 - (way ** 2).sum(axis=1) / 4) / np.linalg.norm(front, axis=1) * np.sign(-front[:, 1]))[:, None]
        knee = hip + way / 2 + front
        for name, start, end in (("UpLeg", hip, knee), ("Leg", knee, hip + way)):
            worlds[side + name] = bones(start, toon_body.turned(toon_body.quaternions(toon_body.aims(np.tile(down, (9, 1)), end - start))))
        worlds[side + "Foot"] = bones(hip + way, np.tile(np.eye(3), (9, 1, 1)))
        worlds[side + "ToeBase"] = bones(hip + way + (0.02 * sign, -0.12, -0.07), np.tile(np.eye(3), (9, 1, 1)))
    for name, up in (("Hips", 0.05), ("Spine", 0.15)):
        worlds[name] = bones((worlds["LeftUpLeg"] + worlds["RightUpLeg"])[:, :3, 3] / 2 + (0.0, 0.0, up), np.tile(np.eye(3), (9, 1, 1)))
    shift = {side: np.tile((-0.04 * sign, 0.0, 0.0), (9, 1)) for side, sign in (("Left", 1), ("Right", -1))}
    hinge = {side: np.array([1.0, 0.0, 0.0]) for side in ("Left", "Right")}
    now, turns = toon_body.legs_moved(worlds, shift, hinge)
    place = lambda found, name: found[name][:, :3, 3]
    went = {side: place(now, side + "Foot") - place(worlds, side + "Foot") for side in shift}
    assert all(np.abs(went[side] - shift[side])[:, :2].max() < 1e-9 for side in shift), "each by its shift and nothing else"
    assert np.abs(went["Left"][:, 2] - went["Right"][:, 2]).max() < 1e-9 and np.abs(went["Left"][:, 2]).max() < 0.006, "both at one height"
    matrices = lambda name: toon_body.turned(toon_body.quaternions(turns[name]))
    for side in shift:
        hip, knee, ankle = (place(now, side + name) for name in ("UpLeg", "Leg", "Foot"))
        thigh, shin = (place(worlds, side + end) - place(worlds, side + start) for start, end in (("UpLeg", "Leg"), ("Leg", "Foot")))
        assert np.allclose(hip, place(worlds, side + "UpLeg")) and np.allclose(np.linalg.norm(knee - hip, axis=1), 0.42) and np.allclose(np.linalg.norm(ankle - knee, axis=1), 0.42), "no bone longer or shorter"
        assert np.allclose(knee - hip, np.einsum("nab,nb->na", matrices(side + "UpLeg"), thigh)), "a thigh goes by its turn"
        assert np.allclose(ankle - knee, np.einsum("nab,nbc,nc->na", matrices(side + "UpLeg"), matrices(side + "Leg"), shin)), "a shin by its own first"
        assert np.allclose(now[side + "Foot"][:, :3, :3], np.eye(3)) and np.allclose(place(now, side + "ToeBase") - ankle, place(worlds, side + "ToeBase") - place(worlds, side + "Foot")), "a foot points where it did"
        assert np.allclose(np.einsum("nab,nbc,ncd->nad", matrices(side + "UpLeg"), matrices(side + "Leg"), matrices(side + "Foot")), np.eye(3), atol=1e-6)
        assert (knee[:, 1] < ((hip + ankle) / 2)[:, 1]).all(), "the knee in front"
    more = {side: np.degrees(np.linalg.norm(turns[side + "Leg"], axis=1)) for side in shift}
    assert more["Right"].max() < 1 and 3 < more["Left"].max() < 15, f"the leg that stood out bends, by {more['Left'].min():.0f} to {more['Left'].max():.0f} degrees; the other one {more['Right'].max():.2f}"
    # A person shares that: the pelvis leans, its hip goes up, and only the rest is left for the knee. The feet stand where they do without it.
    lean = toon_body.pelvis_lean(worlds, shift)
    leant, shared = toon_body.legs_moved(worlds, shift, hinge, lean)
    over, under = (toon_body.turned(toon_body.quaternions(shared[name])) for name in ("Hips", "Spine"))
    up = lambda found: (place(found, "LeftUpLeg") - place(found, "RightUpLeg"))[:, 2]
    assert 0.01 < lean <= toon_body.PELVIS_LEAN and np.allclose(up(leant) - up(worlds), 0.18 * np.sin(lean), atol=1e-6), f"the left hip up by {np.degrees(lean):.1f} degrees"
    assert np.allclose(under @ over, np.eye(3)) and np.allclose(leant["Spine"][:, :3, :3], worlds["Spine"][:, :3, :3]) and np.abs(place(leant, "Spine") - place(worlds, "Spine")).max() < 0.006, "the shoulders stay level"
    assert np.allclose(leant["Hips"][:, :3, :3], over) and np.allclose(place(leant, "Hips"), place(worlds, "Hips"))
    bent = {}
    for side in shift:
        hip, knee, ankle = (place(leant, side + name) for name in ("UpLeg", "Leg", "Foot"))
        thigh = place(worlds, side + "Leg") - place(worlds, side + "UpLeg")
        assert np.abs((ankle - place(now, side + "Foot"))[:, :2]).max() < 1e-9, "the feet stand where they do without it"
        assert np.allclose(np.linalg.norm(knee - hip, axis=1), 0.42) and np.allclose(np.linalg.norm(ankle - knee, axis=1), 0.42), "no bone longer or shorter"
        assert np.allclose(knee - hip, np.einsum("nab,nbc,nc->na", over, toon_body.turned(toon_body.quaternions(shared[side + "UpLeg"])), thigh)), "a thigh hangs from the pelvis that leans"
        bent[side] = np.degrees(np.linalg.norm(shared[side + "Leg"], axis=1)).mean()
    assert np.allclose(place(leant, "LeftFoot")[:, 2], place(leant, "RightFoot")[:, 2]) and bent["Left"] < 0.6 * more["Left"].mean() and bent["Right"] < 3, f"the knee bends by {bent}, not by {more['Left'].mean():.1f}"
    assert toon_body.pelvis_lean(worlds, {side: 0.0 * step for side, step in shift.items()}) == 0, "feet that stay ask for nothing"
    # Now the one leg is too long and now the other: no knee starts to bend from one moment to the next.
    many = np.linspace(-1, 1, 81)
    waves = {name: np.repeat(world[4:5], 81, axis=0) for name, world in worlds.items()}
    for name in ("Hips", "Spine", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot"):
        waves[name][:, 0, 3] += 0.05 * many * (not name.endswith("Foot"))
    long = {side: np.repeat(step[:1], 81, axis=0) for side, step in shift.items()}
    def corner(switch):
        """The sharpest bend in time of the knees (metres a step a step)."""
        with toon_body.lent(toon_body, LEG_SWITCH_M=switch):
            found = toon_body.legs_moved(waves, long, hinge, toon_body.pelvis_lean(waves, long))[0]
        return max(np.abs(np.diff(place(found, side + "Leg"), 2, axis=0)).max() for side in shift)
    assert corner(toon_body.LEG_SWITCH_M) < 0.5 * corner(0.0), f"{1000 * corner(toon_body.LEG_SWITCH_M):.2f} mm, and {1000 * corner(0.0):.2f} with a corner"
    held = {**worlds, "LeftFoot": worlds["LeftFoot"].copy()}
    held["LeftFoot"][:, :3, 3] = place(worlds, "LeftUpLeg") + (0.0, -0.8, 0.1)
    assert np.abs(place(toon_body.legs_moved(held, shift, hinge)[0], "LeftFoot") - place(held, "LeftFoot")).max() < 0.006, "a leg held up level stays"


def test_a_knee_stays_in():
    """A knee that has to bend more comes no further out than it was to be, by a turn of the leg about the line from the hip to the ankle."""
    line, ahead = np.tile((0.02, 0.0, -0.8), (6, 1)), np.array([0.0, 0.01, 0.03, 0.05, 0.07, 0.09])[:, None]
    points = np.cross((0.0, 0.0, 1.0), np.array([-np.cos(0.45), -np.sin(0.45), 0.0]))
    points = points - (points @ line[0]) * line[0] / (line[0] @ line[0])
    points /= np.linalg.norm(points)
    assert points[0] > 0.3 and points[1] < -0.8, "ahead and outwards, where the foot points"
    knee, wanted = line / 2 + ahead * points, line / 2 + 0.8 * ahead * points
    for sign in (1, -1):
        turn = toon_body.knee_kept(line, knee, wanted, np.tile((0.04 * sign, 0.0, 0.0), (6, 1)))
        after = np.einsum("nab,nb->na", toon_body.turned(toon_body.quaternions(turn)), knee)
        assert np.allclose((after * line).sum(axis=1), (knee * line).sum(axis=1)) and np.allclose(np.linalg.norm(after, axis=1), np.linalg.norm(knee, axis=1)), "about the line of the leg"
        assert np.allclose(after[-2:, 0], wanted[-2:, 0], atol=1e-4) and (after[:, 0] <= knee[:, 0] + 1e-9).all() and (after[:, 0] >= wanted[:, 0] - 1e-9).all(), f"{np.round(1000 * after[:, 0])}"
        assert np.linalg.norm(turn, axis=1).max() < toon_body.KNEE_TURN and np.linalg.norm(turn[:2], axis=1).max() < 1e-6, "not a straight leg, which has no side"
    far = np.linalg.norm(toon_body.knee_kept(line, knee, line / 2 - 0.05 * points, np.tile((0.04, 0.0, 0.0), (6, 1))), axis=1)
    assert np.allclose(far[-2:], toon_body.KNEE_TURN), "and so far at the most"


def test_the_turn_that_takes_a_hand_out():
    reach = np.array([-0.15, -0.20, -0.25])
    for out in ((0, -1, 0), (-0.6, -0.8, 0), (1, 0, 0)):
        out = np.array(out, float)
        turn = toon_body.swing(reach, out, 0.03)
        gone = toon_body.turned(np.array([[np.cos(np.linalg.norm(turn) / 2), *(np.sin(np.linalg.norm(turn) / 2) * turn / np.linalg.norm(turn))]]))[0] @ reach - reach
        assert abs(gone @ out - 0.03) < 0.004, f"it went {1000 * (gone @ out):.0f} mm of the 30"
    assert np.allclose(toon_body.swing(reach, reach / np.linalg.norm(reach), 0.03), 0), "no turn takes a hand further along its own arm"
    assert np.linalg.norm(toon_body.swing(reach, np.array([0, -1.0, 0]), 9)) <= toon_body.HAND_TURN_MOST + 1e-9


def test_a_lift_is_no_hop():
    times = np.arange(31) / 30
    step = np.where(np.arange(31) % 15 < 8, 0.0, 0.010)
    made = toon_body.slowed(step, times, 0.1)
    assert np.abs(np.diff(made)).max() <= 0.1 / 30 + 1e-12 and np.abs(made - step).max() <= 0.005, "it goes over by and by, and is never further off than half the step"
    assert abs(made[0] - made[-1]) < 1e-12, "and a loop stays one"
    gentle = 0.002 * np.sin(2 * np.pi * times)
    assert np.allclose(toon_body.slowed(gentle, times, 0.1), gentle, atol=1e-12), "what goes slowly is left as it is"


def test_a_turn_comes_in_and_goes_out():
    asked = np.zeros((30, 3))
    asked[12], asked[13] = (0, 0.2, 0), (0, 0.1, 0.1)
    turns = toon_body.eased(asked, 5, False)
    size = np.linalg.norm(turns, axis=1)
    assert np.all(size >= np.linalg.norm(asked, axis=1) - 1e-12) and size.max() < 0.2 + 1e-9, "at least what is asked, and no more than the most"
    assert np.linalg.norm(np.diff(turns, axis=0), axis=1).max() < 0.06 and np.allclose(turns[:7], 0) and np.allclose(turns[19:], 0), "no jump, and nothing far from it"
    loop = np.zeros((30, 3))
    loop[0] = loop[-1] = (0.2, 0, 0)
    assert np.allclose(toon_body.eased(loop, 5, True)[1:4], toon_body.eased(loop, 5, True)[-2:-5:-1]), "a loop goes on over its end"
    assert not toon_body.eased(np.zeros((9, 3)), 5, True).any()
    # One way out goes over into the opposite one: through nothing, and not twice as far in one step.
    asked[12:16], asked[16:20], asked[20:] = (0, 0.2, 0), (0, -0.2, 0), 0
    assert np.linalg.norm(np.diff(toon_body.eased(asked, 5, False), axis=0), axis=1).max() < 0.2


def test_a_push_is_no_jump():
    asked, most = np.zeros((60, 3)), np.full(59, 0.03)
    asked[24:30], asked[30:34] = (0.3, 0, 0), (-0.2, 0.1, 0)
    made = toon_body.calmed(asked, most, False)
    assert np.linalg.norm(np.diff(made, axis=0), axis=1).max() <= 1.03 * 0.03, "no step is longer than it may be"
    assert made[24:30, 0].max() > 0.25 and np.abs(made[:12]).max() < 0.01, "what is asked for the most is still done, and long before it nothing is"
    against = np.repeat([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)], 30, axis=0)
    assert np.linalg.norm(np.diff(toon_body.calmed(against, most, False), axis=0), axis=1).max() <= 1.021 * 0.03, "one push straight against the other: the limit holds"
    small = np.zeros((60, 3))
    small[8:14], small[40:46] = (0.08, 0, 0), (0.8, 0, 0)
    made = toon_body.calmed(small, most, False)
    assert made[8:14, 0].min() > 0.07, f"a small push is not given up for a large one long after it: {made[8:14, 0].min():.3f}"
    asked[:] = 0
    asked[:3] = asked[-3:] = (0, 0, 0.2)
    made = toon_body.calmed(asked, most, True)
    assert np.allclose(made[0], made[-1]) and made[0, 2] > 0.19 and np.linalg.norm(np.diff(made, axis=0), axis=1).max() <= 1.03 * 0.03, "a loop closes"
    slow = np.cumsum(np.full((60, 3), 0.01), axis=0)
    assert np.array_equal(toon_body.calmed(slow, most, False), slow), "what is slow enough stays as it is"
    turns, more = np.array([(0.3, 0, 0), (0, 0, 0), (0.1, 0.2, -0.3)]), np.array([(0, 0.4, 0), (0, 0, 0), (-0.2, 0, 0.1)])
    matrix = lambda turns: toon_body.turned(toon_body.quaternions(turns))
    assert np.allclose(matrix(toon_body.joined(turns, more)), matrix(more) @ matrix(turns)), "two turns, one after the other"


def test_the_way_out_keeps_its_heading():
    headings = toon_body.WAYS / np.linalg.norm(toon_body.WAYS, axis=1, keepdims=True)
    front, back, side = (int((headings @ way).argmax()) for way in ((0, -1, 0), (0, 1, 0), (1, 0, 0)))
    turns = np.full((20, len(headings)), 2.0)
    turns[:, front], turns[:, back] = 0.4, 0.5
    turns[7:9, front], turns[7:9, back] = 0.5, 0.2
    assert toon_body.least_path(turns, headings) == [front] * 20, "a moment that would do better to the back does not turn it round"
    turns[10:, front], turns[10:, side] = 1.5, 0.3
    path = toon_body.least_path(turns, headings)
    assert path[:8] == [front] * 8 and path[-8:] == [side] * 8, "where another heading does better for long it goes over"


def patch(wide, sunk):
    """A piece of a back with a slit across it, 1 mm high and twice `wide` long, whose upper edge has sunk by so much: (points, faces)."""
    points = [(-wide, 0, 0), (wide, 0, 0), (0, -sunk, 0.0005), (0, 0, -0.0005)] + [(x * 2 * wide, 0, z * 0.015) for z in (1, -1) for x in (-1, 0, 1)]
    faces = [(0, 2, 5), (2, 1, 5), (0, 5, 4), (1, 6, 5), (0, 8, 3), (3, 8, 1), (0, 7, 8), (1, 8, 9), (0, 4, 7), (1, 9, 6)]
    return np.array(points, float), np.array(faces)


def test_a_slit():
    points, faces = patch(0.008, 0.002)
    (one, other, spot), = toon_body.slits(points, faces)
    assert {one, other} == {2, 3} and np.allclose(spot, points[3]), "its edges meet where the skin about them goes through: the one that sank comes out"
    assert not toon_body.slits(*patch(0.008, 0.006)) and not toon_body.slits(*patch(0.002, 0.002)), "a hole is not a slit"
    whole = np.where(faces == 3, 2, faces)
    assert not toon_body.slits(points, whole), "and skin that is whole has none"


def test_a_hem_stays_over_the_shoe():
    """A leg of trousers about a straight shin, and in it a shoe that stands further out in front, and goes on under the hem. The cloth gets
    narrower: the shoe keeps the room it had, and nothing else moves."""
    around, rows = 40, 41
    level, turn = (grid.ravel() for grid in np.meshgrid(np.linspace(0, 0.40, rows), np.linspace(0, 2 * np.pi, around, endpoint=False), indexing="ij"))
    tube = lambda radius: np.stack([radius * np.sin(turn), -radius * np.cos(turn), -level], axis=1)
    here = np.arange((rows - 1) * around)
    beside = here // around * around + (here + 1) % around
    faces = np.concatenate([np.stack([here, beside, here + around], axis=1), np.stack([beside, beside + around, here + around], axis=1)])
    shin, ahead = (np.zeros(3), np.array([0.0, 0.0, -1.0])), toon_body.bump(np.minimum(turn, 2 * np.pi - turn) / 0.8)
    assert np.allclose(toon_body.first_met(np.array([(0, 0, -0.2)] * 2), np.array([(0, -1.0, 0), (0, 0, 1.0)]), tube(0.045)[faces]), (0.045, np.inf))
    shoe = tube(0.030 + 0.012 * ahead)[level > 0.36] + (0, 0, -0.02)
    under = shoe[:, 2] < -0.395
    had = toon_body.hem_room(tube(0.047), faces, shoe, shin)
    assert np.isinf(had[under]).all() and np.isfinite(had[~under]).all() and abs(had[~under].min() - 0.005) < 2e-4, "under the hem no cloth is in front"
    for narrow, room in ((0.044, 0.005), (0.040, 0.005), (0.047, 0.005)):
        step = toon_body.hem_push(tube(narrow), faces, shoe, had, shin)
        assert abs(toon_body.hem_room(tube(narrow) + step, faces, shoe, shin)[~under].min() - room) < 6e-4, "it has the room it had"
        assert not step[level < 0.33].any() and not step[np.cos(turn) < -0.5].any() and np.allclose(step[:, 2], 0), "the cloth further up and behind stays"
    assert not toon_body.hem_push(tube(0.044), faces, shoe[under], had[under], shin).any(), "what stands under the hem asks for nothing"


def test_the_web_of_a_thumb():
    """A sheet of skin, the thumb to one side, the palm to the other: the weights are evened where both pull, and nowhere else, and there it is
    filled, out of the back of the hand and a little forth, on that side of it only."""
    at = np.linspace(-0.05, 0.05, 101)
    points, thumb = np.stack([at, 0 * at, 0 * at], axis=1), toon_body.smooth((at + 0.002) / 0.004)
    weight = toon_body.web_weight(points, thumb, 1 - thumb)
    assert weight[50] == 1 and not weight[np.abs(at) > toon_body.WEB_M + 0.003].any() and np.abs(np.diff(weight)).max() < 0.1
    assert not toon_body.web_weight(points, thumb, 0 * thumb).any(), "a thumb that shares nothing with the palm is left alone"
    up, along = np.array([0, 0, 1.0]), np.array([0, 0.09, 0])
    filled = toon_body.web_filled(points, np.tile(up, (len(points), 1)), thumb, 1 - thumb, along, up)
    assert np.allclose(filled[50], toon_body.WEB_OUT * (0.09 * up + toon_body.WEB_FORTH * along)) and np.abs(np.diff(filled, axis=0)).max() < 0.001
    assert not filled[np.abs(at) > toon_body.WEB_NEAR * 0.09 + 0.003].any() and not toon_body.web_filled(points, np.tile(-up, (len(points), 1)), thumb, 1 - thumb, along, up).any()
    assert not toon_body.web_filled(points, np.tile(up, (len(points), 1)), thumb, 0 * thumb, along, up).any()
    kept = toon_body.four_most(np.array([[0.3, 0.3, 0.2, 0.1, 0.08, 0.0], [0.9, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(kept.sum(axis=1), (0.98, 0.9)) and (kept[0] > 0).sum() == 4 and np.allclose(kept[1], (0.9, 0, 0, 0, 0, 0))


def test_a_hand_leaves_the_body_one_way():
    """Fingers that go in at the front of a chest and are nearly out at the back: they come out where they went in."""
    from mathutils.bvhtree import BVHTree

    points, _, faces = toon_small.box((-0.15, -0.10, 1.0), (0.15, 0.10, 1.4), 0)
    corners = points[faces].reshape(-1, 3)
    middle = np.array([0, 0, 1.2])
    ground = {"Spine2": (BVHTree.FromPolygons(corners.tolist(), np.arange(len(corners)).reshape(-1, 3).tolist()), (corners @ toon_body.WAYS.T).max(axis=0), middle, np.linalg.norm(corners - middle, axis=1).max())}
    finger = np.linspace((0.06, -0.16, 1.2), (0.0, 0.06, 1.2), 14)
    hand = [("LeftHand", np.hstack([finger, np.ones((14, 1))]))]
    # It comes in from the front and goes back, a little to the side at one moment and to the other at the next.
    carried = {"Spine2": np.tile(np.eye(4), (12, 1, 1)), "LeftHand": np.tile(np.eye(4), (12, 1, 1))}
    carried["LeftHand"][:, 1, 3] = -0.4 * np.abs(np.arange(12) - 5.5).clip(1.5, None) / 5.5 + 0.11
    carried["LeftHand"][:, 0, 3] = 0.01 * (-1) ** np.arange(12)
    places, depth, piece = toon_body.how_deep(carried, hand, ground)
    inside = np.flatnonzero(depth.max(axis=1) > 0)
    assert 3 < len(inside) < 10 and abs(depth.max() - 0.10) < 0.03 and set(piece[depth > 0]) == {0}, depth.max(axis=1).round(3)
    shoulder = np.tile((0.2, 0.0, 1.35), (12, 1))
    start, way, far = toon_body.ways_out(places, depth, piece, carried, ground, shoulder)
    assert np.flatnonzero(far).tolist() == inside.tolist() and np.ptp(way[inside], axis=0).max() < 1e-12, "one heading, at the moments the hand is inside"
    assert way[inside[0], 1] < -0.5, f"to the front, and not {way[inside[0]].round(2)}"
    near_start, near_way, near_far = toon_body.nearest_out(places, depth, piece, carried, ground, shoulder)
    assert np.allclose(near_far, depth.max(axis=1)) and np.allclose(np.abs(near_way[inside]).max(axis=1), 1), "the nearest skin is square over the deepest point"
    assert not near_far[far == 0].any() and np.allclose(near_start[inside], places[inside, depth[inside].argmax(axis=1)]), "from that point, at the moments the hand is inside"
    for _ in range(3):
        for k in np.flatnonzero(far):
            turn = toon_body.swing(start[k] - shoulder[k], way[k], far[k] + toon_body.HAND_OVER_M)
            angle, about = np.linalg.norm(turn), np.eye(4)
            about[:3, :3] = toon_body.turned(np.array([[np.cos(angle / 2), *(np.sin(angle / 2) * turn / angle)]]))[0]
            about[:3, 3] = shoulder[k] - about[:3, :3] @ shoulder[k]
            carried["LeftHand"][k] = about @ carried["LeftHand"][k]
        places, depth, piece = toon_body.how_deep(carried, hand, ground)
        start, way, far = toon_body.ways_out(places, depth, piece, carried, ground, shoulder)
    assert not depth.any(), f"turned that way it is still inside by {1000 * depth.max():.0f} mm"
    away = {**carried, "LeftHand": carried["LeftHand"] - np.pad([[9.0]], ((0, 3), (3, 0)))}
    assert 0 < toon_body.how_near(carried, hand, ground) < 0.03 and toon_body.how_near(away, hand, ground) == 0.10, "how near it is to the skin, and no further than it is looked for"


# ---- the shape of a build, on tables made up here: ovals and plain barrels

def oval(across, deep, count=24):
    """How far an oval is from its middle, by way: from the front all the way round, so many thousandths half across and half deep."""
    ways = np.arange(count) * 2 * np.pi / count
    return across * deep / np.hypot(deep * np.sin(ways), across * np.cos(ways))


# Who stands for all of these: 1.6 m tall, by thousandths of that from the middle between the hips (across, to the back, up).
BARREL_JOINTS = {"Spine": (0, 0, 40), "Spine1": (0, 0, 90), "Spine2": (0, 0, 150), "Neck": (0, 0, 280), "Head": (0, 0, 320), "Shoulder": (15, 0, 240), "Arm": (80, 0, 240), "ForeArm": (110, 0, 80),
                 "Hand": (130, -20, -60), "UpLeg": (45, 0, 0), "Leg": (50, 0, -240), "Foot": (55, 10, -470), "floor": (0, 0, -520)}


def barrel(across=70, deep=50, arm=20, leg=36, neck=26):
    """The table of a build that is a barrel with round limbs and a round neck."""
    levels, slim = np.array([-0.2, *np.arange(-0.1, 1.31, 0.1)]), lambda level: toon_body.smooth((level - 0.75) / 0.3)
    sizes = [((1 - slim(level)) * across + slim(level) * neck, (1 - slim(level)) * deep + slim(level) * neck) for level in levels]
    at = lambda level: [np.interp(level, levels, [size[axis] for size in sizes]) for axis in (0, 1)]
    return {"joints": BARREL_JOINTS, "heads": 6.5, "head": (-30, 160, 5), "armpit": 0.7,
            "trunk": [(level, 0, *at(level)) for level in toon_body.SHAPE_TRUNK], "leg": [(level, 0, 0, leg, leg) for level in toon_body.SHAPE_LEG], "arm": [(level, 0, 0, arm, arm) for level in toon_body.SHAPE_ARM],
            "outline": [(level, 0, *oval(*size)[:13]) for level, size in zip(levels, sizes)],
            "shoulder": [(share, *oval(*(2 * [arm * np.sqrt(max(1 - min(share / 0.2, 0) ** 2, 0.01))]))) for share in np.arange(-0.2, 0.41, 0.1)]}


def barrel_places(lift=0.0):
    """The joints of that table in metres, somebody standing on the floor."""
    out = {name: np.array(place, float) * 0.0016 + (0, 0, 0.832 + lift) for name, place in BARREL_JOINTS.items() if name in ("Spine", "Spine1", "Spine2", "Neck", "Head")}
    for name in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot"):
        for side, sign in (("Left", 1), ("Right", -1)):
            out[side + name] = np.array(BARREL_JOINTS[name], float) * 0.0016 * (sign, 1, 1) + (0, 0, 0.832 + lift)
    return {"Hips": np.array([0, 0, 0.85 + lift]), **out}


def edges_of(faces):
    pairs = np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]]), axis=1)
    return np.unique(pairs, axis=0)


def test_a_head_is_as_large_as_its_eyes_say():
    """In a figure that many heads tall the eyes are as far apart, by its stature, as they were told to be, whatever size they came in."""
    for size in (1.0, 1.7):
        unit, head = 0.08 * size, 0.24 * size
        heads = toon_body.heads_by_eyes(unit, head, 54.0)
        stature = heads * head * 1.3
        assert abs(1000 * unit * 1.3 / stature - 54) < 1e-9 and abs(heads - toon_body.heads_by_eyes(0.08, 0.24, 54.0)) < 1e-9


def test_the_lining_of_the_mouth_stays_under_the_skin():
    """A bag that comes out of a slim neck on both sides goes in under it, straight and as far as told; what lies deep enough stays, as does its front at the lips, and the skin always does."""
    def tube(half, deep, middle, heights, count=48):
        turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
        points = np.array([(half * np.sin(t), middle - deep * np.cos(t), z) for z in heights for t in turn])
        rows = [(k * count + n, k * count + (n + 1) % count, (k + 1) * count + (n + 1) % count, (k + 1) * count + n) for k in range(len(heights) - 1) for n in range(count)]
        return points, np.array([some for a, b, c, d in rows for some in ((a, b, c), (a, c, d))])
    skin, skin_faces = tube(0.50, 0.80, 0.40, np.linspace(-2, 0, 41))
    # As wide as the neck and a little more at its sides, its front near that of the neck, its back well inside of it.
    bag, bag_faces = tube(0.53, 0.70, 0.35, np.linspace(-1.5, -0.5, 21))
    points, faces = np.concatenate([skin, bag, bag[:3]]), np.concatenate([skin_faces, bag_faces + len(skin)])
    lining, place = np.arange(len(points)) >= len(skin), np.concatenate([np.arange(len(skin) + len(bag)), len(skin) + np.arange(3)])
    normal = np.cross(points[faces[0, 1]] - points[faces[0, 0]], points[faces[0, 2]] - points[faces[0, 0]])
    if normal @ (points[faces[0, 0]] - (0, 0.4, points[faces[0, 0], 2])) < 0:
        faces = faces[:, ::-1]
    unit = 0.08
    step = toon_body.lining_under(unit * points, faces, lining, place, unit) / unit
    deep = lambda some: toon_body.deep_under(points, faces[~lining[faces].any(axis=1)], some)[0]
    behind = points[:, 1] - points[lining, 1].min()
    back = lining & (behind > toon_body.LINING_FROM[1])
    assert deep(points[back]).min() < -0.02 and deep((points + step)[back]).min() > toon_body.LINING_UNDER - 0.005, deep((points + step)[back]).min()
    assert not step[~lining].any() and not step[behind < toon_body.LINING_FROM[0]].any() and np.abs(step).max() <= toon_body.LINING_MOST
    enough = np.flatnonzero(back)[deep(points[back]) > toon_body.LINING_UNDER + 0.01]
    assert len(enough) > 20 and not step[enough].any() and np.array_equal(step[len(skin):len(skin) + 3], step[-3:])
    # A spot straight over the middle of a triangle, one beside an edge of the skin, and one inside of it.
    flat, one = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], float), np.array([[0, 1, 2]])
    far, way = toon_body.deep_under(flat, one, np.array([(0.2, 0.2, 0.3), (0.2, 0.2, -0.1)]))
    assert np.allclose(far, (-0.3, 0.1)) and np.allclose(way, (0, 0, 1))


def test_a_fold_on_the_shoulders_is_opened():
    """A sheet over a ridge, one strip of which has been pushed over the next: the places under it are found, and after it no place lies under another, the sheet runs on and the rest has not moved."""
    wide, long = 41, 25
    across, down = np.meshgrid(np.linspace(-1, 1, wide), np.linspace(-0.6, 0.6, long), indexing="ij")
    flat = np.stack([across, down, -0.5 * across ** 2], axis=2).reshape(-1, 3)
    at = np.arange(wide * long).reshape(wide, long)
    a, b, c, d = (part.ravel() for part in (at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]))
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    edges = np.unique(np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]]), axis=1), axis=0)
    zone = np.zeros((wide, long), bool)
    zone[5:-5, 4:-4] = True
    zone, folded = zone.ravel(), flat.copy()
    strip = np.exp(-((flat[:, 0] - 0.05) / 0.09) ** 2) * toon_body.smooth((0.4 - np.abs(flat[:, 1])) / 0.2)
    folded += strip[:, None] * (0.34, 0, 0.16)
    assert not toon_body.covered(flat, faces, np.flatnonzero(zone), 0.4).any()
    assert toon_body.covered(folded, faces, np.flatnonzero(zone), 0.4).sum() > 10
    out = toon_body.unfolded(folded, faces, edges, zone, zone, 0.4)
    assert not toon_body.covered(out, faces, np.flatnonzero(zone), 0.4).any() and not toon_body.creased(out, faces).any()
    still = strip < 1e-6
    assert (still & zone).sum() > 100 and np.isclose(out[~zone], flat[~zone]).all(), "what is not in the zone stays"
    assert np.abs(out - flat).max() < 0.12, np.abs(out - flat).max()
    assert toon_body.unfolded(flat, faces, edges, zone, zone, 0.4) is flat, "a skin without folds is left alone"


def test_a_neck_is_as_long_as_told_whatever_the_chin():
    """With the share that `neck_share` gives the joint of the head stands as far over that of the neck as told, in a head as big as told, also when the face is short and the chin high up."""
    for chin in (-0.09, -0.05, -0.01):
        stature, above, root, neck, heads, far = 1.70, 0.17, 0.11, 0.13 + chin, 7.5, 0.040
        head = above - chin
        share = toon_body.neck_share(stature, head, above, chin, neck, heads, root, far)
        times, lift = toon_body.head_times(stature, head, above, chin, neck, heads, share)
        tall = stature + lift + above * (times - 1)
        # The joint of the head stood `neck - chin` over the shoulders, and goes up by the lift.
        assert np.isclose((neck - chin + lift - root) / tall, far) and np.isclose(tall / (head * times), heads), ((neck - chin + lift - root) / tall, tall / (head * times))


def ridge(high, unit=0.0016, deep=70):
    """A hose from one side to the other, whose uppermost skin is `high(how far beside the middle)` thousandths high and which is `deep` of them thick: points, faces, both by a map of rows."""
    across, round_it = np.linspace(-130, 130, 105), np.linspace(0, 2 * np.pi, 24, endpoint=False)
    top = np.array([high(abs(x)) for x in across])
    points = np.stack([np.repeat(across, 24), 30 * np.cos(np.tile(round_it, 105)), np.repeat(top - deep / 2, 24) + deep / 2 * np.sin(np.tile(round_it, 105))], axis=1) * unit
    corner = lambda row, col: row * 24 + col % 24
    faces = np.array([face for row in range(104) for col in range(24) for face in (
        (corner(row, col), corner(row + 1, col), corner(row + 1, col + 1)), (corner(row, col), corner(row + 1, col + 1), corner(row, col + 1)))])
    return points, faces


def test_the_line_of_the_shoulders():
    """The uppermost skin goes to the heights that were measured, on both sides alike; what lies deep under it, what is further out or in than the measures go, and the head stay."""
    unit = 0.0016
    points, faces = ridge(lambda far: 300 - 0.5 * far)
    head = (np.abs(points[:, 0]) < 16 * unit).astype(float)
    wanted = [(far, 300 - 0.5 * far + 7 * np.sin(np.pi * (far - 30) / 70)) for far in range(30, 101, 5)]
    shifted, hips = points + (0.02, 0, 0.8), 0.8
    out = toon_body.on_line(shifted, faces, head, 0.02, hips, unit, wanted)
    far, up, went = (out[:, 0] - 0.02) / unit, (out[:, 2] - hips) / unit, (out - shifted)[:, 2] / unit
    rows = up.reshape(105, 24).max(axis=1)
    for beside, high in wanted:
        for side in (1, -1):
            assert abs(np.interp(side * beside, far[::24], rows) - high) < 0.8, f"{side * beside} beside the middle: {np.interp(side * beside, far[::24], rows):.1f}, measured {high:.1f}"
    assert np.allclose(out[:, :2], shifted[:, :2]) and np.allclose(went.reshape(105, 24), went.reshape(105, 24)[::-1], atol=1e-6)
    deep = np.interp(np.abs(far), np.arange(131), 300 - 0.5 * np.arange(131)) - (shifted[:, 2] - hips) / unit
    assert np.abs(went[deep > 62]).max() < 0.8 and np.abs(went[(np.abs(far) > 110) | (np.abs(far) < 21) | (head > 0.5)]).max() < 1e-9
    again = toon_body.on_line(out, faces, head, 0.02, hips, unit, wanted)
    assert np.abs(again - out).max() / unit < 0.5, "a line that is there stays"


def test_an_outline_goes_through_its_rows():
    levels = np.arange(0, 1.01, 0.1)
    across = lambda level: 60 + 12 * np.sin(4 * level)
    sheet = toon_body.Outline(levels, [oval(across(level), 40) for level in levels])
    ways = np.linspace(-np.pi, 3 * np.pi, 333)
    for level in (0.0, 0.3, 0.444, 0.87):
        true = across(level) * 40 / np.hypot(40 * np.sin(ways), across(level) * np.cos(ways))
        assert np.abs(sheet(np.full(333, level), ways) - true).max() < 0.012 * true.max(), f"at {level} it is {np.abs(sheet(np.full(333, level), ways) - true).max():.2f} off an oval"
    assert np.allclose(sheet(np.full(333, 5.0), ways), sheet(np.full(333, 1.0), ways), rtol=1e-3), "past its last row it goes on as that is"
    # The arm further down is an oval beside its bone, given by its box.
    radii = toon_body.round_the_bone([(6, -4, 20, 14)], ways)[0]
    assert np.allclose(((radii * np.cos(ways) + 6) / 20) ** 2 + ((radii * np.sin(ways) + 4) / 14) ** 2, 1), "every way round it ends on that oval, six inwards and four to the front of the bone"


def test_two_surfaces_meet_softly():
    """Two walls at a right angle, the inside where both are less than nothing: far from the corner nothing changes, in it there is a hollow."""
    x = np.linspace(-1, 1, 201)
    points = np.stack([np.where(x < 0, 0, x), np.where(x < 0, -x, 0)], axis=1)
    wall = lambda way: (points @ way, np.tile([*way, 0.0], (201, 1)))
    # The air is where one of them is over nothing, as between a side and an arm.
    far, way = toon_body.met(*wall(np.array([1.0, 0])), *wall(np.array([0, 1.0])), 0.2)
    assert np.allclose(far[np.abs(x) > 0.25], 0, atol=1e-9) and -0.06 < far[100] < -0.04, f"{far[100]:.3f} in the corner"
    assert np.allclose(np.linalg.norm(way, axis=1), 1) and np.allclose(way[100], (np.sqrt(0.5), np.sqrt(0.5), 0)), "and out of the corner it goes slantwise"
    same = toon_body.met(*wall(np.array([1.0, 0])), *wall(np.array([1.0, 0])), 0.2)[0]
    assert np.abs(same - points[:, 0]).max() < 0.002, "where both run the same way there is no hollow to fill"


def test_a_barrel_knows_how_far_off_a_place_is():
    joints, unit = barrel_places(), 0.0016
    form = toon_body.Form(barrel(), joints, unit)
    ways, heights = np.meshgrid(np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(0.9, 1.05, 7))
    ways, heights = ways.ravel(), heights.ravel()
    skin = np.stack([70 * np.sin(ways), -50 * np.cos(ways), 0 * ways], axis=1) * unit + np.stack([0 * ways, 0 * ways, heights], axis=1)
    out = np.stack([np.sin(ways) / 70, -np.cos(ways) / 50, 0 * ways], axis=1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    for far in (-0.006, 0.0, 0.01):
        found, way = toon_body.way_off(form.on_trunk, skin + far * out, unit / 2)
        assert np.abs(found - far).max() < 0.0012, f"{1000 * far:.0f} mm off it is told {1000 * found.min():.1f} to {1000 * found.max():.1f}"
        assert (way * out).sum(axis=1).min() > 0.98, "and the way out is straight"
    # An arm goes with its own, and on the other side it is the same.
    start, axes, long = form.arm["Left"]
    beside = start + 0.4 * long * axes[2] - 0.05 * axes[0]
    left, right = (form.on_arm(place[None], np.array([side]))[0] for place, side in ((beside, True), (beside * (-1, 1, 1), False)))
    assert abs(left - (0.05 - 20 * unit)) < 1e-3 and abs(left - right) < 1e-9, f"{1000 * left:.1f} and {1000 * right:.1f} mm"


def test_a_crumpled_skin_is_laid_on_the_outlines():
    joints, unit, chance = barrel_places(), 0.0016, np.random.default_rng(3)
    form = toon_body.Form(barrel(), joints, unit)
    points, faces = tube([(0, 0, height) for height in np.linspace(0.70, 1.45, 40)], [0.26, 0.14], [0.20, 0.12], rows=80, around=40)
    crumpled = points + chance.normal(size=points.shape) * 0.004
    edges, ends = edges_of(faces), np.zeros(len(points), bool)
    ends[:40] = ends[-40:] = True
    head = toon_body.smooth((points[:, 2] - 1.29) / 0.06)
    laid = toon_body.skin_laid(form, crumpled, faces, edges, ends, np.zeros(len(points)), head)
    free = (form.level(laid[:, 2]) > 0.05) & (head < 0.3)
    # Trunk and arms are one form there.
    off = form.off(laid, np.zeros(len(points)), laid[:, 0] > 0)[0] / unit
    assert free.sum() > 1200 and np.abs(off[free]).max() < 0.5, f"{np.abs(off[free]).max():.2f} thousandths off the outline"
    assert np.allclose(laid[points[:, 2] > 1.40], crumpled[points[:, 2] > 1.40]) and np.allclose(laid[form.level(crumpled[:, 2]) < -0.12], crumpled[form.level(crumpled[:, 2]) < -0.12]), "what belongs to the head and to the legs stays"
    low = free & (form.level(laid[:, 2]) < 0.6)
    inner = low[edges].all(axis=1)
    long = lambda some: np.linalg.norm(some[edges[inner, 0]] - some[edges[inner, 1]], axis=1)
    assert np.std(long(laid)) / long(laid).mean() < np.std(long(crumpled)) / long(crumpled).mean(), "and it is spread more evenly over it"
    assert not (toon_body.creased(laid, faces) & low).any(), "no triangle is thin or turned back"


def test_what_is_set_anew():
    """A sheet with a crumpled piece in the middle: set anew, it is as smooth as if nothing had been there, and nothing else moves."""
    side = np.linspace(-1, 1, 21)
    x, y = (grid.ravel() for grid in np.meshgrid(side, side))
    sheet, chance = np.stack([x, y, 0.2 * x * x - 0.1 * x * y], axis=1), np.random.default_rng(4)
    one = np.arange(400).reshape(20, 20) + np.arange(20)[:, None]
    faces = np.concatenate([np.stack([one, one + 1, one + 22], axis=2).reshape(-1, 3), np.stack([one, one + 22, one + 21], axis=2).reshape(-1, 3)])
    inside = np.hypot(x, y) < 0.45
    crumpled = sheet + inside[:, None] * chance.normal(size=sheet.shape) * 0.1
    assert toon_body.creased(crumpled, faces)[inside].any() and not toon_body.creased(sheet, faces).any(), "what is thin or folded back is found"
    new = toon_body.set_anew(crumpled, edges_of(faces), inside)
    assert np.allclose(new[~inside], crumpled[~inside]) and np.abs(new - sheet).max() < 0.02, f"{np.abs(new - sheet).max():.3f} off"
    assert toon_body.grown(inside, edges_of(faces), 1).sum() > inside.sum(), "a ring more"
    # A knot of tiny triangles, as at a nipple, and the skin round it.
    knotted = sheet * np.where(inside, 0.08, 1)[:, None]
    found = toon_body.knots(knotted, edges_of(faces), 0.03)
    assert found[np.hypot(x, y) < 0.35].all() and not found[np.hypot(x, y) > 0.8].any()


def leg_rings(points, faces, joints, side):
    """The mean radius of a leg (metres) by how far down from the hip it is cut square to its bone, each centimetre where that goes all the way round: (n x 2)."""
    found, before = [], 0.0
    for start, end in (("UpLeg", "Leg"), ("Leg", "Foot")):
        start, end = joints[side + start], joints[side + end]
        long = np.linalg.norm(end - start)
        down = (end - start) / long
        out = np.array([1.0, 0, 0]) - down * down[0]
        out /= np.linalg.norm(out)
        corners = ((points - start) @ np.stack([out, np.cross(down, out), down]).T)[faces]
        for at in np.arange(0.005, long, 0.01):
            cut = toon_body.section(corners, at)
            if len(cut) < 12 or not toon_body.goes_round(cut, 1.05):
                continue
            way = cut - (cut.min(axis=0) + cut.max(axis=0)) / 2
            ways = np.arctan2(way[:, 1], way[:, 0])
            order = np.argsort(ways)
            found.append((before + at, np.interp(np.arange(72) * np.pi / 36 - np.pi, ways[order], np.linalg.norm(way, axis=1)[order], period=2 * np.pi).mean()))
        before += long
    return np.array(found)


def steepest(rings):
    """By how much of itself that radius changes at the most in a centimetre, over two of them."""
    pairs = [(one, other) for one in rings for other in rings if 0.015 < other[0] - one[0] < 0.025]
    return max(abs(np.log(other[1] / one[1])) / (100 * (other[0] - one[0])) for one, other in pairs)


def ledge(points, faces, joints, side):
    """How deep (metres) the outline of a hip lies under the tightest line round it, from over the joint down to the middle of the thigh, seen from the side and from
    both quarters beside it: where trunk and thigh are each drawn by themselves and meet in a step, that is what the eye sees."""
    hip, knee, most = joints[side + "UpLeg"], joints[side + "Leg"], 0.0
    middle, sign = (joints["LeftUpLeg"][0] + joints["RightUpLeg"][0]) / 2, 1.0 if side == "Left" else -1.0
    heights = hip[2] + (hip[2] - knee[2]) * np.linspace(-0.5, 0.1, 41)
    cuts = [cut[sign * (cut[:, 0] - middle) > 0] for cut in (toon_body.section(points[faces], height) for height in heights)]
    for way in np.radians((-50, -25, 0, 25, 50)):
        out = np.array([(height, ((cut - hip[:2]) @ (sign * np.cos(way), np.sin(way))).max()) for height, cut in zip(heights, cuts) if len(cut)])
        if len(out) < 25:
            continue
        line = []
        for place in out:
            while len(line) > 1 and np.cross(line[-1] - line[-2], place - line[-2]) >= 0:
                line.pop()
            line.append(place)
        line = np.array(line)
        most = max(most, (np.interp(out[:, 0], line[:, 0], line[:, 1]) - out[:, 1]).max())
    return most


def test_a_ledge_at_the_hip_is_seen():
    joints = barrel_places()
    hip, knee = joints["LeftUpLeg"], joints["LeftLeg"]
    heights = np.linspace(1.0, 0.0, 51)
    for step, seen in ((0.0, 0.0), (0.008, 0.004)):
        # An even thigh, and one that is as much thicker from a hand's breadth under the joint on.
        wide = 0.20 - 0.08 * (1 - heights) + 2 * step * toon_body.smooth((0.80 - heights) / 0.05)
        points, faces = tube([knee, hip + (0, 0, 0.08)], wide[::-1], wide[::-1], rows=90, around=40)
        found = ledge(points, faces, joints, "Left")
        assert seen <= found < seen + 0.003, f"a step of {1000 * step:.0f} mm is seen as {1000 * found:.1f}"


def test_the_legs_are_set_before_the_drawing():
    above = {"Hips": None, "Spine": "Hips", **{side + part: "Hips" if part == "UpLeg" else side + up for side in toon_body.SIDES for part, up in (("UpLeg", ""), ("Leg", "UpLeg"), ("Foot", "Leg"), ("ToeBase", "Foot"))}}
    places = {"Hips": (0, 0, 1.0), "Spine": (0, 0, 1.1)}
    for side, sign in zip(toon_body.SIDES, (1, -1)):
        places.update({side + "UpLeg": (0.08 * sign, 0, 0.95), side + "Leg": (0.12 * sign, -0.02, 0.5), side + "Foot": (0.16 * sign, 0.01, 0.08), side + "ToeBase": (0.19 * sign, -0.1, 0.02)})
    places = {name: np.array(place, float) for name, place in places.items()}
    round_ = lambda angle: np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    turns = {name: round_(0.1 * number) for number, name in enumerate(places)}
    for aside in (0.0, -0.05, 0.1):
        turn, there = toon_body.legs_set(turns, places, above, aside)
        for side, sign in zip(toon_body.SIDES, (1, -1)):
            way = there[side + "Foot"] - there[side + "UpLeg"]
            assert np.isclose(sign * way[0] / -way[2], aside), "the ankle comes where the build has it"
            for part, up in (("Leg", "UpLeg"), ("Foot", "Leg"), ("ToeBase", "Foot")):
                assert np.isclose(np.linalg.norm(there[side + part] - there[side + up]), np.linalg.norm(places[side + part] - places[side + up])), "no bone gets longer"
            assert np.allclose(turn[side + "Foot"], turns[side + "Foot"]) and np.allclose(there[side + "ToeBase"] - there[side + "Foot"], places[side + "ToeBase"] - places[side + "Foot"]), "a sole stays flat"
            assert np.allclose(turn[side + "Leg"] @ turns[side + "Leg"].T, turn[side + "UpLeg"] @ turns[side + "UpLeg"].T), "a leg turns as one"
        assert all(np.array_equal(there[name], places[name]) and np.array_equal(turn[name], turns[name]) for name in ("Hips", "Spine", "LeftUpLeg")[:2]), "and nothing over the hips moves"
        again = toon_body.legs_set(turn, there, above, aside)[1]
        assert all(np.allclose(again[name], there[name]) for name in places)


def in_wide_shorts(joints):
    """`made_of_tubes` with loose shorts to over the knee: the skin under them is gone, but for a hand's breadth over the hem and a strip further up."""
    skin, _, pearl = made_of_tubes(joints)
    legs = skin.follows["LeftUpLeg"] + skin.follows["RightUpLeg"] > 0.5
    height, knee, hip = skin.points[:, 2], joints["LeftLeg"][2], joints["LeftUpLeg"][2]
    strip = skin.points[:, 1] > 0.6 * skin.points[legs, 1].max()
    gone = (legs & (height > knee + 0.3 * (hip - knee)) & ~(strip & (height < knee + 0.6 * (hip - knee)))) | (~legs & (height < hip + 0.1) & (skin.follows["LeftArm"] + skin.follows["RightArm"] < 0.5))
    skin.faces = skin.faces[~gone[skin.faces].any(axis=1)]
    parts, start, names = [], 0, list(skin.follows)
    whose = []
    for side in toon_body.SIDES:
        points, faces = tube([joints[side + "UpLeg"] + (0, 0, 0.12), joints[side + "UpLeg"] * 0.12 + joints[side + "Leg"] * 0.88], [0.30], [0.30], rows=40, around=36)
        parts.append((points, faces + start))
        start += len(points)
        whose += [side + "UpLeg"] * len(points)
    whose = np.array(whose)
    shorts = types.SimpleNamespace(points=np.concatenate([points for points, _ in parts]), faces=np.concatenate([faces for _, faces in parts]), kind="bottom", follows={name: (whose == name).astype(float) for name in names})
    return [skin, shorts, pearl]


def test_skin_under_wide_shorts_is_no_bottle():
    """Where a leg goes on under wide shorts it is as thick as the table has it, and not drawn in by as much as they are: they end somewhere else once
    others are cut."""
    joints, unit, table = barrel_places(), 0.0016, barrel()
    pieces = in_wide_shorts(joints)
    drawn, places = toon_body.shaped(pieces, table, joints, 0.0, unit)
    for side in toon_body.SIDES:
        rings = leg_rings(drawn[0], pieces[0].faces[(pieces[0].follows[side + "UpLeg"][pieces[0].faces] > 0.5).all(axis=1)], places, side)
        assert rings[0, 0] < 0.30 and len(rings) > 35, f"{len(rings)} rings from {100 * rings[0, 0]:.0f} cm down"
        assert np.abs(rings[rings[:, 0] < 0.6, 1] / (36 * unit) - 1).max() < 0.05 and steepest(rings[rings[:, 0] < 0.6]) < 0.03, f"{1000 * rings[:, 1].min():.0f} to {1000 * rings[:, 1].max():.0f} mm thick, by {100 * steepest(rings):.0f} % in a centimetre"
    wide = np.ptp(drawn[1][(pieces[1].follows["LeftUpLeg"] > 0.5) & (np.abs(toon_body.Stood(drawn[1], places, {}, 0.0, 1.6).leg_level(drawn[1][:, 2]) - 0.6) < 0.05), 0])
    assert wide > 2 * 38 * unit, f"the shorts stay round it, {1000 * wide:.0f} mm wide"
    # A strip of skin alone tells nothing: it goes with what is worn over it, as does all of a leg that is hidden.
    ring, even = np.full((5, 4), np.nan), np.zeros(5)
    assert toon_body.of_the_skin(ring, np.ones((5, 4)), "own", "want", even) == ("own", "want")
    ring[1:4] = (0, 0, 30, 20)
    had, gets = toon_body.of_the_skin(ring, np.tile((2.0, 1.0, 15.0, 20.0), (5, 1)), None, None, even)
    assert np.allclose(had, (0, 0, 30, 20)) and np.allclose(gets, (2, 1, 15, 20)), "over and under what is whole it goes on by as much"


def test_the_seat_is_widened_slowly():
    """Half a level has a fold, which its depth is read by: with the skin widened by what each level lacks, the other half would stand out there."""
    levels = np.arange(0.1, 1.0, 0.05)
    ring, plain = np.tile((0.0, 0.0, 40.0, 50.0), (len(levels), 1)), np.tile((0.0, 0.0, 44.0, 55.0), (len(levels), 1))
    ring[2:4, 3] = 40
    for much, most in ((np.zeros(len(levels)), 1.33), (toon_body.smooth((0.45 - levels) / 0.15), 1.18)):
        had, gets = toon_body.of_the_skin(ring, plain, None, None, much)
        wide, deep = (gets[:, 2:] / had[:, 2:]).T
        assert abs(deep.max() / most - 1) < 0.03 and np.allclose(deep[-6:], 1.1) and np.allclose(wide, 1.1), f"up to {deep.max():.2f} times as deep"


def test_a_torn_rim_at_the_hips_goes_by_the_legs():
    """Somebody whose skin ends a little over the hip joints, under a wide skirt: up there it is as wide as the legs have it, and not by what the skirt is."""
    # A trunk as wide at the hips as the legs under it.
    joints, unit, table = barrel_places(), 0.0016, barrel(across=81, deep=40)
    skin, _, pearl = made_of_tubes(joints)
    height, hip = skin.points[:, 2], joints["LeftUpLeg"][2]
    legs = skin.follows["LeftUpLeg"] + skin.follows["RightUpLeg"] > 0.5
    # The legs go on up to over the joint, the trunk is gone.
    up = {side: tube([joints[side + "UpLeg"] + (0, 0, 0.02), joints[side + "UpLeg"] - (0, 0, 0.10)], [0.09], [0.09], rows=16, around=36) for side in toon_body.SIDES}
    skin.faces = skin.faces[~((~legs & (height < hip + 0.25) & (skin.follows["LeftArm"] + skin.follows["RightArm"] < 0.5)) | (legs & (height > hip - 0.09)))[skin.faces].any(axis=1)]
    for side, (points, faces) in up.items():
        first, some = len(skin.points), np.zeros(len(points))
        skin.points, skin.faces = np.concatenate([skin.points, points]), np.concatenate([skin.faces, faces + first])
        skin.follows = {name: np.concatenate([share, some + (name == side + "UpLeg")]) for name, share in skin.follows.items()}
    skin.place, skin.edges = np.arange(len(skin.points)), edges_of(skin.faces)
    pairs, count = np.unique(np.sort(np.concatenate([skin.faces[:, (0, 1)], skin.faces[:, (1, 2)], skin.faces[:, (2, 0)]]), axis=1), axis=0, return_counts=True)
    skin.border = np.isin(np.arange(len(skin.points)), pairs[count == 1])
    points, faces = tube([(0, 0, hip + 0.2), (0, 0, joints["LeftLeg"][2])], [0.30, 0.60], [0.26, 0.55], rows=40, around=48)
    skirt = types.SimpleNamespace(points=points, faces=faces, kind="skirt", follows={name: np.zeros(len(points)) for name in skin.follows})
    drawn, places = toon_body.shaped([skin, skirt, pearl], table, joints, 0.0, unit)
    form = toon_body.Form(table, places, unit)
    level = form.level(drawn[0][:, 2])
    for side, sign in zip(toon_body.SIDES, (1, -1)):
        mine = skin.follows[side + "UpLeg"] > 0.5
        out = [((drawn[0] - places[side + "UpLeg"])[mine & (level > low) & (level < low + 0.04)] @ (sign, 0, 0)).max() / unit for low in np.arange(-0.36, 0.03, 0.04)]
        assert np.ptp(out) < 6, f"{side}: from the thigh up to the rim it goes from {min(out):.0f} to {max(out):.0f} thousandths out from the joint"


def test_a_ring_goes_all_the_way_round():
    ways = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.stack([0.05 * np.cos(ways) + 0.3, 0.03 * np.sin(ways)], axis=1)
    assert toon_body.goes_round(ring, 1.05) and not toon_body.goes_round(ring[:14], 1.05) and toon_body.goes_round(ring[:21], 1.05), "a slit is nothing, half a ring is a strip"


def test_a_sheet_is_faired():
    """A ledge goes, a hill stays, and so does all that is held."""
    x, y = (values.ravel() for values in np.meshgrid(np.arange(61) * 0.01, np.arange(41) * 0.01, indexing="ij"))
    at = np.arange(61 * 41).reshape(61, 41)
    edges = np.concatenate([np.stack([at[:-1].ravel(), at[1:].ravel()], axis=1), np.stack([at[:, :-1].ravel(), at[:, 1:].ravel()], axis=1)])
    hill, ledge = 0.02 * np.sin(2 * np.pi * x / 0.4), 0.006 * np.exp(-((x - 0.3) / 0.012) ** 2)
    # An open edge is held, as in a skin.
    free = toon_body.smooth((x - 0.08) / 0.08) * toon_body.smooth((0.52 - x) / 0.08) * (np.abs(y - 0.2) < 0.195)
    out = toon_body.faired(np.stack([x, y, hill + ledge], axis=1), edges, free, 0.10)
    middle = np.abs(y - 0.2) < 0.1
    assert np.abs(out[middle, 2] - hill[middle]).max() < ledge.max() / 2, f"{1000 * np.abs(out[middle, 2] - hill[middle]).max():.1f} mm of a ledge of 6 are left"
    assert np.allclose(out[free <= 0.02], np.stack([x, y, hill + ledge], axis=1)[free <= 0.02]) and np.linalg.norm(out[middle, :2] - np.stack([x, y], axis=1)[middle], axis=1).max() < 0.002, "nothing else moves"
    same = np.random.default_rng(1).normal(size=(9, 3))
    assert np.allclose(toon_body.faired(same, np.array([(0, 1)]), np.zeros(9), 0.1), same), "and nothing where all is held"


def test_shorts_give_way():
    """How near the legs come is no matter of the shorts over them, but of trousers it is."""
    joints, names = barrel_places(), ["LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"]

    def piece(name, radius, end):
        points, faces, whose = [], [], []
        for side in toon_body.SIDES:
            line = [joints[side + "UpLeg"], joints[side + "Leg"], joints[side + "Foot"]]
            some, corners = tube([line[0], *(line[:end + 1][1:] if end > 0 else [0.1 * line[0] + 0.9 * line[1]])], [radius], [radius], rows=30)
            faces.append(corners + sum(map(len, points)))
            points.append(some)
            whose += [names.index(side + ("UpLeg" if height > joints[side + "Leg"][2] else "Leg")) for height in some[:, 2]]
        vertices = [types.SimpleNamespace(groups=[types.SimpleNamespace(group=bone, weight=1.0)]) for bone in whose]
        return types.SimpleNamespace(name=name, places=np.concatenate(points), corners=np.concatenate(faces), whose=np.array(whose), data=types.SimpleNamespace(vertices=vertices), vertex_groups=[types.SimpleNamespace(index=at, name=bone) for at, bone in enumerate(names)])

    body = piece("Body", 0.08, 2)
    for worn, counts in ((piece("Outfit_Bottom", 0.13, 0), False), (piece("Outfit_Bottom", 0.12, 2), True)):
        scene = types.SimpleNamespace(joints=lambda: joints, marks=lambda: types.SimpleNamespace(stature=1.6), sex="male", body=body, garments=[worn], points=lambda obj: obj.places, triangles=lambda obj: (obj.corners,),
                                      share=lambda obj, bone: np.isin(obj.whose, [at for at, name in enumerate(names) if name == bone or name == bone.replace("Up", "")]).astype(float), rig=types.SimpleNamespace(data=types.SimpleNamespace(bones=names)))
        alone, all_, some = (sum(len(bands) for bands in found.values()) for found in (toon_body.leg_bands(types.SimpleNamespace(**{**vars(scene), "garments": []})), toon_body.leg_bands(scene), toon_body.leg_bands(scene, shorts=False)))
        assert all_ > alone and (some == all_) == counts and (some == alone) != counts, f"{worn.places[:, 2].min():.2f} m over the floor: {alone} bands of skin, {all_} with what is worn, {some} without shorts"


def test_a_pose_and_the_way_back():
    """Somebody who leans to one side stands straight as the mean of that and its mirror, and what is drawn in a pose lies, back at rest, where
    the pose brings it to that place."""
    above = {"Hips": None, "Neck": "Hips", "LeftArm": "Neck", "RightArm": "Neck"}
    joints = {"Hips": np.array([0, 0, 1.0]), "Neck": np.array([0, 0, 1.4]), "LeftArm": np.array([0.2, 0, 1.4]), "RightArm": np.array([-0.2, 0, 1.4])}
    turns = {"Hips": rotation(4, "y"), "Neck": rotation(4, "y") @ rotation(10, "x"), "LeftArm": rotation(30, "y"), "RightArm": rotation(-50, "y")}
    places = {"Hips": np.array([0.02, 0.01, 0.98])}
    for name in ("Neck", "LeftArm", "RightArm"):
        places[name] = places[above[name]] + turns[above[name]] @ (joints[name] - joints[above[name]])
    rest, even, there = toon_body.both_alike(joints, turns, places, above)
    flip = np.diag([-1.0, 1, 1])
    assert all(np.allclose(rest[name], joints[name]) for name in joints), "at rest both sides were alike already"
    assert np.allclose(even["LeftArm"], flip @ even["RightArm"] @ flip) and np.allclose(there["LeftArm"], there["RightArm"] * (-1, 1, 1)) and abs(there["Hips"][0]) < 1e-12
    # The first bone may stand beside the middle, which is that between left and right: it comes there too, and nothing else goes with it.
    shifted = {name: place + (0.005 * (name == "Hips"), 0, 0) for name, place in joints.items()}
    moved = {"Hips": places["Hips"] + (0.005, 0, 0)}
    for name in ("Neck", "LeftArm", "RightArm"):
        moved[name] = moved[above[name]] + turns[above[name]] @ (shifted[name] - shifted[above[name]])
    still, _, stood = toon_body.both_alike(shifted, turns, moved, above)
    assert all(np.allclose(still[name], joints[name]) for name in joints) and max(abs(some[name][0]) for some in (still, stood) for name in ("Hips", "Neck")) < 1e-12, "all of it about the middle between the arms"
    assert np.allclose(stood["LeftArm"], stood["RightArm"] * (-1, 1, 1))
    assert np.allclose(even["Neck"], rotation(10, "x"), atol=0.01) and np.allclose(even["LeftArm"], rotation(40, "y"), atol=0.01), "a lean goes, a nod stays, and two arms meet halfway"
    chance = np.random.default_rng(6)
    points, pulls = chance.uniform(-0.3, 0.3, (40, 3)) + (0, 0, 1.2), chance.dirichlet(np.ones(4), 40)
    names = list(above)
    stack = lambda some: np.stack([some[name] for name in names])
    back = toon_body.carried_back(points, pulls, stack(even), stack(rest), stack(there))
    again = sum(pulls[:, at, None] * ((back - rest[name]) @ even[name].T + there[name]) for at, name in enumerate(names))
    assert np.allclose(again, points)


def rotation(degrees, axis):
    """The turn about an axis, as a matrix."""
    angle, (one, other) = np.radians(degrees), {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    out = np.eye(3)
    out[one, one] = out[other, other] = np.cos(angle)
    out[one, other], out[other, one] = -np.sin(angle), np.sin(angle)
    return out


def made_of_tubes(joints, trunk=(0.20, 0.17), limb=(0.05, 0.09)):
    """The pieces of somebody who stands so (`toon_body.shaped`): a skin of a trunk with a neck, arms and legs, all of them round, a shirt over the
    trunk and a pearl on the chest."""
    line = lambda *names: [joints[name] for name in names]
    foot = lambda side: joints[side + "Foot"] * (1, 1, 0) + (0, 0, 0.02)
    parts = [("", *tube([(0, 0, 0.78), (0, 0, 1.33)], [trunk[0], trunk[0], trunk[0], 0.10], [trunk[1], trunk[1], trunk[1], 0.10], rows=70, around=40)), ("Head", *tube([(0, 0, 1.33), (0, 0, 1.58)], [0.10, 0.2, 0.2, 0.05], [0.10, 0.2, 0.2, 0.05]))]
    for side in toon_body.SIDES:
        parts += [(side + "Arm", *tube(np.array(line(side + "Arm", side + "ForeArm")), [limb[0]], [limb[0]], rows=30)), (side + "Arm", *tube(np.array(line(side + "ForeArm", side + "Hand")), [limb[0]], [limb[0]], rows=30)),
                  (side + "UpLeg", *tube(np.array(line(side + "UpLeg", side + "Leg")), [limb[1]], [limb[1]], rows=40)), (side + "UpLeg", *tube(np.array([joints[side + "Leg"], foot(side)]), [limb[1]], [limb[1]], rows=40))]
    names = ("LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg", "Head")
    start = np.cumsum([0] + [len(points) for _, points, _ in parts])
    whose = np.repeat([name for name, _, _ in parts], np.diff(start))
    faces = np.concatenate([some + first for (_, _, some), first in zip(parts, start)])
    skin = types.SimpleNamespace(points=np.concatenate([points for _, points, _ in parts]), faces=faces, kind="skin", follows={name: (whose == name).astype(float) for name in names}, place=np.arange(start[-1]), edges=edges_of(faces))
    pairs, count = np.unique(np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]]), axis=1), axis=0, return_counts=True)
    skin.border = np.isin(np.arange(start[-1]), pairs[count == 1])
    points, faces = tube([(0, 0, 0.95), (0, 0, 1.15)], [trunk[0] + 0.02], [trunk[1] + 0.02], rows=30, around=36)
    none = lambda count: {name: np.zeros(count) for name in names}
    shirt = types.SimpleNamespace(points=points, faces=faces, kind="cloth", follows=none(len(points)))
    pearl = types.SimpleNamespace(points=np.array([(0, -trunk[1] / 2 - 0.003, 1.1)]), faces=np.zeros((0, 3), int), kind="worn", follows=none(1))
    return [skin, shirt, pearl]


def test_somebody_is_drawn_to_a_build():
    """A stout one with thin limbs comes out as the build of the table: every level of trunk, legs and arms, the joints, the shirt over the skin
    with room to it, the pearl on the chest; the soles stay on the floor."""
    joints, unit, table = barrel_places(lift=0.02), 0.0016, barrel()
    joints = {name: place * (1.1 if "Arm" in name or "Shoulder" in name else 1, 1, 1) for name, place in joints.items()}
    pieces = made_of_tubes(joints)
    drawn, places = toon_body.shaped(pieces, table, joints, 0.0, unit)
    skin = pieces[0]
    seen = toon_body.Stood(drawn[0], places, skin.follows, 0.0, 1.6).read(skin.faces)
    for part, levels, free in (("trunk", toon_body.SHAPE_TRUNK, (0.1, 0.7)), ("leg", toon_body.SHAPE_LEG, (0.45, 1.6)), ("arm", toon_body.SHAPE_ARM, (0.27, 1.8))):
        some = (levels > free[0]) & (levels < free[1])
        got, want = seen[part][some, 2:], np.array(table[part])[some, -2:]
        assert np.abs(got / want - 1).max() < 0.05, f"{part}: {100 * np.abs(got / want - 1).max():.1f} % off the table at {levels[some][np.abs(got / want - 1).max(axis=1).argmax()]}"
    goes = barrel_places()
    for name in ("Neck", "Head", "LeftArm", "RightHand", "LeftUpLeg", "RightLeg"):
        assert np.abs(places[name] - goes[name]).max() < 0.004, f"{name} is {1000 * np.abs(places[name] - goes[name]).max():.0f} mm off its place"
    assert abs(places["LeftFoot"][2] - joints["LeftFoot"][2]) < 1e-9, "a foot is as high as its shoe has it"
    form = toon_body.Form(table, places, unit)
    # Beside an arm that hangs against it there is no such room.
    room = toon_body.way_off(form.on_trunk, drawn[1], unit / 2)[0][np.abs(drawn[1][:, 0]) < 60 * unit] / unit
    assert room.min() > toon_body.OUTLINE_ROOM - 0.1 and room.max() < 12, f"the shirt lies {room.min():.1f} to {room.max():.1f} thousandths over the skin"
    pearl = toon_body.way_off(form.on_trunk, drawn[2], unit / 2)[0][0]
    assert 0 < pearl < 0.008, f"the pearl is {1000 * pearl:.1f} mm off the skin"
    # `girth`: somebody who keeps some of what was their own.
    thick = {"trunk": np.full(len(toon_body.SHAPE_TRUNK), 1.2), "arm": np.full(len(toon_body.SHAPE_ARM), 1.1)}
    stout = toon_body.Stood(toon_body.shaped(pieces, table, joints, 0.0, unit, thick)[0][0], places, skin.follows, 0.0, 1.6).read(skin.faces)
    middle = np.abs(toon_body.SHAPE_TRUNK - 0.4) < 0.01
    assert abs(stout["trunk"][middle, 2][0] / 84 - 1) < 0.05, f"{stout['trunk'][middle, 2][0]:.0f} thousandths, a fifth over the 70 of the table"


def test_without_a_table_there_is_no_build():
    assert toon_body.shape_of("lucia", "female") is None, "these tests hide the table of the builds, if there is one"
    with_table(lambda: check(toon_body.shape_of("somebody", "male")["heads"] == 6.5, "a man that no list has gets the first build of the men"))


def check(true, told):
    assert true, told


def with_table(run, **sizes):
    """Runs something with a table made up here in the place of toon_shape."""
    table = types.ModuleType("toon_shape")
    table.WHO, table.BUILDS = {}, {"F1": barrel(**sizes), "M1": barrel(**sizes)}
    held = sys.modules["toon_shape"]
    sys.modules["toon_shape"] = table
    try:
        return run()
    finally:
        sys.modules["toon_shape"] = held


# The knee of somebody who was measured: nearer to the middle than the hip and the ankle are.
KNOCK_KNEES = (BARREL_JOINTS["Foot"][0] - 14, *BARREL_JOINTS["Leg"][1:])


def with_own(scene, run, stature, **sizes):
    """Runs something for somebody who has a table of their own (`toon_shape_rio`), made up here, with how tall they are in it; and no measures of a face."""
    table = types.ModuleType("toon_shape_rio")
    table.FACES, table.BODIES = {}, {"rio-small": {**barrel(**sizes), "joints": {**BARREL_JOINTS, "Leg": KNOCK_KNEES}, "stature": stature}}
    held, scene.person = sys.modules["toon_shape_rio"], "rio-small"
    sys.modules["toon_shape_rio"] = table
    try:
        return run()
    finally:
        sys.modules["toon_shape_rio"] = held


def test_measured_legs_are_drawn_last():
    """Who has bare legs of their own by measure (`toon_barelegs.Legs`) gets them on the build of the table: the skin, the joints of the feet and what they wear are where they say. For
    anybody else nothing is asked."""
    joints, unit, table = barrel_places(lift=0.02), 0.0016, barrel()
    pieces = made_of_tubes(joints)
    plain, places = toon_body.shaped(pieces, table, joints, 0.0, unit)
    asked, real = [], toon_barelegs.Legs

    class Moved:
        """In the place of the legs: the skin a centimetre ahead, the feet two, what is worn three."""

        def __init__(self, points, faces, edges, follows, places, floor, unit, rows, fronts):
            asked.append((rows, fronts, set(follows), len(points)))
            self.points, self.joints = points - (0, 0.01, 0), {name: place - np.array([0, 0.02, 0]) * ("Foot" in name) for name, place in places.items()}

        def goes(self, points, followed):
            return followed - (0, 0.03, 0)

    toon_barelegs.Legs = Moved
    try:
        toon_body.shaped(pieces, table, joints, 0.0, unit)
        assert not asked
        drawn, moved = toon_body.shaped(pieces, table, joints, 0.0, unit, None, ("rows", "fronts"))
    finally:
        toon_barelegs.Legs = real
    assert asked == [("rows", "fronts", {"LeftUpLeg", "RightUpLeg"}, len(pieces[0].points))], asked
    assert np.allclose(drawn[0], plain[0] - (0, 0.01, 0)) and np.array_equal(moved["LeftLeg"], places["LeftLeg"])
    assert all(np.allclose(moved[side + "Foot"], places[side + "Foot"] - (0, 0.02, 0)) for side in toon_body.SIDES)
    assert np.median(plain[1][:, 1] - drawn[1][:, 1]) > 0.02, "what is worn goes along"


def test_the_table_is_whole():
    """The table itself, where it is there: every build has every level, in its order, and everybody has a build."""
    file = Path(toon_body.__file__).with_name("toon_shape.py")
    if not file.is_file():
        print("skipped test_the_table_is_whole: there is no toon_shape.py beside toon_body.py, the figure is drawn by FIGURE", flush=True)
        return
    spec = importlib.util.spec_from_file_location("the_table", file)
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    assert {"F1", "M1"} <= set(table.BUILDS) and set(table.WHO.values()) <= set(table.BUILDS)
    for name, build in table.BUILDS.items():
        for part, levels, wide in (("trunk", toon_body.SHAPE_TRUNK, 4), ("leg", toon_body.SHAPE_LEG, 5), ("arm", toon_body.SHAPE_ARM, 5)):
            rows = np.array(build[part], float)
            assert rows.shape == (len(levels), wide) and np.allclose(rows[:, 0], levels) and (rows[:, -2:] > 5).all(), f"{name} {part}"
        for part, count in (("outline", 15), ("shoulder", 25)):
            rows = np.array(build[part], float)
            assert rows.shape[1] == count and (np.diff(rows[:, 0]) > 0).all() and (rows[:, 2 if part == "outline" else 1:] >= 0).all(), f"{name} {part}"
        assert 0.5 < build["armpit"] < 0.9 and 5 < build["heads"] < 8 and {"Neck", "Head", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "floor"} <= set(build["joints"]), name


# ---- the whole step

def changed(sex):
    """The small character after the step: (before, after, the names of the fork that hold other values)."""
    globals_of = lambda: {(module.__name__, name): repr(value) for module in (parle_build, parle_polish) for name, value in vars(module).items() if name.isupper()}
    held = globals_of()
    scene = toon_pilot.Scene(SOURCE, sex)
    before = types.SimpleNamespace(at=scene.marks(), joints=scene.joints(), points={obj.name: scene.points(obj) for obj in scene.meshes},
                                   keys={obj.name: {key: scene.points(obj, key) - scene.points(obj) for key in scene.keys(obj)} for obj in scene.meshes})
    toon_body.apply(scene)
    now = globals_of()
    return before, scene, [name for name in held if held[name] != now[name]]


def test_the_step_on_a_whole_character():
    for sex in ("female", "male"):
        before, scene, left = changed(sex)
        at, joints = scene.marks(), scene.joints()
        assert not left, f"{sex}: the fork was left with {left}"
        assert abs(at.stature - before.at.stature) < 0.004 and abs(at.floor - before.at.floor) < 0.002, f"{sex}: {before.at.stature:.3f} m became {at.stature:.3f}"
        # The small character stands fewer heads tall than the cast: it goes to the number of its kind, whichever way that is.
        assert abs(at.heads - toon_body.BUILD[sex]["heads"]) < 0.12, f"{sex}: {at.heads:.2f} heads"
        across = lambda found: np.linalg.norm(found["LeftArm"] - found["RightArm"])
        assert across(joints) < across(before.joints) or sex == "male", "a woman's shoulders come in"
        # What is worn on the head goes with it: the hair over the crown, the brows on the forehead, the globes between the lids.
        crown = lambda points: points["Acc_Hair_Long"][:, 2].max()
        after = {obj.name: scene.points(obj) for obj in scene.meshes}
        assert crown(after) > at.crown[2] and abs(after["Acc_Hair_Long"][:, 0].mean()) < 1e-3, f"{sex}: the hair stayed behind"
        assert all(np.isfinite(points).all() for points in after.values())
        for obj in scene.meshes:
            assert set(scene.keys(obj)) == set(before.keys[obj.name]), f"{sex}: {obj.name} lost a shape key"
        # A shape key still does what it did, the blinks at the least as far.
        for key in ("jawOpen", "viseme_aa"):
            was, now = before.keys["Body"][key], scene.points(scene.body, key) - after["Body"]
            assert np.abs(now[:, 2]).max() > 0.7 * np.abs(was[:, 2]).max() * at.head / before.at.head, f"{sex}: {key} opens less"
        # The skeleton goes on being the one the clips were made for: the same bones, every one with its heading.
        assert list(joints) == list(before.joints) and scene.clip_names == ["Idle", "Walk"]


def test_a_build_on_a_whole_character():
    """The whole step with a made-up table, on one who has an `idle`: standing in that, the joints and the skin are where the table has them; and
    without a table nothing of it is drawn, and the step says so."""
    def sways(scene):
        """Where the middle between the thighs, and that between the feet, is to the side all through the walk (2 x frames), in metres."""
        clip, legs = next(action for action in scene.actions() if action.name.startswith("Walk")), [side + part for side in toon_body.SIDES for part in ("UpLeg", "Leg", "Foot")]
        worlds = toon_body.bone_worlds(scene, clip, np.arange(clip.frame_range[0], clip.frame_range[1] + 1), {"Hips", *legs})
        return np.stack([(worlds["Left" + part] + worlds["Right" + part])[:, 0, 3] / 2 for part in ("UpLeg", "Foot")])

    def beside(scene):
        """How far beside the middle each mesh is, by its ends to the left and to the right, in metres."""
        wide = {obj.name: scene.points(obj)[:, 0] for obj in scene.meshes if len(obj.data.vertices)}
        return {name: (x.min() + x.max()) / 2 for name, x in wide.items()}

    def after(run, source=SOURCE):
        scene, told = toon_pilot.Scene(source, "female"), []
        before = sways(scene)
        clip = next(action for action in scene.actions() if action.name.startswith("Idle"))
        say, scene.say, pose = scene.say, lambda *words: told.append(" ".join(map(str, words))), toon_body.idle_pose

        def stands(scene):
            # Only here: the one of the tests has no hands, which the clips of the cast are looked through for.
            name, clip.name = clip.name, "idle"
            try:
                return pose(scene)
            finally:
                clip.name = name
        toon_body.idle_pose = stands
        try:
            run(scene)
            return scene, told, stands(scene), before
        finally:
            scene.say, toon_body.idle_pose = say, pose
    plain, told, *_ = after(toon_body.apply)
    # That one is gone once the next is opened.
    bones, stature = list(plain.joints()), plain.marks().stature
    assert any("there is no table of builds" in line for line in told) and not any("by the table" in line for line in told), told
    straight, *_ = after(lambda scene: with_table(lambda: toon_body.apply(scene)))
    middle = beside(straight)
    scene, told, (places, turns), swayed = after(lambda scene: with_table(lambda: toon_body.apply(scene)), beside_itself())
    assert any("by the table of its build" in line for line in told), told
    unit, floor = scene.marks().stature / 1000, scene.marks().floor
    hip = (places["LeftUpLeg"] + places["RightUpLeg"]) / 2
    wide = np.linalg.norm(places["LeftArm"] - places["RightArm"]) / unit
    assert abs((hip[2] - floor) / unit - 520) < 12 and abs(wide - 160) < 4, f"hips {(hip[2] - floor) / unit:.0f} thousandths high and shoulders {wide:.0f} apart, the table has 520 and 160"
    assert abs((places["Neck"][2] - hip[2]) / unit - 280) < 5, f"the neck {(places['Neck'][2] - hip[2]) / unit:.0f} over the hips"
    points, joints = scene.points(scene.body), scene.joints()
    carried = sum(scene.share(scene.body, name, children=False)[:, None] * ((points - joints[name]) @ turns[name].T + places[name]) for name in places)
    form = toon_body.Form(barrel(), places, unit)
    arms = scene.share(scene.body, "LeftArm") + scene.share(scene.body, "RightArm")
    chest = (form.level(carried[:, 2]) > 0.1) & (form.level(carried[:, 2]) < 0.6) & (arms < 0.1)
    off = toon_body.way_off(form.on_trunk, carried[chest], unit / 2)[0] / unit
    assert chest.sum() > 20 and np.abs(off).max() < 2.5, f"{chest.sum()} points of the trunk are up to {np.abs(off).max():.1f} thousandths off the barrel"
    assert list(joints) == bones, "and the bones are the same"
    # The hips stood 5 mm beside the middle: all of it is about the middle now, and a walk goes where it went.
    off = {name: (joints[name][0] + joints[toon_body.mirrored(name)][0]) / 2 for name in joints}
    assert max(map(abs, off.values())) < 1e-4, {name: f"{1000 * far:.2f} mm" for name, far in off.items() if abs(far) > 1e-4}
    # Its clothes are not cut alike on both sides: they lie as they do on the same one whose hips stand in the middle.
    far = {name: 1000 * (off - middle[name]) for name, off in beside(scene).items()}
    assert abs(middle[scene.body.name]) < 1e-4 and max(map(abs, far.values())) < 0.1, f"beside the middle: {({name: f'{off:.2f} mm' for name, off in far.items()})}"
    assert np.abs(sways(scene) - swayed).max() < 2e-4, f"in the walk the middle of the legs goes up to {1000 * np.abs(sways(scene) - swayed).max():.2f} mm to the side of where it went"
    faces = scene.triangles(scene.body)[0]
    for side in toon_body.SIDES:
        rings = leg_rings(points, faces[(scene.share(scene.body, side + "UpLeg")[faces] > 0.5).all(axis=1)], joints, side)
        assert len(rings) > 8 and steepest(rings) < 0.08, f"{side}: the leg changes by {100 * steepest(rings):.0f} % in a centimetre, over {len(rings)} rings"
    assert np.isfinite(points).all() and abs(scene.marks().stature - stature) < 0.03
    # Who has measures of their own goes by those, not by the build of the others, and is as tall as they say.
    tall = stature - 0.12
    own, told, (places, _), _ = after(lambda scene: with_own(scene, lambda: with_table(lambda: toon_body.apply(scene)), tall, across=82))
    unit, chest = own.marks().stature / 1000, own.points(own.body)
    arms = own.share(own.body, "LeftArm") + own.share(own.body, "RightArm")
    low, high = own.joints()["LeftUpLeg"][2], own.joints()["Neck"][2]
    level = (chest[:, 2] - low) / (high - low)
    trunk = np.abs(chest[(level > 0.1) & (level < 0.6) & (arms < 0.1), 0]).max() / unit
    assert abs(own.marks().stature - tall) < 0.02, f"{own.marks().stature:.3f} m, the table has {tall:.3f}"
    assert abs(trunk - 82) < 5, f"the trunk is {trunk:.0f} thousandths wide to one side, their own table has 82 and that of the others 70"
    assert abs(np.linalg.norm(places["LeftArm"] - places["RightArm"]) / unit - 160) < 4
    # Their knees are where they were measured; without measures a leg goes on to the side as it did.
    knees, ankles = ((places["Left" + name] - places["Right" + name])[0] / unit / 2 for name in ("Leg", "Foot"))
    assert ankles - knees > 8, f"the knees are {knees:.0f} thousandths beside the middle, the ankles {ankles:.0f}; the table has {KNOCK_KNEES[0]} and {BARREL_JOINTS['Foot'][0]}"


def folded(scene, tip, frames):
    """Bends the left arm of the small character so that its hand lies about `tip` at those frames of its first clip."""
    from mathutils import Matrix, Vector

    rig, action = scene.rig, scene.actions()[0]
    rig.animation_data.use_nla, rig.animation_data.action = False, action
    rig.animation_data.action_slot = rig.animation_data.action_suitable_slots[0]
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for name, way in (("LeftArm", Vector((0.94, 0.0, -0.34))), ("LeftForeArm", None)):
            bone = rig.pose.bones[name]
            head = rig.matrix_world @ bone.head
            along = (rig.matrix_world @ rig.pose.bones["LeftForeArm" if name == "LeftArm" else "LeftHand"].head) - head
            turn = along.rotation_difference(Vector(tip) - head if way is None else way).to_matrix().to_4x4()
            bone.matrix = rig.matrix_world.inverted() @ (Matrix.Translation(head) @ turn @ Matrix.Translation(-head)) @ rig.matrix_world @ bone.matrix
            bpy.context.view_layer.update()
            bone.keyframe_insert("rotation_quaternion", frame=frame)
    scene.rest()


def keys_of(scene):
    return {(action.name, *place, axis): [tuple(key.co) for key in curve.keyframe_points] for action in scene.actions() for place, curves in scene.curves(action).items() for axis, curve in curves.items()}


def aimed(scene, action, ways):
    """Keys at every frame of a clip for bones of the small character, one after the other: {bone: (the bone after it, which way that one is to
    be)}, or None for a bone that stays as it rests. Gives the frames."""
    from mathutils import Matrix, Vector

    rig = scene.rig
    rig.animation_data.use_nla, rig.animation_data.action = False, action
    rig.animation_data.action_slot = rig.animation_data.action_suitable_slots[0]
    frames = range(*(int(value) for value in action.frame_range + type(action.frame_range)((0, 1))))
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        for name, to in ways.items():
            bone = rig.pose.bones[name]
            if to:
                head = rig.matrix_world @ bone.head
                turn = ((rig.matrix_world @ rig.pose.bones[to[0]].head) - head).rotation_difference(Vector(to[1])).to_matrix().to_4x4()
                bone.matrix = rig.matrix_world.inverted() @ (Matrix.Translation(head) @ turn @ Matrix.Translation(-head)) @ rig.matrix_world @ bone.matrix
                bpy.context.view_layer.update()
            bone.keyframe_insert("rotation_quaternion", frame=frame)
    scene.rest()
    return np.array(frames, float)


def stood(scene, clip, frames):
    """Where every bone stands at those frames of a clip."""
    return toon_body.bone_worlds(scene, clip, frames, {bone.name for bone in scene.rig.data.bones})


def test_the_back_of_a_neck_is_whole():
    """A slit cut into the skin of the small character as the base of the cast has one across every neck: one edge sunk, and following other bones."""
    import bmesh

    scene = toon_pilot.Scene(SOURCE, "female")
    body, points, place = scene.body, scene.points(scene.body), scene.places(scene.body)
    alone = (np.bincount(place)[place] == 1) & (points[:, 1] > 0.05) & (np.abs(points[:, 2] - 1.59) < 0.02)
    middle, mesh = int(np.flatnonzero(alone)[0]), bmesh.new()
    mesh.from_mesh(body.data)
    mesh.verts.ensure_lookup_table()
    level = [edge for edge in mesh.verts[middle].link_edges if abs(points[edge.other_vert(mesh.verts[middle]).index][2] - points[middle][2]) < 1e-6]
    assert len(level) == 2
    bmesh.ops.split_edges(mesh, edges=level)
    mesh.to_mesh(body.data)
    mesh.free()
    scene._places.pop(body.name)
    first, second = np.flatnonzero(np.linalg.norm(scene.points(body) - points[middle], axis=1) < 1e-6)
    step = np.zeros((len(body.data.vertices), 3))
    step[second] = -0.002 * points[middle] * (1, 1, 0) / np.linalg.norm(points[middle][:2])
    scene.move(body, step)
    body.vertex_groups["Neck"].add([int(second)], 0.4, "REPLACE")
    body.vertex_groups["Head"].add([int(second)], 0.6, "REPLACE")
    before, keys = scene.points(body), {key: scene.shape(body, key) for key in scene.keys(body)}
    assert scene.places(body)[first] != scene.places(body)[second]
    toon_body.closed(scene)
    after, place = scene.points(body), scene.places(body)
    assert place[first] == place[second] and not scene.border(body)[[first, second]].any(), "the two edges are one"
    assert abs(np.linalg.norm(after[first] - before[first]) + np.linalg.norm(after[first] - before[second]) - 0.002) < 1e-6, "between where they were"
    rest = np.arange(len(after)) != first
    rest[second] = False
    assert np.abs(after - before)[rest].max() < 1e-7 and all(np.abs(scene.shape(body, key) - was).max() < 1e-6 for key, was in keys.items())
    follow = [{share.group: round(share.weight, 5) for share in body.data.vertices[int(index)].groups if share.weight} for index in (first, second)]
    assert follow[0] == follow[1], "and they go with the same bones"
    toon_body.closed(scene)
    assert np.abs(scene.points(body) - after).max() < 1e-7


def test_the_pulls_are_soft():
    """A neck whose points follow the spine now more, now less, one beside the other, and a strap that lies on it: after the rule all go by one
    even share, the strap with the skin under it, and who hangs on one bone alone still does."""
    scene = toon_pilot.Scene(SOURCE, "female")
    body, bones = scene.body, [bone.name for bone in scene.rig.data.bones]
    points, had = scene.points(body), toon_body.pulls(scene.body, bones)
    neck, spine = bones.index("Neck"), max((at for at, name in enumerate(bones) if name.startswith("Spine")), key=lambda at: had[:, at].max())
    ring = np.flatnonzero((had[:, neck] > 0.1) & (had[:, spine] > 0.1))
    turn = np.round(np.degrees(np.arctan2(points[ring, 1], points[ring, 0])) / 30).astype(int)
    jumps = had.copy()
    jumps[ring, neck] = np.clip(had[ring, neck] + 0.25 * (-1.0) ** turn, 0, 1)
    jumps[ring, spine] = 1 - jumps[ring, neck]
    toon_body.pulls_laid(body, bones, np.arange(len(points)), had, jumps)
    assert np.allclose(toon_body.pulls(body, bones), jumps, atol=1e-6), "they are read as they were laid"
    faces = scene.triangles(body)[0]
    place = np.full(len(points), -1)
    place[ring] = np.arange(len(ring))
    strap = scene.add_mesh("Outfit_Strap", points[ring] * (1.05, 1.05, 1), place[faces[(place[faces] >= 0).all(axis=1)]], weights={"Neck": jumps[ring, neck], bones[spine]: jumps[ring, spine]})
    toon_body.soft_pulls(scene)
    now = toon_body.pulls(body, bones)
    pairs = scene.edges(body)
    rough = lambda some: np.abs(np.diff(some[pairs], axis=1)).max()
    by_place = lambda some: toon_glb.by_place(some, scene.places(body))
    assert rough(by_place(now)[:, [neck]]) < 0.6 * rough(by_place(jumps)[:, [neck]]), f"{rough(by_place(jumps)[:, [neck]]):.2f} from one point to the next, then {rough(by_place(now)[:, [neck]]):.2f}"
    # To a hundredth: a few rings along this arm and one is at the hand, which is left out of it.
    assert np.allclose(now.sum(axis=1), 1, atol=0.01) and ((now > 0).sum(axis=1) <= 4).all(), "all of each point, by four bones at the most"
    legs = [at for at, name in enumerate(bones) if "Leg" in name or "Foot" in name or "Hand" in name]
    assert np.allclose(now[:, legs], jumps[:, legs], atol=1e-6) and np.allclose(now[points[:, 2] > 1.58], jumps[points[:, 2] > 1.58], atol=1e-6), "legs, hands and head are as they were"
    # All but two: the outermost at the height of the shoulders are in the arms, and have those for the skin under them.
    apart = np.sort(np.abs(toon_body.pulls(strap, bones) - now[ring]).max(axis=1))[:-2]
    assert apart.max() < 0.05 < np.abs(now - jumps)[ring].max(), f"the strap follows other bones than the skin under it: {apart.max():.2f}"
    glasses = next(obj for obj in scene.meshes if obj.name == "Acc_Glasses")
    assert np.allclose(toon_body.pulls(glasses, ["Head"]), 1), "what the head wears stays on the head"


def test_the_legs_come_together():
    scene = toon_pilot.Scene(SOURCE, "female")
    clip = scene.actions()[0]
    frames = aimed(scene, clip, {side + name: None for side in ("Left", "Right") for name in ("UpLeg", "Leg", "Foot")})
    before, stand = keys_of(scene), stood(scene, clip, frames)
    floors = toon_body.floors(scene)
    found = toon_body.legs_in(scene)
    was, now, room, lean = found[clip.name]
    assert abs(lean) < 0.002, "legs that stand alike need no lean of the pelvis"
    off = toon_body.on_the_floor(scene, floors, 1.0)
    assert abs(was - 1) < 0.01 and now < 0.8 and min(now - toon_body.STANCE, (room - toon_body.LEG_ROOM_M) / 0.18) < 0.01, f"ankles {was:.2f}, then {now:.2f} of the way between the hips, {1000 * room:.0f} mm between the legs"
    assert now > toon_body.STANCE - 0.01 and room > toon_body.LEG_ROOM_M - 0.002, "nearer than that they never come"
    after, stands = keys_of(scene), stood(scene, clip, frames)
    changed = {place[:2] for place in before if before[place] != after[place]}
    assert changed == {(clip.name, "Hips")} | {(clip.name, side + name) for side in ("Left", "Right") for name in ("UpLeg", "Leg", "Foot")}, f"the legs and the hips of that clip, nothing else: {changed}"
    for side in ("Left", "Right"):
        assert np.abs(stands[side + "Foot"][:, :3, :3] - stand[side + "Foot"][:, :3, :3]).max() < 1e-3, "a foot points where it did, flat on the floor"
        assert off > 1e-4 and np.abs(stands[side + "Foot"][:, 2, 3] - stand[side + "Foot"][:, 2, 3]).max() < 5e-4, "and as high"
    middle = (stands["LeftFoot"][:, 0, 3] + stands["RightFoot"][:, 0, 3]) / 2 - stands["Hips"][:, 0, 3]
    assert np.abs(middle).max() < 0.002, "both came in by as much"
    again = keys_of(scene)
    toon_body.legs_in(scene)
    assert keys_of(scene) == again, "legs that are that near stay"
    lowest = min(scene.points(obj)[:, 2].min() for obj in [scene.body] + scene.garments)
    assert abs(floors[clip.name][1].min() - lowest) < 0.02 and toon_body.on_the_floor(scene, floors, 1.0) < 1e-5, "and the feet are where they were"


def test_the_pelvis_leans():
    """A leg that stood out is too long once it comes in: in the keys, too, the pelvis leans for it, and all above it stays as it was."""
    sides = ("Left", "Right")
    for side, sign in zip(sides, (1, -1)):
        scene = toon_pilot.Scene(SOURCE, "female")
        clip = scene.actions()[0]
        out = (0.30 * sign, 0.0, -0.95)
        still = {name: None for name in ("Hips", "Spine", *(one + name for one in sides for name in ("UpLeg", "Leg", "Foot")))}
        frames = aimed(scene, clip, {**still, side + "UpLeg": (side + "Leg", out), side + "Leg": (side + "Foot", out)})
        before, stand = keys_of(scene), stood(scene, clip, frames)
        lean = toon_body.legs_in(scene)[clip.name][3]
        after, stands = keys_of(scene), stood(scene, clip, frames)
        assert 0.01 < sign * lean <= toon_body.PELVIS_LEAN, f"{side}: the pelvis leans by {np.degrees(lean):.1f} degrees"
        way = lambda found: (found["LeftUpLeg"] - found["RightUpLeg"])[:, :3, 3]
        tilt = lambda found: np.arctan2(way(found)[:, 2], np.linalg.norm(way(found)[:, :2], axis=1))
        assert np.abs(tilt(stands) - tilt(stand) - lean).max() < 2e-3, f"{side}: the hip of the leg that is too long goes up"
        assert {place[1] for place in before if before[place] != after[place]} <= set(still), "no other bone"
        for name in ("Spine", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot"):
            assert np.abs(stands[name][:, :3, :3] - stand[name][:, :3, :3]).max() < 2e-3, f"{side}: {name} points where it did"
        height = lambda found: (found["LeftFoot"] - found["RightFoot"])[:, 2, 3]
        assert np.abs(height(stands) - height(stand)).max() < 5e-4, "the one foot over the other as much as before"


def test_the_arms_hang():
    angles = lambda stands: {side: toon_body.off_the_vertical(stands, side, sign) for side, sign in (("Left", 1), ("Right", -1))}
    ways = {side + name: (side + after, (sign * 0.42, 0.0, -0.91)) for side, sign in (("Left", 1), ("Right", -1)) for name, after in (("Arm", "ForeArm"), ("ForeArm", "Hand"))}
    for sex in ("female", "male"):
        scene = toon_pilot.Scene(SOURCE, sex)
        clip = scene.actions()[0]
        clip.name = "idle"
        frames = aimed(scene, clip, ways)
        stand, keys = stood(scene, clip, frames), keys_of(scene)
        found = toon_body.arms_hang(scene)
        assert set(found) == {("idle", "Left"), ("idle", "Right")} and all(share == 1 and near > toon_body.HANG_OFF_M for share, near in found.values()), found
        stands, (*wanted, bend) = stood(scene, clip, frames), toon_body.HANG[sex]
        for side in ("Left", "Right"):
            for had, has, to in zip(angles(stand)[side], angles(stands)[side], wanted):
                assert abs(had - 0.43) < 0.02 and abs(has - (had + toon_body.HANG_WAY * (to - had))) < 0.012, f"{sex} {side}: from {had:.3f} to {has:.3f}, for {to:.3f}"
            was, now = ((stands_[side + "Hand"] - stands_[side + "ForeArm"])[:, :3, 3] for stands_ in (stand, stands))
            assert abs((np.arctan2(-now[:, 1], -now[:, 2]) - np.arctan2(-was[:, 1], -was[:, 2])).mean() - bend) < 0.02, "the hand comes a little forward"
        # Where the hand would come too near, the arm goes less far, or not at all.
        nearest = min(near for _, near in found.values())
        for room, most in ((nearest + 0.004, 1), (1.0, 0)):
            for action in scene.actions():
                for place, curves in scene.curves(action).items():
                    toon_body.set_keys(curves, np.array([keys[(action.name, *place, axis)] for axis in sorted(curves)]))
            with toon_body.lent(toon_body, HANG_OFF_M=room):
                shares = [share for share, _ in toon_body.arms_hang(scene).values()]
            assert min(shares) < 1 and max(shares) <= most, shares
        assert np.abs(stood(scene, clip, frames)["LeftHand"] - stand["LeftHand"]).max() < 1e-4, "and then it hangs as it did"
    scene = toon_pilot.Scene(SOURCE, "female")
    assert not toon_body.arms_hang(scene), "a clip in which a character does not just stand keeps its arms"


def test_an_arm_goes_out_by_the_least():
    """Beside a belly the elbow goes out and the hand hardly; beside a hip the hand; and an arm that is free stays."""
    along, free = np.linspace(0, 1.4, 15), toon_body.arm_free
    assert free(np.full(15, -0.01), along) == (0.0, 0.0)
    belly, hip = np.where(along < 0.5, 0.03, -1.0), np.where(along > 0.9, 0.03, -1.0)
    elbow, hand = free(belly, along)
    assert elbow > 0.028 and hand < elbow and elbow + (hand - elbow) * 0.4 > 0.0299, (elbow, hand)
    elbow, hand = free(hip, along)
    assert hand > elbow and elbow + hand - elbow > 0.0299, (elbow, hand)


def test_a_hand_is_turned_about_the_forearm():
    """From either side and from wherever it was a hand comes to show as much of its back as is wanted, and the forearm goes on where it did."""
    turn = lambda ways, by: ways * np.cos(np.linalg.norm(by)) + np.cross(by / np.linalg.norm(by), ways) * np.sin(np.linalg.norm(by)) + by / np.linalg.norm(by) * (ways @ by / np.linalg.norm(by)) * (1 - np.cos(np.linalg.norm(by)))
    for out in (1.0, -1.0):
        way = np.array([out * 0.15, -0.25, -1.0])
        for start in (-20, 10, 60):
            across = np.array([-out * np.sin(np.radians(start)), -np.cos(np.radians(start)), 0.1])
            by = toon_body.hand_turn(across, way, out, 30)
            now = turn(across, by)
            assert abs(np.degrees(np.arctan2(-out * now[0], -now[1])) - 30) < 0.6, f"from {start}: {np.degrees(np.arctan2(-out * now[0], -now[1])):.1f}"
            assert np.linalg.norm(np.cross(by, way)) < 1e-9, "about nothing but the forearm"


def test_an_arm_swings_about_its_shoulder():
    """What hangs from the joint goes to the front and hardly up; the joint, and what is no part of the arm, stay."""
    joint = np.array([[0.2, 0.05, 1.4], [0.21, 0.05, 1.4]])
    hand = np.tile(np.eye(4), (2, 1, 1))
    hand[:, :3, 3] = joint - (0, 0, 0.6)
    kept = np.tile(np.eye(4), (2, 1, 1))
    now = toon_body.swung({"LeftHand": hand, "Hips": kept}, {"LeftHand"}, joint, 6)
    assert now["Hips"] is kept and np.allclose(now["LeftHand"][:, :3, 3] - joint, (0, -0.6 * np.sin(np.radians(6)), -0.6 * np.cos(np.radians(6))))
    shoulder = np.tile(np.eye(4), (2, 1, 1))
    shoulder[:, :3, 3] = joint
    assert np.allclose(toon_body.swung({"LeftArm": shoulder}, {"LeftArm"}, joint, 8)["LeftArm"][:, :3, 3], joint)


def test_the_arms_hang_by_measures():
    """Who has the angles of the arms measured has them, from the front and from the side, whatever there was before; and an arm that would touch goes out by no more than frees it."""
    wide, scene = {}, toon_pilot.Scene(SOURCE, "male")
    clip = scene.actions()[0]
    clip.name = "idle"
    frames = aimed(scene, clip, {side + name: (side + after, (sign * 0.42, 0.0, -0.91)) for side, sign in (("Left", 1), ("Right", -1)) for name, after in (("Arm", "ForeArm"), ("ForeArm", "Hand"))})

    def angles():
        """Each bone's mean way, in degrees off the vertical, from the front and from the side: {side: [(upper arm), (forearm)]}."""
        stands, out = stood(scene, clip, frames), {}
        for side, sign in (("Left", 1), ("Right", -1)):
            places = [stands[side + name][:, :3, 3] for name in ("Arm", "ForeArm", "Hand")]
            ways = [((end - start) / np.linalg.norm(end - start, axis=1, keepdims=True)).mean(axis=0) for start, end in zip(places, places[1:])]
            out[side] = np.degrees([(np.arctan2(sign * way[0], -way[2]), np.arctan2(-way[1], -way[2])) for way in ways])
        return out
    with toon_body.lent(toon_body, HANG_ROOM_M=-1.0):
        found = toon_body.arms_told(scene, (24, 14), (-5, 16))
    assert set(found) == {("idle", "Left"), ("idle", "Right")} and not any(way[:2] != (0, 0) for way in found.values()), found
    for side, now in angles().items():
        assert np.abs(now - [(24, -5), (14, 16)]).max() < 0.4, f"{side}: {np.round(now, 1).tolist()}"
    with toon_body.lent(toon_body, HANG_ROOM_M=-1.0):
        toon_body.arms_told(scene, (24, 14), (-5, 16), 30)
    for side, now in angles().items():
        assert np.abs(now - [(24, -5), (14, 16)]).max() < 0.4, f"{side}: a character without fingers has its arms all the same: {np.round(now, 1).tolist()}"
    stands = stood(scene, clip, frames)
    # How far off the skin the arms hang like that; then a little more than that is asked for.
    with toon_body.lent(toon_body, HANG_ROOM_M=0.3, HANG_TRIES=0, HANG_FORE=(0,)):
        room = max(way[2] for way in toon_body.arms_told(scene, (24, 14), (-5, 16)).values()) + 0.02
    with toon_body.lent(toon_body, HANG_ROOM_M=room, HANG_FORE=(0,)):
        found = toon_body.arms_told(scene, (24, 14), (-5, 16))
    for side, sign in (("Left", 1), ("Right", -1)):
        elbow, hand, near = found["idle", side]
        assert max(elbow, hand) > 0.01 and near > room - 0.003, f"{side}: the elbow {1000 * elbow:.0f} and the hand {1000 * hand:.0f} mm out, {1000 * near:.0f} mm off the skin"
        went = [sign * (stood(scene, clip, frames)[side + name] - stands[side + name])[:, 0, 3].mean() for name in ("ForeArm", "Hand")]
        assert np.abs(np.array(went) - (elbow, hand)).max() < 0.006, f"{side}: {np.round(1000 * np.array(went))} mm out, not {1000 * elbow:.0f} and {1000 * hand:.0f}"
    # Swung to the front besides, an arm gets free with less of a way out, or as much.
    with toon_body.lent(toon_body, HANG_ROOM_M=room):
        swung = toon_body.arms_told(scene, (24, 14), (-5, 16))
    assert all(way[2] > room - 0.003 and way[1] < found[place][1] + 0.003 for place, way in swung.items()), (swung, found)
    assert not toon_body.hands_out(scene, {action.name for action in scene.actions()}), "a clip whose arms are told is not looked at again"
    clip.name = "Wave"
    assert not toon_body.arms_told(scene, (24, 14), (-5, 16)), "a clip in which a character does not just stand keeps its arms"


def test_a_hand_inside_the_chest_comes_out():
    scene = toon_pilot.Scene(SOURCE, "female")
    clip = scene.actions()[0]
    first, last = (int(value) for value in clip.frame_range)
    folded(scene, (0.09, -0.08, 1.28), range(first, last + 1))
    before = keys_of(scene)
    found = toon_body.hands_out(scene)
    assert list(found) == [(clip.name, "Left")], found
    was, now = found[clip.name, "Left"]
    assert was > 0.01 and now < 0.004, f"{1000 * was:.0f} mm deep, then {1000 * now:.0f}"
    after = keys_of(scene)
    assert {place[1:3] for place in before if before[place] != after[place]} == {("LeftArm", "rotation_quaternion")}, "only the arm of that hand is turned, and in that clip"
    # Told by the keys alone; Blender, with the skin on, says the same.
    chest, hand = scene.tree(next(obj for obj in scene.meshes if obj.name == "Outfit_Top")), scene.share(scene.body, "LeftHand") > 0.9
    rig = scene.rig
    rig.animation_data.use_nla, rig.animation_data.action = False, clip
    bpy.context.scene.frame_set((first + last) // 2)
    shown = scene.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = [shown.matrix_world @ shown.data.vertices[int(index)].co for index in np.flatnonzero(hand)]
    under = [(place - point).dot(normal) for point in points for place, normal, _, far in [chest.find_nearest(point)] if abs((place - point).dot(normal)) > 0.8 * far]
    assert max(under, default=0) < 0.012, f"the skin of the hand is still {1000 * max(under):.0f} mm under the shirt"
    scene.rest()
    assert not toon_body.hands_out(scene), "and there is nothing left to do"


def test_a_hand_is_not_thrown_out():
    """The way out turns round in the middle of the clip, as beside the head that turns in `terrified`: the arm goes over by and by."""
    scene = toon_pilot.Scene(SOURCE, "female")
    clip = scene.actions()[0]
    first, last = (int(value) for value in clip.frame_range)
    folded(scene, (0.09, -0.08, 1.28), range(first, last + 1))
    ground, hands = toon_body.laid_on(scene), {"Left": toon_body.hand_points(scene, "Left")}
    needed, unposed = toon_body.hand_frames(scene, ground, hands)
    frames = np.linspace(first, last, max(3, round((last - first) / scene.fps * toon_body.HAND_PACE) + 1))

    def turning(places, *_):
        ways = np.where(np.arange(len(places))[:, None] < len(places) / 2, 1.0, -1.0) * (0.0, 0.0, 1.0)
        return places[:, 0], ways, np.full(len(places), 0.05)

    every = np.arange(first, last + 1)
    went = lambda: np.linalg.norm(np.diff(toon_body.bone_worlds(scene, clip, every, needed)["LeftHand"][:, :3, 3], axis=0), axis=1).max()
    still = went()
    carried = {name: world @ unposed[name] for name, world in toon_body.bone_worlds(scene, clip, frames, needed).items()}
    curves = scene.curves(clip)["LeftArm", "rotation_quaternion"]
    kept = toon_body.read_keys(curves)
    toon_body.taken_out(scene, clip, "LeftArm", hands["Left"], toon_body.bent(ground, carried), frames, needed, unposed, turning)
    assert still < 0.002 < went() <= 1.03 * toon_body.HAND_SPEED / scene.fps + still, f"{1000 * went():.1f} mm in one frame, {1000 * still:.1f} of it its own"
    # Where the hand may go as fast as that, being as fast by itself, there is still how fast an arm may turn.
    def heading():
        bone = toon_body.bone_worlds(scene, clip, every, needed)["LeftArm"][:, :3, :3]
        return bone / np.linalg.norm(bone, axis=1, keepdims=True)

    toon_body.set_keys(curves, kept)
    own = heading()
    with toon_body.lent(toon_body, HAND_SPEED=100.0):
        toon_body.taken_out(scene, clip, "LeftArm", hands["Left"], toon_body.bent(ground, carried), frames, needed, unposed, turning)
    more = heading() @ own.transpose(0, 2, 1)
    turned = np.arccos(np.clip((np.einsum("nij,nij->n", more[1:], more[:-1]) - 1) / 2, -1, 1)).max() * scene.fps
    assert 0.5 * toon_body.HAND_TURN_SPEED < turned < 1.1 * toon_body.HAND_TURN_SPEED, f"the arm is turned by {turned:.2f} a second"


def test_a_neck_is_bent():
    """With the neck turned aside on the chest, the piece of it a hand is felt against is the skin that Blender shows, and not a stiff one."""
    from mathutils import Matrix

    scene = toon_pilot.Scene(SOURCE, "female")
    rig, clip = scene.rig, scene.actions()[0]
    rig.animation_data.use_nla, rig.animation_data.action = False, clip
    rig.animation_data.action_slot = rig.animation_data.action_suitable_slots[0]
    frame = int(clip.frame_range[0])
    bpy.context.scene.frame_set(frame)
    bone = rig.pose.bones["Neck"]
    base = rig.matrix_world @ bone.head
    bone.matrix = rig.matrix_world.inverted() @ Matrix.Translation(base) @ Matrix.Rotation(np.radians(80), 4, "Z") @ Matrix.Translation(-base) @ rig.matrix_world @ bone.matrix
    bone.keyframe_insert("rotation_quaternion", frame=frame)
    bpy.context.view_layer.update()
    shown = scene.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    skin = np.array([shown.matrix_world @ vertex.co for vertex in shown.data.vertices])
    mine = scene.share(scene.body, "Neck") - scene.share(scene.body, "Head") > 0.3
    mine[scene.lining()] = False
    ground = toon_body.laid_on(scene)
    needed, unposed = toon_body.hand_frames(scene, ground, {})
    carried = {name: world @ unposed[name] for name, world in toon_body.bone_worlds(scene, clip, np.array([frame, frame + 1.0]), needed).items()}
    back = np.linalg.inv(carried[toon_body.BENT][0])
    places = skin[mine] @ back[:3, :3].T + back[:3, 3]
    tree = toon_body.tree_at(toon_body.bent(ground, carried)[toon_body.BENT][0], 0)
    off = max(tree.find_nearest(place)[3] for place in places.tolist())
    stiff = np.linalg.norm(places - scene.points(scene.body)[mine], axis=1).max()
    assert mine.sum() > 8 and off < 0.001, f"{1000 * off:.1f} mm off the skin"
    assert stiff > 0.01, f"the bone of the neck alone would do as well: {1000 * stiff:.1f} mm"
    scene.rest()


def test_the_step_is_written_whole():
    scene = toon_pilot.Scene(SOURCE, "female")
    toon_body.apply(scene)
    scene.finish()
    result = str(FOLDER / "cast-small-after.glb")
    scene.save(result)
    assert toon_glb.report(SOURCE, result), "the file lost something on the way"


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_body: ok")
