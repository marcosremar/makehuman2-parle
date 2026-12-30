"""The marks of a face (`tools/toon_marks.py`), on a made-up face: run with `python tests/test_toon_marks.py` (numpy only).

What must hold whatever the person: who gets none is not touched at all, and nor is anybody else in the same run; nothing turns inside out; the eyes stay where they are; shade that is
painted gains colour and never adds up to a stain; and a woman gets nothing at the brow and little at the jaw and in the hollow of the cheek."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import toon_eyes as eyes  # noqa: E402
import toon_marks as marks  # noqa: E402
import toon_skin as skin  # noqa: E402

TIP, MOUTH, CHIN, HIGH, RISE = -0.58, -1.1, -1.62, -1.44, 0.44
SEXES = "male", "female"


def sheet(step=0.045):
    """A face as a sheet of triangles, looking to -y, in eye distances from the middle between the eyes: round from side to side, with a round nose and, under a line that rises to the
    ears, a jaw that turns in. (points, triangles, how many a row)."""
    across, up = np.arange(-1.17, 1.18, step), np.arange(-2.5, 1.0, step)
    x, z = np.meshgrid(across, up)
    nose = 0.33 * np.interp(z, (TIP - 0.14, TIP, -0.3, 0.05, 0.4), (0, 1, 0.55, 0.12, 0)) * np.exp(-(x / 0.17) ** 2)
    back = -0.25 + 0.55 * x ** 2 - nose + 1.1 * np.maximum(CHIN + 0.35 * x ** 2 - z, 0)
    row, points = len(across), np.stack([x, back, z], axis=-1).reshape(-1, 3)
    a = (np.arange(len(up) - 1)[:, None] * row + np.arange(row - 1)).ravel()
    return points, np.concatenate([np.stack([a, a + 1, a + row + 1], axis=1), np.stack([a, a + row + 1, a + row], axis=1)]), row


POINTS, FACES, ROW = sheet()
NORMALS = marks.outwards(POINTS, FACES)
LEVELS, LINE = (TIP, MOUTH, CHIN), (HIGH, RISE)
PLAN = marks.nose_plan(POINTS, NORMALS, TIP)
BY_MARKS = skin.by_marks(np.column_stack([np.abs(POINTS[:, 0]), POINTS[:, 1:]]), *LEVELS)
FOLDED = np.column_stack([np.abs(POINTS[:, 0]), POINTS[:, 1:]])


def moved(sex, much, eye=0.0):
    step = marks.steps(POINTS, sex, LEVELS, LINE, much, np.full(len(POINTS), eye))
    step[:, 1] += much * (1 - eye) * marks.nose_step(POINTS, sex, PLAN, TIP)
    return step


def test_who_gets_how_much():
    assert NORMALS[:, 1].mean() < -0.4, "the sheet looks to the front"
    for kind, much in marks.MUCH.items():
        assert marks.much_for("nobody-known", kind) == much and 0 < much < 1
    assert marks.MUCH["male-old"] < marks.MUCH["male"] and marks.MUCH["female"] < marks.MUCH["male"], "the old have lines of their own"
    assert marks.much_for("carlos", "male", "0") == 0 and marks.much_for("carlos", "male", " 0.3 ") == 0.3, "a number is for everybody"
    said = "carlos=0.6, lucia=0"
    assert [marks.much_for(name, "male", said) for name in ("carlos", "lucia", "andre")] == [0.6, 0, marks.MUCH["male"]], "who is not named gets what they always get"
    assert marks.much_for("carlos", "male", "carlos=0.6,0") == 0.6 and marks.much_for("andre", "male", "carlos=0.6,0") == 0, "a name goes before the number for all"
    assert marks.much_for("carlos", "male", None, True) == 0 and marks.much_for("carlos", "male", "carlos=0.6", True) == 0.6, "a face by measures has its marks in them"
    for wrong in ("1.5", "carlos=-1", "carlos=much"):
        try:
            marks.much_for("carlos", "male", wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong} went through")


def test_none_is_none():
    for sex in SEXES:
        assert not moved(sex, 0).any() and not marks.tints(FOLDED, BY_MARKS, sex, TIP, LINE, 0).any()
        look = eyes.look_of(sex)
        assert marks.marked_eyes(look, sex, 0) == look, "the eyes read what they always read"
        for name, value in marks.marked_lips(skin, sex, 0).items():
            assert value == getattr(skin, name), name


def test_only_who_has_marks_is_drawn_with_them():
    seen = []
    step = SimpleNamespace(value=1)
    step.apply = lambda scene: seen.append((scene.name, step.value))
    plain = step.apply
    marks.drawn_by(step, lambda scene, much: {"value": 1 + much})
    marks.drawn_by(step, lambda scene, much: {"value": 99})
    assert step.apply.without_marks is plain, "a second character does not wrap it again"
    for name, much in (("carlos", 0.5), ("nobody", None), ("lucia", 0)):
        step.apply(SimpleNamespace(name=name, **({} if much is None else {"face_marks": much})))
        assert step.value == 1, "and all is put back"
    assert seen == [("carlos", 1.5), ("nobody", 1), ("lucia", 1)]

    def breaks(scene):
        raise KeyError("a step that fails")
    broken = SimpleNamespace(value=1, apply=breaks)
    marks.drawn_by(broken, lambda scene, much: {"value": 2})
    try:
        broken.apply(SimpleNamespace(face_marks=1))
    except KeyError:
        pass
    assert broken.value == 1, "also when the step fails"


def test_the_jaw_is_where_the_skin_turns():
    # A wall and a floor that meet on a line that rises to the back; as on a face, the floor falls a little on its way in.
    depth = np.repeat(np.arange(-0.3, 1.0, 0.03), 40)
    share = np.tile(np.linspace(0, 1, 40), len(depth) // 40)
    edge = HIGH + RISE * depth
    for side in (-1, 1):
        wall = np.column_stack([np.full(len(depth), side * 0.7), depth, edge + share]), np.tile([side * 1.0, 0, 0], (len(depth), 1))
        floor = np.column_stack([side * 0.7 * (1 - 0.7 * share), depth, edge - 0.5 * share]), np.tile([side * 0.3, 0, -0.95], (len(depth), 1))
        high, rise = marks.jaw_line(np.concatenate([wall[0], floor[0]]), np.concatenate([wall[1], floor[1]]), CHIN)
        assert abs(high - HIGH) < 0.05 and abs(rise - RISE) < 0.06, (side, high, rise)
        assert marks.jaw_line(*wall, CHIN) is None, "a neck without a jaw has no line"
    assert np.allclose(marks.from_jaw(np.array([[0.7, 0.5, HIGH + RISE * 0.5], [0.7, 0.5, HIGH + RISE * 0.5 - 0.2]]), LINE), (0, 0.2)), "less is over it, more under"
    assert np.abs(moved("male", 1)).max() > 0.02 and np.isfinite(marks.steps(POINTS, "male", LEVELS, None, 1, np.zeros(len(POINTS)))).all(), "and a face without a line does without"


def test_the_nose_is_planes():
    x, z = np.abs(POINTS[:, 0]), POINTS[:, 2]
    half = (np.abs(z + 0.35) < 0.03)
    between = {}
    for sex, flat in (("male", 0.25), ("female", 0.75)):
        step = marks.nose_step(POINTS, sex, PLAN, TIP)
        top = x < marks.nose_top(z, TIP, sex) - 0.01
        was, now = POINTS[half & top, 1], (POINTS[:, 1] + step)[half & top]
        assert np.ptp(now) < flat * np.ptp(was) + 0.02, (sex, "the top is flat", np.ptp(was), np.ptp(now))
        assert not step[(x > 0.34) | (z > 0.31) | (z < TIP - 0.1) | (POINTS[:, 1] > 0.1)].any(), "the cheek, the forehead and what is under the tip stay"
        ridge = x < 0.02
        assert step[ridge].max() < 1e-9, "the ridge only comes forward, and the tip is not blunted"
        between[sex] = -step[ridge & (np.abs(z) < 0.03)].min()
    assert between["male"] > 0.025 and between["male"] > 4 * between["female"] > 0, ("between the eyes, where it was lowest, a man's comes out", between)
    man, woman = (np.abs(marks.nose_step(POINTS, sex, PLAN, TIP)).max() for sex in SEXES)
    assert woman < 0.6 * man, "a woman's stays small"
    # What lies behind the skin goes along with the skin before it, or a nostril would come out through the wing.
    skin_at, behind = np.array([[0.05, np.interp(-0.35, PLAN[0], PLAN[1]), -0.35]]), np.array([[0.05, np.interp(-0.35, PLAN[0], PLAN[1]) + 0.12, -0.35]])
    assert abs(marks.nose_step(skin_at, "male", PLAN, TIP) - marks.nose_step(behind, "male", PLAN, TIP))[0] < 0.01


def test_nothing_turns_over_and_both_sides_are_alike():
    other = (np.arange(len(POINTS)).reshape(-1, ROW)[:, ::-1]).ravel()
    for sex in SEXES:
        for much in (0.35, 0.5, 1):
            step = moved(sex, much)
            assert marks.turned_over(POINTS, POINTS + step, FACES) == 0, (sex, much)
            assert np.allclose(step[other] * (-1, 1, 1), step, atol=1e-9), "both sides alike"
            assert np.linalg.norm(step, axis=1).max() < 0.16, "a centimetre and a half at the most, of the whole"
        assert not moved(sex, 1, eye=1.0).any(), "an eye stays"
        assert np.allclose(moved(sex, 0.5) * 2, moved(sex, 1)), "half of the marks are half of the way"
    crossed = POINTS.copy()
    crossed[ROW * 20 + 20] += (0.2, 0, 0)
    assert marks.turned_over(POINTS, crossed, FACES) > 0, "and one that turns would be seen"


def test_a_woman_gets_little_where_it_makes_her_hard():
    man, woman = ({row[0]: row[at] for row in marks.MARKS} for at in (4, 5))
    assert woman["bone of the brow"] == 0 and not any(marks.BROWS["female"]), "nothing at the brow"
    assert woman["hollow of the cheek"] < 0.2 * man["hollow of the cheek"] and woman["corner of the jaw"] == 0 and marks.JAW["female"] < 0.2 * marks.JAW["male"]
    share = {row[0]: row[5] / row[4] for row in marks.TINTS}
    assert share["hollow of the cheek"] <= 0.25 and share["side by the mouth"] <= 0.25 and marks.EDGE_PART["female"] < 0.4 * marks.EDGE_PART["male"]


def test_shade_gains_colour_and_does_not_add_up():
    table = np.array([row[3] for row in marks.TINTS] + [marks.NOSE_SIDE, marks.NOSE_TOP, marks.JAW_EDGE, marks.UNDER_JAW], float)
    for sex in SEXES:
        change = marks.tints(FOLDED, BY_MARKS, sex, TIP, LINE, 1)
        assert (change >= table.min(axis=0) - 1e-9).all() and (change <= table.max(axis=0) + 1e-9).all(), "where two meet they share the place"
        darker = change[:, 0] < -2
        assert darker.any() and (change[darker, 1] > 0).all() and (change[darker, 2] < 1e-9).all(), "what gets darker gets stronger and redder"
        assert np.abs(change[POINTS[:, 2] > 0.75]).max() < 0.5, "the forehead is left alone"
    at = lambda x, up: np.array([[x, -0.2, up]])
    told = lambda x, up, y=-0.2: marks.tints(np.array([[x, y, np.interp(up, (-3, -2, -1, 0, 1), (CHIN, MOUTH, TIP, 0, 1))]]), at(x, up), "male", TIP, LINE, 1)[0]
    assert told(0.19, -0.6)[0] < -8 < 0 < told(0.0, -0.6)[0], "the side of the nose is dark and its top light"
    under, over = (marks.tints(np.array([[0.6, 0.3, HIGH + RISE * 0.3 - off]]), np.array([[0.6, 0.3, -2.8]]), "male", TIP, LINE, 1)[0] for off in (0.1, -0.2))
    assert under[0] < over[0] - 4 and under[1] > over[1] + 10, "the shade of the jaw begins at its edge"


def test_the_fold_is_over_the_eye():
    turns = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rims = [np.column_stack([side * 0.5 + 0.26 * np.cos(turns), 0.12 * np.sin(turns)]) for side in (-1, 1)]
    spots = np.array([(side * 0.5, up) for side in (-1, 1) for up in (0.12 + marks.CREASE_AT, 0.12, 0.45, -0.12 - marks.CREASE_AT)])
    out = marks.crease(spots, rims).reshape(2, 4)
    assert (out[:, 0] > 0.9).all() and (out[:, 1:] < 0.01).all(), out.round(2)
    assert not marks.crease(spots, []).any(), "and no eye, no fold"


def test_the_lips_and_the_lashes():
    for sex in SEXES:
        lips, look, had = marks.marked_lips(skin, sex, 0.5), eyes.look_of(sex), skin.LIPS[sex]
        now = lips["LIPS"][sex]
        assert now["line"] < had["line"] - 3 and now["lower"] > had["lower"] and lips["LINE_WIDE"][sex] < skin.LINE_WIDE[sex], "one thin dark line and a light lower lip"
        assert now["soft"] == had["soft"] and lips["LIPS"][{"male": "female", "female": "male"}[sex]] is skin.LIPS[{"male": "female", "female": "male"}[sex]], "the other sex keeps its own"
        drawn = marks.marked_eyes(look, sex, 0.5)
        assert drawn["lash"][1] > look["lash"][1] and drawn["lash"][2] == look["lash"][2] and set(drawn) == set(look)
        falls = np.array(drawn["brow"])[:, 1] - np.array(look["brow"])[:, 1]
        assert (falls[0] < -0.02 and abs(falls[-1]) < 0.005) if sex == "male" else not falls.any(), "a man's eyebrows come down at the nose"


def test_the_map_is_drawn_on_where_the_face_is():
    unit = 0.087
    points = POINTS * unit + (0, 0, 1.6)
    uv = np.column_stack([(POINTS[:, 0] + 1.3) / 2.6 * 0.3 + 0.02, (POINTS[:, 2] + 2.6) / 3.8 * 0.5 + 0.3])[FACES.ravel()]
    place = lambda x, y, z: np.array([x, y, z]) * unit + (0, 0, 1.6)
    turns = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rims = [np.column_stack([side * 0.5 + 0.26 * np.cos(turns), np.full(24, -0.2), 0.12 * np.sin(turns)]) * unit + (0, 0, 1.6) for side in (-1, 1)]
    look = SimpleNamespace(sex="male", points=points, triangles=FACES, loops=np.arange(FACES.size).reshape(-1, 3), uv=uv, right=place(-0.5, 0, 0), left=place(0.5, 0, 0),
                           nose=place(0, -0.58, TIP), mouth=place(0, -0.3, MOUTH), chin=place(0, -0.3, CHIN), share_head=np.ones(len(points)), lining=np.zeros(len(points), bool), rims=rims,
                           lip_line=None, thick=np.zeros(len(points)))
    size = skin.SIZE
    tone, texel = np.array([62.0, 34.0, 55.0]), skin.texels(uv[look.loops], size)[0]
    image, rough = np.broadcast_to(skin.rgb(tone), (size, size, 3)).copy(), np.zeros((4, 4, 1))
    kept = image.copy()
    out, same, told = marks.toned(skin, look, (image, rough, tone), 0.5)
    assert same is rough and told is tone and np.array_equal(image, kept), "what it was given stays as it was"
    changed = np.abs(out - image).max(axis=2).ravel() > 1e-3
    covered = np.zeros(size * size, bool)
    covered[texel] = True
    assert changed[covered].mean() > 0.2 and not changed.reshape(size, size)[:, size // 2:].any(), "the face, and not the rest of the map"
    at = lambda x, up: skin.lch(out[int(((up + 2.6) / 3.8 * 0.5 + 0.3) * size), int(((x + 1.3) / 2.6 * 0.3 + 0.02) * size)]) - tone
    assert at(0.19, -0.3)[0] < -3 and at(-0.19, -0.3)[0] < -3 < at(0.0, -0.3)[0], "both sides of the nose"
    assert np.abs(at(0.0, 0.85)).max() < 0.5
    look.thick = np.ones(len(points))
    assert np.allclose(marks.toned(skin, look, (image, rough, tone), 0.5)[0].reshape(-1, 3)[texel], image.reshape(-1, 3)[texel], atol=2e-3), "a beard is not painted over"


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_marks: ok")
