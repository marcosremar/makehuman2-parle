"""The figure on the screen (`gui/toon/view.py`, `gui/toon/studio.py`): run with `python tests/test_editor_view.py`. Needs a card with OpenGL 3.3; no window appears."""
import ast

import numpy as np

import editor_small
import toon_small
from editor_small import GLB

from core.toon import places
from core.toon.figure import Figure
from core.toon.simple_shape import Slider
from gui.toon import studio

APP = editor_small.application()
from gui.toon.view import View  # noqa: E402

SLIDERS = {name: Slider(name, "body", {}, -1, 1, rule) for name, rule in (("wide", lambda points, marks: 0.5 * points * [1, 0, 0] * (points[:, 2:] < 1.5)),
                                                                           ("tall", lambda points, marks: 0.1 * points * [0, 0, 1]))}
VIEW = editor_small.hidden(View(), 300, 366)
WIDE, HIGH = 240, 294


def seen_at(place, wide=None, high=None, view=None):
    """Where a place in the room lies on the view, or on a picture of that size: right and down."""
    view = view or VIEW
    wide, high = wide or view.width(), high or view.height()
    x, y, _, w = view.eye.matrix(wide / high) @ [*place, 1]
    return (x / w + 1) / 2 * wide, (1 - y / w) / 2 * high


def shown(look=None, fine=False, view=None):
    image = (view or VIEW).picture(WIDE, HIGH, look, fine)
    return np.frombuffer(image.constBits(), np.uint8).reshape(HIGH, image.bytesPerLine())[:, :3 * WIDE].reshape(HIGH, WIDE, 3).astype(int)


def test_the_light_is_that_of_the_photographs():
    """The numbers are copied from `toon_photo.py`, which runs in Blender alone: here is looked whether they still are the same, there where the newest generators lie."""
    path = places.tools() / "toon_photo.py"
    if not path.is_file():
        return
    said = {}
    for line in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(line, ast.Assign) and isinstance(line.targets[0], ast.Name):
            try:
                said[line.targets[0].id] = ast.literal_eval(line.value)
            except ValueError:
                pass
            if line.targets[0].id == "OWNER":
                words = {word.arg: ast.literal_eval(word.value) for word in line.value.keywords} if isinstance(line.value, ast.Call) else said["OWNER"]
                assert words.get("lens", studio.LENS) == studio.LENS and tuple(words.get("ground", studio.GROUND)) == studio.GROUND, words
                assert tuple(map(tuple, words.get("suns", studio.SUNS))) == studio.SUNS and tuple(map(tuple, words.get("lamps", studio.LAMPS))) == studio.LAMPS, words
                assert words.get("sky", studio.SKY) == studio.SKY, words
    assert said.get("NEAR", studio.NEAR) == studio.NEAR, said["NEAR"]


def test_the_film():
    table = studio.film_table(256)
    assert table.shape == (256, 3) and table.min() >= 0 and 0.95 < table.max() <= 1 and (np.diff(table, axis=0) >= -1e-6).all(), "more light is never darker"


def test_every_light_sees_the_whole_figure():
    points = np.random.default_rng(1).uniform((-0.5, -0.2, 0), (0.5, 0.2, 1.8), (500, 3))
    for matrix, wide, deep in zip(*studio.shadow_views(points)):
        at = np.c_[points, np.ones(500)] @ matrix.T
        at = at[:, :3] / at[:, 3:]
        assert (at[:, 3 - 3:2].__abs__() <= 1).all() and (np.abs(at[:, 2]) <= 1).all() and wide.min() > 0


def test_an_empty_studio():
    empty = shown()
    assert np.abs(empty[0, 0] - studio.DARK).max() < 40 and empty[int(0.742 * HIGH), WIDE // 2].min() > 55


def test_somebody_stands_there():
    ground = shown()
    VIEW.show_figure(Figure.read(GLB), SLIDERS)
    VIEW.show_pose(None)
    whole = shown("whole")
    figure = np.abs(whole - ground).max(axis=2) > 12
    rows = np.flatnonzero(figure.any(axis=1))
    assert abs(rows[0] / HIGH - studio.CROWN) < 0.02 and abs(rows[-1] / HIGH - studio.SOLES) < 0.02, (rows[0] / HIGH, rows[-1] / HIGH)
    assert np.abs(shown("back") - whole).max() > 40 and np.abs(shown("bust") - whole).max() > 40


def test_a_drag_ends_where_one_sets_it():
    """The card alone, from the one number, comes to the same picture as a figure whose points were worked out anew."""
    VIEW.show_shape({"tall": 0.4})
    for value in (0.1, 0.5, 0.9):
        VIEW.show_shape({"tall": 0.4, "wide": value})
    assert VIEW.moving == "wide" and abs(VIEW.much - 0.9) < 1e-9
    dragged = shown("whole")
    other = editor_small.hidden(View(), 300, 366)
    other.show_figure(VIEW.figure, SLIDERS)
    other.show_pose(None)
    other.show_shape({"wide": 0.9, "tall": 0.4})
    far = np.abs(dragged - shown("whole", view=other)).max(axis=2)
    assert (far > 3).mean() < 0.002, (far > 3).mean()
    other.close()
    before = shown("whole")
    VIEW.show_shape({"tall": 0.4})
    assert np.abs(shown("whole") - before).max() > 40
    VIEW.show_shape({})
    assert np.abs(VIEW.placed() - VIEW.figure.whole.points).max() < 1e-6


def test_what_lies_under_the_mouse():
    VIEW.look("face")
    front = np.array(toon_small.EYE) - [0, toon_small.EYE_RADIUS, 0]
    hit = VIEW.hit(*seen_at(front))
    assert hit.part == "eyes" and np.linalg.norm(hit.place - front) < 0.003 and hit.normal[1] < -0.8, hit
    assert np.abs(hit.shares @ hit.piece.points[hit.corners] - hit.place).max() < 1e-6 and VIEW.hit(2, 2) is None
    assert (hit.piece.triangles[hit.triangle] == hit.corners).all()
    VIEW.show_shape({"tall": 1.0})
    moved = VIEW.hit(*seen_at(front * [1, 1, 1.1]))
    assert np.linalg.norm(moved.place - hit.place) < 0.003 and abs(moved.now[2] - 1.1 * hit.place[2]) < 0.003, "said on the figure as its file has it, whatever the sliders do"
    VIEW.show_shape({})


def test_a_picture_that_lies_on_a_shirt():
    VIEW.look("whole")
    hit = VIEW.hit(*seen_at((0, -0.12, 1.2)))
    assert hit.part == "top", hit
    plain = shown("whole")
    print_ = np.zeros((20, 40, 4), np.uint8)
    print_[:, :20], print_[:, 20:] = (0, 255, 0, 255), (0, 0, 255, 255)
    VIEW.lay(print_, hit, 0.10)
    laid = shown("whole")
    spot = lambda side: tuple(int(value) for value in reversed(seen_at((side * 0.05, -0.12, 1.2), WIDE, HIGH)))
    left, right = laid[spot(-1)], laid[spot(1)]
    assert left[1] > 2 * left[2] and right[2] > 2 * right[1], ("the left half of a picture lies at the left of who looks", left, right)
    VIEW.lay(print_, hit, 0.10, turn=180)
    turned = shown("whole")[spot(-1)]
    assert turned[2] > 2 * turned[1]
    VIEW.lay(None)
    assert np.abs(shown("whole") - plain).max() < 3


def test_a_colour_that_is_tried():
    figure = VIEW.figure
    before = shown("whole")
    figure.tints["Outfit_Top"] = (0.0, 1.0, 1.0)
    VIEW.show_pieces()
    tried = shown("whole")
    figure.tints["Outfit_Top"] = np.full((8, 8, 3), (0, 0, 255), np.uint8)
    VIEW.show_pieces()
    other = shown("whole")
    figure.tints.clear()
    VIEW.show_pieces()
    assert np.abs(shown("whole") - before).max() < 3
    spot = tuple(int(value) for value in reversed(seen_at((0, -0.12, 1.2), WIDE, HIGH)))
    assert before[spot].min() > 120 and tried[spot][0] < 40 and np.abs(before[spot] - tried[spot])[1:].max() < 10, ("no red light, the rest as it was", before[spot], tried[spot])
    assert other[spot][2] > 100 > 40 > other[spot][:2].max(), ("and another image in the place of its own", other[spot])


def test_faces():
    VIEW.show_face({"eyeBlinkLeft": 1.0})
    shut = shown("face")
    VIEW.show_face({})
    assert np.abs(shown("face") - shut).max() > 40


def test_a_clip_runs():
    import time
    times = []
    VIEW.ticked.connect(lambda clip, at: times.append(at))
    VIEW.play("Walk")
    until = time.time() + 20
    while len(times) < 4 and time.time() < until:
        APP.processEvents()
    VIEW.stop()
    assert len(times) >= 4 and all(0 <= at <= 0.5 for at in times) and VIEW.clip == "Walk"


def wait(seconds):
    import time
    until = time.time() + seconds
    while time.time() < until:
        APP.processEvents()


def test_it_turns_by_itself():
    VIEW.look("bust")
    before, clip = VIEW.eye.turn, VIEW.time
    VIEW.spin(40)
    wait(0.5)
    assert VIEW.clock.isActive() and VIEW.eye.turn - before > 5 and VIEW.time == clip, "without a clip nothing else moves"
    VIEW.held = True
    wait(0.1)
    before = VIEW.eye.turn
    wait(0.3)
    assert VIEW.eye.turn == before, "a hand on it holds it"
    VIEW.held = False
    VIEW.play("Walk")
    wait(0.3)
    VIEW.stop()
    clip, before = VIEW.time, VIEW.eye.turn
    wait(0.3)
    assert VIEW.time == clip and VIEW.eye.turn != before, "the clip stands, and it turns on"
    VIEW.spin()
    assert not VIEW.clock.isActive()


def test_somebody_speaks_beside_a_clip():
    VIEW.look("face")
    VIEW.show_pose("idle", 0.0)
    before = shown()
    VIEW.show_face({"jawOpen": 1.0, "nobody": 1.0})
    assert np.abs(shown() - before).max() > 20
    VIEW.play("Walk")
    for much in (0.2, 0.6, 0.0):
        VIEW.show_face({"jawOpen": much})
        wait(0.05)
    VIEW.stop()
    VIEW.show_pose("idle", 0.0)
    assert np.abs(shown() - before).max() < 3


if __name__ == "__main__":
    editor_small.run(globals())
