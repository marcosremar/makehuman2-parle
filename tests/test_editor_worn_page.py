"""The tab of the accessories (`gui/toon/panels/worn.py`): run with `python tests/test_editor_worn_page.py`. No window appears, and nothing is made here: what the document
says and what the page shows of it is what counts; the pieces have `test_editor_worn.py`."""
from types import SimpleNamespace

import editor_small

from PySide6.QtCore import QPoint, Qt

APP = editor_small.application()
from PySide6.QtTest import QTest  # noqa: E402
from core.toon import simple_shape, workshop  # noqa: E402
simple_shape.sliders = lambda: {}
from core.toon.parts.worn import SHELF, THINGS, worn_by  # noqa: E402
from gui.toon import window  # noqa: E402

workshop.files, window.Desk._there = lambda: [], lambda desk, name: name == "worn"
WINDOW = editor_small.hidden(window.ToonWindow(), 1000, 760)
DESK = WINDOW.desk
EDITOR, SAID = DESK.editor, []
EDITOR.said.connect(SAID.append)


def page():
    """The page with somebody in it who has nothing on."""
    assert EDITOR.open("cast-ana")
    found = DESK.open_tab("worn")
    APP.processEvents()
    SAID.clear()
    return found


def press(found, name):
    tile = next(tile for tile, of in found.shelf.tiles if of == name)
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton)
    APP.processEvents()


on = lambda found: [name for tile, name in found.shelf.tiles if tile.isChecked()]
opened = lambda found: [name for name, part in found.parts.items() if part.knob.isChecked()]
rows = lambda found: [row.path for part in found.parts.values() for row in part.every()]


def test_three_presses():
    found = page()
    assert [name for _, name in found.shelf.tiles] == list(SHELF) and on(found) == [] and not found.parts
    where = [tile.mapTo(found, QPoint(0, 0)) for tile, _ in found.shelf.tiles]
    for name in ("round_glasses", "boater", "hoops"):
        press(found, name)
        assert opened(found) == [name], "what one has just put on is open"
    assert on(found) == list(worn_by(EDITOR.person)) == ["round_glasses", "boater", "hoops"] and len(EDITOR.history.done) == 3
    assert [tile.mapTo(found, QPoint(0, 0)) for tile, _ in found.shelf.tiles] == where, "the pictures stay under the hand"
    assert all(path.count(".") == 2 for path in rows(found)) and {path.split(".")[1] for path in rows(found)} == {"glasses", "hat", "hoops"}


def test_every_thing_has_its_rows():
    found = page()
    for name, thing in THINGS.items():
        press(found, name)
        assert name in on(found) and [row.path for row in found.parts[name].every()] == [f"worn.{thing.word}.{ask.word}" for ask in sorted(thing.asks, key=lambda ask: ask.more)], name
        assert all(row.label.text() for row in found.parts[name].every())


def test_pressed_again_it_goes():
    found = page()
    press(found, "cap")
    press(found, "cap")
    assert on(found) == [] and not found.parts and not EDITOR.person.get("worn"), EDITOR.person.words
    EDITOR.undo()
    APP.processEvents()
    assert on(found) == ["cap"] and list(found.parts) == ["cap"], "and a step back brings it and its rows"
    off = found.parts["cap"].inside.itemAt(found.parts["cap"].inside.count() - 1).widget()
    off.click()
    assert on(found) == []


def test_another_colour_leaves_the_rows_in_place():
    found = page()
    press(found, "cap")
    row = next(row for row in found.parts["cap"].every() if row.path == "worn.cap.colour")
    patch, value = next((patch, value) for patch, value in row.patches if value == [206, 38, 48])
    patch.click()
    assert EDITOR.person.get("worn.cap.colour") == value and patch.isChecked() and row in found.parts["cap"].every(), "the row under the hand is still that row"
    assert len(EDITOR.history.done) == 2


def test_a_place_that_is_taken():
    found = page()
    press(found, "sunglasses_up")
    press(found, "straw_hat")
    assert on(found) == ["sunglasses", "straw_hat"] and "desceram" in SAID[-1] and len(EDITOR.history.done) == 2, SAID
    press(found, "cap")
    assert on(found) == ["sunglasses", "cap"], "one thing on the head at a time"


def test_no_hat_over_a_turban():
    found = page()
    EDITOR.change("hair.style", "turban")
    dim = [name for tile, name in found.shelf.tiles if tile.dim]
    assert set(dim) == {name for name, thing in THINGS.items() if thing.takes == "crown"}, dim
    was = dict(EDITOR.person.words)
    press(found, "boater")
    assert EDITOR.person.words == was and on(found) == [] and "turbante" in SAID[-1]
    press(found, "hoops")
    assert on(found) == ["hoops"], "but earrings"


def test_a_press_on_the_figure():
    found = page()
    for name in ("cap", "hoops"):
        press(found, name)
    hit = lambda piece, part="worn": SimpleNamespace(piece=SimpleNamespace(name=piece), part=part)
    found.touched(hit("Acc_Cap+1"))
    assert opened(found) == ["cap"] and found.gone.isEnabled()
    found.touched(hit("Body", "skin"))
    assert not found.gone.isEnabled(), "Delete takes off what was pressed on, and nothing after a press beside it"
    found.touched(hit("Acc_Cap"))
    found.gone.activated.emit()
    assert on(found) == ["hoops"] and not found.gone.isEnabled()
    found.touched(None)


def test_somebody_else_comes():
    found = page()
    press(found, "boater")
    assert EDITOR.open("cast-ana")
    APP.processEvents()
    assert on(found) == [] and not found.parts


if __name__ == "__main__":
    editor_small.run(globals())
