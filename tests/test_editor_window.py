"""The window of the cartoon editor (`gui/toon/window.py`, `widgets.py`, `people.py`): run with `python tests/test_editor_window.py`. No window appears."""
import contextlib
import io
from dataclasses import replace
from types import SimpleNamespace

import editor_small
from editor_small import FOLDER

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeySequence, QShortcut

APP = editor_small.application()
from PySide6.QtTest import QTest  # noqa: E402
from core.toon import library, places, simple_shape, workshop  # noqa: E402
simple_shape.sliders = lambda: {slider.name: slider for slider in simple_shape.SLIDERS}
from core.toon.person import Person  # noqa: E402
from gui.toon import widgets, window  # noqa: E402

# The small person has fewer joints than the plain sliders ask for: these do with what it has.
simple_shape.SLIDERS[:] = [simple_shape.Slider("head_size", "head", {"pt": "Tamanho da cabeça", "en": "Head size"}, -1, 1, lambda points, marks: 0.2 * (points - [0, 0, 1.5]) * (points[:, 2:] > 1.45)),
                           simple_shape.Slider("height", "body", {"pt": "Altura", "en": "Height"}, -1, 1, lambda points, marks: 0.1 * points * [0, 0, 1])]
# And neither the tabs nor the parts that others have made by now: each has a test of its own.
workshop.files, window.Desk._there = lambda: [], lambda desk, name: False
WINDOW = editor_small.hidden(window.ToonWindow(), 1000, 640)
DESK = WINDOW.desk
EDITOR = DESK.editor


def row(path):
    return next(one for one in DESK.page.every() if one.path == path)


def press(keys):
    """What is bound to those keys. Qt hands them out in the window in use alone, and this one must not come before what somebody is doing here."""
    found = [one for one in DESK.findChildren(QShortcut) if one.key() == QKeySequence(keys)]
    assert len(found) == 1, (keys, found)
    found[0].activated.emit()


def test_somebody_is_opened():
    assert EDITOR.open("cast-ana") and DESK.open_tab("body") is DESK.page
    APP.processEvents()
    assert DESK.name.text() == "Ana" and not DESK.back.isEnabled() and [one.path for one in DESK.page.every()] == ["shape.head_size", "shape.height"]
    assert "Ana" in WINDOW.windowTitle() and not WINDOW.isWindowModified()


def test_who_is_not_there_is_not_opened():
    said = []
    EDITOR.said.connect(said.append)
    with contextlib.redirect_stderr(io.StringIO()):
        assert not EDITOR.open("nobody") and not EDITOR.open(FOLDER / "nobody.json")
    EDITOR.said.disconnect(said.append)
    assert len(said) == 2 and EDITOR.person.get("name") == "Ana", said


def test_one_section_at_a_time():
    head, body = DESK.page.sections
    assert head.knob.isChecked() and head.under.isVisible() and not body.under.isVisible(), "the first one is open"
    assert row("shape.head_size").height() == 48
    body.knob.click()
    assert body.under.isVisible() and not head.under.isVisible() and not head.knob.isChecked()
    body.knob.click()
    assert not body.under.isVisible(), "and it shuts by the same button"
    body.knob.click()


def test_a_slider_under_the_hand():
    slide = row("shape.height").slide
    at = lambda share: QPoint(int(9 + (slide.width() - 18) * share), slide.height() // 2)
    QTest.mousePress(slide, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(0.5))
    for share in (0.6, 0.7, 0.8):
        QTest.mouseMove(slide, at(share))
    assert abs(EDITOR.person.get("shape.height") - 0.6) < 0.02 and abs(EDITOR.view.values["height"] - 0.6) < 0.02, EDITOR.person.words
    QTest.mouseRelease(slide, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(0.8))
    assert len(EDITOR.history.done) == 1 and DESK.back.isEnabled() and "altura" in DESK.back.toolTip() and WINDOW.isWindowModified()
    one, other = row("shape.height"), row("shape.head_size")
    assert one.number.text() == "+60" and one.back.isVisible() and other.number.text() == "" and other.back.isHidden(), "nothing but the name as long as it is as it was"
    head, body = DESK.page.sections
    assert body.knob.dot and not head.knob.dot, "the title tells where something was changed"


def test_the_way_back_moves_the_slider_too():
    press("Ctrl+Z")
    assert EDITOR.person.shape() == {} and row("shape.height").slide.value == 0 and not EDITOR.view.values and row("shape.height").number.text() == ""
    press("Ctrl+Shift+Z")
    assert abs(row("shape.height").slide.value - 0.6) < 0.02
    row("shape.height").back.click()
    assert EDITOR.person.shape() == {} and len(EDITOR.history.done) == 2


def test_a_number_can_be_typed():
    one = row("shape.head_size")
    DESK.page.sections[0].open()
    QTest.mouseDClick(one.label, Qt.MouseButton.LeftButton)
    assert one.field.text() == "0"
    one.field.setText("-50")
    QTest.keyClick(one.field, Qt.Key.Key_Return)
    assert EDITOR.person.get("shape.head_size") == -0.5 and one.field is None and one.number.text() == "-50"


def test_the_place_a_slider_changes_lights_up():
    import numpy as np
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QImage
    view, one = EDITOR.view, row("shape.head_size")

    def shown():
        view.lit = 0.0
        image = view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGB888)
        return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, :3 * image.width()].astype(int)

    view.settle()
    before, count = shown(), view.gathering.count
    one.near.timeout.emit()
    assert view.glowing == "head_size" and view.moving == "head_size"
    lit = shown()
    high = len(lit)
    assert np.abs(lit - before)[:high // 3].max() > 30 and np.abs(lit - before)[high // 2:].max() == 0, "the head alone"
    assert view.gathering.count == count, "and the picture below it stays as fine as it was"
    APP.sendEvent(one, QEvent(QEvent.Type.Leave))
    assert view.glowing is None and np.abs(shown() - before).max() == 0
    one.near.timeout.emit()
    one.tell(-0.5, True)
    assert view.glowing is None, "who drags wants to see the figure"
    one.tell(-0.5)


def test_a_press_on_the_figure_opens_what_belongs_there():
    from test_editor_view import seen_at
    head, body = DESK.page.sections
    DESK.look("whole")
    view = EDITOR.view
    place = lambda z: QPoint(*(int(value) for value in seen_at((0, -0.1, z), view=view)))
    body.open()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, place(1.58))
    assert head.knob.isChecked() and not body.knob.isChecked()
    turn = view.eye.turn
    QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, place(1.15))
    QTest.mouseMove(view, place(1.15) + QPoint(2, 1))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, place(1.15) + QPoint(2, 1))
    assert body.knob.isChecked() and view.eye.turn == turn, "a hand that trembles does not turn it"
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(3, 3))
    assert body.knob.isChecked()


def test_pulling_at_the_figure():
    """Pulled up at the forehead they grow a head, at the hips they grow; the place follows the hand, it is one step back, and beside the figure the hand still turns it."""
    from test_editor_view import seen_at
    kept, window.Desk.PULLING = EDITOR.person.shape(), True
    EDITOR.open("cast-ana")
    DESK.open_tab("body")
    DESK.look("whole")
    APP.processEvents()
    view, none, left = EDITOR.view, Qt.KeyboardModifier.NoModifier, Qt.MouseButton.LeftButton
    assert not DESK.pull.isHidden() and view.tool is None
    DESK.pull.click()
    assert view.tool is DESK.puller and view.cursor().shape() == DESK.puller.cursor

    def pull(z, *ways):
        at = QPoint(*(int(value) for value in seen_at((0, -0.1, z), view=view)))
        hit = view.hit(at.x(), at.y())
        QTest.mousePress(view, left, none, at)
        for way in ways:
            at = at + QPoint(*way)
            QTest.mouseMove(view, at)
        QTest.mouseRelease(view, left, none, at)
        return hit

    steps, before = len(EDITOR.history.done), EDITOR.person.copy()
    DESK.look("bust")
    hit = pull(1.66, (0, -8), (0, -5), (0, -5))
    grown, moved = EDITOR.person.get("shape.head_size"), hit.shares @ view.placed(hit.points) - hit.now
    assert 0 < grown <= 1 and not EDITOR.person.get("shape.height") and moved[2] > 0, (EDITOR.person.shape(), moved)
    assert len(EDITOR.history.done) == steps + 1 and row("shape.head_size").slide.value == grown and DESK.toast.text() == "Tamanho da cabeça"
    EDITOR.undo()
    assert EDITOR.person == before
    DESK.look("whole")
    pull(1.15, (0, 8), (0, 5))
    assert EDITOR.person.get("shape.height") < 0 and not EDITOR.person.get("shape.head_size"), "down at the hips: smaller"
    EDITOR.undo()
    turn = view.eye.turn
    pull(1.15, (15, 0), (15, 0), (15, 0))
    assert EDITOR.person == before and view.eye.turn == turn and DESK.toast.text() == window.say("pull_nothing"), "nothing here goes aside in the middle, and that is said"
    head, body = DESK.page.sections
    head.open()
    pull(1.15)
    assert body.knob.isChecked() and EDITOR.person == before, "a mere press opens what belongs there"
    QTest.mousePress(view, left, none, QPoint(4, 40))
    QTest.mouseMove(view, QPoint(40, 40))
    QTest.mouseRelease(view, left, none, QPoint(40, 40))
    assert view.eye.turn != turn and EDITOR.person == before
    DESK.open_tab("people")
    assert DESK.pull.isHidden() and view.tool is None, "nothing to pull at on that page"
    DESK.open_tab("body")
    assert view.tool is DESK.puller, "it stays as one had it"
    DESK.pull.click()
    assert view.tool is None and view.cursor().shape() == Qt.CursorShape.OpenHandCursor
    EDITOR.change_all({f"shape.{name}": value for name, value in kept.items()})
    window.Desk.PULLING = False


def test_the_wheel_over_a_slider_moves_the_page_and_not_the_slider():
    assert not hasattr(widgets.Slide, "wheelEvent") or widgets.Slide.wheelEvent is widgets.QWidget.wheelEvent


def test_as_it_was():
    QTest.keyPress(EDITOR.view, Qt.Key.Key_A)
    assert EDITOR.view.values == {} and EDITOR.person.get("shape.head_size") == -0.5
    QTest.keyRelease(EDITOR.view, Qt.Key.Key_A)
    assert EDITOR.view.values == {"head_size": -0.5}
    QTest.keyClicks(DESK.name, "a")
    assert DESK.name.text() == "Anaa" and EDITOR.person.get("name") == "Anaa", "in the name an a is an a"


def test_the_views():
    for number, word in enumerate(window.LOOKS):
        press(str(number + 1))
        assert EDITOR.view.last == word and DESK.looks.checkedId() == number


def test_nobody_stands_behind_the_buttons():
    view = EDITOR.view
    for word in ("whole", "back"):
        DESK.look(word)
        points = view.placed()
        ends = []
        for place in (points[points[:, 2].argmin()], points[points[:, 2].argmax()]):
            _, y, _, w = view.eye.matrix(view.width() / view.height()) @ [0, points[:, 1].mean(), place[2], 1]
            ends.append((1 - y / w) / 2 * view.height())
        assert DESK.looks.button(0).geometry().top() > ends[0] > 0.8 * view.height() and 0 < ends[1] < 0.2 * view.height(), (word, ends, DESK.looks.button(0).geometry())


class Panel(widgets.Page):
    title, look = "hair", "bust"

    def __init__(self, editor):
        super().__init__(editor)
        self.choice("hair.style", {"pt": "Estilo", "en": "Style"}, [("bun", {"pt": "Coque", "en": "Bun"}), ("afro", {"pt": "Black", "en": "Afro"})])
        self.colour("hair.colour", {"pt": "Cor", "en": "Colour"}, [(20, 20, 20), (90, 60, 40)])
        self.slider("hair.tall", {"pt": "Altura do cabelo", "en": "Tall"}, 0.5, 4.0)
        more = self.more()
        more.switch("old", {"pt": "Mais velho", "en": "Older"})
        more.colour("tone", {"pt": "Tom", "en": "Tone"}, [("dark", (152, 100, 74)), ("fair", (232, 181, 148))], free=False)
        more.text("job", {"pt": "Profissão", "en": "Job"})


def with_files(found, call):
    """As if those files lay among the tabs and the parts."""
    import sys
    there = DESK._there
    DESK._there = lambda name: f"gui.toon.panels.{name}" in found or there(name)
    sys.modules.update(found)
    try:
        call()
    finally:
        DESK._there = there
        for name in found:
            del sys.modules[name]


def test_a_tab_is_a_few_lines():
    with_files({"gui.toon.panels.hair": SimpleNamespace(Panel=Panel, WORDS={"hair_word": ("Palavra", "Word")})}, lambda: DESK.open_tab("hair"))
    assert isinstance(DESK.page, Panel) and EDITOR.view.last == "bust" and window.say("hair_word") == "Palavra"
    choice, colour = row("hair.style"), row("hair.colour")
    choice.tiles[1][0].click()
    assert EDITOR.person.get("hair.style") == "afro" and choice.tiles[1][0].isChecked() and not choice.tiles[0][0].isChecked()
    colour.patches[1][0].click()
    assert EDITOR.person.get("hair.colour") == [90, 60, 40] and colour.patches[1][0].isChecked()
    EDITOR.undo()
    assert not colour.patches[1][0].isChecked() and EDITOR.person.get("hair.colour") is None
    more = DESK.page.rows[-1]
    assert not more.under.isVisible() and not more.changed
    more.knob.click()
    assert more.under.isVisible()
    old, tone, job = more.rows
    old.knob.click(), tone.patches[0][0].click(), QTest.keyClicks(job.line, "gari")
    assert EDITOR.person.get("old") is True and EDITOR.person.get("tone") == "dark" and EDITOR.person.get("job") == "gari" and more.changed
    old.knob.click()
    assert EDITOR.person.said("old") is None


def test_small_pictures_of_the_choices():
    import toon_editor
    from core.toon import library
    with_files({"gui.toon.panels.hair": SimpleNamespace(Panel=Panel)}, lambda: DESK.open_tab("hair"))
    before = EDITOR.person.copy()
    with contextlib.redirect_stdout(io.StringIO()):
        assert toon_editor.tiles(DESK, "hair.style", "bust") == 0
    assert library.tile("hair.style", "afro").is_file() and EDITOR.person == before and not EDITOR.history.undone
    again = Panel(EDITOR)
    tiles = [tile for tile, _ in next(one for one in again.every() if one.path == "hair.style").tiles]
    assert all(tile.source and tile.shown is None for tile in tiles), "from now on a row finds them by itself, and reads none before it is seen"
    editor_small.hidden(again).grab()
    widgets.Tile.read_all()
    assert all(tile.shown.width() > 100 for tile in tiles)
    again.close()


def test_a_broken_tab_stops_nobody():
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        with_files({"gui.toon.panels.worn": SimpleNamespace(Panel=lambda editor: 1 / 0)}, lambda: DESK.open_tab("worn"))
    assert "ZeroDivisionError" in said.getvalue() and isinstance(DESK.page, Panel), "the one that was open stays"
    DESK.open_tab("body")


class Worn(widgets.Page):
    """Rows that come and go with what somebody wears."""
    title, there, gone = "worn", None, 0

    def __init__(self, editor):
        super().__init__(editor)
        self.now = self.section("worn")

    def show_person(self, person):
        if sorted(person.get("worn")) != self.there:
            self.there = sorted(person.get("worn"))
            self.now.empty()
            for name in self.there:
                self.now.heading({"pt": name, "en": name})
                self.now.slider(f"worn.{name}.size", {"pt": "Tamanho", "en": "Size"}, 1.0, 5.0)
            self.now.more().switch("old", {"pt": "Idoso", "en": "Old"})
        super().show_person(person)

    def left(self):
        self.gone += 1


def test_rows_come_and_go():
    with_files({"gui.toon.panels.worn": SimpleNamespace(Panel=Worn)}, lambda: DESK.open_tab("worn"))
    page = DESK.page
    assert [one.path for one in page.every()] == ["old"] and page.now.knob.isChecked()
    EDITOR.change("worn.hoops.size", 3.0)
    assert [one.path for one in page.every()] == ["worn.hoops.size", "old"] and row("worn.hoops.size").slide.value == 3.0
    APP.processEvents()
    assert row("worn.hoops.size").isVisible() and page.now.inside.count() == 3
    EDITOR.undo()
    APP.processEvents()
    assert [one.path for one in page.every()] == ["old"] and page.now.inside.count() == 1
    DESK.open_tab("worn")
    assert page.gone == 0
    DESK.open_tab("body")
    assert page.gone == 1, "who is left is told"


def test_pieces_are_made_when_something_is_chosen():
    asked = []

    def make(part, person, figure, quick=True):
        asked.append(person.get("hair.style"))
        if person.get("hair.style") == "wrong":
            raise RuntimeError("as somebody else's file may do")
        return [replace(figure.own[part][0], name=person.get("hair.style"))]

    EDITOR.workshop.makers = {"hair": SimpleNamespace(READS={"hair": ("hair",)}, make=make)}
    for style in ("afro", "puffs"):
        EDITOR.change("hair.style", style, going_on=True)
    assert not asked
    EDITOR.change("hair.style", "curls")
    # It is made a moment after the last change; on a busy machine that is a longer moment.
    for _ in range(50):
        QTest.qWait(100)
        if asked:
            break
    QTest.qWait(100)
    assert asked == ["curls"] and EDITOR.figure.piece("hair").name == "curls"
    curls, own, shape = EDITOR.figure.piece("hair"), EDITOR.figure.own["hair"][0], EDITOR.person.shape()
    EDITOR.figure.tints["curls"] = (2.0, 1.0, 1.0)
    QTest.keyPress(EDITOR.view, Qt.Key.Key_A)
    assert EDITOR.figure.piece("hair") is own and not EDITOR.figure.tints and EDITOR.view.values == {} and shape, "as it was: the shape, the hair and the colours"
    QTest.keyRelease(EDITOR.view, Qt.Key.Key_A)
    assert EDITOR.figure.piece("hair") is curls and EDITOR.figure.tints.pop("curls") and EDITOR.view.values == shape and asked == ["curls"], "and nothing is made again for it"
    QTest.keyPress(EDITOR.view, Qt.Key.Key_A)
    EDITOR.change("blush", 0.7)
    assert EDITOR.figure.piece("hair") is curls and EDITOR.view.values == shape, "who changes something sees it"
    QTest.keyRelease(EDITOR.view, Qt.Key.Key_A)
    with contextlib.redirect_stderr(io.StringIO()):
        EDITOR.change("hair.style", "wrong")
        for _ in range(50):
            QTest.qWait(100)
            if len(asked) > 1:
                break
        QTest.qWait(100)
    assert asked == ["curls", "wrong"] and EDITOR.figure.piece("hair").name == "curls" and "cabelo" in DESK.toast.text()
    EDITOR.undo()
    assert EDITOR.figure.piece("hair").name == "curls" and asked == ["curls", "wrong"]


def test_saved_and_opened_again():
    before = EDITOR.person.copy()
    press("Ctrl+S")
    path = EDITOR.path
    assert path.is_file() and not EDITOR.history.unsaved and not WINDOW.isWindowModified()
    for _ in range(50):
        QTest.qWait(100)
        if path.with_suffix(".png").is_file():
            break
    QTest.qWait(100)
    assert path.with_suffix(".png").stat().st_size > 5000, "a moment later there is a picture of them as well"
    path.with_suffix(".png").unlink()
    press("Ctrl+S")
    assert EDITOR.open("cast-ana") and EDITOR.person.shape() == {} and EDITOR.path is None
    assert path.with_suffix(".png").is_file(), "also of who saves and goes on to somebody else at once"
    assert EDITOR.open(path) and Person(before.words).shape() == EDITOR.person.shape() == EDITOR.view.values and EDITOR.path == path


def test_who_types_on_after_saving_is_asked():
    DESK.name.setText("")
    QTest.keyClicks(DESK.name, "Maria")
    press("Ctrl+S")
    assert not EDITOR.history.unsaved and not WINDOW.isWindowModified()
    QTest.keyClicks(DESK.name, " Clara")
    assert EDITOR.person.get("name") == "Maria Clara" and EDITOR.history.unsaved and WINDOW.isWindowModified()
    asked, exec_, clicked = [], window.QMessageBox.exec, window.QMessageBox.clickedButton
    window.QMessageBox.exec = lambda box: asked.append(box.text())
    window.QMessageBox.clickedButton = lambda box: next(one for one in box.buttons() if one.text() == window.say("keep"))
    try:
        assert DESK.may_go() and len(asked) == 1 and "Maria Clara" in asked[0]
    finally:
        window.QMessageBox.exec, window.QMessageBox.clickedButton = exec_, clicked
    assert "Maria Clara" in EDITOR.path.read_text(encoding="utf-8") and not EDITOR.history.unsaved


def test_everybody_there_is():
    """The first tab: one's own people and those to start from, a press away."""
    from gui.toon import people
    page = DESK.open_tab("people")
    chosen = lambda: [name for name, tile in page.tiles.items() if tile.isChecked()]
    mine = EDITOR.path.stem
    assert list(page.tiles) == [mine, "cast-ana"] and chosen() == [mine], (list(page.tiles), chosen())
    page.copy(SimpleNamespace(path=EDITOR.path))
    assert len(page.tiles) == 3 and chosen() == [mine], "a copy, and one still works on the first"
    page.tiles["cast-ana"].click()
    assert EDITOR.path is None and EDITOR.person.get("name") == "Ana" and chosen() == ["cast-ana"]
    # Somebody thinks better of it: who was open stays open, and marked.
    EDITOR.change("eyes", "blue")
    DESK.may_go = lambda: False
    page.tiles[mine].click()
    del DESK.may_go
    assert EDITOR.path is None and EDITOR.person.get("eyes") == "blue" and chosen() == ["cast-ana"], chosen()
    EDITOR.undo()
    # The people of Rio stand in front of the cast; of whom there are two looks, the look is said; and among many one can look for a name.
    for name in ("rio-tiao-trabalho", "rio-tiao-praia", "cast-bento"):
        (places.people()[0] / f"{name}.glb").write_bytes(b"")
    people.MANY = 3
    page.show_person(EDITOR.person)
    assert list(page.tiles)[-4:] == ["rio-tiao-praia", "rio-tiao-trabalho", "cast-ana", "cast-bento"], list(page.tiles)
    assert page.tiles["rio-tiao-praia"].words == "Tião (praia)", page.tiles["rio-tiao-praia"].words
    shown = lambda: [name for name, tile in page.tiles.items() if not tile.isHidden()]
    page.search("tiao PRAIA")
    assert shown() == ["rio-tiao-praia"], shown()
    page.search("ben")
    assert shown() == ["cast-bento"] and [heading.isHidden() for heading, _, _ in page.groups] == [True, True, False]
    page.search("")
    assert len(shown()) == len(page.tiles)
    for name in ("rio-tiao-trabalho", "rio-tiao-praia", "cast-bento"):
        (places.people()[0] / f"{name}.glb").unlink()


def test_somebody_is_there_from_the_start():
    assert DESK.begin() is DESK.pages["people"] and EDITOR.path == library.entries()[0].path, "who was worked on last"
    assert DESK.begin("cast-ana") is DESK.pages["body"] and EDITOR.path is None and EDITOR.person.get("base") == "cast-ana"
    assert DESK.looks.checkedId() == window.LOOKS.index("whole"), "the view one sees is marked"


if __name__ == "__main__":
    editor_small.run(globals())
