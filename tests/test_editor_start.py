"""What the editor needs when it is opened by a double click (gui/toon/start.py, `Editor de cartoon.vbs`), and where it looks for things (core/toon/places.py)."""
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import editor_small
from editor_small import ROOT, run

from core.toon import places
from gui.toon import start

APP = editor_small.application()
FOLDER = Path(tempfile.mkdtemp(prefix="toon-start-"))


def test_what_is_missing_is_told_by_name():
    assert start.missing() == [], "whoever runs the tests has them all"
    assert start.missing({"json": "json", "no_such_library": "no-such-library"}) == ["no-such-library"]


def test_what_is_printed_goes_into_a_file():
    out, err = sys.stdout, sys.stderr
    try:
        for word in ("one", "two"):
            file = start.log(FOLDER / "log")
            print(word)
            print("wrong", file=sys.stderr)
            sys.stdout.close()
    finally:
        sys.stdout, sys.stderr = out, err
        start.faulthandler.disable()
    assert file.read_text(encoding="utf-8").split() == ["two", "wrong"]
    assert file.with_name("registro-antes.txt").read_text(encoding="utf-8").split() == ["one", "wrong"], "that of the time before is still there"


def test_only_one_at_a_time():
    class Window:
        front = 0

        def isMinimized(self):
            return False

        def raise_(self):
            Window.front += 1

        def activateWindow(self):
            pass

        def winId(self):
            return 0

    name = f"toon-test-{FOLDER.name}"
    first = start.Only(name)
    first.watch(Window())
    assert first.first
    second = start.Only(name)
    assert not second.first, "somebody pressed twice"
    until = time.perf_counter() + 5
    while not Window.front and time.perf_counter() < until:
        APP.processEvents()
        time.sleep(0.01)
    assert Window.front == 1, "the window that is there comes to the front"
    first.server.close()
    assert start.Only(name).first, "and after it is closed it opens again"


def test_the_window_fits_and_comes_back_where_it_was():
    from PySide6.QtWidgets import QWidget
    file, window = FOLDER / "janela.txt", editor_small.hidden(QWidget())
    free = window.screen().availableGeometry()
    assert not start.placed(window, file, 9000, 9000), "nobody was here before"
    assert free.contains(window.geometry()), "larger than the screen it can not be"
    window.setGeometry(free.x() + 40, free.y() + 60, 500, 400)
    start.keep_place(window, file)
    other = editor_small.hidden(QWidget())
    assert start.placed(other, file) and other.size() == window.size()


def test_the_file_to_press_on():
    """It is read by Windows in whatever language that has, so it holds plain letters only; and it names tabs there can be."""
    from gui.toon.window import TABS
    script = (ROOT / "Editor de cartoon.vbs").read_bytes()
    text = script.decode("ascii")
    assert text.count("\r\n") == text.count("\n")
    named = re.search('TABS = "(.*)"', text)[1].split(",")
    assert named and all(name in TABS for name in named)
    assert "toon_editor.py" in text and "--own" in text
    assert (ROOT / "toon_editor.py").is_file()


def test_a_copy_of_the_program_has_places_of_its_own():
    home, root = places.HOME, places.ROOT
    try:
        places.HOME, places.ROOT = FOLDER / "home", FOLDER / "copy"
        for folder in (places.HOME, places.ROOT):
            folder.mkdir()
        assert places.told() == {}
        # (A whole path of the machine this runs on: one with a drive is none on Linux.)
        anywhere = str((FOLDER / "anywhere" / "tools").resolve())
        (places.HOME / "lugares.json").write_text(json.dumps({"tools": anywhere, "people": ["models"], "own": "mine"}))
        assert Path(places.told()["tools"]) == Path(anywhere), "a whole path stays what it is"
        assert Path(places.told()["people"][0]) == places.HOME / "models", "the others are meant from where the file lies"
        (places.ROOT / "lugares.json").write_text(json.dumps({"tools": "tools"}))
        said = places.told()
        assert Path(said["tools"]) == places.ROOT / "tools" and Path(said["own"]) == places.HOME / "mine"
        assert "models" in str(said["people"]), "what the one of the copy does not say is as the other says"
        (places.ROOT / "lugares.json").write_text("{ half a file")
        assert Path(places.told()["tools"]) == Path(anywhere)
    finally:
        places.HOME, places.ROOT = home, root


if __name__ == "__main__":
    run(globals())
