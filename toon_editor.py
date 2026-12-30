#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    The cartoon editor in a window of its own:

      python toon_editor.py [--person NAME or FILE.glb or FILE.json] [--tab hair]      without a name: who was worked on last, and everybody else to choose from
        --own                  opened by a double click (`Editor de cartoon.vbs`): no console, so what is missing is told in a small window, and the rest stands in `registro.txt`
        --tabs people,body     with these tabs only

    And for who works on it, without any window on the screen:

      python toon_editor.py --person cast-lucia --tab hair --shot picture.png       the window with that tab open, as a picture
        --set shape.head_size=0.5 --set "hair.colour=[90,60,40]"                    after these changes (what stands after = is read as JSON, else as a word)
        --look bust, --size 1240x820, --only view (the figure alone), --drag shape.head_size (a slider dragged through its way: how long each picture takes)
        --beside   the pieces are made in a process of their own, as in the program (else here, so that what goes wrong in one is easier to find)
      python toon_editor.py --pictures                                              a picture for everybody in the library who has none yet
      python toon_editor.py --person cast-lia --tab hair --tiles hair.style --look bust       the small pictures of the choices of that row (`library.tile`)
"""
import argparse
import json
import os
import sys
import time
import traceback

BEGAN = time.perf_counter()
# On a PC that is busy, eight threads that wait for each other over a small sum take longer than one that does it alone.
for word in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(word, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def words_of(text):
    path, _, value = text.partition("=")
    try:
        return path, json.loads(value)
    except ValueError:
        return path, value or None


def main():
    parser = argparse.ArgumentParser(description="The cartoon editor")
    parser.add_argument("--person", default=None)
    parser.add_argument("--tab")
    parser.add_argument("--look", choices=("whole", "bust", "face", "back"))
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    parser.add_argument("--shot", metavar="FILE.png")
    parser.add_argument("--size", default="1240x820")
    parser.add_argument("--only", choices=("view", "window"), default="window")
    parser.add_argument("--drag", metavar="PATH")
    parser.add_argument("--pictures", action="store_true")
    parser.add_argument("--tiles", metavar="PATH")
    parser.add_argument("--beside", action="store_true")
    parser.add_argument("--tabs", type=lambda text: text.split(","))
    parser.add_argument("--own", action="store_true")
    asked = parser.parse_args()
    if asked.own:
        return own(asked)

    import OpenGL
    # To ask the card after every word whether it was a good one takes a tenth of the time of a picture. The tests do ask.
    if "OpenGL.GL" not in sys.modules:
        OpenGL.ERROR_CHECKING = bool(os.environ.get("TOON_GL_CHECK"))
    import cv2
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from gui.toon import widgets
    from gui.toon.view import wanted_format
    cv2.setNumThreads(1)
    QSurfaceFormat.setDefaultFormat(wanted_format())
    app = QApplication(sys.argv[:1])
    from gui.toon.window import ToonWindow
    hidden = bool(asked.shot or asked.drag or asked.pictures or asked.tiles)
    window = ToonWindow(beside=asked.beside or not hidden, tabs=asked.tabs)
    if hidden:
        # Nothing may appear on the screen of who is working on this PC.
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(*(int(one) for one in asked.size.split("x")))
    window.show()
    desk = window.desk
    if asked.pictures:
        return pictures(desk)
    page = desk.begin(asked.person, asked.tab)
    if asked.set:
        desk.editor.change_all(dict(words_of(text) for text in asked.set))
    if asked.look:
        desk.look(asked.look)
    app.processEvents()
    if not hidden:
        return app.exec()
    # Whoever takes pictures wants all of it made, not what is shown meanwhile.
    desk.editor.make_now()
    if asked.tiles:
        return tiles(desk, asked.tiles, asked.look)
    if asked.drag:
        dragged(desk, asked.drag)
    if asked.shot:
        app.processEvents()
        desk.view.settle()
        # The small pictures of a page are read when they are first seen.
        window.grab()
        widgets.Tile.read_all()
        picture = desk.view.grabFramebuffer() if asked.only == "view" else window.grab()
        picture.save(asked.shot)
        print(f"{asked.shot}: {picture.width()} x {picture.height()}, {time.perf_counter() - BEGAN:.1f} s since the start")
    return 0 if page is not None else 1


def own(asked):
    """The program as its owner opens it."""
    from core.toon import places
    from gui.toon import start
    file = start.log(places.HOME)
    gone = start.missing()
    if gone:
        start.tell(f"Falta instalar uma parte do editor neste computador: {', '.join(gone)}.")
        return 1
    try:
        return opened(asked, start, places.HOME)
    except Exception:  # noqa: BLE001 - whatever it is, who double-clicked has to be told
        traceback.print_exc()
        start.tell(f"O editor não abriu. O motivo ficou anotado em {file}")
        return 1


def opened(asked, start, home):
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication
    start.own_icon()
    QSurfaceFormat.setDefaultFormat(start.wanted_format())
    app = QApplication(sys.argv[:1])
    only = start.Only("toon-editor")
    if not only.first:
        return 0
    small = start.Opening()
    small.show()
    app.processEvents()
    import OpenGL
    OpenGL.ERROR_CHECKING = bool(os.environ.get("TOON_GL_CHECK"))
    import cv2

    from gui.toon.window import ToonWindow
    from gui.toon.words import say
    cv2.setNumThreads(1)
    window = ToonWindow(beside=True, tabs=asked.tabs)
    known = start.placed(window, home / "janela.txt")
    window.desk.begin(asked.person, asked.tab)
    window.show()
    small.close()
    only.watch(window)
    start.in_front(window)
    print(f"open after {time.perf_counter() - BEGAN:.1f} s", flush=True)
    if not known:
        window.desk.tell(say("first_time"), 12000)
    app.aboutToQuit.connect(only.close)
    app.aboutToQuit.connect(lambda: start.keep_place(window, home / "janela.txt"))
    app.lastWindowClosed.connect(lambda: print(f"closed after {time.perf_counter() - BEGAN:.1f} s", flush=True))
    code = app.exec()
    print(f"left after {time.perf_counter() - BEGAN:.1f} s", flush=True)
    # All is written, and the helper knows. To clear the libraries away one after the other takes Python seconds in which the program is neither there nor gone.
    sys.stdout.flush()
    os._exit(code)


def pictures(desk):
    from core.toon import library
    library.PICTURES.mkdir(parents=True, exist_ok=True)
    missing = library.without_picture()
    for entry in missing:
        if desk.editor.open(entry.path):
            desk.view.picture(384, 480, "bust").save(str(library.PICTURES / f"{entry.name}.png"))
            print(entry.name, f"{time.perf_counter() - BEGAN:.1f} s", flush=True)
    print(f"{len(missing)} pictures in {library.PICTURES}")
    return 0


def tiles(desk, path, look=None):
    """Tries every choice of the row at that place of the document on who is open, and keeps a picture of each; the person stays as they were."""
    from core.toon import library
    row = next((row for row in desk.page.every() if row.path == path and hasattr(row, "tiles")), None)
    if row is None:
        print(f"no row of choices at {path} in this tab")
        return 1
    editor, before = desk.editor, desk.editor.person.said(path)
    for tile, value in row.tiles:
        editor.person.set(path, value)
        editor.make_now()
        editor.view.show_shape(editor.person.drawn())
        file = library.tile(path, value)
        file.parent.mkdir(parents=True, exist_ok=True)
        editor.view.picture(2 * tile.wide, 2 * tile.high, look or desk.page.look).save(str(file))
        print(file, flush=True)
    editor.person.set(path, before)
    editor.make_now()
    return 0


def dragged(desk, path):
    """How long it takes from the change to the finished picture, for sixty places of a slider."""
    from OpenGL import GL as gl
    view, editor, took = desk.view, desk.editor, []
    for step in range(60):
        began = time.perf_counter()
        editor.change(path, round(-1 + 2 * (step + 1) / 60, 3), going_on=True)
        view.makeCurrent()
        view.paintGL()
        gl.glFinish()
        view.doneCurrent()
        took.append(1000 * (time.perf_counter() - began))
    editor.change(path, 1.0)
    print(f"{path}: the first picture {took[0]:.0f} ms, then {sorted(took[1:])[29]:.0f} ms in the middle, {sorted(took)[-4]:.0f} ms for 95 of 100")
    print({word: round(value, 1) for word, value in {**editor.told, **view.told}.items()})


if __name__ == "__main__":
    sys.exit(main())
