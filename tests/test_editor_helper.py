"""The process that makes the pieces beside the window (`core/toon/helper.py`): run with `python tests/test_editor_helper.py`. No window appears."""
import contextlib
import gc
import io
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import editor_small
import numpy as np
from editor_small import FOLDER, GLB, ROOT

APP = editor_small.application()
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from core.toon import helper, workshop  # noqa: E402
from core.toon.figure import Figure, Piece  # noqa: E402
from core.toon.person import Person  # noqa: E402

# What the process in these tests makes: hair that takes its time, and glasses that look at it. It prints, and loads a library while its other thread waits for a question.
PARTS = '''
import time
from dataclasses import replace
import numpy as np
from core.toon.figure import Piece

READS, CUT = {"hair": ("hair",), "worn": ("worn", "hair.style")}, {}

def make(part, person, figure, quick=True):
    print("a generator that talks")
    told = person.get("hair") or {}
    if part == "worn":
        return [replace(figure.own["worn"][0], name="glasses on " + figure.piece("hair").name)]
    if told["style"] == "wrong":
        raise RuntimeError("as somebody else's file may do")
    if told["style"] == "gone":
        import os
        os._exit(3)
    if told["style"] not in CUT:
        import sqlite3
        time.sleep(float(told.get("takes", 0)))
        own = figure.own["hair"][0]
        CUT[told["style"]] = Piece(told["style"], "hair", own.points * 1.1, own.triangles, own.uv)
    return [replace(CUT[told["style"]], image=np.full((8, 8, 3), told.get("colour", 0), np.uint8))]
'''
SCRIPT = f'''
import sys, types
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / "tests")!r}]
from core.toon import helper, workshop
parts = types.ModuleType("parts")
exec(open({str(FOLDER / "parts.py")!r}).read(), parts.__dict__)
workshop.files = lambda: [parts]
helper.main()
'''
(FOLDER / "parts.py").write_text(PARTS, encoding="utf-8")
(FOLDER / "small_helper.py").write_text(SCRIPT, encoding="utf-8")
COMMAND = [sys.executable, str(FOLDER / "small_helper.py")]
START = Person({"base": "cast-ana", "hair": {"style": "bun"}, "worn": {"glasses": {}}})


def two_sides():
    here, there = Figure.read(GLB, images=False), Figure.read(GLB, images=False)
    return here, there, helper.Shared(here), helper.Shared(there)


def test_what_both_have_stays_what_it_is():
    here, there, window, other = two_sides()
    pass_on = lambda message, have=(): helper.Reader(window, helper.Writer(other, set(have)).written(message)).read()
    assert pass_on([there.own["hair"][0]])[0] is here.own["hair"][0], "a piece of the file"
    painted = pass_on([replace(there.own["skin"][0], image=np.zeros((4, 4, 3), np.uint8))])[0]
    skin = here.own["skin"][0]
    assert painted.points is skin.points and painted.keys is skin.keys and painted.image.shape == (4, 4, 3) and not isinstance(skin.image, np.ndarray)
    del painted
    made = Piece("new", "hair", np.random.rand(50, 3), np.arange(9).reshape(3, 3), keys={"jawOpen": (np.arange(2), np.ones((2, 3)), np.zeros((2, 3)))})
    first = pass_on([made])[0]
    assert np.array_equal(first.points, made.points) and len(window.arrays) == 5
    again = pass_on([replace(made, tint=(1, 0, 0, 1))], window.arrays)[0]
    assert again.points is first.points and again.keys["jawOpen"][1] is first.keys["jawOpen"][1] and again is not first
    small = len(helper.Writer(other, set(window.arrays)).written([made]))
    del first, again
    gc.collect()
    assert len(window.arrays) == 0, "only who shows it keeps it"
    assert np.array_equal(pass_on([made], window.arrays)[0].points, made.points) and small < 0.5 * made.points.nbytes, small


def test_an_array_in_the_place_of_another_is_another():
    figure = Figure.read(GLB, images=False)
    shared, seen = helper.Shared(figure), set()
    for _ in range(50):
        array = np.zeros(1000)
        number = shared.number(array)
        assert number == shared.number(array) and number not in seen
        seen.add(number)


def test_an_expression_goes_without_the_file_it_was_read_from():
    here, there, window, other = two_sides()
    name, key = next(iter(there.own["skin"][0].keys.items()))
    sent = helper.Writer(other, set()).written({name: key})
    assert len(sent) < 200_000
    for one, two in zip(helper.Reader(window, sent).read()[name], here.own["skin"][0].keys[name]):
        assert np.array_equal(one, two)


def bench(file, newer=lambda: False):
    """The helper without a process: (it, what it says)."""
    figure, heard = Figure.read(GLB, images=False), []
    shared = helper.Shared(figure)
    workshop.files = lambda: [file]
    return helper.Bench(lambda message: heard.append(helper.Reader(shared, message[8:]).read()), newer), heard


def question(number, person, parts):
    asked = []
    one = helper.Helper(None)
    one.questions, one.number = SimpleNamespace(put=asked.append), number - 1
    one.figure, one.shared = FIGURE, helper.Shared(FIGURE)
    one.ask(FIGURE, GLB, START, person, parts)
    return helper.pickle.loads(asked[0])


FIGURE = Figure.read(GLB, images=False)


def test_who_looks_at_another_part_gets_it():
    looked = []

    def make(part, person, figure, quick=True):
        looked.append((part, figure.piece("hair").name))
        return [replace(figure.own[part][0], name=f"{part} {person.get('hair.style')}")]

    file = SimpleNamespace(READS={"brows": ("brows",), "hair": ("hair",), "worn": ("worn", "hair.style")}, make=make)
    one, heard = bench(file)
    person = START.copy()
    person.set("hair.style", "afro"), person.set("brows", {"thick": 2})
    one.answer(question(1, person, ["worn"]))
    assert [part for part, _ in looked] == ["hair", "worn"] and looked[1] == ("worn", "hair afro"), "the brows have nothing to do with it"
    assert [(told.number, told.part) for told in heard] == [(1, "worn"), (1, None)] and heard[0].took > 0, "and only what was asked for is sent"
    one.answer(question(2, person, ["hair", "worn"]))
    assert len(looked) == 2 and [told.part for told in heard[2:]] == ["hair", "worn", None] and heard[2].took == 0
    one.answer(question(3, person, ["shoes"]))
    assert heard[-2].part == "shoes" and heard[-2].pieces is None and "shoes" in heard[-2].wrong


def test_the_newest_question_goes_first():
    asked, file = [], SimpleNamespace(READS={"brows": ("brows",), "hair": ("hair",)})
    file.make = lambda part, person, figure, quick=True: asked.append(part) or [replace(figure.own[part][0], name="new")]
    one, heard = bench(file, lambda: True)
    person = START.copy()
    person.set("hair.style", "afro"), person.set("brows", {"thick": 2})
    one.answer(question(1, person, ["brows", "hair"]))
    assert asked == ["hair"] and [told.part for told in heard] == ["hair"], "after each part it looks"
    waiting = helper.queue.SimpleQueue()
    for number in range(3):
        waiting.put(helper.pickle.dumps(number))
    assert helper.newest(waiting) == 2


def test_what_somebody_may_want_next():
    steps, file = [], SimpleNamespace(READS={"hair": ("hair",)}, make=lambda *_, **__: 1 / 0)

    def ahead(person, figure):
        for kind in ("tee", "shirt", "wrong"):
            steps.append(kind)
            if kind == "wrong":
                raise RuntimeError(kind)
            yield

    file.ahead = ahead
    one, heard = bench(file)
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        one.answer(question(1, START, []))
        one.answer(question(2, START, []))
    assert steps == ["tee", "shirt", "wrong"] and "RuntimeError: wrong" in said.getvalue() and [told.part for told in heard] == [None, None]
    steps.clear()
    one, _ = bench(file, lambda: len(steps) == 1)
    one.look_ahead = lambda person: None
    one.answer(question(1, START, []))
    helper.Bench.look_ahead(one, START)
    assert steps == ["tee"], "it stops when somebody asks"


def waited(yes, longest=240.0):
    began = time.perf_counter()
    while not yes():
        assert time.perf_counter() - began < longest, "nothing came"
        QTest.qWait(10)


def test_a_process_of_its_own():
    """Asked, answered, broken, gone and asked again."""
    heard, figure = [], Figure.read(GLB, images=False)
    here = threading.get_ident()
    one = helper.Helper(lambda message: heard.append((threading.get_ident(), message)), COMMAND)
    person = START.copy()

    def ask(parts, **hair):
        heard.clear()
        person.set("hair", hair)
        one.ask(figure, GLB, START, person, parts)

    def told():
        waited(lambda: heard and (not heard[-1][1] or one.read(heard[-1][1]).part is None))
        assert all(thread != here for thread, _ in heard)
        return [one.read(message) for _, message in heard]

    ask(["hair", "worn"], style="afro", colour=9)
    hair, glasses, end = told()
    assert hair.pieces[0].name == "afro" and hair.pieces[0].normals.shape == hair.pieces[0].points.shape and hair.pieces[0].bones is not None, "finished"
    assert glasses.pieces[0].name == "glasses on afro" and glasses.pieces[0].points is figure.own["worn"][0].points and end.part is None and one.lent == {}
    ask(["hair"], style="afro", colour=90)
    other = told()[0].pieces[0]
    assert other.points is hair.pieces[0].points and other.normals.shape == other.points.shape and other.image.max() == 90 and hair.pieces[0].image.max() == 9
    ask(["hair"], style="wrong")
    assert "as somebody else's file may do" in told()[0].wrong
    ask(["hair"], style="gone")
    (gone,) = told()
    assert gone.part is None and gone.wrong and not one.knows(figure)
    ask(["hair"], style="afro", colour=30)
    assert told()[0].pieces[0].image.max() == 30 and one.knows(figure), "another one was started"
    old = heard[-1][1]
    one.ask(Figure.read(GLB, images=False), GLB, START, START)
    assert one.read(old) is None, "of somebody who is not open any more"
    keeper = one.keeper
    one.close()
    assert not keeper.is_alive() and not one.knows(figure), "it has ended, though it was asked something just now"


def test_the_true_process_is_understood():
    """The one the editor starts, by its own command; the others of this file have small parts of their own to make."""
    heard, figure = [], Figure.read(GLB, images=False)
    one = helper.Helper(heard.append)
    one.ask(figure, GLB, START, START)
    waited(lambda: heard)
    told = one.read(heard[0])
    assert isinstance(told, helper.Told) and told.part is None and not told.wrong, told
    # And should the window not understand what it hears, it says so and waits for nothing.
    with contextlib.redirect_stderr(io.StringIO()):
        told = one.read(heard[0][:8] + b"nobody knows what this is")
    assert told.part is None and told.wrong and not one.knows(figure), told


def test_the_window_goes_on_meanwhile():
    from gui.toon import window
    workshop.files, window.Desk._there = lambda: [PLAIN], lambda desk, name: False
    here = editor_small.hidden(window.ToonWindow(beside=True), 700, 500)
    editor = here.desk.editor
    editor.helper.command = COMMAND
    assert editor.open("cast-ana") and not editor.helper.knows(editor.figure), "nobody needs it who moves sliders alone"
    editor.start.set("hair", {"style": "bun"}), editor.workshop.start.set("hair", {"style": "bun"}), editor.person.set("hair", {"style": "bun"})
    signs, ticks, own = [], [], editor.figure.piece("hair")
    editor.awaiting.connect(signs.append)
    clock = QTimer(interval=20)
    clock.timeout.connect(lambda: ticks.append(time.perf_counter()))
    clock.start()
    editor.change("hair", {"style": "afro", "takes": 1.5, "colour": 9})
    waited(lambda: editor.figure.piece("hair").name == "afro")
    waited(lambda: not editor.awaited)
    assert signs[0] == ["hair", "worn"] and signs[-1] == [], signs
    assert editor.figure.piece("worn").name == "glasses on afro" and here.desk.making.isHidden() and len(ticks) > 15, len(ticks)
    editor.undo()
    assert editor.figure.piece("hair") is own and not editor.awaited, "the way back needs nobody"
    editor.redo()
    assert editor.figure.piece("hair").name == "afro" and not editor.awaited
    # Somebody changes their mind: what comes too late is kept and not shown, and what was tried is given back at once.
    editor.change("hair", {"style": "curls", "takes": 0.5})
    waited(lambda: editor.helper.number >= 2)
    editor.change("hair", {"style": "bun"})
    waited(lambda: any('"curls"' in key[1] for key in editor.workshop.kept))
    assert editor.figure.piece("hair") is own and not editor.awaited
    # While one looks at how it was, nothing comes in between.
    editor.change("hair", {"style": "puffs", "takes": 0.3})
    waited(lambda: editor.helper.number >= 3)
    editor.before(True)
    waited(lambda: editor.unheard)
    assert editor.figure.piece("hair") is own
    editor.before(False)
    waited(lambda: not editor.awaited)
    assert editor.figure.piece("hair").name == "puffs"
    with contextlib.redirect_stderr(io.StringIO()):
        editor.change("hair", {"style": "wrong"})
        waited(lambda: not editor.awaited)
    assert editor.figure.piece("hair").name == "puffs" and "cabelo" in here.desk.toast.text()
    editor.change("hair", {"style": "wool"})
    editor.make_now()
    assert editor.figure.piece("hair").name == "wool", "who takes a picture waits for it"
    editor.close()
    assert not editor.helper.knows(editor.figure)


class PLAIN:
    """The same parts as in the process: the window reads them as well, but never has them make anything."""
    READS = {"hair": ("hair",), "worn": ("worn", "hair.style")}

    @staticmethod
    def make(*_, **__):
        raise AssertionError("in the window nothing is made")


if __name__ == "__main__":
    editor_small.run(globals())
