"""The tab that makes the file for the game (`gui/toon/panels/export.py`): run with `python tests/test_editor_export.py`. No window appears. What the file holds is a matter of
`test_editor_build.py`; here it is what one sees and presses."""
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import editor_small

from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent

APP = editor_small.application()
from core.toon import bring_in, build, places, simple_shape, workshop  # noqa: E402
simple_shape.sliders = lambda: {}
from core.toon.person import Person  # noqa: E402
from gui.toon import window, words  # noqa: E402
from gui.toon.panels import export  # noqa: E402

workshop.files, window.Desk._there = lambda: [], lambda desk, name: name == "export"
window.Workshop = lambda figure, start: workshop.Workshop(figure, start, bring_in.along({}))
WINDOW = editor_small.hidden(window.ToonWindow(), 1000, 760)
DESK = WINDOW.desk
EDITOR, SAID, OUT = DESK.editor, [], Path(editor_small.FOLDER)
EDITOR.said.connect(SAID.append)


def page():
    assert EDITOR.open("cast-ana")
    found = DESK.open_tab("export")
    found.line.jobs, found.line.going = [], False
    found.show_line()
    found.foretell()
    APP.processEvents()
    SAID.clear()
    return found


def waited(found, seconds=50):
    """Till nobody is being made any more, with the window alive all the while. Gives back what the rows said."""
    end, lines = time.monotonic() + seconds, []
    while time.monotonic() < end and (found.line.worker or found.line.changes != found.seen):
        APP.processEvents()
        lines += [entry.line.text() for entry in found.entries.values() if entry.job.state == "running"]
        time.sleep(0.01)
    assert not found.line.worker, "it did not come to an end"
    return lines


def test_the_button():
    """Pressed, somebody is made while the window goes on; then the row says what came out, and the button how long it takes."""
    found = page()
    found.line.times.known.clear()
    found.foretell()
    assert found.go.isEnabled() and "não medi" in found.foretold.text() and found.shelf.isHidden()
    EDITOR.change("name", "Ana Clara")
    found.go.click()
    # It goes on at once: this is another one than the one that is being made.
    EDITOR.change("name", "Outra")
    lines = waited(found)
    job = found.line.jobs[0]
    assert job.state == "done", (job.why, job.log.read_text(encoding="utf-8")[-900:])
    assert job.result == places.HOME / "prontos" / "ana-clara.glb" and job.result.is_file() and Person.read(job.result.with_suffix(".json")).get("name") == "Ana Clara"
    assert SAID == ["Pronto: Ana Clara"] and any(":" in line for line in lines), (SAID, lines[:3])
    text = found.entries[job].line.text()
    assert "MB" in text and "2 animações" in text and "7 expressões" in text, text
    assert re.search(r"\d\.\d{3} triângulos", text), "as one writes numbers in Portuguese"
    found.foretell()
    assert "Fica pronto em" in found.foretold.text() and found.name() == "outra"
    EDITOR.change("name", "Ana Clara")
    found.foretell()
    assert "ana-clara.glb já está nessa pasta" in found.foretold.text()
    found.go.click()
    waited(found)
    assert [job.fresh for job in found.line.jobs] == [False], "nothing has changed: it is not made twice, and stands in the list once"


class Slow(build.Job):
    """Takes as long as somebody says, and goes the way it is told."""
    ways, free = {}, set()

    def _make(self, work, times, found):
        self.course = build.Course(["chain.clothes", "straight.write"], times)
        self.step = "clothes"
        self.course.begin("chain.clothes")
        while self.name not in self.free and not self.unwanted:
            time.sleep(0.005)
        if self.unwanted:
            raise build.Failed("broken", {})
        if self.name in self.ways:
            raise build.Failed(*self.ways[self.name])
        self.report, self.state = dict(REPORT), "done"


REPORT = {"mb": 12.1, "triangles": 44783, "calls": 9, "clips": 58, "expressions": 81, "through": {"cm2": 0.2}, "before": {"cm2": 0.0}}


def test_the_list():
    found, before = page(), build.Job
    build.Job = Slow
    Slow.ways, Slow.free = {"bia": ("no_disk", {})}, set()
    times = found.line.times = build.Times(OUT / "steps.json")
    times.known.update({"chain.clothes": [100.0], "straight.write": [20.0], "straight.read": [1.0], "straight.pieces": [1.0], "straight.check": [8.0]})
    try:
        folder = OUT / "gente"
        folder.mkdir()
        for name in ("ana", "bia", "caio", "davi"):
            Person({"base": "cast-ana", "name": name.title()}).write(folder / f"{name}.json")
        (folder / "notas.json").write_text("{}")
        found.add_paths([folder])
        shown = lambda: [found.rows_.itemAt(place).widget().job.name for place in range(found.rows_.count())]
        knobs = lambda name: {word for word, knob in next(entry for job, entry in found.entries.items() if job.name == name).knobs.items() if not knob.isHidden()}
        assert SAID == ["Não são pessoas deste editor: notas.json"] and shown() == ["ana", "bia", "caio", "davi"]
        end = time.monotonic() + 20
        while (not found.line.running or found.line.running.step != "clothes") and time.monotonic() < end:
            time.sleep(0.005)
        found.tick()
        assert knobs("ana") == {"stop"} and knobs("bia") == {"down", "away"} and knobs("caio") == {"up", "down", "away"} and knobs("davi") == {"up", "away"}
        first = found.entries[found.line.running]
        assert first.line.text() == "Roupa: faltam cerca de 2 minutos" and not first.bar.isHidden() and first.bar.share is not None, first.line.text()
        assert "para todos" in found.all_left.text() and "minutos" in found.all_left.text()
        found.entries[found.line.waiting[2]].knobs["up"].click()
        assert shown() == ["ana", "bia", "davi", "caio"]
        # Somebody presses the big button: who is open goes before all who only wait.
        EDITOR.change("name", "Eva")
        found.go.click()
        assert shown() == ["ana", "eva", "bia", "davi", "caio"] and found.halt.text() == "Pausar"
        found.halt.click()
        assert found.halt.text() == "Continuar" and not found.line.going
        Slow.free |= {"ana", "eva", "bia", "davi"}
        waited(found)
        assert [job.state for job in found.line.jobs if job.name in ("ana", "eva")] == ["done", "done"] and [job.name for job in found.line.waiting] == ["bia", "davi", "caio"], "halted, nobody else is begun"
        found.halt.click()
        end = time.monotonic() + 20
        while not (found.line.running and found.line.running.name == "caio" and found.line.running.step) and time.monotonic() < end:
            APP.processEvents()
        found.show_line()
        assert shown()[0] == "caio" and knobs("bia") == {"again", "away"} and knobs("davi") == {"away"}
        bad = next(entry for job, entry in found.entries.items() if job.name == "bia")
        assert bad.line.text() == "Faltou espaço no disco." and "Não deu certo: Bia" in SAID and "Pronto: Davi" in SAID
        found.entries[found.line.running].knobs["stop"].click()
        waited(found)
        found.show_line()
        assert next(job for job in found.line.jobs if job.name == "caio").state == "stopped" and knobs("caio") == {"again", "away"}
        # What stands in the list is there tomorrow as well.
        assert [told["name"] for told in json.loads(found.line.path.read_text(encoding="utf-8"))] == [job.name for job in found.line.jobs]
        found.clear.click()
        assert not found.line.jobs and found.shelf.isHidden() and not found.entries
    finally:
        build.Job = before


def test_what_it_says():
    assert [export.about(seconds) for seconds in (3, 12, 41, 70, 290, 4500)] == ["poucos segundos", "uns 10 segundos", "uns 40 segundos", "cerca de 1 minuto", "cerca de 5 minutos", "cerca de 1 h 15 min"]
    assert export.number(44783) == "44.783" and export.number(12.1) == "12,1"
    filled = {"name": "Ana", "what": ("o cabelo", "the hair"), "can": ["a roupa", "the clothes"], "step": build.STEPS["clothes"], "folder": "x", "project": "jogo", "base": "y"}
    for word in build.SAID:
        text = export.sentence((word, filled))
        assert not re.search(r"[{}\[(]'|\{", text) and text.endswith((".", "?")), text
    # After the list was read again from its file, pairs are lists.
    assert export.sentence(("too_long", {"step": list(build.STEPS["hair"])})) == "Passou do tempo limite no passo Cabelo e foi interrompido."
    report = lambda now, before: {"through": {"cm2": now, "part": "top"}, "before": {"cm2": before, "part": "top"}}
    assert export.skin_line(report(0.3, 0)) == ("A pele não atravessa a roupa nas poses que conferi.", False)
    assert "já era assim" in export.skin_line(report(185, 183))[0] and "mais que no modelo" in export.skin_line(report(247, 185))[0] and "parte de cima" in export.skin_line(report(9, 0))[0]
    for word, pair in export.WORDS.items():
        assert len(pair) == 2 and all(pair) and set(re.findall(r"{(\w+)}", pair[0])) == set(re.findall(r"{(\w+)}", pair[1])), word


def test_the_place_where_skin_comes_through():
    found = page()
    job = found.line.add(EDITOR.person, "ana", OUT)
    job.state, job.report = "done", {**REPORT, "through": {"cm2": 90.0, "part": "top", "clip": EDITOR.figure.clips[-1], "at": 0.3, "behind": True}}
    found.show_line()
    entry = found.entries[job]
    assert not entry.look.isHidden()
    entry.look.click()
    assert EDITOR.view.clip == EDITOR.figure.clips[-1] and EDITOR.view.last == "back"
    found.left()
    assert EDITOR.view.time == 0 and EDITOR.view.clip == EDITOR.figure.clips[0]
    # Of somebody who is not there any more nothing can be shown.
    EDITOR.change("name", "Outra pessoa")
    found.show_person(EDITOR.person)
    assert entry.look.isHidden()


def test_the_folder_and_what_is_dropped():
    found = page()
    game = OUT / "o-jogo" / "gente"
    game.mkdir(parents=True)
    (game.parent / "project.godot").write_text("")
    kept, export.QFileDialog.getExistingDirectory = export.QFileDialog.getExistingDirectory, lambda *asked: str(game)
    try:
        found.choose_folder()
        assert "é de um projeto (o-jogo)" in SAID[-1] and found.folder == places.HOME / "prontos"
        export.QFileDialog.getExistingDirectory = lambda *asked: str(OUT)
        found.choose_folder()
        assert found.folder == OUT and OUT.name in found.where.whole
    finally:
        export.QFileDialog.getExistingDirectory = kept
    asked, found.add_paths = [], lambda paths: asked.extend(paths)
    what = QMimeData()
    what.setUrls([QUrl.fromLocalFile(str(OUT / "ana.json")), QUrl.fromLocalFile(str(OUT / "foto.png")), QUrl.fromLocalFile(str(game))])
    event = QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, what, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    found.dropEvent(event)
    assert [path.name for path in asked] == ["ana.json", "gente"]
    del found.add_paths


def cap(path, name="Cap"):
    """A cap as an OBJ: half a ball."""
    import toon_small
    points, uv, faces = toon_small.ball((0, 0, 1), (0.25, 0.29, 0.22), 20, 8, 0, last=1.57)
    path.write_text("\n".join([f"o {name}", *(f"v {x:.5f} {z:.5f} {-y:.5f}" for x, y, z in points), *(f"vt {u:.4f} {v:.4f}" for u, v in uv), *(f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in faces + 1)]))
    return path


def test_a_piece_from_outside():
    """Dropped, it is on the figure; one sets it, says that it is something else, takes it off; and what can not be opened says so."""
    found = page()
    outside, person = found.outside.rows[0], lambda word: EDITOR.person.get(word)
    what = QMimeData()
    what.setUrls([QUrl.fromLocalFile(str(cap(OUT / "Boné azul.obj")))])
    found.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, what, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    EDITOR.make_now()
    assert person("brought.hat.kind") == "hat" and not found.outside.under.isHidden(), SAID
    assert [piece.name for piece in EDITOR.figure.worn["worn"]][-1:] == ["Acc_Hat"] and "hair" in EDITOR.figure.worn, "the hair lies under it"
    worn = outside.worn
    assert list(worn.on) == ["hat"] and "Boné azul.obj: o que é?" == outside.asked.text() and "Escolha uma cor" in worn.notes["hat"].text(), worn.notes["hat"].text()
    before = EDITOR.figure.worn["worn"][-1].points[:, 2].max()
    row = next(row for row in worn.every() if row.path == "brought.hat.up")
    row.tell(2.0)
    EDITOR.make_now()
    assert abs(EDITOR.figure.worn["worn"][-1].points[:, 2].max() - before - 0.02) < 1e-3 and row.changed
    # It is something else after all: the same file goes from the one place to the other.
    knobs = {knob.text(): knob for knob in outside.kinds.findChildren(export.widgets.QPushButton)}
    assert len(knobs) == len(bring_in.KINDS)
    knobs["Cabelo"].click()
    EDITOR.make_now()
    assert list(person("brought")) == ["hair"] and list(worn.on) == ["hair"] and "worn" not in EDITOR.figure.worn
    # And off again; the arrow back brings it back.
    worn.sections[0].findChildren(export.widgets.QPushButton)[-1].click()
    assert person("brought") is None and not worn.sections and not EDITOR.figure.worn
    EDITOR.undo()
    assert list(worn.on) == ["hair"]
    # A name that says nothing: one is asked, and nothing is put on by itself. A broken file puts nothing on either.
    outside.bring(cap(OUT / "peca1.obj", "Object"))
    assert "o que é?" in outside.asked.text() and list(person("brought")) == ["hair"]
    (OUT / "ruim.glb").write_bytes(b"glTF" + bytes(30))
    outside.bring(OUT / "ruim.glb")
    assert outside.asked.text() == "O arquivo está incompleto ou estragado." and outside.kinds.isHidden() and list(person("brought")) == ["hair"]


def test_who_can_not_be_made():
    """Of the old cast nothing is known that the steps in Blender could begin with: the button says so before one presses it."""
    found = page()
    EDITOR.change("hair", {"style": "coils"})
    found.foretell()
    assert not found.go.isEnabled() and "elenco antigo" in found.foretold.text() and "o cabelo ainda não" in found.foretold.text(), found.foretold.text()
    EDITOR.undo()
    found.foretell()
    assert found.go.isEnabled()


if __name__ == "__main__":
    editor_small.run(globals())
