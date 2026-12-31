"""Somebody new out of a phrase in the cartoon editor (`core/toon/newcomer.py` and `Maker` in `gui/toon/people.py`): run with `python tests/test_editor_phrase.py`. No window appears, and no
Blender is started: a small stand-in lays down what the steps would. That the steps themselves know somebody told in a phrase is a matter of `test_toon_new.py`."""
import json
import shutil
import threading
import time
from pathlib import Path

import editor_small
from editor_small import FOLDER

APP = editor_small.application()
from PySide6.QtTest import QTest  # noqa: E402
from core.toon import build, library, newcomer, places, simple_shape, workshop  # noqa: E402
simple_shape.sliders = lambda: {}
from gui.toon import window  # noqa: E402

workshop.files, window.Desk._there = lambda: [], lambda desk, name: False
WINDOW = editor_small.hidden(window.ToonWindow(), 1000, 700)
DESK = WINDOW.desk
PHRASE = "mulher negra de 28 anos, alta, cabelo black power, vestido amarelo, bigode de gato"
RAN, GO, ENDS = [], threading.Event(), {"code": 0}


def stand_in(command, env, heard, log, held, longest, behind, waits):
    """What the two programs do, as far as one sees it from outside."""
    RAN.append((command, env))
    if "toon_pilot.py" not in " ".join(command):
        return 0
    heard("STEP hair")
    GO.wait(20)
    if ENDS["code"]:
        return ENDS["code"]
    made, tag, pictures = Path(command[command.index("--") + 1]), command[command.index("--as") + 1], Path(command[command.index("--photos") + 1])
    shutil.copyfile(editor_small.GLB, made)
    name = json.loads((made.parent / f"{tag.split('-')[1]}.json").read_text(encoding="utf-8"))["name"]
    made.with_suffix(".json").write_text(json.dumps({"kind": "toon-person", "version": 1, "base": tag, "name": name, "sex": "female"}), encoding="utf-8")
    pictures.mkdir()
    (pictures / f"{tag}-{newcomer.VIEW}.png").write_bytes(b"")
    return 0


build.run, build.blender, build.slot = stand_in, lambda: Path("blender"), lambda seconds: []


def told(phrase, name=""):
    """Types it into the first tab and presses the button."""
    page = DESK.open_tab("people")
    maker = page.maker
    maker.phrase.setText("")
    maker.name.setText("")
    QTest.keyClicks(maker.phrase, phrase)
    QTest.keyClicks(maker.name, name)
    maker.button.click()
    return page, maker


def ended(maker, until=lambda maker: not maker.clock.isActive()):
    end = time.monotonic() + 30
    while time.monotonic() < end and not until(maker):
        APP.processEvents()
        time.sleep(0.01)
    assert until(maker), maker.line.text()


def test_a_phrase_becomes_somebody_to_open():
    GO.clear()
    page, maker = told(PHRASE, "Dona Marina")
    assert maker.busy and maker.halt.isVisibleTo(maker) and not maker.button.isVisibleTo(maker)
    ended(maker, lambda maker: "cabelo" in maker.line.text())
    assert "Dona Marina" in maker.line.text() and "gato" in maker.line.text(), "what was not understood is said while it is made"
    assert not list(places.made().glob("*.glb")), "nobody is there before all of them is"
    GO.set()
    ended(maker)
    page = DESK.pages["people"]
    assert "Dona Marina" in maker.line.text() and page.maker is maker and not maker.phrase.text() and maker.button.isVisibleTo(maker)
    assert "parle-donamarina-casa" in page.tiles and page.everybody["parle-donamarina-casa"].title == "Dona Marina" and page.everybody["parle-donamarina-casa"].group == "made"
    assert sorted(path.name for path in places.made().iterdir() if path.is_file()) == ["donamarina.json", *(f"parle-donamarina-casa.{ending}" for ending in ("glb", "json", "png"))]
    entry = json.loads((places.made() / "donamarina.json").read_text(encoding="utf-8"))
    assert entry["sex"] == "female" and entry["years"] == 28 and entry["tone"].startswith("deep") and entry["looks"]["casa"]["outfit"]["top"]["kind"] == "dress"
    page.tiles["parle-donamarina-casa"].click()
    assert DESK.editor.person.get("name") == "Dona Marina" and DESK.editor.person.get("base") == "parle-donamarina-casa"


def test_the_steps_find_them_again():
    import os
    env = RAN[-1][1]
    assert all("donamarina" in " ".join(command) for command, _ in RAN) and str(places.made() / "obra" / "donamarina") in env["TOON_NEW"].split(os.pathsep)
    places.tools()
    import toon_people
    assert str(places.made()) in os.environ["TOON_NEW"].split(os.pathsep) and toon_people.person("parle-donamarina-casa")["years"] == 28, "also for who changes something and exports"


def test_nobody_is_written_over():
    assert newcomer.key_of("Dona Marina") == "donamarinab" and newcomer.key_of("Kátia") == "katiab" and newcomer.key_of("Zoé 2") == "zoe" and newcomer.key_of("...") == "pessoa"


def test_who_can_not_be_made():
    before = len(RAN)
    _, maker = told("xyz blorf")
    ended(maker)
    assert "Não entendi" in maker.line.text() and maker.phrase.text() == "xyz blorf" and len(RAN) == before
    kept, build.blender = build.blender, lambda: None
    _, maker = told("homem alto")
    ended(maker)
    build.blender = kept
    assert "Blender" in maker.line.text() and len(RAN) == before
    ENDS["code"] = 1
    GO.set()
    _, maker = told("homem alto", "Beto Novo")
    ended(maker)
    ENDS["code"] = 0
    assert "Parou no passo Cabelo" in maker.line.text() and maker.phrase.text() == "homem alto" and not (places.made() / "betonovo.json").exists(), maker.line.text()


def test_it_can_be_stopped():
    GO.clear()
    _, maker = told("olhos verdes, 28 anos", "Lia Nova")
    ended(maker, lambda maker: "cabelo" in maker.line.text())
    assert "homem ou mulher" in maker.line.text(), "nobody said, so it is said what was taken"
    threading.Timer(0.2, GO.set).start()
    ENDS["code"] = 1
    maker.halt.click()
    ENDS["code"] = 0
    assert not maker.busy and maker.job.state == "stopped" and "Parado" in maker.line.text() and "parle-lianova-casa" not in DESK.pages["people"].tiles


if __name__ == "__main__":
    editor_small.run(globals())
