"""The tab for trying a person out (`gui/toon/panels/play.py`): run with `python tests/test_editor_play.py`. No window appears, and time goes as the test says."""
from types import SimpleNamespace

import editor_small

from PySide6.QtCore import Qt

APP = editor_small.application()
from PySide6.QtTest import QTest  # noqa: E402
from core.toon import simple_shape, workshop  # noqa: E402
simple_shape.sliders = lambda: {}
from core.toon import acting  # noqa: E402
from core.toon.speech import SHAPES, Speech  # noqa: E402
from gui.toon import window  # noqa: E402
from gui.toon.panels import play  # noqa: E402

workshop.files, window.Desk._there = lambda: [], lambda desk, name: name == "play"
WINDOW = editor_small.hidden(window.ToonWindow(), 1000, 760)
DESK = WINDOW.desk
EDITOR, VIEW = DESK.editor, DESK.view
# What the small person can do of a smile.
SMILE = acting.spread(acting.FACES["smile"].does, ("mouthSmileLeft", "mouthSmileRight"))
MUCH = SMILE["mouthSmileLeft"]


class Clock:
    """Time that stands still till somebody lets it go on."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def player():
    clock, shown = Clock(), []
    view = SimpleNamespace(show_face=shown.append, figure=SimpleNamespace(expressions=[*SHAPES, *SMILE, "browInnerUp"]))
    return play.Player(view, clock), clock, shown


def page():
    """The page with somebody in it on whom nothing has been tried."""
    assert EDITOR.open("cast-ana")
    found = DESK.open_tab("play")
    APP.processEvents()
    found.player.now = found.clock = Clock()
    found.left()
    DESK.look("face")
    return found


def later(found, seconds):
    """So much later, the page having been called as often as it would be."""
    for _ in range(max(1, round(30 * seconds))):
        found.clock.now += seconds / max(1, round(30 * seconds))
        found.player.tick()


row = lambda found, path: next(row for row in found.by_hand.every() if row.path == path)
chosen = lambda found: [name for tile, name in found.faces.tiles if tile.isChecked()]
running = lambda found: [name for name, knob in found.clips.items() if knob.isChecked()]


def test_a_face_comes_and_stays():
    one, clock, shown = player()
    one.face(SMILE)
    assert shown[-1] == dict.fromkeys(SMILE, 0.0) and one.clock.isActive()
    clock.now += one.OVER / 2
    one.tick()
    assert abs(shown[-1]["mouthSmileLeft"] - MUCH / 2) < 1e-9
    # Another one before it is there: from where the face is now.
    one.face({"browInnerUp": 1.0})
    assert abs(shown[-1]["mouthSmileLeft"] - MUCH / 2) < 1e-9 and shown[-1]["browInnerUp"] == 0
    clock.now += one.OVER
    one.tick()
    assert shown[-1] == {"browInnerUp": 1.0} and not one.clock.isActive(), "and nothing works any more"


def test_it_says_a_sentence_and_goes_back_to_the_face():
    one, clock, shown = player()
    heard, ended = [], []
    one.heard.connect(heard.append)
    one.ended.connect(lambda: ended.append(True))
    one.face(SMILE, 0.0)
    speech = Speech("Fala, meu camarada!")
    one.speak(speech)
    begun = len(shown) - 1
    while one.clock.isActive():
        clock.now += 1 / 60
        one.tick()
        assert clock.now < 100 + speech.length + 1, "it comes to an end"
    faces = shown[begun:]
    assert faces[0] == SMILE == {name: round(much, 9) for name, much in faces[-1].items() if much} and ended == [True] and heard[-1] is None
    assert max(face.get("viseme_aa", 0) for face in faces) > 0.5 and min(face["mouthSmileLeft"] for face in faces) < 0.3
    # (Lips shut for an m within three pictures: that is the speech, and the rest of the smile gives way with them. Nothing else may jump, nor what comes after it.)
    steps = lambda name, faces: max(abs(one.get(name, 0) - other.get(name, 0)) for one, other in zip(faces, faces[1:]))
    assert steps("mouthSmileLeft", faces) < 0.3 * steps("viseme_PP", faces) and all(steps(name, faces[-20:]) < 0.1 for name in {**faces[-20], **SMILE}), "nothing jumps"
    said = [letters for letters in heard if letters]
    assert speech.text[said[0][0]] == "F" and all(first < last for first, last in said)


def test_stopped_in_the_middle_of_a_word():
    one, clock, shown = player()
    one.speak(Speech("Papagaio"))
    clock.now += 0.4
    one.tick()
    was = shown[-1]
    one.hush()
    assert any(was.values()) and all(abs(shown[-1].get(name, 0) - much) < 1e-9 for name, much in was.items()), "from where the mouth is"
    clock.now += one.OVER
    one.tick()
    assert not any(shown[-1].values()) and not one.clock.isActive()


def test_the_pictures_of_the_faces():
    found = page()
    assert [name for _, name in found.faces.tiles] == list(acting.FACES) and chosen(found) == ["calm"]
    QTest.mouseClick(found.faces.tiles[1][0], Qt.MouseButton.LeftButton)
    later(found, 0.3)
    assert chosen(found) == ["smile"] and VIEW.face == SMILE and row(found, "mouthSmile").slide.value == MUCH
    assert not EDITOR.history.done, "nothing of it goes into the document"


def test_the_pictures_are_of_who_is_there():
    found = page()
    faces, was = [tile for tile, _ in found.faces.tiles], (VIEW.eye, VIEW.eye.far, VIEW.last)
    found.looks = None
    found.warm()
    for tile in faces:
        tile.show_picture(None)
    found.chosen("smile")
    found._take()
    assert not any(tile.shown for tile in faces), "not while something moves"
    later(found, 0.3)
    for _ in faces:
        found._take()
    shots = [tile.shown.toImage() for tile in faces]
    assert all(not shot.isNull() for shot in shots) and shots[0] != shots[1] and (VIEW.eye, VIEW.eye.far, VIEW.last) == was and VIEW.face == SMILE, "and nothing else has moved"
    found.warm()
    assert not found.waiting, "once"
    EDITOR.change("skin.tone", 0.9)
    assert found.waiting == list(acting.FACES), "and again when they look different"


def test_moved_by_hand():
    found = page()
    found.chosen("smile")
    later(found, 0.3)
    row(found, "mouthSmile").tell(0.3, True)
    assert VIEW.face == dict.fromkeys(SMILE, 0.3) and chosen(found) == [], "at once, and it is none of the pictures any more"
    row(found, "mouthSmile").tell(MUCH)
    later(found, 0.2)
    assert chosen(found) == ["smile"], "or it is again"
    row(found, "both").tell(False)
    seen = lambda: [one.path for one in found.by_hand.every() if not one.isHidden()]
    assert "mouthSmile" not in seen() and {"mouthSmileLeft", "mouthSmileRight", "jawOpen", "eyeBlinkLeft"} <= set(seen()) and "eyeWideLeft" not in seen()
    assert row(found, "mouthSmileLeft").slide.value == MUCH and row(found, "mouthSmileLeft").label.text() == "Sorriso, lado esquerdo"
    row(found, "mouthSmileLeft").give_back()
    later(found, 0.2)
    assert VIEW.face == {"mouthSmileRight": MUCH}
    row(found, "both").tell(True)
    assert "mouthSmile" in seen() and "mouthSmileLeft" not in seen() and VIEW.face == {"mouthSmileRight": MUCH}, "that alone moves nothing"


def test_a_sentence_one_types():
    found = page()
    found.talk()
    assert found.player.speech is None, "nothing written, nothing said"
    QTest.keyClicks(found.line, "Bom dia, Rio")
    QTest.keyClick(found.line, Qt.Key.Key_Return)
    assert found.line.toPlainText() == "Bom dia, Rio" and found.player.speech and found.speaks.text() == "Parar"
    words = set()
    while found.player.speech:
        later(found, 0.05)
        words |= {mark.cursor.selectedText() for mark in found.line.extraSelections()}
    assert words == {"Bom", "dia,", "Rio"} and not found.line.extraSelections() and found.speaks.text() == "Falar"
    assert found.line.textCursor().position() == len("Bom dia, Rio"), "who is writing goes on where they were"
    found.talk()
    later(found, 0.2)
    found.speaks.click()
    assert found.player.speech is None and found.speaks.text() == "Falar"
    # What one writes while it speaks is not what is being said: nothing is marked in it.
    found.talk()
    later(found, 0.2)
    QTest.keyClicks(found.line, "!")
    later(found, 0.1)
    assert found.player.speech and not found.line.extraSelections()


def test_a_word_beside_a_small_picture():
    """Qt counts what lies beyond the first 65536 letters as two."""
    line = play.Line("")
    line.setPlainText("\N{SMILING FACE WITH OPEN MOUTH} Oi, Zé")
    line.mark((2, 5))
    marked, = line.extraSelections()
    assert marked.cursor.selectedText() == "Oi,"
    assert play.word_round("Oi, Zé", 0, 1) == (0, 3) and play.word_round("Oi, Zé", 5, 6) == (4, 6)


def test_the_clips():
    found = page()
    assert list(found.clips) == ["Idle", "Walk"] and [part.knob.words for part in found.sections] == ["Rosto", "Falar", "Outros"]
    found.clips["Walk"].click()
    assert VIEW.running and VIEW.clip == "Walk" and running(found) == ["Walk"] and VIEW.last == "bust", "one sees more than the face"
    found.slow.click()
    assert VIEW.running and VIEW.speed == play.SLOW
    found.chosen("smile")
    assert VIEW.running and VIEW.last == "bust", "a face beside a clip"
    found.clips["Idle"].click()
    assert VIEW.clip == "Idle" and running(found) == ["Idle"]
    found.clips["Idle"].click()
    assert not VIEW.running and running(found) == [] and VIEW.clip == "idle"
    found.chosen("calm")
    assert VIEW.last == "face", "and back to it"
    DESK.look("whole")
    found.chosen("smile")
    assert VIEW.last == "whole", "but a view somebody has chosen stays"
    found.play("Walk", far=True)
    found.turning.click()
    assert VIEW.turning
    found.still.click()
    assert not (VIEW.running or VIEW.turning or running(found) or found.turning.isChecked()) and found.trial.face == SMILE, "the button stops what moves"


def test_with_gestures():
    found, was = page(), play.GESTURES
    play.GESTURES = "Walk"
    try:
        row_ = next(one for part in found.sections for one in part.every() if one.path == "gestures")
        row_.tell(True)
        found.line.setPlainText("Oi")
        found.talk()
        assert VIEW.running and VIEW.clip == "Walk" and VIEW.last == "bust"
        later(found, found.player.speech.length + 0.1)
        assert not VIEW.running, "they end with the sentence"
        found.clips["Idle"].click()
        found.talk()
        assert VIEW.clip == "Idle"
        later(found, found.player.speech.length + 0.1)
        assert VIEW.running and VIEW.clip == "Idle", "but a clip somebody has chosen goes on"
        row_.tell(False)
    finally:
        play.GESTURES = was


def test_all_is_gone_with_the_page():
    found = page()
    found.chosen("smile")
    found.play("Walk")
    found.turning.click()
    found.line.setPlainText("Boa noite")
    found.talk()
    later(found, 0.3)
    DESK.open_tab("worn")
    assert not (VIEW.face or VIEW.running or VIEW.turning or found.player.clock.isActive() or found.player.speech or found.line.extraSelections()) and VIEW.clip == "idle"
    assert found.line.toPlainText() == "Boa noite" and chosen(found) == ["calm"] and row(found, "mouthSmile").slide.value == 0
    assert EDITOR.person.words == EDITOR.start.words and not EDITOR.history.done


if __name__ == "__main__":
    editor_small.run(globals())
