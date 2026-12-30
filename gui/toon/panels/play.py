"""
    License information: data/licenses/makehuman_license.txt

    Trying it out (tab): faces to choose and to mix by hand, a sentence one types and the figure says, and the clips there are. Nothing of it goes into the document, and what
    one has tried is gone when one goes to another tab (`left`).

    What there is and how it is called stands in `core/toon/acting.py`, how a sentence becomes a mouth that moves in `core/toon/speech.py`; here is only what is shown when.
    There is no sound.
"""
import copy
import json
import time
from types import SimpleNamespace

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QTextCursor
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QTextEdit, QVBoxLayout, QWidget

from core.toon import acting
from core.toon.speech import SHAPES, Speech, smooth
from gui.toon import widgets
from gui.toon.words import say

WORDS = {"play_talk": ("Falar", "Speak"), "play_stop": ("Parar", "Stop"), "play_slow": ("Devagar", "Slowly"), "play_spin": ("Girar", "Turn"),
         "play_gestures": ("Com gestos", "With gestures"), "play_hint": ("Escreva uma frase e aperte Enter", "Type a sentence and press Enter"),
         "play_try": ("Ou escolha uma:", "Or choose one:"), "play_both": ("Os dois lados juntos", "Both sides together"),
         "play_left": ("{what}, lado esquerdo", "{what}, left side"), "play_right": ("{what}, lado direito", "{what}, right side")}
SENTENCES = ("Fala, meu camarada! Bora pra Lapa?", "Bom dia! Quanto é a água de coco?", "Cê tá vindo pra praia, né?", "Boa noite! Uma mesa pra dois, por favor.",
             "Que vista linda! Olha o Pão de Açúcar!")
# What runs beside a sentence with gestures, how fast things go slowly, and how fast the figure turns by itself (degrees a second).
GESTURES, SLOW, SLOW_TALK, SPIN = "talkConversation", 0.5, 0.7, 30.0
# The views from near to far.
VIEWS = ("face", "bust", "whole")
# All the expressions this page moves.
MOVED = set(SHAPES) | {name + side for does in [look.does for look in acting.FACES.values()] + [dict(moved) for moved in acting.BY_HAND.values()]
                       for name in does for side in ("", *acting.SIDES)}
STYLE = f"""
QPushButton#clip {{ padding: 6px 8px; text-align: left; }}
QPushButton#clip:checked, QPushButton#above:checked {{ border-color: {widgets.WARM}; }}
QPushButton#above {{ padding: 6px 4px; }}
QPlainTextEdit {{ background: {widgets.RAISED}; border: 1px solid {widgets.LINE}; border-radius: 6px; padding: 4px 6px;
                  selection-background-color: {widgets.WARM}; selection-color: {widgets.WARM_TEXT}; }}
QPlainTextEdit:focus {{ border-color: {widgets.WARM}; }}
"""
widgets.ICONS.update({"slow": '<circle cx="12" cy="12.500" r="8"/><path d="M12 8v4.500l3 2M9.500 2.500h5"/>',
                      "spin": '<path d="M4 12c0-2 3.600-3.600 8-3.600s8 1.600 8 3.600-3.600 3.600-8 3.600M12 12.800l-2.800 2.800L12 18.400"/>'})


class Player(QObject):
    """What the face does at every moment: it goes over from one expression to the next, and speaks with it. Its clock runs only as long as something moves."""
    heard = Signal(object)                 # which letters of the text are being said (from, to); None in a pause and at the end
    ended = Signal()                       # a sentence is over
    OVER = 0.25

    def __init__(self, view, now=time.perf_counter):
        super().__init__()
        self.view, self.now = view, now
        self.was, self.goal, self.since, self.over = {}, {}, 0.0, 0.0
        self.speech, self.begun, self.shown = None, 0.0, {}
        self.clock = QTimer(self, interval=33)
        self.clock.timeout.connect(self.tick)

    def face(self, weights, over=OVER):
        """Goes to that expression, in so many seconds."""
        self.was, self.goal, self.since, self.over = self._face()[0], dict(weights), self.now(), over
        self._go()

    def speak(self, speech):
        self.speech, self.begun = speech, self.now()
        self._go()

    def hush(self):
        """Stops in the middle of a word."""
        if self.speech:
            self._said()
            self._go()

    def _said(self):
        """Nothing more is said: from what the mouth does now the face goes back to what it was."""
        self.speech = None
        self.was, self.since, self.over = self.shown, self.now(), self.OVER
        self.heard.emit(None)

    def rest(self):
        """All as if nothing had been tried."""
        self.clock.stop()
        self.was, self.goal, self.shown, self.speech, self.since, self.over = {}, {}, {}, None, self.now(), 0.0
        self.view.show_face({})

    def _go(self):
        self.tick()
        if self.speech or self.now() - self.since < self.over:
            self.clock.start()

    def _face(self):
        """The expression alone, on its way to the next, and whether it is there."""
        gone = self.now() - self.since
        if not 0 <= gone < self.over:
            return self.goal, True
        return acting.between(self.was, self.goal, float(smooth(gone / self.over))), False

    def tick(self):
        at = self.now() - self.begun
        if self.speech and at >= self.speech.length:
            self._said()
            self.ended.emit()
        face, there = self._face()
        if self.speech:
            # (Not at once: a broad smile gets less as the mouth sets out to speak.)
            face = acting.between(face, acting.speaking(face, self.speech.at(at)), float(smooth(at / self.OVER)))
            self.heard.emit(self.speech.letters_at(at))
        self.shown = face
        known = self.view.figure.expressions
        self.view.show_face({name: much for name, much in face.items() if name in known})
        if there and self.speech is None:
            self.clock.stop()


class Trial:
    """What the rows of a page ask of an editor (`widgets.Row`), for what is only tried: here they move the face on the screen, and the document stays as it is. `face`
    is what the expressions of the figure are at; a name without a side stands for both."""

    def __init__(self, changed):
        self.face, self.switches, self.there, self.changed = {}, {"both": True, "gestures": False}, (), changed
        rest = dict(self.switches)
        self.person, self.start = self, SimpleNamespace(get=lambda path: rest.get(path, 0.0), said=lambda path: rest.get(path) or None)

    def sides(self, path):
        """The expressions of this figure a row moves."""
        return tuple(acting.spread({path: 1.0}, self.there))

    def get(self, path):
        return self.switches[path] if path in self.switches else max((self.face.get(one, 0.0) for one in self.sides(path)), default=0.0)

    def change(self, path, value, going_on=False, title=None):
        if path in self.switches:
            self.switches[path] = bool(value)
        else:
            moved = self.sides(path)
            self.face = {name: much for name, much in {**self.face, **dict.fromkeys(moved, value or 0.0)}.items() if much}
        self.changed(path, going_on)

    def about_to(self, path=None):
        pass


class Panel(widgets.Page):
    title, look = "play", "face"

    def __init__(self, editor):
        super().__init__(editor)
        self.setStyleSheet(STYLE)
        self.player, self.trial, self.clips, self.asked, self.text = Player(editor.view), Trial(self.tried), {}, None, ""
        self.warmed, self.went, self.looks, self.waiting = None, None, None, []
        self.taking = QTimer(self, singleShot=True)
        self.taking.timeout.connect(self._take)
        self.player.heard.connect(self.heard)
        self.player.ended.connect(self.silent)
        editor.opened.connect(self.anew)
        editor.awaiting.connect(lambda parts: self.warm())
        self._fill()

    # ---- the page

    def _fill(self):
        self.there = tuple(self.editor.figure.clips), tuple(self.editor.figure.expressions)
        self.trial.there = self.there[1]
        above = QWidget()
        row = QHBoxLayout(above)
        row.setContentsMargins(0, 6, 0, 4)
        row.setSpacing(6)
        self.still, self.slow, self.turning = (self._knob(word, drawing) for word, drawing in (("play_stop", "stop"), ("play_slow", "slow"), ("play_spin", "spin")))
        for knob in (self.still, self.slow, self.turning):
            row.addWidget(knob)
        self.slow.setCheckable(True)
        self.turning.setCheckable(True)
        self.still.clicked.connect(self.stop)
        self.slow.toggled.connect(self.slower)
        self.turning.toggled.connect(lambda yes: self.editor.view.spin(SPIN if yes else 0.0))
        self.add(above)
        self._face_part()
        self._talk_part()
        self.clips = {}
        for group, names in acting.by_groups(self.there[0]).items():
            part, knobs = self.section(acting.group_label(group)), []
            for name in names:
                # (The group goes along with each button: when one is pressed, the loop has gone on to the last.)
                knob = self.clips[name] = self._clip(say(acting.clip_label(name)), lambda name=name, group=group: self.play(name, group in acting.WITH_THE_FEET))
                knob.setCheckable(True)
                knob.setFixedWidth((self.INSIDE - 6) // 2)
                knobs.append(knob)
            part.add(widgets.Flow(knobs, 2, 6))

    def _knob(self, words, drawing):
        found = QPushButton(say(words))
        found.setObjectName("above")
        found.setIcon(widgets.icon(drawing))
        return found

    def _clip(self, text, action):
        found = QPushButton(text)
        found.setObjectName("clip")
        found.setToolTip(text)
        found.clicked.connect(lambda checked=False: action())
        return found

    def _face_part(self):
        part = self.section("face")
        self.faces = part.row(Faces(self.editor, self.chosen))
        # A slider for each, and for what has two sides one for each of them: seen are these or those (`_sides`).
        more = self.by_hand = part.row(widgets.More(self.trial, "more"))
        self.together, self.apart = [], []
        more.row(widgets.SwitchRow(self.trial, "both", "play_both"))
        for label, moved in acting.BY_HAND.items():
            there = [(name, words) for name, words in moved if self.trial.sides(name)]
            if there:
                more.heading(label)
            for name, words in there:
                row = more.slider(name, words, 0.0, 1.0)
                if name not in self.trial.there:
                    self.together.append(row)
                    self.apart += [more.slider(name + side, with_side(words, how), 0.0, 1.0) for side, how in (("Left", "play_left"), ("Right", "play_right"))]
        self._sides()

    def _sides(self):
        for rows, seen in ((self.together, self.trial.switches["both"]), (self.apart, not self.trial.switches["both"])):
            for row in rows:
                row.setVisible(seen)

    def _talk_part(self):
        part = self.section("play_talk")
        self.line = part.add(Line(say("play_hint")))
        self.line.asked.connect(self.talk)
        part.add(self._space(6))
        self.speaks = part.add(widgets.button("play_talk", "first", self.talk_or_stop))
        self.gestures = part.row(widgets.SwitchRow(self.trial, "gestures", "play_gestures"))
        part.note("play_try")
        for text in SENTENCES:
            part.add(self._space(4))
            part.add(self._clip(text, lambda text=text: (self.line.setPlainText(text), self.talk())))

    @staticmethod
    def _space(high):
        found = QWidget()
        found.setFixedHeight(high)
        return found

    def show_person(self, person):
        # Nothing here stands in the document: the rows ask for what is tried.
        super().show_person(self.trial)
        self.warm()

    def showEvent(self, event):
        super().showEvent(event)
        self.warm()

    def warm(self):
        """Makes ready what takes a moment, as soon as somebody sees the page and nothing on the figure is still being made."""
        figure = self.editor.figure
        if not self.isVisible() or figure is None or self.editor.awaited:
            return
        if self.warmed is not figure:
            # The first time a figure makes a face its expressions have to be worked out, a fifth of a second: here, so little of all of them that nobody sees it.
            self.warmed = figure
            self.editor.view.show_face(dict.fromkeys((name for name in figure.expressions if name in MOVED), 0.001))
            QTimer.singleShot(60, self.player.tick)
        looks = figure, json.dumps(self.editor.person.words, sort_keys=True, default=str)
        if looks != self.looks:
            self.looks, self.waiting = looks, list(acting.FACES)
        if self.waiting and not self.taking.isActive():
            self.taking.start(120)

    def _take(self):
        """The next picture of a face, on this very person: each smiles in a way of their own. Not while something moves: it takes as long as two or three pictures on the screen."""
        if self.waiting and self.isVisible() and not self.editor.awaited:
            if self.editor.view.running or self.player.clock.isActive():
                return self.taking.start(300)
            name = self.waiting.pop(0)
            self.faces.show_picture(name, Faces.taken(self.editor.view, name, 2 * self.faces.wide, 2 * self.faces.HIGH, fine=False))
            self.taking.start(5)

    def _see(self, word):
        """The view in which a thing is to be seen: farther off if this one is too near for it, and nearer again if it was this page that went away. A view somebody has
        chosen by hand stays, as long as it shows enough."""
        view, last = self.editor.view, self.editor.view.last
        now, wanted = (VIEWS.index(one) if one in VIEWS else len(VIEWS) for one in (last, word))
        if now < wanted or now > wanted and last == self.went:
            view.look(word)
            # (Then no button of the window says that it is still another one.)
            view.looked.emit()
            self.went = word

    # ---- faces

    def chosen(self, name):
        """One of the pictures: that face, and the sliders where it has them."""
        self._see("bust" if self.editor.view.running else "face")
        self.trial.face = acting.spread(acting.FACES[name].does, self.trial.there)
        self.player.face(self.trial.face)
        self._show_face(name)

    def tried(self, path, going_on):
        """One of the rows that only try something."""
        if path == "both":
            self._sides()
        elif path != "gestures":
            self.player.face(self.trial.face, 0.0 if going_on else 0.1)
        self._show_face(next((name for name, look in acting.FACES.items() if acting.spread(look.does, self.trial.there) == self.trial.face), None))

    def _show_face(self, name):
        self.faces.choose(name)
        self.show_person(None)

    # ---- a sentence

    def talk_or_stop(self):
        self.hush() if self.player.speech else self.talk()

    def talk(self):
        text = self.line.toPlainText()
        speech = Speech(text, SLOW_TALK if self.slow.isChecked() else 1.0)
        if not speech.length:
            return self.line.setFocus()
        view = self.editor.view
        self.text = text
        self.speaks.setText(say("play_stop"))
        if self.trial.switches["gestures"] and not view.running and GESTURES in self.clips:
            view.play(GESTURES, SLOW if self.slow.isChecked() else 1.0)
            self.asked = GESTURES
        self._see("bust" if view.running else "face")
        self.player.speak(speech)

    def hush(self):
        self.player.hush()
        self.silent()

    def silent(self):
        """Nothing is said any more: what ran only for that ends too."""
        self.speaks.setText(say("play_talk"))
        if self.asked and self.editor.view.clip == self.asked:
            self.editor.view.stop()
            self.editor.view.show_pose()
        self.asked = None

    def heard(self, letters):
        if self.line.toPlainText() == self.text:
            self.line.mark(letters and word_round(self.text, *letters))

    # ---- the clips

    def play(self, name, far=False):
        view = self.editor.view
        if view.running and view.clip == name:
            return self.stand()
        self.asked = None
        view.play(name, SLOW if self.slow.isChecked() else 1.0)
        self._show_clip(name)
        self._see("whole" if far else "bust")

    def stand(self):
        self.editor.view.stop()
        self.editor.view.show_pose()
        self._show_clip(None)

    def _show_clip(self, name):
        for one, knob in self.clips.items():
            knob.setChecked(one == name)

    def slower(self, yes):
        view = self.editor.view
        if view.running:
            view.play(view.clip, SLOW if yes else 1.0)

    # ---- all of it

    def stop(self):
        """The button: nothing moves any more; the face stays as one chose it."""
        self.hush()
        self.stand()
        self.turning.setChecked(False)

    def left(self):
        self.stop()
        self.player.rest()
        self.trial.face, self.went = {}, None
        self._show_face("calm")

    def anew(self):
        """Somebody else is there: nothing is tried on them yet, and they may have other clips."""
        self.left()
        if self.there != (tuple(self.editor.figure.clips), tuple(self.editor.figure.expressions)):
            self.empty()
            self._fill()
            self.open_first()
        self.warm()


def with_side(words, how):
    """The label of a slider in both languages, for one side of the face."""
    return tuple(WORDS[how][number].format(what=words[number]) for number in (0, 1))


def word_round(text, first, last):
    """From where to where the word goes in which those letters are."""
    while first > 0 and not text[first - 1].isspace():
        first -= 1
    while last < len(text) and not text[last].isspace():
        last += 1
    return first, last


class Line(QPlainTextEdit):
    """What is to be said: Enter says it. The word that is being said is marked, and where one is writing stays where it is."""
    asked = Signal()

    def __init__(self, hint):
        super().__init__()
        self.setPlaceholderText(hint)
        self.setFixedHeight(70)
        self.setTabChangesFocus(True)
        self.marked = None
        self.textChanged.connect(lambda: self.mark(None))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.asked.emit()
        else:
            super().keyPressEvent(event)

    def mark(self, letters):
        if letters == self.marked:
            return
        self.marked, marks = letters, []
        if letters:
            # Qt counts a letter outside of the first 65536 as two.
            at = [len(self.toPlainText()[:letter].encode("utf-16-le")) // 2 for letter in letters]
            one = QTextEdit.ExtraSelection()
            one.cursor = self.textCursor()
            one.cursor.setPosition(at[0])
            one.cursor.setPosition(at[1], QTextCursor.MoveMode.KeepAnchor)
            one.format.setBackground(QColor(widgets.WARM))
            one.format.setForeground(QColor(widgets.WARM_TEXT))
            marks.append(one)
        self.setExtraSelections(marks)


class Faces(QWidget):
    """The faces, three in a row, each with a picture that the page takes of who is there."""
    path, changed, COLUMNS, GAP, HIGH = "play.face", False, 3, 6, 84

    def __init__(self, editor, chosen):
        super().__init__()
        self.wide, self.tiles = (widgets.Page.INSIDE - self.GAP * (self.COLUMNS - 1)) // self.COLUMNS, []
        for name, look in acting.FACES.items():
            tile = widgets.Tile(look.label, None, self.wide, self.HIGH)
            tile.clicked.connect(lambda checked=False, name=name: chosen(name))
            self.tiles.append((tile, name))
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 2, 0, 4)
        box.addWidget(widgets.Flow([tile for tile, _ in self.tiles], self.COLUMNS, self.GAP))
        self.choose("calm")

    def choose(self, name):
        for tile, of in self.tiles:
            tile.setChecked(of == name)

    def show_person(self, person):
        """(The document says nothing of it.)"""

    def show_picture(self, name, image):
        next(tile for tile, of in self.tiles if of == name).show_picture(image)

    @staticmethod
    def taken(view, name, width, height, fine=True):
        """The picture of a face (a QImage), near, on who is there. What one looks at stays as it is."""
        eye, last, face = view.eye, view.last, view.face
        view.eye = copy.deepcopy(eye)
        view.show_face(acting.spread(acting.FACES[name].does, view.figure.expressions))
        view.look("face")
        view.eye.far *= 0.80
        view.eye.aim = view.eye.aim + (0, 0, 0.012)
        image = view.picture(width, height, fine=fine)
        view.eye, view.last = eye, last
        view.show_face(face)
        return image
