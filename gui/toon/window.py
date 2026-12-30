"""
    License information: data/licenses/makehuman_license.txt

    The cartoon editor. `Editor` is what the tabs talk to: it holds the person, the way back and the figure, and is the only one that changes the document. `Desk` is
    all one sees, in one widget, so that it can stand in a window of its own (`ToonWindow`, `toon_editor.py`) or in that of MakeHuman.

    A tab is a file `gui/toon/panels/<name>.py` with a class `Panel` (`gui.toon.widgets.Page`), named as in TABS. One that is not there is not shown; it is read when it is
    first opened, so that a heavy one costs nobody else anything.
"""
import importlib
import importlib.util
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QButtonGroup, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget

from core.toon import library, places, simple_shape
from core.toon.figure import Figure, shape_rules
from core.toon.helper import Helper
from core.toon.history import History
from core.toon.person import Person
from core.toon.workshop import Workshop
from gui.toon import widgets, words
from gui.toon.people import People
from gui.toon.touch import Puller
from gui.toon.view import View
from gui.toon.words import say

TABS = ("people", "body", "face", "skin", "hair", "clothes", "worn", "play", "mix", "export")
LOOKS = ("whole", "bust", "face", "back")
# Those where something is chosen that has to be made.
MAKING = ("skin", "hair", "clothes", "worn")
# What was made in so many milliseconds the last time is made again and again while somebody drags its slider.
BLINK = 250.0


class Editor(QObject):
    """What a tab may use: `person` (to read), `start` (the same person as they were at the start), `figure`, `view`, and the functions here."""
    changed = Signal(object, list, bool)     # the person, the paths where something else is said now, and whether it goes on
    opened = Signal()                        # somebody else is there
    said = Signal(str)                       # a line for who uses it
    awaiting = Signal(list)                  # the parts that are not yet on the figure as the document has them; none: all is as it says
    _came = Signal(object)                   # a message of the helper, on its way from the thread that heard it

    def __init__(self, view, beside=False):
        """`beside`: the pieces are made in a process of their own (`core/toon/helper.py`), as in the program; else here, while everything else waits."""
        super().__init__()
        self.view, self.sliders = view, simple_shape.sliders()
        self.person, self.start, self.figure, self.history, self.path = Person(), Person(), None, History(Person()), None
        self.workshop, self.told, self.glb = None, {}, None
        self.later = QTimer(self, singleShot=True, interval=40)
        self.later.timeout.connect(self._make)
        self.helper = Helper(self._came.emit) if beside else None
        self._came.connect(self._heard, Qt.ConnectionType.QueuedConnection)
        self.awaited, self.past, self.unheard, self.due = [], False, [], None
        self.shortly = QTimer(self, singleShot=True, interval=100)
        self.shortly.timeout.connect(self._photograph)

    # ---- whom one works on

    def open(self, name):
        """Opens somebody: a name of the library, the path of a GLB, or of a document. Gives back whether it went well; who was there stays if not."""
        self.photograph()
        began = time.perf_counter()
        try:
            own = Path(str(name)).suffix.lower() == ".json"
            person = Person.read(name) if own else Person.start(str(name))
            glb = places.glb(person.get("base"))
            if glb is None:
                raise FileNotFoundError(say("no_figure"))
            figure = Figure.read(glb)
            figure.sex = person.get("sex")
        except (OSError, ValueError, KeyError) as wrong:
            traceback.print_exc()
            self.said.emit(say("not_opened", name=Path(str(name)).stem, why=wrong))
            return False
        self.person, self.figure, self.history, self.path, self.glb = person, figure, History(person), Path(name) if own else None, glb
        self.start = Person.start(person.get("base"))
        self.workshop, self.past, self.unheard, self.due = Workshop(figure, self.start), False, [], None
        self.view.show_figure(figure, self.sliders, self.view.last or "whole")
        self.view.show_shape(person.drawn())
        self._pieces(None, False)
        self.told["open"] = 1000 * (time.perf_counter() - began)
        self.opened.emit()
        self.changed.emit(person, [], False)
        return True

    def save(self):
        """Writes the person among one's own. The first time under a new name, afterwards into the same file. First it is said that all is safe, then comes the picture."""
        self.before(False)
        try:
            self.path = library.save(self.person, self.path)
        except OSError as wrong:
            self.said.emit(say("not_saved", why=wrong))
            return False
        self.history.keep()
        self.said.emit(say("saved", name=self.person.get("name") or self.path.stem))
        self.changed.emit(self.person, [], False)
        self.shortly.start()
        return True

    def photograph(self):
        """If the picture of who was just saved is still to be taken, then now: they are about to go."""
        if self.shortly.isActive():
            self.shortly.stop()
            self._photograph()

    def _photograph(self):
        """The picture for the library: small there, so a few laid over each other are enough. With what is still being made it is taken once more."""
        self.view.picture(384, 480, "bust", 6).save(str(self.path.with_suffix(".png")))
        self.due = self.path if self.awaited else None
        self.changed.emit(self.person, [], False)

    def close(self):
        """Nobody looks any more: the helper ends. The next piece that is wanted starts another one."""
        self.photograph()
        if self.helper:
            self.helper.close()

    # ---- the document

    def change(self, path, value, going_on=False, title="change"):
        """The only way to change anything: says `value` at `path` in the document (None: nothing, so it is as in the base), as one step back. `going_on` while a
        slider is dragged: all of that is one step. `title` is the word on the control, for the arrow back."""
        self.change_all({path: value}, title, going_on)

    def change_all(self, values, title="change", going_on=False):
        """Several places at once, as one step: a set of clothes, somebody drawn by lot."""
        if going_on:
            self.view.glow()
        changed = self.history.change(values, title, going_on)
        if changed or not going_on:
            self._show(changed, going_on)

    def undo(self):
        title = self.history.next_undo
        paths = self.history.undo()
        if paths:
            self.said.emit(say("undone", what=say(title).lower()))
            self._show(paths)

    def redo(self):
        title = self.history.next_redo
        paths = self.history.redo()
        if paths:
            self.said.emit(say("redone", what=say(title).lower()))
            self._show(paths)

    def about_to(self, path=None):
        """The mouse rests on the control of that place (None: it went away). What it changes lights up softly on the figure, and is made ready, so that the first picture
        of a drag comes as fast as the others."""
        first, _, name = (path or "").partition(".")
        if self.figure:
            self.view.glow(name if first == "shape" else None)

    def get_ready(self, paths):
        """Somebody is about to use these places: what takes a moment is worked out beside the window."""
        if self.view.shaped:
            self.view.shaped.prepare([path.split(".")[1] for path in paths if path.startswith("shape.")])

    def get_ready_to_make(self):
        """Somebody is about to choose something that has to be made: the helper starts, or reads who is open now."""
        if self.helper and self.figure and not self.helper.knows(self.figure):
            self._make()

    def before(self, yes):
        """Shows the person as at the start, for as long as somebody holds the button: shape, hair, clothes and colours."""
        if self.figure is None or yes == self.past:
            return
        self.past = yes
        self.figure.as_it_was(yes)
        self.view.show_pieces({} if yes else self.person.drawn())
        if not yes:
            unheard, self.unheard = self.unheard, []
            for message in unheard:
                self._heard(message)

    def _show(self, paths, going_on=False):
        began = time.perf_counter()
        self.before(False)
        if any(path.split(".")[0] in ("shape", "libras_hands") for path in paths):
            self.view.show_shape(self.person.drawn())
        self._pieces(paths, going_on)
        self.changed.emit(self.person, paths, going_on)
        self.told["change"] = 1000 * (time.perf_counter() - began)

    # ---- pieces that are not those of the GLB

    def _pieces(self, paths, going_on):
        """Has the parts made anew that hang on those places of the document (None: on any). What can be seen of it at once is shown at once."""
        if self.workshop is None:
            return
        wanted = self.workshop.wanted(self.person, paths)
        waiting = [part for part in wanted if not self.workshop.quickly(part, self.person)]
        if wanted:
            self.view.show_pieces()
        if waiting and not going_on:
            self.later.start()
        elif waiting and self.helper and not self.later.isActive() and all(self.told.get(part, 2 * BLINK) < BLINK for part in waiting):
            # The hand goes on, and the piece comes along.
            self.later.start()
        self._still_awaited()

    def _still_awaited(self):
        """Tells what is being made, if that is not what it was."""
        awaited = self.workshop.wanted(self.person)
        if awaited != self.awaited:
            self.awaited = awaited
            self.awaiting.emit(awaited)
        if self.due and not awaited:
            if not self.history.unsaved:
                self._photograph()
            self.due = None

    def make_now(self):
        """Shows the person as the document says, and comes back when all of it is made: for who takes pictures."""
        if self.workshop:
            self._pieces(None, True)
            if self.awaited:
                self._make()
            while self.awaited:
                QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents)

    def _make(self):
        """Has all made that is still wanted: by the helper, and then it comes part for part (`_heard`), or here."""
        self.later.stop()
        if self.helper:
            return self.helper.ask(self.figure, self.glb, self.start, self.person, self.workshop.wanted(self.person))
        for part in self.workshop.wanted(self.person):
            began, person = time.perf_counter(), self.person.copy()
            try:
                self.workshop.put(part, person, self.workshop.make(part, person))
            except Exception:  # noqa: BLE001 - somebody else's file
                self._not_made(part, traceback.format_exc())
            self.told[part] = 1000 * (time.perf_counter() - began)
        self.view.lay(None)
        self.view.show_pieces()
        self._still_awaited()

    def _heard(self, message):
        """The helper has made something. What the document does not say any more is kept for the way back."""
        if self.past:
            # Somebody looks at how it was: it waits till they let go.
            return self.unheard.append(message)
        told = self.helper.read(message)
        if told is None:
            return
        still = told.part is not None and told.key in (None, self.workshop.key(told.part, self.person))
        if told.part is None:
            for part in self.workshop.wanted(self.person) if told.wrong else ():
                self._not_made(part, told.wrong)
        elif told.pieces is None:
            if still:
                self._not_made(told.part, told.wrong)
        elif not still:
            self.workshop.keep(told.key, told.pieces)
        else:
            self.told[told.part] = told.took or self.told.get(told.part, 0.0)
            self.workshop.put(told.part, self.person, told.pieces)
            self.view.lay(None)
            self.view.show_pieces()
        self._still_awaited()

    def _not_made(self, part, why):
        """The figure stays as it is, and the reason stands where the program was started."""
        print(why, file=sys.stderr)
        self.said.emit(say("not_made", what=say(f"part_{part}")))
        self.workshop.made[part] = self.person.copy()


class PlainSliders(widgets.Page):
    """The sliders there are for the body or for the face: a section for each group, with those one needs most, and the others of it under "Mais". Who presses on the
    figure comes to the group that belongs there. (It is that tab as long as it has no file of its own, and what such a file can start from.)"""
    # Of the groups with more than a handful, those that come first.
    FIRST = {"head": ("forehead_high", "forehead_wide", "skull_high", "skull_wide", "skull_back"), "eyes": ("eyes_big", "eyes_high", "eyes_apart", "eyes_up", "eyes_tilt"),
             "nose": ("nose_long", "nose_wide", "nose_tip_big", "nose_tip_up", "nose_bridge", "nose_out"), "mouth": ("mouth_wide", "mouth_up", "lip_upper", "lip_lower", "mouth_corners"),
             "trunk": ("chest_wide", "bust_big", "waist_wide", "belly", "hips_wide", "buttocks")}

    def __init__(self, editor, title="body"):
        super().__init__(editor)
        self.title, self.look = title, "bust" if title == "face" else None
        self.groups, self.of, titles = {}, {}, getattr(shape_rules(), "GROUPS", {})
        for name, slider in editor.sliders.items():
            if not getattr(slider, "side", "") and getattr(slider, "tab", "body") == title:
                self.of[name] = slider.group
        for group in dict.fromkeys(self.of.values()):
            section = self.groups[group] = self.section(titles.get(group) or (f"group_{group}" if f"group_{group}" in words.WORDS else group))
            names = [name for name, of in self.of.items() if of == group]
            first = [name for name in self.FIRST.get(group, ()) if name in names] or names[:6]
            self._rows(section, first)
            if len(first) < len(names):
                self._rows(section.more(), [name for name in names if name not in first])

    def _rows(self, into, names):
        for name in names:
            slider = self.editor.sliders[name]
            ends = getattr(slider, "ends", None)
            into.slider(f"shape.{name}", slider.label, slider.low, slider.high, 0.0, ends=ends and [{word: pair[side] for word, pair in ends.items()} for side in (0, 1)])
            if name == "hands_big":
                into.switch("libras_hands", "libras_hands").setToolTip(say("libras_hands_tip"))

    def touched(self, hit):
        name = hit and self.editor.view.shaped.belongs(hit.place, self.of)
        if name:
            self.groups[self.of[name]].open()


class Desk(QWidget):
    """The whole editor: above what goes for all, at the left the tabs and the page of the one that is open, and the figure."""

    PULLING = False                 # the button for pulling at the figure: shown once the tables of the face are there (`touch.Puller`)

    def __init__(self, own_format=True, beside=False, tabs=None):
        """`tabs`: only these of TABS are shown (None: all that are there)."""
        super().__init__()
        self.only = tabs
        self.setObjectName("toon")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(widgets.STYLE)
        self.view = View(own_format=own_format)
        self.editor = Editor(self.view, beside)
        self.pages, self.knobs, self.page = {}, {}, None
        all_ = QVBoxLayout(self)
        all_.setContentsMargins(0, 0, 0, 0)
        all_.setSpacing(0)
        all_.addWidget(self._bar())
        below = QHBoxLayout()
        below.setSpacing(0)
        self.side = QStackedWidget()
        self.side.setObjectName("side")
        self.side.setFixedWidth(widgets.Page.WIDE)
        below.addWidget(self._tabs())
        below.addWidget(self.side)
        below.addWidget(self.view, 1)
        all_.addLayout(below, 1)
        self._over_the_view()
        self.editor.changed.connect(self._changed)
        self.editor.opened.connect(lambda: self.view.last in LOOKS and self.look(self.view.last))
        self.editor.said.connect(self.tell)
        self.editor.awaiting.connect(self._awaiting)
        for keys, action in (("Ctrl+Z", self.editor.undo), ("Ctrl+Shift+Z", self.editor.redo), ("Ctrl+Y", self.editor.redo), ("Ctrl+S", self.editor.save), ("Ctrl+O", lambda: self.open_tab("people")), *((str(number + 1), lambda word=word: self.look(word)) for number, word in enumerate(LOOKS))):
            QShortcut(QKeySequence(keys), self, action, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view.looked.connect(lambda: self.looks.checkedButton() and self._nowhere())
        self.view.clicked.connect(lambda hit: self.page is not None and self._ask("touched", hit))
        self.view.installEventFilter(self)
        self.installEventFilter(self)

    # ---- the parts of it

    def _bar(self):
        bar = QWidget()
        bar.setObjectName("bar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        bar.setFixedHeight(54)
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(6)
        self.name = QLineEdit()
        self.name.setFixedWidth(200)
        self.name.setMaxLength(40)
        self.name.setPlaceholderText(say("name"))
        self.name.setAccessibleName(say("name"))
        self.name.textEdited.connect(lambda text: self.editor.change("name", text or None, True, "name"))
        self.name.editingFinished.connect(lambda: self.editor.change("name", self.name.text() or None, False, "name"))
        # With Enter it is said: the keys are for the figure again.
        self.name.returnPressed.connect(self.view.setFocus)
        self.back, self.forth = widgets.small("undo", self.editor.undo, "undo", 22, widgets.TEXT), widgets.small("redo", self.editor.redo, "redo", 22, widgets.TEXT)
        self.was = widgets.button("before", tip="before_tip")
        self.was.setIcon(widgets.icon("before"))
        self.was.pressed.connect(lambda: self.editor.before(True))
        self.was.released.connect(lambda: self.editor.before(False))
        self.keep = widgets.button("save", action=self.editor.save)
        self.out = widgets.button("export", "first", lambda: self.open_tab("export"))
        row.addWidget(self.name)
        row.addSpacing(10)
        for one in (self.back, self.forth):
            row.addWidget(one)
        row.addStretch()
        for one in (self.was, self.keep, self.out):
            row.addWidget(one)
        self.out.setVisible(self._shown("export"))
        return bar

    def _there(self, name):
        """Whether that tab has a file of its own."""
        return importlib.util.find_spec(f"gui.toon.panels.{name}") is not None

    def _shown(self, name):
        """Whether that tab stands at the left: it has a file of its own, or is one of the three that are made here; and it is one of those that were asked for."""
        here = name == "people" or name in ("body", "face") and any(getattr(slider, "tab", "body") == name for slider in self.editor.sliders.values())
        return (here or self._there(name)) and (self.only is None or name in self.only)

    def _tabs(self):
        side = QWidget()
        side.setObjectName("tabs")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        side.setFixedWidth(88)
        column = QVBoxLayout(side)
        column.setContentsMargins(6, 10, 6, 10)
        column.setSpacing(4)
        group = QButtonGroup(self)
        for name in TABS:
            if not self._shown(name):
                continue
            knob = QToolButton()
            knob.setObjectName("tab")
            knob.setText(say(name))
            knob.setIcon(widgets.icon(name))
            knob.setIconSize(QSize(26, 26))
            knob.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            knob.setCheckable(True)
            knob.setCursor(Qt.CursorShape.PointingHandCursor)
            knob.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            knob.setFixedHeight(58)
            knob.clicked.connect(lambda checked=False, name=name: self.open_tab(name))
            group.addButton(knob)
            column.addWidget(knob)
            self.knobs[name] = knob
        column.addStretch()
        return side

    def _over_the_view(self):
        """What lies on the picture: the four views, the line that tells what happened, and the one that tells what is being made."""
        grid = QGridLayout(self.view)
        grid.setContentsMargins(16, 16, 16, 16)
        self.looks = QButtonGroup(self)
        row = QHBoxLayout()
        row.setSpacing(4)
        for number, word in enumerate(LOOKS):
            knob = QToolButton()
            knob.setObjectName("look")
            knob.setText(say(f"look_{word}"))
            knob.setToolTip(f"{say('look_tip')} ({number + 1})")
            knob.setCheckable(True)
            knob.setCursor(Qt.CursorShape.PointingHandCursor)
            knob.clicked.connect(lambda checked=False, word=word: self.look(word))
            self.looks.addButton(knob, number)
            row.addWidget(knob)
        self.pull = QToolButton()
        self.pull.setObjectName("look")
        self.pull.setText(say("pull"))
        self.pull.setIcon(widgets.icon("pull", widgets.WARM))
        self.pull.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.pull.setToolTip(say("pull_tip"))
        self.pull.setCheckable(True)
        self.pull.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pull.toggled.connect(self.pulling)
        self.pull.hide()
        row.addSpacing(18)
        row.addWidget(self.pull)
        self.puller = Puller(self.editor, self._pullable, self._pulls, lambda: self.tell(say("pull_nothing")), lambda hit: self._ask("touched", hit))
        self.toast = QLabel()
        self.toast.setObjectName("toast")
        self.toast.hide()
        self.quiet = QTimer(self, singleShot=True, interval=3500)
        self.quiet.timeout.connect(self.toast.hide)
        self.making = QLabel()
        self.making.setObjectName("toast")
        self.making.hide()
        self.slow = QTimer(self, singleShot=True, interval=400)
        self.slow.timeout.connect(self.making.show)
        self.view.covered = 16 + self.looks.button(0).sizeHint().height() + 8
        grid.addWidget(self.making, 0, 0, Qt.AlignmentFlag.AlignHCenter)
        grid.setRowStretch(1, 1)
        grid.addWidget(self.toast, 2, 0, Qt.AlignmentFlag.AlignHCenter)
        grid.addLayout(row, 3, 0, Qt.AlignmentFlag.AlignHCenter)

    # ---- what one does

    def look(self, word):
        self.view.look(word)
        self.looks.button(LOOKS.index(word)).setChecked(True)

    def _pullable(self):
        """The sliders one can pull at on the page that is open: all it has. (Those for one side alone are left to the page.)"""
        names = [row.path.split(".", 1)[1] for row in self.page.every() if str(getattr(row, "path", "")).startswith("shape.")] if self.page is not None else []
        return [name for name in names if name in self.editor.sliders and not getattr(self.editor.sliders[name], "side", "")]

    def _can_pull(self):
        """Another page is open: whether one can pull there at the figure, and what the hand does on it."""
        own = getattr(self.page, "tool", None)
        self.pull.setVisible(self.PULLING and own is None and bool(self._pullable()))
        self.view.use(self.puller if own is None and self.pull.isChecked() and not self.pull.isHidden() else own)
        if self.view.tool is self.puller:
            self.editor.get_ready([f"shape.{name}" for name in self._pullable()])

    def pulling(self, yes):
        self._can_pull()
        if yes:
            self.tell(say("pull_on"))

    def _pulls(self, name):
        self._ask("show_row", f"shape.{name}")
        self.tell(say(self.editor.sliders[name].label))

    def _nowhere(self):
        """Turned by hand, it is none of the four views any more."""
        self.looks.setExclusive(False)
        self.looks.checkedButton().setChecked(False)
        self.looks.setExclusive(True)

    def tell(self, line, long_=3500):
        self.toast.setText(line)
        self.toast.show()
        self.quiet.start(long_)

    def _awaiting(self, parts):
        """What takes more than a moment is told of: until it is there the figure wears what it had on before."""
        if not parts:
            self.slow.stop()
            self.making.hide()
            return
        self.making.setText(say("making", what=", ".join(say(f"part_{part}") for part in parts)))
        if self.making.isHidden() and not self.slow.isActive():
            self.slow.start()

    def open_tab(self, name):
        """Opens a tab, and reads its file the first time. Gives back its page, or None if it could not be read: then who made it finds out why where the program was
        started, and who uses the editor goes on with the other tabs."""
        if name not in self.pages:
            try:
                if name == "people":
                    page = People(self)
                elif self._there(name):
                    found = importlib.import_module(f"gui.toon.panels.{name}")
                    words.add(getattr(found, "WORDS", {}))
                    page = found.Panel(self.editor)
                else:
                    page = PlainSliders(self.editor, name)
                page.show_person(self.editor.person)
            except Exception:  # noqa: BLE001 - somebody else's tab: whatever is wrong with it, the others go on
                traceback.print_exc()
                if name in self.knobs:
                    self.knobs[name].setEnabled(False)
                return None
            self.pages[name] = page
            self.side.addWidget(page)
            page.open_first()
        page = self.pages[name]
        if self.page is not None and self.page is not page:
            self._ask("left")
        self.page = page
        self._ask("show_person", self.editor.person)
        self.side.setCurrentWidget(page)
        self.view.lay(None)
        self._can_pull()
        if name in self.knobs:
            self.knobs[name].setChecked(True)
        if name in MAKING:
            self.editor.get_ready_to_make()
        if getattr(page, "look", None) and self.editor.figure and page.look != self.view.last:
            self.look(page.look)
        return page

    def _ask(self, what, *told):
        """Has the page that is open do something. If that breaks, who made it finds out why where the program was started, and the rest goes on."""
        try:
            getattr(self.page, what)(*told)
        except Exception:  # noqa: BLE001 - somebody else's tab
            traceback.print_exc()

    def begin(self, name=None, tab=None):
        """Somebody is on the screen from the start: whom one names, else who was worked on last, else the first there is; and all the others are a press away."""
        first = name or next((entry.path for entry in library.entries()), None)
        if first:
            self.editor.open(first)
        # Else the first thing one types would become the name of whoever is there.
        self.view.setFocus()
        return self.open_tab(tab or ("body" if name else "people"))

    def _changed(self, person, paths, going_on):
        if self.page is not None:
            self._ask("show_person", person)
        if not self.name.hasFocus():
            self.name.setText(person.get("name"))
        history = self.editor.history
        self.back.setEnabled(bool(history.done))
        self.forth.setEnabled(bool(history.undone))
        self.back.setToolTip(f"{say('undo')}: {say(history.next_undo).lower()}" if history.done else say("nothing_undo"))
        self.forth.setToolTip(f"{say('redo')}: {say(history.next_redo).lower()}" if history.undone else say("nothing_redo"))
        window = self.window()
        if isinstance(window, ToonWindow):
            window.setWindowTitle(f"{person.get('name') or say('editor')}[*] - {say('editor')}")
            window.setWindowModified(history.unsaved)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == Qt.Key.Key_A and not event.modifiers() and not event.isAutoRepeat():
            self.editor.before(event.type() == QEvent.Type.KeyPress)
            return True
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_P and not event.modifiers() and not event.isAutoRepeat() and not self.pull.isHidden():
            self.pull.toggle()
            return True
        if event.type() == QEvent.Type.KeyPress and not event.modifiers() and sys.platform == "win32" and 0 <= event.nativeScanCode() - 2 < len(LOOKS):
            # On a French keyboard the keys 1 to 4 say & é " ' as long as nobody holds shift: they are known by where they lie.
            self.look(LOOKS[event.nativeScanCode() - 2])
            return True
        if event.type() == QEvent.Type.WindowDeactivate and watched is self:
            # Another window came before this one while the key was down: it will not hear that it was let go.
            self.editor.before(False)
        return super().eventFilter(watched, event)

    def may_go(self):
        """Asks what to do with changes nobody saved; whether one may go on."""
        if not self.editor.history.unsaved:
            return True
        ask = QMessageBox(self.window())
        ask.setStyleSheet(widgets.STYLE + f"QMessageBox {{ background: {widgets.PANEL}; }}")
        ask.setText(say("keep_question", name=self.editor.person.get("name") or say("editor")))
        keep, drop = ask.addButton(say("keep"), QMessageBox.ButtonRole.AcceptRole), ask.addButton(say("drop"), QMessageBox.ButtonRole.DestructiveRole)
        ask.addButton(say("cancel"), QMessageBox.ButtonRole.RejectRole)
        ask.setDefaultButton(keep)
        ask.exec()
        return self.editor.save() if ask.clickedButton() is keep else ask.clickedButton() is drop


class ToonWindow(QMainWindow):
    """The editor in a window of its own."""

    def __init__(self, beside=False, tabs=None):
        super().__init__()
        self.desk = Desk(beside=beside, tabs=tabs)
        self.setCentralWidget(self.desk)
        self.setWindowIcon(widgets.icon("face", widgets.WARM, 64))
        self.setWindowTitle(say("editor"))
        self.resize(1240, 820)

    def closeEvent(self, event):
        if self.desk.may_go():
            self.desk.editor.close()
            event.accept()
        else:
            event.ignore()
