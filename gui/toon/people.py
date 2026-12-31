"""
    License information: data/licenses/makehuman_license.txt

    The first tab: everybody there is, as pictures to press on. Over them somebody new can be told in a phrase (`Maker`). One's own people, who can be copied and taken away, then those
    who were made from a phrase, those of Rio and the others to start from.
"""
from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QMessageBox, QVBoxLayout, QWidget

from core.toon import library, newcomer, places
from gui.toon import widgets
from gui.toon.words import say

GROUPS = (("own", "own_people"), ("made", "made_people"), ("rio", "rio_people"), ("cast", "cast_people"))
# From so many people on one can look for a name.
MANY = 12


class Maker(QWidget):
    """A phrase and a name: somebody new is made of them (`core/toon/newcomer.py`) while one goes on working. `came` is called when they are there."""

    def __init__(self, came):
        super().__init__()
        self.came, self.job = came, None
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        heading = QLabel(say("new_person"))
        heading.setObjectName("heading")
        heading.setContentsMargins(0, 12, 0, 2)
        self.phrase, self.name = QLineEdit(), QLineEdit()
        for line, hint, called, longest in ((self.phrase, "new_phrase", "new_phrase_name", 400), (self.name, "new_name", "new_name", 40)):
            line.setPlaceholderText(say(hint))
            line.setAccessibleName(say(called))
            line.setToolTip(say(called))
            line.setMaxLength(longest)
            line.returnPressed.connect(self.go)
        self.phrase.textChanged.connect(lambda: self.show_job())
        self.button, self.halt = widgets.button("new_go", "first", self.go), widgets.button("new_halt", action=self.stop)
        beside = QHBoxLayout()
        beside.setSpacing(6)
        for one in (self.name, self.button, self.halt):
            beside.addWidget(one)
        self.line = QLabel()
        self.line.setObjectName("soft")
        self.line.setWordWrap(True)
        # What stands here is partly what somebody typed.
        self.line.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(heading)
        box.addWidget(self.phrase)
        box.addLayout(beside)
        box.addWidget(self.line)
        self.clock = QTimer(self, interval=250)
        self.clock.timeout.connect(self.look)
        QCoreApplication.instance().aboutToQuit.connect(self.close_down)
        self.show_job()

    @property
    def busy(self):
        return bool(self.job and self.job.state == "running")

    def go(self):
        if self.phrase.text().strip() and not self.busy:
            self.job = newcomer.Newcomer(self.phrase.text(), self.name.text())
            self.job.start()
            self.clock.start()
            self.show_job()

    def stop(self):
        if self.busy:
            self.job.stop()
            self.look()

    def close_down(self):
        self.clock.stop()
        if self.busy:
            self.job.stop()

    def look(self):
        """How far it is; when it has ended, once more and no longer."""
        ended = not self.busy
        if ended:
            self.clock.stop()
        self.show_job()
        if ended and self.job.state == "done":
            self.phrase.clear()
            self.name.clear()
            self.came()

    def show_job(self):
        job, lines = self.job, []
        if job:
            name = job.title or say("new_somebody")
            if job.state == "running":
                lines.append(say("new_at", name=name, step=say(tuple(job.step)).lower()))
            elif job.state == "done":
                lines.append(say("new_done", name=name[:1].upper() + name[1:]))
            elif job.state == "stopped":
                lines.append(say("new_stopped"))
            else:
                sentence, filled = job.why
                lines.append(say(tuple(sentence), **{word: say(tuple(value)) if isinstance(value, tuple) else value for word, value in filled.items()}))
            if job.missed:
                lines.append(say("new_missed", what=", ".join(job.missed)))
            if job.state in ("running", "done") and job.read and job.sex is None:
                lines.append(say("new_woman"))
        self.line.setText("\n".join(lines))
        self.line.setVisible(bool(lines))
        self.button.setVisible(not self.busy)
        self.button.setEnabled(bool(self.phrase.text().strip()))
        self.halt.setVisible(self.busy)


class People(widgets.Page):
    """`desk` is the editor (`gui.toon.window.Desk`): it opens whom one presses on, once it is settled what becomes of who is open."""
    title, look = "people", "whole"
    COLUMNS, WIDTH, HEIGHT = 3, 96, 116

    def __init__(self, desk):
        super().__init__(desk.editor)
        self.desk, self.seen, self.tiles, self.groups, self.searched = desk, None, {}, [], ""
        self.maker = Maker(self.came)

    def came(self):
        """Somebody new is there: their picture comes among the others."""
        self.show_person(self.editor.person)

    def show_person(self, person):
        super().show_person(person)
        if self.folders() != self.seen:
            self.fill()
        for name, tile in self.tiles.items():
            tile.setChecked(self.everybody[name].path == self.editor.path if self.everybody[name].own else self.editor.path is None and name == self.editor.start.get("base"))

    @staticmethod
    def folders():
        """What tells that somebody came or went."""
        return [(str(folder), folder.stat().st_mtime_ns) for folder in (places.own(), *places.people())]

    def fill(self):
        self.seen, at = self.folders(), self.verticalScrollBar().value()
        # What somebody types there, and who is being made, stays.
        self.inside.removeWidget(self.maker)
        self.empty()
        self.add(self.maker)
        found = library.entries()
        self.everybody, self.tiles, self.groups = {entry.name: entry for entry in found}, {}, []
        if len(found) >= MANY:
            search = self.add(QLineEdit(self.searched))
            search.setPlaceholderText(say("search"))
            search.setAccessibleName(say("search"))
            search.setClearButtonEnabled(True)
            search.textChanged.connect(self.search)
        for group, title in GROUPS:
            here = [entry for entry in found if entry.group == group]
            if not here and group != "own":
                continue
            heading = self.heading(title)
            if here:
                self.groups.append((heading, self.add(widgets.Flow([self.tile(entry) for entry in here], self.COLUMNS, 6)), [entry.name for entry in here]))
            else:
                self.note("nobody_own" if len(found) else "nobody_start")
        if self.searched:
            self.search(self.searched)
        self.verticalScrollBar().setValue(at)

    def search(self, text):
        """Leaves those whose name, or whose file, has all these words in it: "tiao", "praia"."""
        self.searched, wanted = text, [library.slug(word) for word in text.split()]
        for heading, flow, names in self.groups:
            fit = [name for name in names if all(word in f"{name} {library.slug(self.everybody[name].title)}" for word in wanted)]
            flow.only([self.tiles[name] for name in fit])
            heading.setVisible(bool(fit))

    def tile(self, entry):
        tile = widgets.Tile({"pt": entry.title, "en": entry.title}, entry.picture and str(entry.picture), self.WIDTH, self.HEIGHT)
        tile.clicked.connect(lambda checked=False: self.open(entry))
        self.tiles[entry.name] = tile
        if entry.own:
            for number, (name, tip, action) in enumerate((("bin", "take_away", self.take_away), ("twice", "copy", self.copy))):
                knob = widgets.small(name, lambda entry=entry, action=action: action(entry), tip, 15, widgets.TEXT)
                knob.setParent(tile)
                knob.setStyleSheet("QToolButton { background: rgba(20, 23, 29, 170); } QToolButton:hover { background: rgba(54, 61, 73, 240); }")
                knob.setGeometry(self.WIDTH - 31 - 28 * number, 5, 26, 26)
        return tile

    def open(self, entry):
        if entry.path != self.editor.path and self.desk.may_go():
            self.editor.open(entry.path)
        # Also where one thought better of it: a tile that is pressed on stays pressed.
        self.show_person(self.editor.person)

    def copy(self, entry):
        library.twice(entry.path)
        self.show_person(self.editor.person)

    def take_away(self, entry):
        ask = QMessageBox(self.window())
        ask.setStyleSheet(widgets.STYLE + f"QMessageBox {{ background: {widgets.PANEL}; }}")
        ask.setText(say("take_away_question", name=entry.title))
        yes = ask.addButton(say("take_away"), QMessageBox.ButtonRole.DestructiveRole)
        ask.setDefaultButton(ask.addButton(say("cancel"), QMessageBox.ButtonRole.RejectRole))
        ask.exec()
        if ask.clickedButton() is yes:
            library.forget(entry.path)
            self.show_person(self.editor.person)
