"""
    License information: data/licenses/makehuman_license.txt

    The first tab: everybody there is, as pictures to press on. One's own people, who can be copied and taken away, then those of Rio and the others to start from.
"""
from PySide6.QtWidgets import QLineEdit, QMessageBox

from core.toon import library, places
from gui.toon import widgets
from gui.toon.words import say

GROUPS = (("own", "own_people"), ("rio", "rio_people"), ("cast", "cast_people"))
# From so many people on one can look for a name.
MANY = 12


class People(widgets.Page):
    """`desk` is the editor (`gui.toon.window.Desk`): it opens whom one presses on, once it is settled what becomes of who is open."""
    title, look = "people", "whole"
    COLUMNS, WIDTH, HEIGHT = 3, 96, 116

    def __init__(self, desk):
        super().__init__(desk.editor)
        self.desk, self.seen, self.tiles, self.groups, self.searched = desk, None, {}, [], ""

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
        self.empty()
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
