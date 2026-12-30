"""
    License information: data/licenses/makehuman_license.txt

    Worn things (tab): a picture of all there is, pressed to put it on and pressed again to take it off, and under them what one may choose of those a person has on. What
    there is, how it is called, what can be chosen of it and what goes together says `core/toon/parts/worn.py`: what is new there is here by itself.

    The pictures stay where they are while one presses: only what stands below them is filled anew when something is put on or taken off, and what one touched last is open.
    A press on the figure opens what lies there, and Delete takes it off.
"""
import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import QVBoxLayout, QWidget

from core.toon import library
from core.toon.parts.worn import SHELF, THINGS, head_of, in_the_way, name_of, put_on, take_off, told_of, worn_by
from gui.toon import studio, widgets
from gui.toon.words import say

WORDS = {"worn_press": ("Toque para pôr; toque de novo para tirar.", "Press to put it on, press again to take it off."), "worn_now": ("Usando agora", "Worn now"),
         "worn_nothing": ("Nada por enquanto.", "Nothing so far."), "worn_off": ("Tirar", "Take off"),
         "worn_off_tip": ("Ou toque nele no boneco e aperte Delete", "Or press on it on the figure, and then Delete"),
         "worn_came_down": ("Os óculos desceram para o nariz.", "The glasses came down on the nose.")}


class Panel(widgets.Page):
    title, look = "worn", "bust"

    def __init__(self, editor):
        super().__init__(editor)
        self.touched_last, self.on, self.parts, self.at_hand = [], None, {}, None
        self.note("worn_press")
        self.shelf = self.row(Shelf(editor, self.pressed))
        self.heading("worn_now")
        self.rack = self.row(Rack(editor))
        self.gone = QShortcut(QKeySequence(Qt.Key.Key_Delete), editor.view, self.take_off_at_hand, context=Qt.ShortcutContext.WidgetShortcut)
        self.gone.setEnabled(False)

    def show_person(self, person):
        on = worn_by(person)
        if self.on != [name for name in SHELF if name in on]:
            self.on = [name for name in SHELF if name in on]
            self._fill()
        super().show_person(person)

    def _fill(self):
        """A part for each thing they have on. What was touched last is open."""
        self.rack.empty()
        self.sections, self.parts = [], {}
        for name in self.on:
            thing = THINGS[name]
            part = self.parts[name] = self.rack.row(widgets.Section(self, thing.label))
            self.sections.append(part)
            for ask in thing.asks:
                if not ask.more:
                    choose(part, thing, ask)
            if any(ask.more for ask in thing.asks):
                more = part.more()
                for ask in thing.asks:
                    if ask.more:
                        choose(more, thing, ask)
            part.add(widgets.button("worn_off", action=lambda name=name: self.take_off(name), tip="worn_off_tip"))
        if not self.on:
            self.rack.note("worn_nothing")
        last = next((name for name in reversed(self.touched_last) if name in self.parts), None)
        if last:
            self.parts[last].open()

    def _touch(self, name):
        self.touched_last = [one for one in self.touched_last if one != name] + [name]

    def pressed(self, name):
        """One of the pictures."""
        person = self.editor.person
        if name in worn_by(person):
            return self.take_off(name)
        why = in_the_way(person, name)
        if why:
            self.editor.said.emit(say(why))
            return self.shelf.show_person(person)
        self._touch(name)
        changes = put_on(person, name)
        self.editor.change_all(changes, THINGS[name].label)
        if any(told and path != f"worn.{THINGS[name].word}" for path, told in changes.items()):
            self.editor.said.emit(say("worn_came_down"))

    def take_off(self, name):
        self.editor.change_all(take_off(name), THINGS[name].label)

    def touched(self, hit):
        """A press on the figure: what lies there opens, and is what Delete takes off."""
        self.at_hand = hit and next((name for name in self.on if hit.part == "worn" and THINGS[name].piece == name_of(hit.piece)), None)
        self.gone.setEnabled(bool(self.at_hand))
        if self.at_hand:
            self._touch(self.at_hand)
            self.parts[self.at_hand].open()

    def take_off_at_hand(self):
        if self.at_hand in self.on:
            self.take_off(self.at_hand)
        self.touched(None)

    def left(self):
        self.touched(None)


def choose(into, thing, ask):
    """The row for something one may choose of a thing."""
    path = f"worn.{thing.word}.{ask.word}"
    if ask.kind == "colour":
        into.colour(path, ask.label, ask.among)
    elif ask.kind == "size":
        into.slider(path, ask.label, ask.low, ask.high, ask.usual if ask.start is None else ask.start)
    else:
        into.choice(path, ask.label, ask.among, columns=len(ask.among), height=36)


class Rack(QWidget, widgets.Group):
    """The part of the page that is another whenever something is put on or taken off."""

    def __init__(self, editor):
        QWidget.__init__(self)
        inside = QVBoxLayout(self)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.setSpacing(2)
        self._begin(editor, inside)


class Picture(widgets.Tile):
    """One that may be dim: what it shows can not be had now."""
    dim = False

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.dim:
            veil = QColor(widgets.PANEL)
            veil.setAlpha(175)
            QPainter(self).fillRect(self.rect(), veil)


class Shelf(QWidget):
    """All there is, three in a row: what a person has on is marked, and what their hair leaves no room for is dim and says why."""
    path, COLUMNS, GAP, HIGH = "worn", 3, 6, 84

    def __init__(self, editor, pressed):
        super().__init__()
        wide, self.tiles = (widgets.Page.INSIDE - self.GAP * (self.COLUMNS - 1)) // self.COLUMNS, []
        for name in SHELF:
            picture = library.tile(self.path, name)
            tile = Picture(THINGS[name].short, str(picture) if picture.is_file() else None, wide, self.HIGH)
            tile.setAccessibleName(say(THINGS[name].label))
            tile.clicked.connect(lambda checked=False, name=name: pressed(name))
            self.tiles.append((tile, name))
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 4, 0, 0)
        box.addWidget(widgets.Flow([tile for tile, _ in self.tiles], self.COLUMNS, self.GAP))

    def show_person(self, person):
        on = worn_by(person)
        for tile, name in self.tiles:
            why = None if name in on else in_the_way(person, name)
            tile.setChecked(name in on)
            tile.setToolTip(say(why or THINGS[name].label))
            if tile.dim != bool(why):
                tile.dim = bool(why)
                tile.update()

    @staticmethod
    def taken(view, name, width, height):
        """The picture of a thing (a QImage): on a head that is of one grey all over, as in a shop window, and as near as it fills it. The figure in the view stays like that:
        who takes pictures opens somebody anew afterwards."""
        figure, thing = view.figure, THINGS[name]
        for part in ("brows", "lashes", "beard", "hair", "top", "bottom", "shoes", "worn"):
            figure.put(part, [])
        for part in ("skin", "eyes", "mouth"):
            figure.put(part, [bare(piece) for piece in figure.own[part]])
        figure.put("worn", head_of(figure).pieces(thing, told_of(thing), quick=False))
        view.show_figure(figure, view.shaped.sliders, "bust")
        view.show_pose("idle", 0.0)
        at = np.concatenate([view.placed(span) for piece, span, _ in figure.whole.spans if piece.part == "worn"]).astype(float)
        if thing.takes == "lobes":
            # One ear, the one on their left.
            at = at[at[:, 0] > 0]
        turn, tilt, air, least = {"eyes": (24.0, 4.0, 1.25, 0.0), "crown": (31.5, 6.0, 1.15, 0.0), "lobes": (62.0, 0.0, 1.5, 0.075)}[thing.takes]
        eye = view.eye
        eye.turn, eye.tilt, eye.aim = turn, tilt, (at.min(axis=0) + at.max(axis=0)) / 2
        right, over = eye.across()
        across, up = np.ptp(at @ right), np.ptp(at @ over)
        eye.far = max(air * max(up, across * height / width), least) / 2 / math.tan(math.radians(studio.LENS) / 2)
        return view.picture(width, height)


def bare(piece):
    """The same without its picture, in the grey of a shop window."""
    from dataclasses import replace
    return replace(piece, image=None, relief=None, tint=(0.23, 0.26, 0.31, 1.0), rough=0.7)
