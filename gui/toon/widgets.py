"""
    License information: data/licenses/makehuman_license.txt

    What the tabs of the cartoon editor are made of. A tab is a `Page`, and nearly all of it are rows that belong to one place in the document:

        class Panel(Page):
            title, look = "hair", "bust"                         # a word of `words.py`; the view it is opened with

            def __init__(self, editor):
                super().__init__(editor)
                self.choice("hair.style", "hair_style", [("coils", "hair_coils", picture), ("afro", "hair_afro", picture)])
                shape = self.section("hair_shape")                   # a part that opens and shuts, one of them at a time
                shape.slider("hair.tall", "hair_tall", 0.5, 4.0)
                more = shape.more()                                  # what one seldom needs
                more.slider("hair.clump", "hair_clump", 0.6, 1.6)
                self.section("colour").colour("hair.colour", "colour", BROWNS)

    A row says what it changes through `editor.change`, shows by itself what the document says, also after a step back, and gives back what the person had at the
    start by a button that is there as soon as something is different; there is nothing else to write. What a row cannot do is added with `add(widget)`, and brought up
    to date in `show_person`. A page is told in `touched(hit)` when somebody presses on the figure.
"""
from pathlib import Path

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QColorDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget
from shiboken6 import isValid

from core.toon import library
from gui.toon.words import say

# The colours of the window: those of the studio, and one warm one for what is chosen.
GROUND, PANEL, RAISED, LINE, TEXT, SOFT, WARM, WARM_TEXT = "#171a20", "#1f232b", "#2b303a", "#363d49", "#eceef2", "#9aa4b4", "#f0a35e", "#24180c"
STYLE = f"""
QWidget {{ background: transparent; color: {TEXT}; font-family: "Segoe UI", "Noto Sans", sans-serif; font-size: 13px; }}
QWidget#toon, QDialog {{ background: {GROUND}; }}
QWidget#bar {{ background: {PANEL}; border-bottom: 1px solid {LINE}; }}
QWidget#tabs {{ background: {GROUND}; }}
QWidget#side, QWidget#page {{ background: {PANEL}; }}
QScrollArea {{ background: {PANEL}; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 3px; min-height: 36px; }}
QScrollBar::handle:vertical:hover {{ background: {SOFT}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QLabel#heading {{ font-size: 15px; font-weight: 600; }}
QLabel#soft {{ color: {SOFT}; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {SOFT}; }}
QPushButton:pressed, QPushButton:checked {{ background: {LINE}; }}
QPushButton:disabled {{ color: {LINE}; }}
QPushButton:focus, QToolButton:focus, QLineEdit:focus {{ border: 1px solid {WARM}; }}
QPushButton#first {{ background: {WARM}; color: {WARM_TEXT}; border-color: {WARM}; font-weight: 600; }}
QPushButton#first:hover {{ background: #f7b77c; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 5px; }}
QToolButton:hover {{ background: {RAISED}; }}
QToolButton#back {{ padding: 1px; }}
QToolButton#tab {{ border-radius: 8px; padding: 6px 2px; font-size: 12px; color: {SOFT}; }}
QToolButton#tab:checked {{ background: {PANEL}; color: {TEXT}; }}
QToolButton#look {{ background: rgba(20, 23, 29, 190); padding: 6px 12px; color: {SOFT}; border-radius: 6px; }}
QToolButton#look:hover {{ color: {TEXT}; }}
QToolButton#look:checked {{ background: rgba(54, 61, 73, 230); color: {TEXT}; }}
QWidget#section {{ border-bottom: 1px solid {LINE}; }}
QToolButton#more {{ color: {SOFT}; padding: 6px 0; text-align: left; }}
QToolButton#more:hover {{ background: transparent; color: {TEXT}; }}
QLineEdit {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 9px; selection-background-color: {WARM}; selection-color: {WARM_TEXT}; }}
QLabel#toast {{ background: rgba(20, 23, 29, 215); border-radius: 6px; padding: 8px 14px; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 5px; }}
"""

# Drawn by us, on 24 x 24, as lines.
ICONS = {
    "body": '<circle cx="12" cy="4.6" r="2.4"/><path d="M7.5 9.5h9M12 9.5v6M12 15.5l-3 6M12 15.5l3 6M7.5 9.5L6 15M16.5 9.5L18 15"/>',
    "face": '<path d="M5 10.5a7 7 0 0 1 14 0c0 5-3 10-7 10s-7-5-7-10z"/><path d="M9.3 11.2v.6M14.7 11.2v.6M9.6 15.6c1.4 1.2 3.4 1.2 4.8 0"/>',
    "skin": '<path d="M12 3.5c3.4 4 5.8 7 5.8 10.4a5.8 5.8 0 0 1-11.6 0C6.2 10.5 8.600 7.500 12 3.500z"/><path d="M9.300 14.200a2.800 2.800 0 0 0 2.500 2.700"/>',
    "hair": '<path d="M5 20c-1-9 1-16 7-16s8 7 7 16M8 20v-6.500c2.600-.2 5-1.500 6.300-3.700.3 1.700 1 2.900 1.900 3.700V20"/>',
    "clothes": '<path d="M8.500 4L3.500 7l1.800 4 2.200-1v10h9V10l2.200 1 1.800-4-5-3a3.500 3.500 0 0 1-7 0z"/>',
    "worn": '<circle cx="7" cy="13.500" r="3.700"/><circle cx="17" cy="13.500" r="3.700"/><path d="M10.700 12.800c.8-.6 1.800-.6 2.600 0M3.500 12L5 7.500M20.500 12L19 7.500"/>',
    "play": '<circle cx="12" cy="12" r="8.500"/><path d="M8.800 9.500v1M15.200 9.500v1M8 13.800c1.900 3.600 6.100 3.600 8 0z"/>',
    "mix": '<circle cx="9" cy="12" r="5.800"/><circle cx="15" cy="12" r="5.800"/>',
    "export": '<path d="M12 3.500v11M8 7.500l4-4 4 4M5 13v6.500h14V13"/>',
    "undo": '<path d="M8 5L4 9l4 4M4 9h10a5.500 5.500 0 0 1 0 11h-3"/>', "redo": '<path d="M16 5l4 4-4 4M20 9H10a5.500 5.500 0 0 0 0 11h3"/>',
    "back": '<path d="M5 12a7 7 0 1 0 2.200-5.100M7 3.500V7.200h3.700"/>', "people": '<circle cx="8.500" cy="8" r="3.300"/><path d="M2.500 19.500c.4-4 2.700-6 6-6s5.600 2 6 6M15.500 4.900a3.300 3.300 0 0 1 0 6.200M17.500 13.900c2.300.7 3.700 2.600 4 5.600"/>',
    "before": '<path d="M2.500 12c2.300-4 5.500-6 9.500-6s7.200 2 9.500 6c-2.300 4-5.500 6-9.500 6s-7.200-2-9.500-6z"/><circle cx="12" cy="12" r="2.800"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>', "down": '<path d="M7 10l5 5 5-5"/>', "right": '<path d="M10 7l5 5-5 5"/>', "bin": '<path d="M4.500 7h15M9 7V4.500h6V7M6.500 7l1 13h9l1-13M10 11v5.500M14 11v5.500"/>',
    "pull": '<path d="M4 12h15M14 7l5 5-5 5"/><circle cx="5" cy="12" r="2.2"/>',
    "twice": '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>', "stop": '<rect x="7" y="7" width="10" height="10" rx="1.500"/>',
}


def icon(name, colour=TEXT, size=24):
    """One of ICONS as a QIcon, drawn at twice its size for fine screens."""
    text = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{colour}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    found = QPixmap(2 * size, 2 * size)
    found.fill(Qt.GlobalColor.transparent)
    painter = QPainter(found)
    QSvgRenderer(QByteArray(text.encode())).render(painter)
    painter.end()
    found.setDevicePixelRatio(2)
    return QIcon(found)


def pixmap(picture, width, height):
    """A picture (the path of a file, a QPixmap, a QImage or h x w x 3 or 4 numbers) cut to fill that size."""
    if hasattr(picture, "shape"):
        rows = picture.copy(order="C")
        picture = QImage(rows.data, rows.shape[1], rows.shape[0], rows.strides[0], QImage.Format.Format_RGBA8888 if rows.shape[2] == 4 else QImage.Format.Format_RGB888).copy()
    found = QPixmap.fromImage(picture) if isinstance(picture, QImage) else QPixmap(picture) if not isinstance(picture, QPixmap) else picture
    if found.isNull():
        return found
    found = found.scaled(2 * width, 2 * height, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    found = found.copy((found.width() - 2 * width) // 2, (found.height() - 2 * height) // 3, 2 * width, 2 * height)
    found.setDevicePixelRatio(2)
    return found


def button(what, name=None, action=None, tip=None):
    """A button with a word on it; `name` "first" is the one that is meant most."""
    found = QPushButton(say(what))
    if name:
        found.setObjectName(name)
    if tip:
        found.setToolTip(say(tip))
    if action:
        found.clicked.connect(lambda: action())
    return found


def small(name, action=None, tip=None, size=18, colour=SOFT):
    """A button that is only a small drawing."""
    found = QToolButton()
    found.setIcon(icon(name, colour))
    found.setIconSize(QSize(size, size))
    found.setCursor(Qt.CursorShape.PointingHandCursor)
    if tip:
        found.setToolTip(say(tip))
        found.setAccessibleName(say(tip))
    if action:
        found.clicked.connect(lambda: action())
    return found


class Slide(QWidget):
    """The line and the knob of a slider. `said(value, going_on)` while it is dragged and when it is let go."""
    said = Signal(float, bool)

    def __init__(self, low, high, rest):
        super().__init__()
        self.low, self.high, self.rest, self.value, self.held = low, high, rest, rest, False
        self.setFixedHeight(22)
        self.setMinimumWidth(120)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _x(self, value):
        return 9 + (self.width() - 18) * (value - self.low) / (self.high - self.low)

    def show_value(self, value):
        self.value = min(max(float(value), self.low), self.high)
        self.update()

    def _go(self, value, going_on):
        # It holds on to where it rests, if one comes near.
        if going_on and abs(value - self.rest) < 0.012 * (self.high - self.low):
            value = self.rest
        self.show_value(value)
        self.said.emit(self.value, going_on)

    def _under(self, event):
        return self.low + (event.position().x() - 9) / max(self.width() - 18, 1) * (self.high - self.low)

    def enterEvent(self, event):
        self.update()

    def leaveEvent(self, event):
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.held = True
            # On the knob nothing jumps; beside it the knob comes to the mouse.
            self.off = self._under(event) - self.value if abs(event.position().x() - self._x(self.value)) < 11 else 0.0
            self._go(self._under(event) - self.off, True)

    def mouseMoveEvent(self, event):
        if self.held:
            self._go(self._under(event) - self.off, True)

    def mouseReleaseEvent(self, event):
        if self.held:
            self.held = False
            self._go(self.value, False)

    def keyPressEvent(self, event):
        way = {Qt.Key.Key_Left: -1, Qt.Key.Key_Down: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: 1}.get(event.key())
        if way is None or event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return super().keyPressEvent(event)
        self._go(self.value + way * (0.1 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.01) * (self.high - self.low), False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle, at, rest = self.height() / 2, self._x(self.value), self._x(self.rest)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(LINE))
        painter.drawRoundedRect(QRectF(9, middle - 2, self.width() - 18, 4), 2, 2)
        painter.setBrush(QColor(WARM))
        painter.drawRoundedRect(QRectF(min(at, rest), middle - 2, abs(at - rest), 4), 2, 2)
        if self.low < self.rest < self.high:
            painter.setBrush(QColor(SOFT))
            painter.drawRoundedRect(QRectF(rest - 1, middle - 6, 2, 12), 1, 1)
        warm = self.held or self.underMouse() or self.hasFocus()
        painter.setBrush(QColor("#ffffff") if warm else QColor("#d7dbe2"))
        painter.setPen(QPen(QColor(WARM), 2) if self.hasFocus() or self.held else QPen(QColor(0, 0, 0, 90), 1))
        painter.drawEllipse(QPointF(at, middle), 7.5, 7.5)


class Row(QWidget):
    """A place in the document with a word over it. `editor` is who is told; `path` what is changed; `show_value` is told what the document says there."""

    def __init__(self, editor, path, words):
        super().__init__()
        self.editor, self.path, self.words, self.changed = editor, path, words, False
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 5, 0, 5)
        self.box.setSpacing(3)
        self.head = QHBoxLayout()
        self.head.setSpacing(4)
        self.label = QLabel(say(words))
        self.head.addWidget(self.label)
        self.head.addStretch()
        self.back = small("back", self.give_back, "give_back", 15)
        self.back.setObjectName("back")
        kept = self.back.sizePolicy()
        kept.setRetainSizeWhenHidden(True)
        self.back.setSizePolicy(kept)
        self.back.setFixedSize(24, 22)
        self.box.addLayout(self.head)

    def at_start(self):
        """What the person had there at the start."""
        return self.editor.start.get(self.path)

    def give_back(self):
        self.editor.change(self.path, self.editor.start.said(self.path), title=self.words)

    def tell(self, value, going_on=False):
        self.editor.change(self.path, value, going_on, title=self.words)

    def show_person(self, person):
        value = person.get(self.path)
        self.changed = value != self.at_start()
        self.back.setVisible(self.changed)
        self.show_value(value)

    def show_value(self, value):
        pass


class SliderRow(Row):
    """A slider. Its value is written there as soon as it is another than at the start, from 0 to 100, or from -100 to 100 if it rests in the middle. `whole` keeps to
    whole numbers in the document; `ends` are the words for what the two ends do (least, most)."""

    def __init__(self, editor, path, words, low=-1.0, high=1.0, rest=None, whole=False, ends=None):
        super().__init__(editor, path, words)
        self.box.setContentsMargins(0, 2, 0, 4)
        self.box.setSpacing(0)
        self.whole = whole
        self.rest = rest if rest is not None else 0.0 if low < 0 < high else low
        self.slide = Slide(low, high, self.rest)
        self.number = QLabel()
        self.number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.head.addWidget(self.number)
        self.head.addWidget(self.back)
        self.back.setFixedSize(22, 20)
        self.setFixedHeight(48)
        self.box.addWidget(self.slide)
        self.setToolTip(" - ".join(say(one) for one in ends) + f"\n{say('type_number')}" if ends else say("type_number"))
        self.slide.said.connect(lambda value, going_on: (self._number(value), self.tell(round(value) if whole else round(value, 4), going_on)))
        self.slide.setAccessibleName(say(words))
        # Only where the mouse stays for a moment: on its way to another row it says nothing.
        self.near = QTimer(self, singleShot=True, interval=110)
        self.near.timeout.connect(lambda: editor.about_to(path))
        self.field = None

    def enterEvent(self, event):
        self.near.start()

    def leaveEvent(self, event):
        self.near.stop()
        self.editor.about_to(None)

    def mouseDoubleClickEvent(self, event):
        # On the name: on the line itself, two quick presses are two presses.
        self.type()

    def _share(self, value):
        low, high = self.slide.low, self.slide.high
        return 100 * value / max(-low, high) if low < 0 < high else 100 * (value - low) / (high - low)

    def _said(self, value):
        """The value as it is written: a share of the way."""
        return f"{self._share(value):+.0f}" if self.slide.low < 0 < self.slide.high and round(self._share(value)) else f"{self._share(value):.0f}"

    def _number(self, value):
        start = self.at_start()
        self.number.setText("" if value == (self.rest if start is None else start) else self._said(value))

    def show_value(self, value):
        value = self.rest if value is None else value
        self._number(value)
        if not self.slide.held:
            self.slide.show_value(value)

    def type(self):
        """A field in the place of the number, for who wants to say it exactly."""
        self.slide.held = False
        self.field = QLineEdit(self._said(self.slide.value), self)
        self.field.setGeometry(self.width() - 66, 0, 64, 28)
        self.field.selectAll()
        self.field.show()
        self.field.setFocus()
        self.field.editingFinished.connect(self._typed)

    def _typed(self):
        field, self.field = self.field, None
        if field is None:
            return
        low, high = self.slide.low, self.slide.high
        try:
            share = float(field.text().replace(",", ".").strip(" %")) / 100
            value = share * max(-low, high) if low < 0 < high else low + share * (high - low)
            self.slide.show_value(value)
            self.tell(round(self.slide.value) if self.whole else round(self.slide.value, 4))
        except ValueError:
            pass
        field.deleteLater()


class Swatch(QToolButton):
    """A round patch of one colour, or of two halves."""

    def __init__(self, colours, size=26):
        super().__init__()
        self.colours, self.size = colours, size
        self.setCheckable(True)
        self.setFixedSize(size + 6, size + 6)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        about = QRectF(3, 3, self.size, self.size)
        painter.setPen(Qt.PenStyle.NoPen)
        for number, colour in enumerate(self.colours):
            painter.setBrush(QColor(*[int(one) for one in colour]))
            painter.drawPie(about, 16 * (90 + 360 * number // len(self.colours)), 16 * 360 // len(self.colours))
        if self.isChecked() or self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(WARM), 2))
            painter.drawEllipse(about.adjusted(-2, -2, 2, 2))
        elif self.underMouse():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(SOFT), 1.5))
            painter.drawEllipse(about.adjusted(-2, -2, 2, 2))


class Flow(QWidget):
    """Widgets in a grid as many wide as asked."""

    def __init__(self, widgets, columns, gap=4):
        super().__init__()
        self.widgets, self.columns, self.grid = widgets, columns, QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(gap)
        self._set(widgets)
        self.grid.setColumnStretch(columns, 1)

    def _set(self, widgets):
        for number, widget in enumerate(widgets):
            self.grid.addWidget(widget, number // self.columns, number % self.columns)

    def only(self, widgets):
        """These of them, one beside the other, and the rest not."""
        for widget in self.widgets:
            self.grid.removeWidget(widget)
            widget.setVisible(widget in widgets)
        self._set(widgets)


class ColourRow(Row):
    """A colour: patches to choose from (each a colour, or a pair (what the document gets, colour to show): the names of tones are such), and any other one."""

    def __init__(self, editor, path, words, colours, free=True, columns=8):
        super().__init__(editor, path, words)
        self.head.addWidget(self.back)
        self.patches = []
        for one in colours:
            named = isinstance(one[0], (str, list, tuple))
            value, shown = one if named else (list(one), one)
            patch = Swatch([shown] if isinstance(shown[0], (int, float)) else shown)
            patch.clicked.connect(lambda checked=False, value=value: self.tell(value))
            self.patches.append((patch, list(value) if isinstance(value, tuple) else value))
        widgets = [patch for patch, _ in self.patches]
        self.own = None
        if free:
            self.own = small("plus", self.choose, "free_colour", 16)
            self.own.setFixedSize(32, 32)
            widgets.append(self.own)
        self.box.addWidget(Flow(widgets, columns, 2))

    def show_value(self, value):
        self.value = value
        for patch, of in self.patches:
            patch.setChecked(of == value)

    def choose(self):
        before = self.value if isinstance(self.value, list) else [128, 128, 128]
        asked = QColorDialog(QColor(*[int(one) for one in before]), self.window())
        asked.setWindowTitle(say("pick_colour"))
        asked.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog)
        said = lambda colour: [colour.red(), colour.green(), colour.blue()]
        asked.currentColorChanged.connect(lambda colour: self.tell(said(colour), True))
        done = asked.exec()
        self.tell(said(asked.currentColor()) if done else before if isinstance(self.value, list) else None)


class Tile(QToolButton):
    """A picture with a word under it, to be chosen. The picture of a file is read when the tile is first seen, one tile after the other: a page full of them is there at once."""
    waiting = []

    def __init__(self, words, picture, width, height):
        super().__init__()
        self.words, self.wide, self.high, self.shown, self.source = say(words), width, height, None, None
        self.setCheckable(True)
        self.setFixedSize(width, height + (22 if self.words else 0))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(self.words)
        self.setAccessibleName(self.words)
        self.show_picture(picture)

    def show_picture(self, picture):
        self.source = picture if isinstance(picture, (str, Path)) else None
        self.shown = None if picture is None or self.source else self._fit(picture)
        self.update()

    def _fit(self, picture):
        return pixmap(picture, self.wide - 4, self.high - 4)

    @staticmethod
    def read_next():
        """Reads the picture of the one that waits longest."""
        while Tile.waiting:
            tile = Tile.waiting.pop(0)
            # It may be gone by now, with the row it stood in.
            if isValid(tile):
                if tile.source and tile.shown is None:
                    tile.shown = tile._fit(str(tile.source))
                tile.update()
                break
        if Tile.waiting:
            QTimer.singleShot(0, Tile.read_next)

    @staticmethod
    def read_all():
        """All that wait, now: before somebody takes a photograph of the page."""
        while Tile.waiting:
            Tile.read_next()

    def paintEvent(self, event):
        if self.source and self.shown is None and self not in Tile.waiting:
            Tile.waiting.append(self)
            if len(Tile.waiting) == 1:
                QTimer.singleShot(0, Tile.read_next)
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        about = QRectF(2, 2, self.wide - 4, self.high - 4)
        shape = QPainterPath()
        shape.addRoundedRect(about, 7, 7)
        painter.fillPath(shape, QColor(RAISED))
        if self.shown is not None and not self.shown.isNull():
            painter.setClipPath(shape)
            painter.drawPixmap(about.toRect(), self.shown)
            painter.setClipping(False)
        chosen = self.isChecked()
        if chosen or self.underMouse() or self.hasFocus():
            painter.setPen(QPen(QColor(WARM if chosen or self.hasFocus() else SOFT), 2 if chosen else 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(shape)
        painter.setPen(QColor(TEXT if chosen else SOFT))
        pictured = self.source is not None or self.shown is not None
        inside = QRectF(0, self.high, self.wide, 20) if pictured else about
        painter.drawText(inside, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.words if not pictured else painter.fontMetrics().elidedText(self.words, Qt.TextElideMode.ElideRight, self.wide))


class ChoiceRow(Row):
    """One of several, by pictures: `options` are (what the document gets, word) or (what the document gets, word, picture). Where nobody gives a picture it is the one
    that was taken of it (`library.tile`), and one may come later: `show_picture(value, picture)`."""

    def __init__(self, editor, path, words, options, columns=3, height=84):
        super().__init__(editor, path, words)
        self.head.addWidget(self.back)
        width = (Page.INSIDE - 6 * (columns - 1)) // columns
        self.tiles = []
        for value, word, *picture in options:
            taken = library.tile(path, value)
            tile = Tile(word, picture[0] if picture and picture[0] is not None else str(taken) if taken.is_file() else None, width, height)
            tile.clicked.connect(lambda checked=False, value=value: self.tell(value))
            self.tiles.append((tile, value))
        self.box.addWidget(Flow([tile for tile, _ in self.tiles], columns, 6))

    def show_value(self, value):
        for tile, of in self.tiles:
            tile.setChecked(of == value)

    def show_picture(self, value, picture):
        for tile, of in self.tiles:
            if of == value:
                tile.show_picture(picture)


class SwitchRow(Row):
    """On or off: `on` and `off` are what the document gets (True and nothing)."""

    def __init__(self, editor, path, words, on=True, off=None):
        super().__init__(editor, path, words)
        self.on, self.off = on, off
        self.head.addWidget(self.back)
        self.knob = Switch()
        self.knob.clicked.connect(lambda checked: self.tell(self.on if checked else self.off))
        self.knob.setAccessibleName(say(words))
        self.head.addWidget(self.knob)

    def show_value(self, value):
        self.knob.setChecked(value is not None and value is not False and value == self.on)


class Switch(QToolButton):
    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.setFixedSize(42, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(WARM), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(WARM if self.isChecked() else LINE))
        painter.drawRoundedRect(QRectF(1, 2, 40, 20), 10, 10)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(31 if self.isChecked() else 11, 12), 7.5, 7.5)


class TextRow(Row):
    """A line one types; it is said while one types, as one step."""

    def __init__(self, editor, path, words, hint="", longest=40):
        super().__init__(editor, path, words)
        self.head.addWidget(self.back)
        self.line = QLineEdit()
        self.line.setPlaceholderText(say(hint))
        self.line.setMaxLength(longest)
        self.line.textEdited.connect(lambda text: self.tell(text or None, True))
        self.line.editingFinished.connect(lambda: self.tell(self.line.text() or None))
        self.box.addWidget(self.line)

    def show_value(self, value):
        if self.line.text() != (value or "") and not self.line.hasFocus():
            self.line.setText(value or "")


class Group:
    """What puts rows one under the other: a page, or the part of it under "Mais"."""

    def _begin(self, editor, inside):
        self.editor, self.inside, self.rows = editor, inside, []

    def add(self, widget):
        self.inside.addWidget(widget)
        return widget

    def row(self, row):
        """Puts in a row, or anything that has its `path`, `changed` and `show_person`. It shows at once what the document says."""
        self.rows.append(row)
        row.show_person(self.editor.person)
        return self.add(row)

    def empty(self):
        """Takes out all that stands in it, so that it can be filled anew: what somebody puts on brings its rows, and takes them along."""
        self.rows = []
        while self.inside.count():
            widget = self.inside.takeAt(0).widget()
            if widget:
                # Not at once: it may be the very button that was pressed.
                widget.hide()
                widget.deleteLater()

    def heading(self, words):
        found = QLabel(say(words))
        found.setObjectName("heading")
        found.setContentsMargins(0, 12, 0, 2)
        return self.add(found)

    def note(self, words):
        found = QLabel(say(words))
        found.setObjectName("soft")
        found.setWordWrap(True)
        return self.add(found)

    def slider(self, path, words, low=-1.0, high=1.0, rest=None, whole=False, ends=None):
        return self.row(SliderRow(self.editor, path, words, low, high, rest, whole, ends))

    def colour(self, path, words, colours, free=True, columns=8):
        return self.row(ColourRow(self.editor, path, words, colours, free, columns))

    def choice(self, path, words, options, columns=3, height=84):
        return self.row(ChoiceRow(self.editor, path, words, options, columns, height))

    def switch(self, path, words, on=True, off=None):
        return self.row(SwitchRow(self.editor, path, words, on, off))

    def text(self, path, words, hint="", longest=40):
        return self.row(TextRow(self.editor, path, words, hint, longest))

    def more(self, words="more"):
        """What one seldom needs: shut until somebody wants it. Rows are put into what comes back as into the page."""
        return self.row(More(self.editor, words))

    def show_person(self, person):
        for row in self.rows:
            row.show_person(person)

    def every(self):
        """All its rows, also those in its parts."""
        return [one for row in self.rows for one in (row.every() if isinstance(row, Group) else [row])]


class Fold(QWidget, Group):
    """A part of a page that opens and shuts by the button over it. `changed`: something in it is not as it was at the start."""

    def __init__(self, editor, knob, below=0):
        QWidget.__init__(self)
        outside = QVBoxLayout(self)
        outside.setContentsMargins(0, 0, 0, 0)
        outside.setSpacing(0)
        self.knob, self.under, self.changed = knob, QWidget(), False
        self.knob.setCheckable(True)
        self.knob.setCursor(Qt.CursorShape.PointingHandCursor)
        self.knob.toggled.connect(self.open)
        inside = QVBoxLayout(self.under)
        inside.setContentsMargins(0, 0, 0, below)
        inside.setSpacing(0)
        outside.addWidget(self.knob)
        outside.addWidget(self.under)
        self._begin(editor, inside)
        self.under.setVisible(False)

    def open(self, yes=True):
        self.under.setVisible(yes)
        self.knob.setChecked(yes)

    def show_person(self, person):
        Group.show_person(self, person)
        self.changed = any(row.changed for row in self.rows)


class More(Fold):
    def __init__(self, editor, words):
        knob = QToolButton()
        knob.setObjectName("more")
        knob.setText(say(words))
        knob.setIcon(icon("right", SOFT))
        knob.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        super().__init__(editor, knob)

    def open(self, yes=True):
        super().open(yes)
        self.knob.setIcon(icon("down" if yes else "right", SOFT))


class Title(QToolButton):
    """The line over a section, with a warm dot if something in it was changed."""

    def __init__(self, words):
        super().__init__()
        self.words, self.dot = say(words), False
        self.setAccessibleName(self.words)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(40)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = self.font()
        font.setPixelSize(14)
        font.setWeight(font.Weight.DemiBold)
        painter.setFont(font)
        warm = self.isChecked() or self.underMouse() or self.hasFocus()
        painter.setPen(QColor(TEXT if warm else "#c3cad5"))
        painter.drawText(QRectF(0, 0, self.width() - 30, self.height()), Qt.AlignmentFlag.AlignVCenter, self.words)
        if self.dot:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(WARM))
            painter.drawEllipse(QPointF(painter.fontMetrics().horizontalAdvance(self.words) + 12, self.height() / 2 + 1), 3, 3)
        x, y, up = self.width() - 13, self.height() / 2, 1 if self.isChecked() else -1
        painter.setPen(QPen(QColor(WARM if self.hasFocus() else SOFT), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline([QPointF(x - 4.5, y + 2.2 * up), QPointF(x, y - 2.2 * up), QPointF(x + 4.5, y + 2.2 * up)])


class Section(Fold):
    """One of the parts of a page of which one is open at a time."""

    def __init__(self, page, words):
        super().__init__(page.editor, Title(words), 10)
        self.page = page
        self.setObjectName("section")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)

    def open(self, yes=True):
        if yes:
            for other in self.page.sections:
                if other is not self and other.knob.isChecked():
                    other.open(False)
            self.editor.get_ready([row.path for row in self.every()])
        super().open(yes)
        if yes and self.isVisible():
            # Once the page has its new length: all of it is to be seen, and its title in any case.
            QTimer.singleShot(0, lambda: (self.page.ensureWidgetVisible(self, 0, 0), self.page.ensureWidgetVisible(self.knob, 0, 0)))

    def show_person(self, person):
        super().show_person(person)
        if self.knob.dot != self.changed:
            self.knob.dot = self.changed
            self.knob.update()


class Page(QScrollArea, Group):
    """A tab. `title` is a word of `words.py` and the name of its drawing, `look` the view it is opened with (None: as one left it), `tool` what the hand does on the
    figure while it is open (`gui/toon/touch.py`; None: it turns it)."""
    title, look, tool = "", None, None
    WIDE, INSIDE = 344, 300

    def __init__(self, editor):
        QScrollArea.__init__(self)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setObjectName("page")
        inside = QVBoxLayout(body)
        inside.setContentsMargins(20, 6, 18, 20)
        inside.setSpacing(2)
        inside.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setWidget(body)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setFixedWidth(self.WIDE)
        self.sections = []
        self._begin(editor, inside)

    def section(self, words):
        """A part of the page under a title that opens and shuts it; of all of them one is open at a time. The first one that is made is open."""
        found = self.row(Section(self, words))
        self.sections.append(found)
        return found

    def empty(self):
        super().empty()
        self.sections = []

    def show_row(self, path):
        """Opens the parts of the page that row lies in, and brings it to where one sees it."""
        row = next((one for one in self.every() if getattr(one, "path", None) == path), None)
        around = row and row.parentWidget()
        while around is not None and around is not self:
            if isinstance(around, Fold) and not around.knob.isChecked():
                around.open()
            around = around.parentWidget()
        if row:
            QTimer.singleShot(0, lambda: self.ensureWidgetVisible(row, 0, 60))

    def left(self):
        """Somebody goes to another tab: what was only tried here should not stay on the figure."""

    def open_first(self):
        """The page is there: the first section opens, if none is open (`Desk.open_tab` asks for it)."""
        if self.sections and not any(section.knob.isChecked() for section in self.sections):
            self.sections[0].open()

    def touched(self, hit):
        """Somebody pressed on the figure and let go at the same place: `hit` (`View.hit`), None beside the figure. A page may go to what belongs there."""
