"""
    License information: data/licenses/makehuman_license.txt

    The hand on the figure. As long as `view.tool` is set (a page sets its own when it is opened: `Page.tool`), it is asked first when somebody presses the left button
    on the picture, and what it does not take turns the figure as ever:

        press(hit)       -> True to take the hand. `hit` is what lies there (`View.hit`), None beside the figure
        drag(hit, way)      while it moves: what lies under it now, and by how many points of the screen it moved
        release()

    `Placer` is one that is ready: a picture that is moved over the figure, for a print on a shirt or a tattoo.
    `Puller` is the other: whoever pulls at the nose has a longer nose. A tool that is `blind` is not told what lies under the hand while it moves (looking takes time), and `cursor`
    is what the arrow of the mouse looks like.
"""
import numpy as np
from PySide6.QtCore import Qt


class Placer:
    """Moves a picture over the figure. `picture`: h x w x 4, red first; `high` in metres; `parts` it may lie on. While it is dragged it lies there as light only; `done(hit)`
    is called when it is let go, and says where it lies in the document, so that who makes the piece paints it in earnest: `hit.place` and `hit.normal` at rest, without
    any slider, or `hit.uv`. With `near` (a place and how far, metres) only a press on it is taken: the picture that lies there already is what one takes hold of."""

    def __init__(self, view, picture, high, done, parts=("skin",), turn=0.0, near=None):
        self.view, self.picture, self.high, self.done, self.parts, self.turn, self.near, self.last = view, picture, high, done, parts, turn, near, None

    def _on(self, hit):
        return hit is not None and hit.part in self.parts

    def press(self, hit):
        if not self._on(hit) or self.near and np.linalg.norm(hit.place - np.asarray(self.near[0], float)) > self.near[1]:
            return False
        self.drag(hit, None)
        return True

    def drag(self, hit, way):
        if self._on(hit):
            self.last = hit
            self.view.lay(self.picture, hit, self.high, self.turn)

    def release(self):
        if self.last is not None:
            self.done(self.last)


class Puller:
    """Takes hold of the figure where the hand is, and pulls. Which slider that is, the place and the way tell: the one that takes this very place along that way, and as little else as
    can be. The nose pulled down gets longer, pulled aside broader. From then on the place follows the hand until it is let go; it is one step back.

    `names()` are the sliders of the page that is open, `took(name)` hears which one it was, `nothing()` that there is none for that way, `pressed(hit)` of a press that pulled nothing."""
    blind, cursor = True, Qt.CursorShape.PointingHandCursor
    START = 7                       # points of the screen the hand goes before it is known where to
    SEEN = 12                       # what a slider moves by fewer than about so many counts for little
    WHOLE = 90                      # and so many at least it goes for all of a slider: some move a few millimetres

    def __init__(self, editor, names, took, nothing, pressed):
        self.editor, self.names, self.took, self.nothing, self.pressed = editor, names, took, nothing, pressed
        self.hit, self.gone, self.name, self.told = None, np.zeros(2), None, False

    def press(self, hit):
        if hit is None:
            return False
        self.hit, self.gone, self.name, self.told = hit, np.zeros(2), None, False
        return True

    def drag(self, _, way):
        self.gone += way.x(), -way.y()
        if self.name is None:
            if np.linalg.norm(self.gone) < self.START:
                return
            self.name = self._meant()
            if self.name is None:
                if not self.told and np.linalg.norm(self.gone) > 4 * self.START:
                    self.told = True
                    self.nothing()
                return
            self.gone[:], self.told = 0, True
            self.took(self.name)
        slider = self.editor.sliders[self.name]
        value = self.began + float(self.gone @ self.way) / max(self.size, self.WHOLE)
        value = round(min(max(value, slider.low), slider.high), 3)
        # Nobody hits the middle exactly.
        self.editor.change(f"shape.{self.name}", 0.0 if abs(value) < 0.03 else value, True, title=slider.label)

    def _meant(self):
        """The slider for this pull. In the middle of a face nothing goes aside, for both sides do the same: then what counts is what lies a little farther that way."""
        view, way = self.editor.view, self.gone / np.linalg.norm(self.gone)
        across, up = view.seen(self.hit.now)
        for far in (0, 24, 48):
            hit = self.hit if not far else view.hit(across + far * way[0], up - far * way[1])
            ranked = self._ranked(hit, way) if hit is not None else []
            if ranked:
                _, name, seen = ranked[0]
                self.size = float(np.linalg.norm(seen))
                self.way, self.began = seen / self.size, float(self.editor.person.get(f"shape.{name}") or 0.0)
                return name
        return None

    def _ranked(self, hit, way):
        """The sliders that take that place along the pull, the best first: (how well it fits, name, points of the screen right and up for a step of 1). It fits the better the more of
        its reach is here, the less of the figure goes along, the straighter it goes, and what one would hardly see does not count."""
        view, near = self.editor.view, []
        rest = np.asarray(view.figure.whole.points[hit.points], float)
        for name in self.names():
            most, broad = view.shaped.reach(name)
            step = np.asarray(view.shaped.sliders[name].field(rest, view.figure.marks), float)
            near.append((float(np.linalg.norm(hit.shares @ step)) / most * (1 - 0.6 * broad), name))
        near = [name for share, name in sorted(near, reverse=True)[:12] if share > 0.08]
        found, metre = [], view.metre(hit)
        for name, (right, up, far) in view.ways(hit, near).items():
            most, broad = view.shaped.reach(name)
            along, seen = abs(right * way[0] + up * way[1]), metre * np.array([right, up])
            if far > 1e-6:
                found.append((along / most * (1 - 0.6 * broad) * (along / far) ** 0.5 * metre * along / (metre * along + self.SEEN), name, seen))
        return sorted((one for one in found if one[0] > 0.1), key=lambda one: -one[0])

    def release(self):
        if self.name:
            path = f"shape.{self.name}"
            self.editor.change(path, self.editor.person.get(path), title=self.editor.sliders[self.name].label)
        elif not self.told:
            self.pressed(self.hit)
        self.hit = self.name = None
