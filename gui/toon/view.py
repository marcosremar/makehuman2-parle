"""
    License information: data/licenses/makehuman_license.txt

    The figure on the screen, in the light of the photographs (`gui/toon/studio.py`), to be turned, moved and looked at from near.

        view.show_figure(figure, sliders)      # somebody else
        view.show_shape({"head_size": 0.3})    # all the sliders that are not at rest
        view.show_pose("idle", 0.0)            # a clip at a time; None: standing straight
        view.show_face({"mouthSmileLeft": 1})  # expressions
        view.look("bust")                      # whole, bust, back, face
        view.picture(384, 480, "bust")         # a QImage, for the library
        view.play("walk"); view.stop()         # a clip that runs
        view.hit(x, y)                         # what lies under the mouse
        view.lay(picture, hit, 0.12)           # a picture on the figure there, 12 cm high: a print or a tattoo while it is moved by hand
        view.tool = tool                       # who gets the mouse when somebody presses on the figure (`gui/toon/touch.py`)
        view.glow("nose_wide")                 # what that slider changes lights up softly; view.glow() ends it

    The first picture is there at once. While nothing moves, more are laid over it, each asking the light at other places (`Gathering`).

    Why a drag costs nothing: the card holds the figure under all sliders but the one being dragged, how far that one takes each point, and how the surface turns
    on the way (`Surface.bending`). While it is dragged one number goes to the card, and the joints, which are 71. Only when another slider is taken the points
    are worked out anew: `ready_for(name)` does that ahead, as soon as the mouse is over it.

    The left button turns, the right one (or the middle one, or the left one with Shift) moves, the wheel goes nearer: as in the rest of MakeHuman.
"""
import ctypes
import math
import time
from types import SimpleNamespace

import numpy as np
from OpenGL import GL as gl
from PySide6.QtCore import QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtOpenGL import QOpenGLFramebufferObject
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from core.toon.figure import Shaped, length_one
from gui.toon import studio
from gui.toon.start import wanted_format

DEPTHS = studio.DEPTHS
TAPS = 12                      # how many places of a map of depths each point asks of each light
# Pictures that are laid over each other once nothing moves any more, and how long it waits for that (ms): the first is there at once, and after a second edges and
# shadows are as fine as on a photograph.
GATHERED, REST = 24, 140
# What is drawn after everything else, for it lets something through; and what throws no shadow: glasses drew lines under the eyes that read as wrinkles.
LAST = ("brows", "lashes")
VIEWS = {"whole": (0.0, 0.0), "back": (180.0, 0.0), "bust": (31.5, 0.0), "face": (0.0, 0.0)}
FACE_HIGH, BUST_HIGH = 0.36, 0.505
# The light on what a slider changes: its colour (golden: a blue one makes skin grey, and a white one is not seen on a white shirt), how strong, and in how many seconds
# it comes.
GLOW, COMES = (1.0, 0.80, 0.30, 0.52), 0.18
ARRAYS = (("aPoint", 3), ("aStep", 3), ("aNormal", 3), ("aWas", 3), ("aFacing", 3), ("aFirst", 3), ("aSecond", 3), ("aUv", 2), ("aBones", 4), ("aWeights", 4))


class Program:
    """Two shaders in one, with the places of their words."""

    def __init__(self, vertex, fragment):
        self.number, self.places = gl.glCreateProgram(), {}
        for kind, text in ((gl.GL_VERTEX_SHADER, vertex), (gl.GL_FRAGMENT_SHADER, fragment)):
            shader = gl.glCreateShader(kind)
            gl.glShaderSource(shader, text)
            gl.glCompileShader(shader)
            if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
                raise RuntimeError(gl.glGetShaderInfoLog(shader).decode(errors="replace"))
            gl.glAttachShader(self.number, shader)
            gl.glDeleteShader(shader)
        gl.glLinkProgram(self.number)
        if not gl.glGetProgramiv(self.number, gl.GL_LINK_STATUS):
            raise RuntimeError(gl.glGetProgramInfoLog(self.number).decode(errors="replace"))
        block = gl.glGetUniformBlockIndex(self.number, "Bones")
        if block != gl.GL_INVALID_INDEX:
            gl.glUniformBlockBinding(self.number, block, 0)

    def __getitem__(self, word):
        if word not in self.places:
            self.places[word] = gl.glGetUniformLocation(self.number, word)
        return self.places[word]


class Gathering:
    """The frames pictures are gathered in: `many`, four samples a point, to draw in; `one`, the same as one sample; `sum`, the mean of all that came so far, `count` of `all`."""

    def __init__(self, width, height, all_=GATHERED):
        self.size, self.count, self.all = (width, height), 0, all_
        self.many, self.one, self.sum = (int(name) for name in gl.glGenFramebuffers(3))
        self.stores = [int(name) for name in gl.glGenRenderbuffers(2)]
        self.last, self.mean = self.textures = [int(name) for name in gl.glGenTextures(2)]
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.many)
        for name, kind, place in zip(self.stores, (gl.GL_RGBA8, gl.GL_DEPTH_COMPONENT24), (gl.GL_COLOR_ATTACHMENT0, gl.GL_DEPTH_ATTACHMENT)):
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, name)
            gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, 4, kind, width, height)
            gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, place, gl.GL_RENDERBUFFER, name)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        for frame, name, kind in ((self.one, self.last, gl.GL_RGBA8), (self.sum, self.mean, gl.GL_RGBA16F)):
            gl.glBindTexture(gl.GL_TEXTURE_2D, name)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, kind, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
            for word in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
                gl.glTexParameteri(gl.GL_TEXTURE_2D, word, gl.GL_NEAREST)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, frame)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, name, 0)
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"no picture of {width} x {height} on this card")

    def free(self):
        gl.glDeleteFramebuffers(3, [self.many, self.one, self.sum])
        gl.glDeleteRenderbuffers(2, self.stores)
        gl.glDeleteTextures(self.textures)


class Eye:
    """Where one looks from: round `aim` (metres), `turn` degrees to the character's left of straight ahead, `tilt` up, `far` metres away."""

    def __init__(self):
        self.aim, self.turn, self.tilt, self.far = np.array([0.0, 0.0, 0.85]), 0.0, 0.0, 6.0

    @property
    def way(self):
        turn, tilt = math.radians(self.turn), math.radians(self.tilt)
        return np.array([math.sin(turn) * math.cos(tilt), -math.cos(turn) * math.cos(tilt), math.sin(tilt)])

    @property
    def place(self):
        return self.aim + self.far * self.way

    def high(self):
        """How many metres the picture is high where one looks at."""
        return 2 * self.far * math.tan(math.radians(studio.LENS) / 2)

    def matrix(self, wide, beside=(0.0, 0.0)):
        """`beside`: moved by so much, in halves of the picture."""
        near, moved = max(self.far - 1.6, 0.03), np.eye(4)
        moved[:2, 3] = beside
        return moved @ studio.through_lens(studio.LENS, wide, near, self.far + 2.5) @ studio.looking(self.place, self.aim)

    def across(self):
        """The ways right and up in the picture."""
        view = studio.looking(self.place, self.aim)
        return view[0, :3], view[1, :3]


def crossed(eye, way, a, b, c):
    """The shares of the three corners at the place where a line of sight goes through their triangle."""
    one, two, off = b - a, c - a, eye - a
    side = np.cross(way, two)
    size = one @ side
    if abs(size) < 1e-15:
        return np.full(3, 1 / 3)
    second, third = off @ side / size, way @ np.cross(off, one) / size
    shares = np.clip((1 - second - third, second, third), 0, 1)
    return shares / shares.sum()


class View(QOpenGLWidget):
    looked = Signal()                      # it is seen from somewhere else: by hand, or because it turns
    clicked = Signal(object)               # somebody pressed on it and let go at the same place: what lies there (`hit`)
    ticked = Signal(str, float)            # a clip runs: its name and the time in it

    def __init__(self, parent=None, own_format=True):
        super().__init__(parent)
        if own_format:
            self.setFormat(wanted_format())
        self.setMinimumSize(QSize(320, 360))
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.figure, self.shaped, self.eye = None, None, Eye()
        self.values, self.moving, self.much = {}, None, 0.0
        self.clip, self.time, self.face = "idle", 0.0, {}
        self.bones, self.points, self.joints = None, None, None
        self.wide, self.crowded = 0.0, True    # how much farther out the arms hang than told, and whether that has to be looked at anew
        self.todo, self.drawn, self.last = set(), {}, None
        self.told = {}                     # how long things took, in milliseconds
        self._at, self.tool, self.taken, self.laid, self.pressed = QPointF(), None, False, None, None
        self.glowing, self.lit = None, 0.0
        self.covered = 0                   # so many points of its height, at the bottom, lie under buttons: whoever stands there stands above them
        self.running, self.turning, self.held = False, 0.0, False
        self.speed, self.since, self.clock = 1.0, 0.0, QTimer(self, interval=33)
        self.clock.timeout.connect(self._tick)
        self.gathering, self.fitted, self.calm = None, None, QTimer(self, singleShot=True, interval=REST)
        self.calm.timeout.connect(self.rested)

    # ---- what is shown

    def show_figure(self, figure, sliders, look="whole"):
        if self.shaped:
            # What was still being worked out for who was here before is of no use any more.
            self.shaped.prepare([])
        self.figure, self.shaped = figure, Shaped(figure, sliders)
        self.values, self.moving, self.much, self.face, self.laid, self.glowing = {}, None, 0.0, {}, None, None
        self.stop()
        self.renewed()
        if look:
            self.look(look)

    def show_pieces(self, values=None):
        """The figure has other pieces, or other paint on those it has (`Figure.put`, `Figure.tints`); with `values` the sliders stand there from now on (`show_shape`)."""
        if self.figure.whole.points is not self.body.points:
            self.values = self.values if values is None else self.allowed(values)
            self.renewed()
        elif values is not None:
            self.show_shape(values)
        self.stamp = self.figure.stamp
        self.todo.add("images")
        self.renew()

    def renewed(self):
        """Other pieces are there, or others in their place: everything is worked out and sent anew."""
        whole = self.body = self.figure.whole
        self.shaped.forget()
        self.points, self.joints = self.shaped.at(self.values)
        self.facing = whole.surface.facing(self.points) if self.values else whole.facing
        self.step, self.first, self.second, self.joint_step = None, None, None, 0.0
        self.moving, self.much, self.stamp, self.fitted, self.glowing, self.crowded = None, 0.0, self.figure.stamp, None, None, True
        self.todo |= {"pieces", "points", "normals", "facing", "step"}
        self._stand()

    def show_shape(self, values):
        """`values` is {slider: value} of all that are not at rest. If only the one changed that changed the last time, the card does it alone."""
        values = self.allowed(values)
        if self.figure.whole.points is not self.body.points:
            self.values = values
            return self.renewed()
        other = [name for name in {**self.values, **values} if self.values.get(name, 0.0) != values.get(name, 0.0)]
        if not other:
            return
        if len(other) == 1:
            self.ready_for(other[0])
            self.much = values.get(other[0], 0.0) - self.begun
            self.values = values
        else:
            self.values = values
            self._summed()
        if self.face:
            self.todo |= {"points", "normals"}
        self._stand()

    def allowed(self, values):
        """Of the values of a document those of the sliders there are, as far as they go together (`Shaped.held`)."""
        return self.shaped.held({name: float(value) for name, value in values.items() if value and name in self.shaped.sliders})

    def _summed(self):
        """The figure under all its sliders, summed up here and not on the card."""
        self.points, self.joints = self.shaped.at(self.values)
        self.facing = self.figure.whole.surface.facing(self.points)
        self.step, self.moving, self.much, self.joint_step, self.glowing, self.crowded = None, None, 0.0, 0.0, None, True
        self.todo |= {"points", "facing", "step"}

    def rested(self):
        """Nothing moves any more. What the card did alone for the slider that was dragged is done once more in full, as the file will have it: with no lid inside its eye."""
        if self.moving and self.much and self.figure.whole.points is self.body.points:
            self._summed()
            self._stand()
        self.update()

    def ready_for(self, name):
        """Has the card hold what it needs to drag that slider, from where the figure is now. The picture stays the same."""
        if self.figure is None or name == self.moving or name not in self.shaped.sliders:
            return
        if self.moving:
            # The one before stays where it was let go: its way is a sum, so nothing has to be measured again.
            self.points = self.points + np.float32(self.much) * self.step
            self.joints = self.joints + self.much * self.joint_step
            self.facing = self.facing + np.float32(self.much) * (self.first + np.float32(self.much) * self.second)
        self.step, self.joint_step = self.shaped.step(name)
        self.first, self.second = self.figure.whole.surface.bending(self.points, self.step)
        self.moving, self.much, self.begun = name, 0.0, self.values.get(name, 0.0)
        far = np.linalg.norm(self.step, axis=1)
        self.most = float(far.max(initial=0.0))
        # Whether hands or hips are among it: a nose makes nobody hold their arms otherwise.
        self.crowded = self.figure.bones is not None and self.figure.crowds(self.step)
        # What takes nearly everything along has no place of its own to be shown.
        self.somewhere = 0 < (far > 0.3 * self.most).mean() < 0.6
        self.glowing = None
        self.todo |= {"points", "facing", "step"}

    def glow(self, name=None):
        """The place that slider changes lights up softly, till another one is named, or none."""
        if self.figure is None:
            return
        if name:
            self.ready_for(name)
        name = name if name and name == self.moving and self.somewhere else None
        if name != self.glowing:
            self.glowing, self.lit = name, time.perf_counter()
            self.update()

    def show_pose(self, clip="idle", time=0.0):
        self.clip, self.time = clip, time
        self._stand()

    def show_face(self, weights):
        """{expression: 0 to 1}: all that are not at rest. It may be called as often as one likes: the picture shows the last one, beside a clip that runs."""
        self.face = {name: float(much) for name, much in weights.items() if much}
        self.todo |= {"points", "normals"}
        self.renew()

    def play(self, clip, speed=1.0):
        """Runs a clip, over and over, from where it is."""
        self.time = self.time if clip == self.clip else 0.0
        self.clip, self.speed, self.since, self.running = clip, speed, time.perf_counter(), True
        self.clock.start()

    def stop(self):
        """The clip stands still where it is."""
        self.running = False
        if not self.turning:
            self.clock.stop()

    def spin(self, degrees=0.0):
        """The figure turns by itself, so many degrees a second (less than nothing: the other way round), also while a clip runs, till it is told 0. It waits while a hand
        is on it."""
        self.turning, self.since = degrees, time.perf_counter()
        if degrees:
            self.clock.start()
        elif not self.running:
            self.clock.stop()

    def _tick(self):
        now = time.perf_counter()
        gone, self.since = now - self.since, now
        if self.turning and not self.held:
            self.turn(self.turning * gone, 0.0)
            self.looked.emit()
        if self.running:
            length = self.figure.clip(self.clip).length
            at = (self.time + self.speed * gone) % length if length else 0.0
            self.show_pose(self.clip, at)
            self.ticked.emit(self.clip, at)

    def renew(self):
        """What is shown is not what it was: a new picture, and once nothing moves any more the others over it."""
        if self.gathering:
            self.gathering.count = 0
        self.calm.start()
        self.update()

    @property
    def straight(self):
        """Whether it stands straight, as somebody stands who is looked at: idle that does not run."""
        return self.clip == "idle" and not self.time and not self.running

    def _stand(self):
        """The joints under the sliders, in the clip. Who stands still stands straight."""
        if self.figure.bones is None:
            self.bones = np.eye(4, dtype=np.float32)[None]
        else:
            joints, stride = self.joints + self.much * self.joint_step, self.shaped.stride(self.values)
            if self.straight and self.crowded:
                # The hands hang beside the hips, and go aside when these grow.
                self.wide = self.figure.room(self.points if self.step is None or not self.much else self.points + np.float32(self.much) * self.step, joints, stride)
            self.bones = self.figure.pose("stand" if self.straight else self.clip, self.time, joints, stride, self.wide)
        self.todo.add("bones")
        self.renew()

    def placed(self, every=slice(None)):
        """Where the points are now, in the clip and under the sliders (all, or those numbers): for what is measured on the picture, not for drawing it."""
        whole = self.figure.whole
        points = self.points[every] if self.step is None or not self.much else self.points[every] + np.float32(self.much) * self.step[every]
        out = np.zeros_like(points)
        for corner in range(4):
            of = self.bones[whole.bones[every, corner]]
            out += whole.weights[every, corner, None] * (np.einsum("vab,vb->va", of[:, :3, :3], points) + of[:, :3, 3])
        return out

    def ways(self, hit, names):
        """Where each of these sliders takes a touched place on the picture: {name: (right, up, how far in all), metres for a step of 1}, as it stands there now, bones and all."""
        whole, out, some = self.figure.whole, {}, 0.05
        rest, now = np.asarray(whole.points[hit.points], float), self.placed(hit.points)
        points = self.points[hit.points] + (np.float32(self.much) * self.step[hit.points] if self.step is not None else 0)
        clip, joints = "stand" if self.straight else self.clip, self.joints + self.much * self.joint_step
        right, up = self.eye.across()
        for name in names:
            step, bones = np.asarray(self.shaped.sliders[name].field(rest, self.figure.marks), float), self.bones
            if self.figure.bones is not None:
                bones = self.figure.pose(clip, self.time, joints + some * self.shaped.joints_of(name), self.shaped.stride(self.values), self.wide)
            of = np.einsum("vc,vcab->vab", whole.weights[hit.points], bones[whole.bones[hit.points]])
            way = hit.shares @ (np.einsum("vab,vb->va", of[:, :3, :3], points + some * step) + of[:, :3, 3] - now) / some
            out[name] = float(way @ right), float(way @ up), float(np.linalg.norm(way))
        return out

    def seen(self, place):
        """Where a place in the room lies on the view, from its upper left corner."""
        x, y, _, far = self.eye.matrix(max(self.width(), 1) / max(self.height(), 1)) @ [*place, 1]
        return (x / far + 1) / 2 * self.width(), (1 - y / far) / 2 * self.height()

    def metre(self, hit):
        """How many points of the screen a metre has where that place lies."""
        far = max(float((self.eye.place - hit.now) @ self.eye.way), 0.01)
        return max(self.height(), 1) / (2 * far * math.tan(math.radians(studio.LENS) / 2))

    # ---- where one looks from

    def look(self, word, wide=None):
        """One of the four views: "whole", "back" as the photographs of the whole figure, "bust" as those of the bust, "face" from the front and near."""
        if self.figure is None:
            return
        placed = self.placed()
        eyes = [placed[span] for piece, span, _ in self.figure.whole.spans if piece.part == "eyes"]
        self.eye.turn, self.eye.tilt = VIEWS[word]
        self.last = word
        if word in ("whole", "back") or not eyes:
            low, high, free = placed[:, 2].min(), placed[:, 2].max(), 1 - self.covered / max(self.height(), 1)
            tall = float(high - low) / (studio.SOLES - studio.CROWN) / free
            self.eye.aim = np.array([0.0, float(placed[:, 1].mean()), low + (studio.SOLES * free - 0.5) * tall])
        else:
            tall = BUST_HIGH if word == "bust" else FACE_HIGH
            eyes = np.concatenate(eyes)
            self.eye.aim = eyes.mean(axis=0).astype(float) + np.array((0, *(studio.BUST if word == "bust" else (0.0, -0.035))))
        self.eye.far = tall / 2 / math.tan(math.radians(studio.LENS) / 2)
        self.renew()

    def turn(self, across, up):
        self.eye.turn = (self.eye.turn + across + 180) % 360 - 180
        self.eye.tilt = min(max(self.eye.tilt + up, -85.0), 85.0)
        self.renew()

    def move(self, across, up):
        """By shares of the height of the picture."""
        right, over = self.eye.across()
        self.eye.aim = self.eye.aim - self.eye.high() * (across * right - up * over)
        self.eye.aim = np.clip(self.eye.aim, (-1.2, -1.2, -0.3), (1.2, 1.2, 2.4))
        self.renew()

    def nearer(self, times, at=(0.0, 0.0)):
        """`times` as near; `at` is what stays where it is, from the middle of the picture, in shares of its height."""
        far = min(max(self.eye.far / times, 0.35), 14.0)
        times = self.eye.far / far
        right, over = self.eye.across()
        self.eye.aim = self.eye.aim + self.eye.high() * (1 - 1 / times) * (at[0] * right + at[1] * over)
        self.eye.far = far
        self.renew()

    # ---- the hand on the figure

    def hit(self, x, y):
        """What lies on the picture at that place (from its upper left corner, as an event of the mouse has it): None, or `piece`, which `triangle` of it, the `corners` of
        that (three numbers of its points) and the `shares` of them, and by these `place` and `normal` (at rest, on the figure as its file has it, no slider in it: what a
        document may say), `uv` on its map; `now` where that is on the screen, and `points`, the corners as numbers in `figure.whole`."""
        if self.figure is None:
            return None
        self.makeCurrent()
        self._ready()
        wide, high = max(self.width(), 1), max(self.height(), 1)
        across, up = 2 * x / wide - 1, 1 - 2 * y / high
        # The one place, blown up to a whole picture that is one point large.
        near = np.array([[wide, 0, 0, -across * wide], [0, high, 0, -up * high], [0, 0, 1, 0], [0, 0, 0, 1.0]]) @ self.eye.matrix(wide / high)
        gl.glBindVertexArray(self.array)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.finger)
        gl.glViewport(0, 0, 1, 1)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        gl.glClearBufferuiv(gl.GL_COLOR, 0, (0, 0, 0, 0))
        gl.glClearBufferfv(gl.GL_DEPTH, 0, (1.0,))
        program = self.programs["which"]
        gl.glUseProgram(program.number)
        gl.glUniformMatrix4fv(program["uSeen"], 1, gl.GL_TRUE, near.astype(np.float32))
        gl.glUniform1f(program["uMuch"], self.much)
        gl.glUniform1i(program["uImage"], 0)
        for piece, _, span in self.figure.whole.spans:
            gl.glUniform1ui(program["uFirst"], span.start)
            self._paint(program, piece)
            self._triangles(span.start, span.stop)
        found = int(np.frombuffer(gl.glReadPixels(0, 0, 1, 1, gl.GL_RED_INTEGER, gl.GL_UNSIGNED_INT), np.uint32)[0])
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.defaultFramebufferObject())
        self.doneCurrent()
        if not found:
            return None
        piece, span, _ = next(entry for entry in self.figure.whole.spans if entry[2].start < found <= entry[2].stop)
        points = self.figure.whole.triangles[found - 1]
        a, b, c = self.placed(points).astype(float)
        right, over = self.eye.across()
        way = -self.eye.way + math.tan(math.radians(studio.LENS) / 2) * (across * wide / high * right + up * over)
        # Where the line of sight goes through the plane of the triangle, in shares of its corners.
        shares = crossed(self.eye.place, way, a, b, c)
        corners = points - span.start
        by = lambda values: shares @ np.asarray(values, float)[corners]
        return SimpleNamespace(piece=piece, part=piece.part, triangle=int(self.figure.whole.numbers[found - 1]), corners=corners, points=points, shares=shares, place=by(piece.points), normal=length_one(by(piece.normals)[None])[0],
                               uv=None if piece.uv is None else by(piece.uv), now=shares @ np.stack([a, b, c]))

    def lay(self, picture=None, hit=None, high=0.1, turn=0.0):
        """Has a picture (h x w x 4, red first) lie on the figure where `hit` is, `high` metres high, turned by `turn` degrees with the clock. It is only light on
        that piece, so it follows the mouse; who made the piece paints it in earnest afterwards. Without a picture there is none any more."""
        self.laid = None if picture is None or hit is None else SimpleNamespace(picture=picture, piece=hit.piece.name, points=hit.points, shares=hit.shares, high=high, turn=turn)
        self.todo.add("images")
        self.renew()

    def _onto(self):
        """Of the picture that lies on the figure: the matrix from a place before the bones to it, and the way out of it."""
        laid = self.laid
        much, there = np.float32(self.much if self.step is not None else 0.0), laid.points
        middle = laid.shares @ (self.points[there] + (much * self.step[there] if much else 0))
        out = laid.shares @ length_one(self.facing[there] + (much * (self.first[there] + much * self.second[there]) if much else 0))
        out = out / max(np.linalg.norm(out), 1e-9)
        up = np.array([0.0, 0.0, 1.0]) if abs(out[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
        up = up - (up @ out) * out
        up /= np.linalg.norm(up)
        right, angle = np.cross(up, out), math.radians(laid.turn)
        up, right = math.cos(angle) * up + math.sin(angle) * right, math.cos(angle) * right - math.sin(angle) * up
        wide = laid.high * laid.picture.shape[1] / laid.picture.shape[0]
        onto = np.eye(4)
        for row, way, size, start in ((0, right, wide, 0.5), (1, -up, laid.high, 0.5), (2, out, 0.6 * max(wide, laid.high), 0.0)):
            onto[row, :3], onto[row, 3] = way / size, start - way @ middle / size
        return onto.astype(np.float32), out

    def use(self, *tool):
        """What the hand does on the figure from now on (`touch.py`; None: it turns it), and what the arrow of the mouse looks like for that."""
        if tool:
            self.tool = tool[0]
        self.setCursor(getattr(self.tool, "cursor", Qt.CursorShape.OpenHandCursor))

    def mousePressEvent(self, event):
        self._at, self.held = event.position(), True
        self.taken, self.pressed = False, event.position() if event.button() == Qt.MouseButton.LeftButton and not event.modifiers() else None
        if self.tool and event.button() == Qt.MouseButton.LeftButton and not event.modifiers():
            self.taken = bool(self.tool.press(self.hit(event.position().x(), event.position().y())))
        if not self.taken:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.use()
        self.held = False
        if self.taken:
            self.taken = False
            self.tool.release()
        elif self.pressed is not None:
            self.clicked.emit(self.hit(self.pressed.x(), self.pressed.y()))
        self.pressed = None

    def mouseMoveEvent(self, event):
        if self.pressed is not None and not self.taken:
            if (event.position() - self.pressed).manhattanLength() < 5:
                # A hand is never quite still: that is not turning yet.
                return
            self.pressed = None
        way, self._at = event.position() - self._at, event.position()
        if self.taken:
            return self.tool.drag(None if getattr(self.tool, "blind", False) else self.hit(event.position().x(), event.position().y()), way)
        moves = event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton) or event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        if moves and event.buttons():
            self.move(way.x() / self.height(), way.y() / self.height())
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.turn(-0.45 * way.x(), 0.35 * way.y())
        self.looked.emit()

    def wheelEvent(self, event):
        at, way = event.position(), event.angleDelta()
        if abs(way.x()) > abs(way.y()):
            # Two fingers go sideways over a touch pad: the figure turns with them.
            self.turn(-0.25 * way.x(), 0.0)
        else:
            self.nearer(1.12 ** (way.y() / 120), ((at.x() - self.width() / 2) / self.height(), (self.height() / 2 - at.y()) / self.height()))
        self.looked.emit()
        event.accept()

    # ---- the card

    def initializeGL(self):
        self.drawn = {}
        self.programs = {"paint": Program(studio.VERTEX, studio.PAINT), "depth": Program(studio.VERTEX, studio.DEPTH), "which": Program(studio.VERTEX, studio.WHICH), "glow": Program(studio.VERTEX, studio.GLOW),
                         "behind": Program(studio.BEHIND_VERTEX, studio.BEHIND), "over": Program(studio.BEHIND_VERTEX, studio.OVER)}
        self.gathering = None
        self.array, self.empty = gl.glGenVertexArrays(2)
        names = gl.glGenBuffers(len(ARRAYS) + 2)
        self.buffers = dict(zip([name for name, _ in ARRAYS] + ["triangles", "bones"], (int(name) for name in names)))
        gl.glBindBuffer(gl.GL_UNIFORM_BUFFER, self.buffers["bones"])
        gl.glBufferData(gl.GL_UNIFORM_BUFFER, 128 * 64, None, gl.GL_DYNAMIC_DRAW)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        table = studio.film_table()
        self.film = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.film)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB16F, len(table), 1, 0, gl.GL_RGB, gl.GL_FLOAT, table)
        for word, value in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, word, value)
        self.depths = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self.depths)
        gl.glTexImage3D(gl.GL_TEXTURE_2D_ARRAY, 0, gl.GL_DEPTH_COMPONENT24, DEPTHS, DEPTHS, studio.COUNT + 1, 0, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None)
        # Beside a map nothing stands in the light.
        beside = (1.0, 1.0, 1.0, 1.0)
        for word, value in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_BORDER), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_BORDER),
                            (gl.GL_TEXTURE_COMPARE_MODE, gl.GL_COMPARE_REF_TO_TEXTURE), (gl.GL_TEXTURE_COMPARE_FUNC, gl.GL_LEQUAL)):
            gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, word, value)
        gl.glTexParameterfv(gl.GL_TEXTURE_2D_ARRAY, gl.GL_TEXTURE_BORDER_COLOR, beside)
        # The same maps, asked for their depths: the texture itself is set to be asked whether something stands before a place.
        self.bare = gl.glGenSamplers(1)
        for word, value in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST), (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_BORDER), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_BORDER),
                            (gl.GL_TEXTURE_COMPARE_MODE, gl.GL_NONE)):
            gl.glSamplerParameteri(self.bare, word, value)
        gl.glSamplerParameterfv(self.bare, gl.GL_TEXTURE_BORDER_COLOR, beside)
        self.shade, self.finger = (int(name) for name in gl.glGenFramebuffers(2))
        kept = [int(name) for name in gl.glGenRenderbuffers(2)]
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.finger)
        for name, kind, place in zip(kept, (gl.GL_R32UI, gl.GL_DEPTH_COMPONENT24), (gl.GL_COLOR_ATTACHMENT0, gl.GL_DEPTH_ATTACHMENT)):
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, name)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, kind, 1, 1)
            gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, place, gl.GL_RENDERBUFFER, name)
        self.images = {}
        self.todo |= {"pieces", "points", "normals", "facing", "step", "bones"} if self.figure else set()

    def _send(self, name, values):
        """An array for every point; without values all points have nothing there."""
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.buffers[name])
        number, width = next((number, width) for number, (word, width) in enumerate(ARRAYS) if word == name)
        if values is None:
            gl.glDisableVertexAttribArray(number)
            gl.glVertexAttrib3f(number, 0.0, 0.0, 0.0)
            return
        whole = name == "aBones"
        values = np.ascontiguousarray(values, np.uint8 if whole else np.float32)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, values.nbytes, values, gl.GL_DYNAMIC_DRAW if name in ("aPoint", "aStep", "aNormal", "aFacing", "aFirst", "aSecond") else gl.GL_STATIC_DRAW)
        gl.glEnableVertexAttribArray(number)
        if whole:
            gl.glVertexAttribIPointer(number, width, gl.GL_UNSIGNED_BYTE, 0, None)
        else:
            gl.glVertexAttribPointer(number, width, gl.GL_FLOAT, gl.GL_FALSE, 0, None)

    def _image(self, image, light):
        """The number of an image on the card, sent when it is first asked for. `light`: it is a colour, not a relief."""
        key = id(image)
        if key not in self.images:
            number = gl.glGenTextures(1)
            # Not in the place of one that is being drawn with.
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, number)
            through = image.shape[2] == 4
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, (gl.GL_SRGB8_ALPHA8 if through else gl.GL_SRGB8) if light else gl.GL_RGBA8 if through else gl.GL_RGB8, image.shape[1], image.shape[0], 0,
                            gl.GL_RGBA if through else gl.GL_RGB, gl.GL_UNSIGNED_BYTE, np.ascontiguousarray(image))
            gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
            for word, value in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT), (gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)):
                gl.glTexParameteri(gl.GL_TEXTURE_2D, word, value)
            self.images[key] = image, int(number)
        return self.images[key][1]

    def _send_all(self):
        """What changed since the last picture goes to the card."""
        whole = self.figure.whole
        gl.glBindVertexArray(self.array)
        gl.glBindBufferBase(gl.GL_UNIFORM_BUFFER, 0, self.buffers["bones"])
        if "pieces" in self.todo:
            for name, values in (("aUv", whole.uv), ("aBones", whole.bones), ("aWeights", whole.weights), ("aWas", whole.facing)):
                self._send(name, values)
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.buffers["triangles"])
            triangles = np.ascontiguousarray(whole.triangles, np.uint32)
            gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, triangles.nbytes, triangles, gl.GL_STATIC_DRAW)
        if self.todo & {"pieces", "images"}:
            shown = {id(image) for piece in self.figure.pieces for image in (piece.image, piece.relief, self.figure.tints.get(piece.name)) if image is not None}
            shown |= {id(self.laid.picture)} if self.laid else set()
            for key in [key for key in self.images if key not in shown]:
                gl.glDeleteTextures([self.images.pop(key)[1]])
        if self.todo & {"points", "normals"}:
            points, normals = self.points, whole.normals
            if self.face:
                there, moves, turns = self.shaped.face(self.face, self.values)
                points, normals = points.copy(), normals.copy()
                points[there] += moves
                normals[there] += turns
            self._send("aPoint", points)
            self._send("aNormal", normals)
        if "facing" in self.todo:
            self._send("aFacing", self.facing)
        if "step" in self.todo:
            for name, values in (("aStep", self.step), ("aFirst", self.first if self.step is not None else None), ("aSecond", self.second if self.step is not None else None)):
                self._send(name, values)
        if "bones" in self.todo:
            matrices = np.ascontiguousarray(self.bones.transpose(0, 2, 1), np.float32)
            gl.glBindBuffer(gl.GL_UNIFORM_BUFFER, self.buffers["bones"])
            gl.glBufferSubData(gl.GL_UNIFORM_BUFFER, 0, matrices.nbytes, matrices)

    def _triangles(self, first, last):
        gl.glDrawElements(gl.GL_TRIANGLES, 3 * (last - first), gl.GL_UNSIGNED_INT, ctypes.c_void_p(12 * first))

    def _paint(self, program, piece):
        """What a shader has to know of a piece before it is drawn."""
        tried = self.figure.tints.get(piece.name, (1.0, 1.0, 1.0))
        image, tried = (tried, (1.0, 1.0, 1.0)) if isinstance(tried, np.ndarray) and tried.ndim == 3 else (piece.image, tried)
        gl.glUniform1i(program["uHasImage"], int(image is not None))
        if image is not None:
            number = self._image(image, True)
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, number)
        gl.glUniform4f(program["uTint"], *(one * by for one, by in zip(piece.tint, (*tried[:3], 1.0))))
        gl.glUniform1i(program["uThrough"], {"": 0, "MASK": 1, "BLEND": 2}[piece.seen_through])
        (gl.glDisable if piece.two_sided else gl.glEnable)(gl.GL_CULL_FACE)

    def _shadows(self, wide, sky=None):
        """The maps of depths of all lights, for what is on a picture so wide against its height; with `sky`, a way into it, the one map of that way alone."""
        if sky is None:
            # Where the maps lie stays as it is for a quarter of the way of a slider (they have a margin): to fit them takes longer than to draw them.
            dragged = {self.moving: round(4 * self.values.get(self.moving, 0.0))} if self.moving else {}
            seen = self.eye.matrix(wide)
            fitted = seen.tobytes(), self.clip, self.time, tuple(sorted({**self.values, **dragged}.items()))
            if fitted != self.fitted:
                points = self.placed(slice(None, None, max(len(self.points) // 3000, 1))).astype(float)
                on = np.c_[points, np.ones(len(points))] @ seen.T
                self.standing = points, points[(np.abs(on[:, :2]) < 1.15 * on[:, 3:4]).all(axis=1)]
                self.froms, self.wides, self.deeps = (np.concatenate([values, values[-1:]]) for values in studio.shadow_views(*self.standing))
                self.fitted = fitted
            lights = range(studio.COUNT)
        else:
            for values, one in zip((self.froms, self.wides, self.deeps), studio.shadow_views(*self.standing, where=[(*sky, 0.0)])):
                values[-1] = one[0]
            lights = [studio.COUNT]
        gl.glBindVertexArray(self.array)
        program = self.programs["depth"]
        gl.glUseProgram(program.number)
        gl.glUniform1f(program["uMuch"], self.much)
        gl.glUniform1i(program["uImage"], 0)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.shade)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        gl.glViewport(0, 0, DEPTHS, DEPTHS)
        gl.glEnable(gl.GL_DEPTH_TEST)
        # What stands nearer to a light than its map begins still throws its shadow.
        gl.glEnable(gl.GL_DEPTH_CLAMP)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        # Throws a shadow: all but what lets light through and glasses. They lie one after the other, so a few strokes do.
        runs, cut = [], []
        for piece, _, span in self.figure.whole.spans:
            if piece.part in LAST or piece.seen_through == "BLEND" or "glasses" in piece.name.lower():
                continue
            if piece.seen_through == "MASK" and piece.image is not None and piece.image.shape[2] == 4:
                cut.append((self._image(piece.image, True), span.start, span.stop))
            elif runs and runs[-1][1] == span.start:
                runs[-1][1] = span.stop
            else:
                runs.append([span.start, span.stop])
        for light in lights:
            gl.glFramebufferTextureLayer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, self.depths, 0, light)
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
            gl.glUniformMatrix4fv(program["uSeen"], 1, gl.GL_TRUE, self.froms[light])
            gl.glUniform1i(program["uThrough"], 0)
            for first, last in runs:
                self._triangles(first, last)
            gl.glUniform1i(program["uThrough"], 1)
            for number, first, last in cut:
                gl.glActiveTexture(gl.GL_TEXTURE0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, number)
                self._triangles(first, last)
        gl.glDisable(gl.GL_DEPTH_CLAMP)

    def _picture(self, into, gathering):
        """One more picture into the gathering, and the mean of all into the frame of that number."""
        (width, height), number = gathering.size, gathering.count
        if number < gathering.all:
            # The light of the sky comes from everywhere alike at first; the others look along one way into it each, and see what stands before it.
            sky = studio.skies(gathering.all - 1)[number - 1] if number else None
            if self.figure is not None:
                self._shadows(width / height, sky)
            self._draw(gathering.many, width, height, number, sky)
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, gathering.many)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, gathering.one)
            gl.glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
            gathering.count += 1
            # The first is there for the hand; it counts no more once there are others.
            self._over(gathering.sum, gathering.last, 1 / max(gathering.count - 1, 1), width, height)
        self._over(into, gathering.mean, 1.0, width, height, 1.0)

    def _over(self, into, texture, share, width, height, noise=0.0):
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, into)
        gl.glViewport(0, 0, width, height)
        gl.glDisable(gl.GL_DEPTH_TEST)
        (gl.glEnable if share < 1 else gl.glDisable)(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        program = self.programs["over"]
        gl.glUseProgram(program.number)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glUniform1i(program["uOne"], 0)
        gl.glUniform1f(program["uShare"], share)
        gl.glUniform1f(program["uNoise"], noise)
        gl.glBindVertexArray(self.empty)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glDisable(gl.GL_BLEND)
        gl.glBindVertexArray(0)
        gl.glUseProgram(0)

    def _draw(self, into, width, height, number=0, sky=None):
        """The picture of that number, `width` x `height` points large, into the frame `into`."""
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, into)
        gl.glViewport(0, 0, width, height)
        gl.glEnable(gl.GL_MULTISAMPLE)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        program = self.programs["behind"]
        gl.glUseProgram(program.number)
        gl.glUniform1f(program["uShape"], width / height)
        gl.glBindVertexArray(self.empty)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        if self.figure is None:
            return
        gl.glBindVertexArray(self.array)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LEQUAL)
        where, strong = studio.lights()
        aside, over = studio.jitter(number)
        seen = self.eye.matrix(width / height, (2 * aside / width, 2 * over / height)).astype(np.float32)
        # First only how deep everything is, which costs next to nothing; so the light, which is dear, is asked for no place that something else hides.
        program = self.programs["depth"]
        gl.glUseProgram(program.number)
        gl.glUniformMatrix4fv(program["uSeen"], 1, gl.GL_TRUE, seen)
        gl.glUniform1f(program["uMuch"], self.much)
        gl.glUniform1i(program["uThrough"], 0)
        gl.glColorMask(False, False, False, False)
        for piece, _, span in self.figure.whole.spans:
            if not piece.seen_through:
                (gl.glDisable if piece.two_sided else gl.glEnable)(gl.GL_CULL_FACE)
                self._triangles(span.start, span.stop)
        gl.glColorMask(True, True, True, True)
        program = self.programs["paint"]
        gl.glUseProgram(program.number)
        gl.glUniformMatrix4fv(program["uSeen"], 1, gl.GL_TRUE, seen)
        gl.glUniform1f(program["uTurn"], 2.39996323 * number)
        gl.glUniform1f(program["uStart"], (0.5 + 0.6180339887 * number) % 1.0)
        gl.glUniform4f(program["uSome"], *(sky if sky is not None else (0.0, 0.0, 1.0)), 1.0 if sky is not None else 0.0)
        gl.glUniform3f(program["uEye"], *self.eye.place)
        gl.glUniform1f(program["uMuch"], self.much)
        gl.glUniform4fv(program["uWhere"], studio.COUNT + 1, np.concatenate([where, np.zeros((1, 4), np.float32)]))
        gl.glUniform2fv(program["uStrong"], studio.COUNT, strong)
        gl.glUniformMatrix4fv(program["uFrom"], studio.COUNT + 1, gl.GL_TRUE, self.froms)
        gl.glUniform2fv(program["uWide"], studio.COUNT + 1, self.wides)
        gl.glUniform2fv(program["uDeep"], studio.COUNT + 1, self.deeps)
        for word, value in (("uSky", studio.SKY), ("uBounced", studio.BOUNCED), ("uSame", studio.SAME), ("uRise", studio.RISE), ("uNear", studio.NEAR)):
            gl.glUniform1f(program[word], value)
        gl.glUniform1i(program["uTaps"], TAPS)
        laid = self._image(self.laid.picture, True) if self.laid else None
        for number, (word, kind, texture) in enumerate((("uImage", None, None), ("uRelief", None, None), ("uFilm", gl.GL_TEXTURE_2D, self.film), ("uDepths", gl.GL_TEXTURE_2D_ARRAY, self.depths),
                                                        ("uLaid", gl.GL_TEXTURE_2D, laid), ("uBare", gl.GL_TEXTURE_2D_ARRAY, self.depths))):
            gl.glUniform1i(program[word], number)
            if texture is not None:
                gl.glActiveTexture(gl.GL_TEXTURE0 + number)
                gl.glBindTexture(kind, texture)
        gl.glBindSampler(5, self.bare)
        if self.laid:
            onto, off = self._onto()
            gl.glUniformMatrix4fv(program["uOnto"], 1, gl.GL_TRUE, onto)
            gl.glUniform3f(program["uOff"], *off)
        for piece, _, span in sorted(self.figure.whole.spans, key=lambda entry: entry[0].seen_through == "BLEND"):
            # The relief goes to the card before the colour is laid ready: sent afterwards, for the first picture of all, it took its place, and that picture was purple.
            number = self._image(piece.relief, False) if piece.relief is not None else None
            self._paint(program, piece)
            gl.glUniform1i(program["uHasRelief"], int(piece.relief is not None))
            if piece.relief is not None:
                gl.glActiveTexture(gl.GL_TEXTURE1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, number)
            gl.glUniform1i(program["uHasLaid"], int(self.laid is not None and self.laid.piece == piece.name))
            for word, value in (("uRough", piece.rough), ("uGloss", piece.gloss), ("uGlow", piece.glow)):
                gl.glUniform1f(program[word], value)
            (gl.glEnable if piece.seen_through == "MASK" else gl.glDisable)(gl.GL_SAMPLE_ALPHA_TO_COVERAGE)
            (gl.glEnable if piece.seen_through == "BLEND" else gl.glDisable)(gl.GL_BLEND)
            gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ONE, gl.GL_ONE)
            gl.glDepthMask(gl.GL_FALSE if piece.seen_through == "BLEND" else gl.GL_TRUE)
            self._triangles(span.start, span.stop)
        gl.glDepthMask(gl.GL_TRUE)
        for word in (gl.GL_SAMPLE_ALPHA_TO_COVERAGE, gl.GL_BLEND, gl.GL_CULL_FACE):
            gl.glDisable(word)
        gl.glBindSampler(5, 0)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindVertexArray(0)
        gl.glUseProgram(0)

    def _glow(self, into, width, height):
        """The soft light on what the slider at hand changes, over the picture that is there: it is drawn alone, so the pictures below stay gathered."""
        come = min((time.perf_counter() - self.lit) / COMES, 1.0)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, into)
        gl.glViewport(0, 0, width, height)
        gl.glBindVertexArray(self.array)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LEQUAL)
        gl.glDepthMask(True)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_CULL_FACE)
        seen, runs = self.eye.matrix(width / height).astype(np.float32), [span for piece, _, span in self.figure.whole.spans if not piece.seen_through]
        for word in ("depth", "glow"):
            program = self.programs[word]
            gl.glUseProgram(program.number)
            gl.glUniformMatrix4fv(program["uSeen"], 1, gl.GL_TRUE, seen)
            gl.glUniform1f(program["uMuch"], self.much)
            if word == "depth":
                gl.glUniform1i(program["uThrough"], 0)
                gl.glColorMask(False, False, False, False)
            else:
                gl.glColorMask(True, True, True, True)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA, gl.GL_ZERO, gl.GL_ONE)
                gl.glUniform1f(program["uMost"], self.most)
                gl.glUniform3f(program["uEye"], *self.eye.place)
                gl.glUniform4f(program["uGlow"], *GLOW[:3], GLOW[3] * come * come * (3 - 2 * come))
            for span in runs:
                self._triangles(span.start, span.stop)
        for word in (gl.GL_BLEND, gl.GL_CULL_FACE, gl.GL_DEPTH_TEST):
            gl.glDisable(word)
        gl.glBindVertexArray(0)
        gl.glUseProgram(0)
        if come < 1:
            QTimer.singleShot(16, self.update)

    def _ready(self):
        if self.figure is not None and self.todo:
            if self.figure.whole.points is not self.body.points:
                self.renewed()
            self._send_all()
            self.todo.clear()

    def paintGL(self):
        began = time.perf_counter()
        self._ready()
        size = self.size() * self.devicePixelRatioF()
        size = max(size.width(), 1), max(size.height(), 1)
        if self.gathering is None or self.gathering.size != size:
            if self.gathering:
                self.gathering.free()
            self.gathering = Gathering(*size)
        into, gathering = self.defaultFramebufferObject(), self.gathering
        # More than one only when nothing moved for a while: a hand on a slider must not wait for them.
        if gathering.count and self.calm.isActive():
            self._over(into, gathering.mean, 1.0, *size, 1.0)
        else:
            self._picture(into, gathering)
            if gathering.count < GATHERED and not self.calm.isActive():
                QTimer.singleShot(4, self.update)
        if self.glowing:
            self._glow(into, *size)
        self.told["paint"] = 1000 * (time.perf_counter() - began)

    def settle(self):
        """Gathers all pictures now, instead of one after the other while nothing moves: before somebody takes a photograph of the window."""
        self.calm.stop()
        self.makeCurrent()
        for _ in range(GATHERED):
            self.paintGL()
        self.doneCurrent()

    def picture(self, width, height, look=None, fine=True):
        """A photograph of what is shown, or of one of the views: a QImage of that size, as fine as it gets; `fine` may also say how many pictures are laid over each other for it
        (False: one). What one looks at on the screen stays."""
        eye, last, covered = self.eye, self.last, self.covered
        self.eye, self.covered = Eye(), 0
        self.eye.aim, self.eye.turn, self.eye.tilt, self.eye.far = eye.aim.copy(), eye.turn, eye.tilt, eye.far
        if look:
            self.look(look)
        self.makeCurrent()
        self._ready()
        frame, gathering = QOpenGLFramebufferObject(width, height), Gathering(width, height, GATHERED if fine is True else max(int(fine), 1))
        for _ in range(gathering.all):
            self._picture(frame.handle(), gathering)
        image = frame.toImage().convertToFormat(QImage.Format.Format_RGB888)
        gathering.free()
        del frame
        self.doneCurrent()
        self.eye, self.last, self.covered = eye, last, covered
        self.renew()
        return image
