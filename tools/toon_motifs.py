"""
    License information: data/licenses/makehuman_license.txt

    Draws what is printed on the clothes of the people of Rio, once: `python tools/toon_motifs.py [name ...]` makes a picture with a clear ground of every print that
    `PRINTS` in `toon_people` tells of, data/toon_prints/<name>.png. It wants Pillow and the fonts of Windows, which the Python inside Blender has not: so the pictures go
    with the program, and `toon_prints` reads them and lays them on the cloth. The fonts stay where they are.

    A drawing is told in shares of its own width, x to the right and y down, in a few flat colours: on a map it is some hundred points across, and has to be known for what
    it is from three metres away. Everything is drawn larger than it is kept (`MORE`), which makes its edges soft.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_people import PRINTS  # noqa: E402
from toon_prints import FINE, FOLDER, saved_picture  # noqa: E402

# How many times as large it is drawn.
MORE = 4
FONTS = {"hand": "segoeprb.ttf", "narrow": "impact.ttf", "heavy": "ariblk.ttf", "serif": "georgiab.ttf", "sign": "bahnschrift.ttf"}
FONT_FOLDER = Path("C:/Windows/Fonts")
CLEAR = (0, 0, 0, 0)
DARK = (44, 40, 52)


# ---- to draw with

class Board:
    """A clear picture `wide` points across and `tall` shares of its width high. Places and lengths are in shares of the width."""

    def __init__(self, wide, tall):
        self.wide, self.size = wide * MORE, (wide, max(int(round(wide * tall)), 1))
        self.image = Image.new("RGBA", (self.size[0] * MORE, self.size[1] * MORE))
        self.pen = ImageDraw.Draw(self.image)

    def shape(self, points, colour):
        self.pen.polygon([(float(x) * self.wide, float(y) * self.wide) for x, y in points], fill=colour)

    def disc(self, x, y, wide, colour, tall=None):
        a, b = wide / 2, (tall or wide) / 2
        self.pen.ellipse([(x - a) * self.wide, (y - b) * self.wide, (x + a) * self.wide, (y + b) * self.wide], fill=colour)

    def line(self, points, wide, colour):
        """A line with round ends through many places, `wide` across: one number, or some for even steps of it."""
        points = np.asarray(points, float)
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        steps = np.linspace(0, far[-1], int(far[-1] * self.wide / 2) + 2)
        wide = np.atleast_1d(wide)
        for x, y, w in zip(np.interp(steps, far, points[:, 0]), np.interp(steps, far, points[:, 1]), np.interp(steps / far[-1], np.linspace(0, 1, len(wide)), wide)):
            self.disc(x, y, w, colour)

    def paste(self, points):
        """Colours for all of the picture (rows x columns x 4, 0..255), over what is there."""
        self.image.alpha_composite(Image.fromarray(np.asarray(points, np.uint8), "RGBA"))

    def done(self):
        return self.image.resize(self.size, Image.LANCZOS)


def smooth(places, steps=14):
    """A soft line through a few places (k x 2), by Catmull and Rom."""
    p = np.asarray(places, float)
    p = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    parts = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate(parts + [p[-2:-1]])


def wave(low, high, level, deep, turns, start=0.0):
    x = np.linspace(low, high, 160)
    return np.stack([x, level - deep * np.sin(2 * np.pi * (turns * (x - low) / (high - low) + start))], axis=1)


def around(x, y, far, count, start=0.0):
    turn = np.radians(start) + 2 * np.pi * np.arange(count) / count
    return np.stack([x + far * np.cos(turn), y + far * np.sin(turn)], axis=1)


# ---- the drawings: how high each is, as a share of its width, and how it is drawn

SUGARLOAF = [(0.0, 0.40), (0.09, 0.375), (0.18, 0.30), (0.26, 0.275), (0.35, 0.30), (0.42, 0.27), (0.475, 0.16), (0.525, 0.055), (0.585, 0.018), (0.645, 0.05),
             (0.695, 0.15), (0.735, 0.225), (0.80, 0.245), (0.87, 0.31), (0.94, 0.375), (1.0, 0.40)]


def hills(b, ink, sun):
    """The Sugarloaf and its neighbour over the sea, the sun beside them."""
    b.disc(0.16, 0.125, 0.20, sun)
    b.shape(smooth(SUGARLOAF), ink)
    for level, wide in ((0.447, 0.026), (0.503, 0.020)):
        b.line(wave(0.02, 0.98, level, 0.011, 4), (wide * 0.5, wide, wide, wide * 0.5), ink)


def sea(b, ink):
    for number, level in enumerate((0.065, 0.185, 0.305)):
        b.line(wave(0.035 + 0.05 * number, 0.965 - 0.05 * number, level, 0.036, 3), (0.030, 0.052, 0.052, 0.030), ink)


def record(b, ink, label):
    b.disc(0.5, 0.5, 0.98, ink)
    light = tuple(int(c + 0.26 * (255 - c)) for c in ink)
    for wide in (0.88, 0.76, 0.64, 0.52):
        b.disc(0.5, 0.5, wide, light)
        b.disc(0.5, 0.5, wide - 0.022, ink)
    for start in (-68, 112):  # where the light lies on it
        turn = np.radians(np.linspace(start, start + 24, 12))
        out, in_ = (np.stack([0.5 + far * np.cos(turn), 0.5 + far * np.sin(turn)], axis=1) for far in (0.455, 0.215))
        b.shape(np.concatenate([out, in_[::-1]]), light)
    b.disc(0.5, 0.5, 0.36, label)
    b.disc(0.5, 0.5, 0.07, CLEAR)


def ball(b, ink, second, third):
    """A volleyball: six squares blown up to a ball, each of three strips."""
    n = b.wide
    x, y = np.meshgrid(*[(np.arange(n) + 0.5) / n * 2 - 1] * 2)
    far = np.hypot(x, y) / 0.97
    p = np.stack([x / 0.97, -y / 0.97, np.sqrt(np.maximum(1 - far ** 2, 0))], axis=-1)
    a, c = np.radians(24), np.radians(-33)
    p = p @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
    side = np.abs(p).argmax(axis=-1)
    pick = lambda more: np.take_along_axis(p, ((side + more) % 3)[..., None], axis=-1)[..., 0]
    deep = np.maximum(np.abs(pick(0)), 1e-6)
    along, across = np.arctan(pick(1) / deep) / (np.pi / 4), np.arctan(pick(2) / deep) / (np.pi / 4)
    strip = np.clip(np.floor((along + 1) * 1.5), 0, 2).astype(int)
    out = np.array([second, ink, third], float)[strip]
    seam = np.minimum(np.abs(np.abs(along) - 1 / 3), 1 - np.maximum(np.abs(along), np.abs(across))) < 0.045
    out[seam | (far > 0.955)] = DARK
    b.paste(np.concatenate([out, 255.0 * (far <= 1)[..., None]], axis=-1))


def badge(b, sun=(250, 190, 50), hill=(20, 120, 90), water=(30, 130, 190), sand=(250, 240, 220)):
    """The sun, the Sugarloaf before it and the waves of the pavement, all in one round."""
    for x, y in around(0.5, 0.5, 1, 24):
        way, side = np.array([x, y]) - 0.5, np.array([0.5 - y, x - 0.5])
        b.shape([0.5 + 0.395 * way + 0.030 * side, 0.5 + 0.49 * way, 0.5 + 0.395 * way - 0.030 * side], sun)
    n = b.wide
    x, y = np.meshgrid(*[(np.arange(n) + 0.5) / n] * 2)
    inside = np.hypot(x - 0.5, y - 0.5) < 0.365
    line = smooth(SUGARLOAF)
    top = np.interp((x - 0.09) / 0.82, line[:, 0], line[:, 1])
    sea_ = 0.60
    out = np.broadcast_to(np.array(sun, float), (n, n, 3)).copy()
    out[y > sea_ - 0.98 * (0.42 - top)] = hill
    for number, colour in enumerate((water, sand, water, sand, water, sand)):
        out[y > sea_ + 0.052 * number + 0.014 * np.sin(2 * np.pi * (x * 4.2 + 0.25 * number))] = colour
    b.paste(np.concatenate([out, 255.0 * inside[..., None]], axis=-1))


def arches(b, ink, moon):
    """The aqueduct of Lapa: two rows of white arches, the moon behind."""
    b.disc(0.80, 0.095, 0.165, moon)
    b.shape([(0.0, 0.085), (1.0, 0.085), (1.0, 0.125), (0.985, 0.125), (0.985, 0.44), (0.015, 0.44), (0.015, 0.125), (0.0, 0.125)], ink)
    count, step = 9, 0.97 / 9
    for number in range(count):
        middle = 0.015 + step * (number + 0.5)
        for top, low, wide in ((0.155, 0.262, 0.060), (0.300, 0.441, 0.072)):
            b.disc(middle, top + wide / 2, wide, CLEAR)
            b.pen.rectangle([(middle - wide / 2) * b.wide, (top + wide / 2) * b.wide, (middle + wide / 2) * b.wide, low * b.wide], fill=CLEAR)


def berimbau(b, wood=(112, 70, 44), gourd=(200, 134, 62), string=(120, 120, 124)):
    """The bow, its gourd, the string and the stick that beats it."""
    bow = smooth([(0.24, 0.03), (0.44, 0.13), (0.575, 0.33), (0.605, 0.56), (0.54, 0.78), (0.41, 0.97)])
    b.line([(0.245, 0.04), (0.418, 0.95)], 0.013, string)
    b.line(bow, (0.030, 0.044, 0.030), wood)
    b.disc(0.665, 0.70, 0.29, gourd)
    b.disc(0.625, 0.655, 0.085, tuple(int(c + 0.42 * (255 - c)) for c in gourd))
    b.line([(0.05, 0.45), (0.47, 0.565)], (0.018, 0.030), wood)


def loaf(b, crust=(206, 134, 62), light=(246, 208, 142), rim=(146, 86, 38)):
    outline = smooth([(0.03, 0.34), (0.06, 0.20), (0.20, 0.09), (0.50, 0.045), (0.80, 0.09), (0.94, 0.20), (0.97, 0.34), (0.90, 0.46), (0.70, 0.50), (0.30, 0.50), (0.10, 0.46),
                      (0.03, 0.34)])
    b.shape(outline, rim)
    b.shape(0.5 * np.array([(1, 0.565)]) + (outline - 0.5 * np.array([(1, 0.565)])) * (0.955, 0.91), crust)
    for x in (0.25, 0.43, 0.61, 0.79):
        b.line([(x - 0.075, 0.335), (x - 0.02, 0.235), (x + 0.045, 0.155)], (0.018, 0.062, 0.018), light)


def scissors(b, ink):
    """Open, the points up."""
    for side in (-1, 1):
        at = lambda x, y: (0.5 + side * x, y)
        b.shape([at(-0.045, 0.47), at(0.245, 0.02), at(0.275, 0.10), at(0.050, 0.52)], ink)
        b.line([at(-0.005, 0.47), at(-0.11, 0.62), at(-0.17, 0.70)], (0.085, 0.060, 0.055), ink)
        b.disc(*at(-0.225, 0.80), 0.29, ink, 0.31)
        b.disc(*at(-0.228, 0.803), 0.155, CLEAR, 0.18)
    b.disc(0.5, 0.485, 0.036, CLEAR)


def fish(b, ink):
    """Plain, as on a sign: a long body, an eye and the line of the gills."""
    turn = np.radians(np.arange(0, 361, 6))
    round_ = lambda wave: np.sign(wave) * np.abs(wave) ** 0.72
    b.shape(np.stack([0.425 - 0.405 * round_(np.cos(turn)), 0.25 - 0.175 * round_(np.sin(turn))], axis=1), ink)
    b.shape(np.concatenate([smooth([(0.79, 0.25), (0.885, 0.155), (0.985, 0.015)]), smooth([(0.985, 0.015), (0.925, 0.14), (0.895, 0.25), (0.925, 0.36), (0.965, 0.485)]),
                            smooth([(0.965, 0.485), (0.885, 0.345), (0.79, 0.25)])]), ink)
    b.disc(0.130, 0.195, 0.050, CLEAR)
    b.line(smooth([(0.285, 0.115), (0.318, 0.24), (0.285, 0.365)]), 0.018, CLEAR)


def lime(b, rind=(78, 152, 36), pith=(238, 247, 206), flesh=(134, 202, 46), light=(196, 232, 116)):
    b.disc(0.5, 0.5, 0.98, rind)
    b.disc(0.5, 0.5, 0.86, pith)
    for number in range(8):
        turn = np.radians(45 * number + 22.5)
        way, side = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
        rim = [0.385 * (np.cos(a) * way + np.sin(a) * side) for a in np.radians(np.linspace(-18.5, 18.5, 11))]
        b.shape(np.array([0.052 * way, *rim]) + 0.5, flesh)
        b.line(0.5 + np.array([0.17 * way + 0.012 * side, 0.29 * way + 0.030 * side]), (0.012, 0.028), light)


def bowl(b, fruit=(84, 30, 110), wood=(190, 112, 56), rim=(222, 148, 84)):
    """Açaí in its bowl, banana and strawberry on it."""
    b.shape(smooth([(0.08, 0.30), (0.16, 0.16), (0.34, 0.06), (0.52, 0.075), (0.70, 0.05), (0.86, 0.16), (0.92, 0.30)]), fruit)
    for x, y in ((0.30, 0.165), (0.455, 0.215), (0.615, 0.15), (0.765, 0.215)):
        b.disc(x, y, 0.135, (252, 226, 146), 0.10)
        b.disc(x, y, 0.045, (226, 184, 96), 0.032)
    for x, y in ((0.395, 0.125), (0.535, 0.115), (0.69, 0.255), (0.225, 0.245)):
        b.shape(smooth([(x - 0.045, y - 0.028), (x, y - 0.040), (x + 0.045, y - 0.028), (x, y + 0.055), (x - 0.045, y - 0.028)]), (214, 44, 54))
    b.shape(smooth([(0.04, 0.30), (0.10, 0.50), (0.24, 0.66), (0.40, 0.715), (0.60, 0.715), (0.76, 0.66), (0.90, 0.50), (0.96, 0.30)]), wood)
    b.shape([(0.36, 0.69), (0.64, 0.69), (0.67, 0.775), (0.33, 0.775)], tuple(int(0.82 * c) for c in wood))
    b.line([(0.045, 0.305), (0.955, 0.305)], 0.055, rim)


def heart(b, ink):
    turn = np.linspace(0, 2 * np.pi, 160)
    b.shape(np.stack([0.5 + 0.0300 * 16 * np.sin(turn) ** 3, 0.405 - 0.0300 * (13 * np.cos(turn) - 5 * np.cos(2 * turn) - 2 * np.cos(3 * turn) - np.cos(4 * turn))], axis=1), ink)


def flower(b, ink, middle):
    """Six flat petals, two of them on top, and the middle."""
    for x, y in around(0.5, 0.5, 0.255, 6, 0):
        b.disc(x, y, 0.46, ink)
    b.disc(0.5, 0.5, 0.50, ink)
    b.disc(0.5, 0.5, 0.29, middle)


def paw(b, ink):
    for x, y, lean in ((0.125, 0.36, -18), (0.365, 0.165, -6), (0.635, 0.165, 6), (0.875, 0.36, 18)):
        turn, c, s = np.linspace(0, 2 * np.pi, 60), np.cos(np.radians(lean)), np.sin(np.radians(lean))
        a, h = 0.098 * np.cos(turn), 0.145 * np.sin(turn)
        b.shape(np.stack([x + a * c - h * s, y + a * s + h * c], axis=1), ink)
    b.shape(smooth([(0.5, 0.40), (0.645, 0.46), (0.785, 0.64), (0.775, 0.80), (0.64, 0.845), (0.5, 0.80), (0.36, 0.845), (0.225, 0.80), (0.215, 0.64), (0.355, 0.46), (0.5, 0.40)]), ink)


def dashes(b, ink):
    """Four slanting stripes, each longer than the last: who runs."""
    for number in range(4):
        x, tall = 0.03 + 0.215 * number, 0.24 + 0.052 * number
        b.shape([(x, 0.41), (x + 0.115, 0.41), (x + 0.115 + 0.52 * tall, 0.41 - tall), (x + 0.52 * tall, 0.41 - tall)], ink)


def cheese(b, ink, sun, rays, cut=(255, 244, 214), line=(146, 88, 44), white=(250, 246, 234)):
    """Two skewers of grilled cheese crossed over the sun and the sea."""
    for x, y in around(0.5, 0.56, 1, 20, 9):
        way, side = np.array([x - 0.5, y - 0.56]), np.array([0.56 - y, x - 0.5])
        middle = np.array([0.5, 0.56])
        b.shape([middle + 0.405 * way + 0.036 * side, middle + 0.485 * way, middle + 0.405 * way - 0.036 * side], rays)
    n, m = b.image.size
    x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(m) + 0.5) / n)
    out = np.broadcast_to(np.array(sun, float), (m, n, 3)).copy()
    out[y > 0.60 - 0.115 * np.exp(-((x - 0.27) / 0.07) ** 2) - 0.05 * np.exp(-((x - 0.72) / 0.09) ** 2)] = ink
    for number, colour in enumerate((white, ink, white, ink)):
        out[y > 0.675 + 0.066 * number + 0.020 * np.sin(2 * np.pi * (x * 3.2 + 0.3 * number))] = colour
    b.paste(np.concatenate([out, 255.0 * (np.hypot(x - 0.5, y - 0.56) < 0.375)[..., None]], axis=-1))
    for side in (-1, 1):
        way, across = np.array([side * 0.27, -0.963]), np.array([0.963, side * 0.27])
        low = np.array([0.5 - side * 0.045, 0.905])
        b.line([low, low + 0.86 * way], 0.017, line)
        for wide, first, last, colour in ((0.158, 0.330, 0.795, line), (0.128, 0.345, 0.780, cut)):
            b.shape([low + first * way - wide / 2 * across, low + first * way + wide / 2 * across, low + last * way + wide / 2 * across, low + last * way - wide / 2 * across], colour)
        for far in (0.42, 0.51, 0.60, 0.69):
            b.line([low + far * way - 0.060 * across, low + (far + 0.045) * way + 0.060 * across], 0.017, line)


def cross(b, ink):
    """The cross of a doctor or a chemist. Green: the red one is a protected sign."""
    b.shape([(0.33, 0), (0.67, 0), (0.67, 1), (0.33, 1)], ink)
    b.shape([(0, 0.33), (1, 0.33), (1, 0.67), (0, 0.67)], ink)


DRAWINGS = {"hills": (0.53, hills), "sea": (0.38, sea), "record": (1.0, record), "ball": (1.0, ball), "badge": (1.0, badge), "arches": (0.445, arches), "berimbau": (1.0, berimbau),
            "loaf": (0.545, loaf), "scissors": (0.97, scissors), "fish": (0.50, fish), "lime": (1.0, lime), "bowl": (0.78, bowl), "heart": (0.90, heart), "flower": (1.0, flower),
            "paw": (0.86, paw), "dashes": (0.42, dashes), "cheese": (1.06, cheese), "cross": (1.0, cross)}


# How wide the drawing is on the pictures of the owner of the cast, as a share of the words under it, where that is not what `PRINTS` tells; and how far over them it stands.
SHARES = {"futevolei": 0.42, "volei": 0.49, "rio": 0.64, "lapa": 0.94, "mate-limao": 0.44, "studio-katia": 0.22, "corre-rio": 0.58, "acai": 0.51,
          "charme": 0.55}
OVER = 0.085


# ---- a print

def lettered(words, font, wide, colour, outline=None):
    """One line of words, drawn so large that its ink is `wide` points across."""
    room = lambda size, round_: ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), words, font=ImageFont.truetype(str(FONT_FOLDER / FONTS[font]), size), stroke_width=round_)
    left, _, right, _ = room(400, 0)
    size = max(int(400 * wide / (right - left)), 6)
    round_ = max(int(round(0.055 * size)), 1) if outline else 0
    left, top, right, low = room(size, round_)
    image = Image.new("RGBA", (right - left, low - top))
    ImageDraw.Draw(image).text((-left, -top), words, font=ImageFont.truetype(str(FONT_FOLDER / FONTS[font]), size), fill=(*colour, 255), stroke_width=round_, stroke_fill=outline)
    return image


def bowed(row, bow, top, low):
    """A line of words between two bows: where `bow` (one value a column) is 1 its upper edge comes down by `top` points and its lower one by `low`, and the letters grow or shrink with
    that."""
    ink = np.asarray(row).astype(np.float32)
    ink[..., :3] *= ink[..., 3:] / 255
    tall, wide = ink.shape[:2]
    ink = np.pad(ink, ((1, 1), (0, 0), (0, 0)))
    down = np.arange(tall + int(np.ceil(max(low, 0))))[:, None]
    from_ = np.clip((down + 0.5 - top * bow) / (1 + (low - top) * bow / tall) + 0.5, 0, tall + 0.999)
    one, share, column = from_.astype(int), (from_ % 1)[..., None], np.arange(wide)[None]
    out = (1 - share) * ink[one, column] + share * ink[one + 1, column]
    out[..., :3] /= np.maximum(out[..., 3:] / 255, 1e-3)
    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8), "RGBA")


def arched(rows, across):
    """Lines of words set in an arch, as on a tee: the letters of the first grow towards its two ends, those of the next give way, till one is level again."""
    top, low, out = 0.035 * across, 0.070 * across, []
    for number, row in enumerate(rows):
        if number:
            top, low = low, max(low - 0.36 * row.height, 0)
        bow = (2 * (np.arange(row.width) + 0.5 + (across - row.width) // 2) / across - 1) ** 2
        out.append(bowed(row, bow, top, low))
    return out


def print_of(about):
    """The picture of one entry of `PRINTS`: the drawing, if there is one, over the lines, one under the other."""
    wide = int(round(about["wide"] * FINE))
    rows, gaps = [], []
    if "drawing" in about:
        tall, draw = DRAWINGS[about["drawing"]]
        names = draw.__code__.co_varnames[1:draw.__code__.co_argcount]
        board = Board(int(round(wide * about.get("share", 1.0))), tall)
        draw(board, **{name: about[name] for name in names if name in about})
        rows.append(board.done())
        gaps.append(OVER * wide)
    for words, colour, *share in about["lines"]:
        rows.append(lettered(words, about["font"], wide * (share[0] if share else 1.0) * (0.84 if "plate" in about else 1.0), colour, about.get("outline")))
        gaps.append(0.065 * wide)
    gaps[-1] = 0
    across = max(wide, max(row.width for row in rows))
    room = int(0.09 * wide) if "plate" in about else 0
    heights = [row.height for row in rows]
    if len(about["lines"]) > 1 and "drawing" not in about and not room and about["wide"] > 0.12:
        rows = arched(rows, across)
    page = Image.new("RGBA", (across, int(sum(heights) + sum(gaps)) + rows[-1].height - heights[-1] + 2 * room + 1))
    if room:
        ImageDraw.Draw(page).rounded_rectangle([0, 0, page.width - 1, page.height - 1], int(0.07 * wide), fill=(*about["plate"], 255))
    y = room
    for row, gap, tall in zip(rows, gaps, heights):
        page.alpha_composite(row, ((across - row.width) // 2, int(y)))
        y += tall + gap
    return np.asarray(page)


def main(names):
    for name in names or PRINTS:
        about = PRINTS[name]
        saved_picture(FOLDER / f"{name}.png", print_of({**about, "share": SHARES.get(name, about.get("share", 1.0))}))


if __name__ == "__main__":
    main(sys.argv[1:])
