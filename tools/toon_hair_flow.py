"""
    License information: data/licenses/makehuman_license.txt

    Two kinds of long hair of the people of Rio, built lock by lock (numpy only, as `toon_hair_scalp`, whose `Scalp` and `Sheet` they work with):

      parted_waves    big soft locks with fine grooves: each leaves the parting, runs level over the forehead, turns down outside of the face and falls in one long wave; behind and under them the hair of the neck, in the shade
      crown_of_curls  a cap in the colour of the shade between the curls; at its edge a row of loops that go up and back, on it arcs that lie across each other, and long curls that hang over it at the sides and behind

    Places are told in gaps between the eyes: `aside` of the middle, `back` from the eyes to the front of the ear (a share), and `over` the eyes.
"""
import numpy as np

from toon_hair_base import unit
from toon_hair_scalp import UP, Sheet, cloud, cross, grain, ramp

NOWHERE = np.zeros(3)


class Places:
    """Places on a scalp told in gaps between the eyes, in the centimetres the styles work in."""

    def __init__(self, scalp):
        head = scalp.head
        self.scalp, self.gap = scalp, head.unit / scalp.cm
        self.eyes = (head.eyes[2] - scalp.middle[2]) / scalp.cm
        self.front, self.ear, self.behind = ((y - scalp.middle[1]) / scalp.cm for y in (head.eyes[1], head.ear_front, head.ear_back))

    def level(self, over):
        return self.eyes + np.asarray(over, float) * self.gap

    def ahead(self, aside, over):
        """The place on the skin one sees from the front there: so far `aside`, so high."""
        x, z, y = aside * self.gap, self.level(over), -self.gap
        for _ in range(12):
            far = self.scalp.skin(unit(np.array([[x, y, z]])))[0][0]
            y = -np.sqrt(max(far ** 2 - x ** 2 - z ** 2, 0.02))
        return np.array([x, y, z])

    def edge(self, aside):
        """How high over the eyes the edge of the hair is there, seen from the front."""
        levels = np.linspace(0.45, 1.35, 46)
        depth = np.array([self.scalp.skin(unit(self.ahead(aside, one)[None]))[1][0] for one in levels])
        return float(np.interp(0.0, np.maximum.accumulate(depth), levels))

    def beside(self, back, over, side=1):
        """The same seen from the side: so far back from the eyes."""
        y, z, x = self.front + back * (self.ear - self.front), self.level(over), side * self.gap
        for _ in range(12):
            far = self.scalp.skin(unit(np.array([[x, y, z]])))[0][0]
            x = side * np.sqrt(max(far ** 2 - y ** 2 - z ** 2, 0.02))
        return np.array([x, y, z])

    def round_it(self, turn, over):
        """How far the skin is from the upright line through the middle at an azimuth (0 the face) and a height."""
        flat = np.array([np.sin(turn), -np.cos(turn)])
        z, r = self.level(over), self.gap
        for _ in range(12):
            far = self.scalp.skin(unit(np.array([[*(flat * r), z]])))[0][0]
            r = np.sqrt(max(far ** 2 - z ** 2, 0.02))
        return r


def smoothed(way, times):
    for _ in range(times):
        way[1:-1] = 0.25 * way[:-2] + 0.5 * way[1:-1] + 0.25 * way[2:]
    return way


def evenly(way, count, later=1.0):
    """The same way in so many steps, even ones, or with `later` under 1 the longer ones first."""
    gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
    at = np.linspace(0, 1, count) ** later * gone[-1]
    return np.stack([np.interp(at, gone, way[:, k]) for k in range(3)], axis=1)


def grooved(sheet, count, shade=(1, 1, 1, 1), deep=0.30, streaks=None, whole=False, band=0.0):
    """Paints the four strips with so many soft ridges side by side, light on the ridge and dark in the groove, and over all of them one broad light `band` and one dark edge; `shade`: how light each strip is. With `streaks` the last two are light locks, over their `whole` length or towards the tip."""
    size, wide, begin, random = Sheet.SIZE, Sheet.STRIP, sheet.look.get("tip_from", 0.25), sheet.random
    less = size // sheet.SIZE
    y, x = np.meshgrid((np.arange(size) + 0.5) / size, (np.arange(wide) + 0.5 - 2) / 60, indexing="ij")
    for strip in range(4):
        light = bool(streaks) and strip > 1
        sheet.inks[strip] = *((("streak_colours", strip, end) for end in (0, 1)) if light else ("colour", "tip")), None
        if light:
            much = 0.55 + 0.45 * y if whole else ramp(*sheet.look.get("streak_from", (0.04, 0.52)), y)
        else:
            much = ramp(begin, begin + 0.70, y)
        # The bands wander a little, and not all are as deep nor as broad.
        aside = x + 0.018 * np.sin(2 * np.pi * (1.3 * y + 0.37 * strip)) + (0.045 if count > 3 else 0.012) * np.sin(2 * np.pi * (1.7 * x + 0.23 * strip))
        depth = deep * (1 + 0.30 * grain(random, (size, wide), 80, 9).clip(-1.5, 1.5))
        middle = 0.40 + 0.05 * np.sin(2 * np.pi * (0.9 * y + 0.31 * strip))
        broad = band * (np.exp(-((x - middle) / 0.20) ** 2) - 0.45 - 0.9 * ramp(0.72, 0.95, x) - 0.35 * ramp(0.14, 0.0, x))
        fine = 0.07 * grain(random, (size, wide), 60, 1.0)
        bright = (1.0 + broad + fine - depth * np.cos(2 * np.pi * count * aside)) * (1 + 0.14 * np.exp(-((y - 0.22) / 0.10) ** 2)) * shade[strip]
        painted = np.stack([1 - much, much, 0 * much], axis=-1) * np.clip(bright, 0.05, 3.5)[..., None]
        sheet.shares[:, strip * sheet.STRIP:(strip + 1) * sheet.STRIP] = painted.reshape(sheet.SIZE, less, sheet.STRIP, less, 3).mean(axis=(1, 3))


def frame(ways, out):
    along = unit(np.gradient(ways, axis=1))
    across = unit(cross(out, along))
    return along, across, cross(along, across)


def uv_of(strip, across, down):
    """Places on the strips: `strip` (n), `across` (k) and `down` (n x steps), as n x steps x k x 2."""
    uv = np.empty((*down.shape, len(across), 2))
    uv[..., 0] = (np.asarray(strip)[:, None, None] * Sheet.STRIP + 2 + 60 * across) / Sheet.SIZE
    uv[..., 1] = 1 - np.clip(down, 0.002, 0.998)[..., None]
    return uv


def locks(sheet, ways, half, high, out, strip, down, top=5, relief=0.0):
    """Locks, closed, with a body: a round back of `top` points and a flatter one under it, every second one of them lower by the share `relief`: fine strands along it. `half` and `high` (n x steps), `out` (n x steps x 3) where the back looks; the last ring is drawn to a point, and the first."""
    count, steps = ways.shape[:2]
    turn = np.linspace(0, np.pi, top)
    x, y, over = np.cos(turn), np.sin(turn) * (1 - relief * ((np.arange(top) % 2 == 0) & (np.arange(top) > 0) & (np.arange(top) < top - 1))), np.linspace(0, 1, top)
    # (The seam under it: the first point again, for the map.)
    x, y, over = np.append(x, (0.0, x[0])), np.append(y, (-0.55, y[0])), np.append(over, (0.5, 0.0))
    half, high = half.copy(), high.copy()
    half[:, [0, -1]] = high[:, [0, -1]] = 0
    _, across, other = frame(ways, out)
    points = ways[:, :, None] + (x * half[..., None])[..., None] * across[:, :, None] + (y * high[..., None])[..., None] * other[:, :, None]
    sides = len(x) - 1
    corner = (np.arange(count)[:, None, None] * steps + np.arange(steps - 1)[:, None]) * (sides + 1) + np.arange(sides)
    first, last, middle, more = corner[:, 0].ravel(), corner[:, -1].ravel(), corner[:, 1:-1].ravel(), sides + 1
    faces = [np.stack([first, first + more + 1, first + more], axis=1), np.stack([last, last + 1, last + more], axis=1),
             np.stack([middle, middle + 1, middle + more + 1], axis=1), np.stack([middle, middle + more + 1, middle + more], axis=1)]
    sheet.add(points.reshape(-1, 3), np.concatenate(faces), uv_of(strip, over, down).reshape(-1, 2))


def lappet(sheet, points, strip, down):
    """A sheet of strands (columns x steps x 3), seen from both sides; every two columns show one strip of the map."""
    columns, steps = points.shape[:2]
    a = (np.arange(columns - 1)[:, None] * steps + np.arange(steps - 1)).ravel()
    faces = np.concatenate([np.stack([a, a + steps + 1, a + steps], axis=1), np.stack([a, a + 1, a + steps + 1], axis=1)])
    uv = np.concatenate([uv_of(np.array([strip]), np.array([k % 2]), down[None])[:, :, 0] for k in range(columns)]).reshape(-1, 2)
    inside = points - 0.12 * unit(points * (1, 1, 0))
    sheet.add(points.reshape(-1, 3), faces, uv)
    # (Its inside, which one sees beside the neck, gets hardly any light and is painted lighter.)
    uv = uv + (Sheet.STRIP / Sheet.SIZE, 0)
    sheet.add(inside.reshape(-1, 3), faces[:, ::-1], uv)


# ---- waves with a parting

# What lies behind the ears and over the head, from below: how many a side, the first and last azimuth (0 the face), where on the way from the parting down they begin (0 at the parting), how far off the head they fall, how far down they reach
# (shares of the longest: the least and the most), half of how broad they are, and how light the strip is they wear. The upper ones are shorter, and broader: their tips lie on the ones below, one here and one there.
LAYERS = (("inner", 5, 100, 172, 0.45, 0.62, (0.95, 1.12), (1.25, 1.70), 2), ("main", 7, 90, 176, 0.0, 1.00, (0.80, 1.12), (1.15, 1.95), 0),
          ("upper", 5, 88, 168, 0.0, 1.30, (0.42, 0.80), (1.25, 1.90), 1))


def layered(at, look, random, line_at, lean, hem, far, begin):
    """The hair behind the ears in LAYERS: a list of (way, how broad, strip, side, number, how much it swings) as `parted_waves` has them, `number` from 100 on. Those beside the head leave the parting and are combed back; behind, they come out of one place,
    the crown, like spokes, and those in the middle begin before it and go over it: else both sides would meet there in a seam."""
    scalp, gap, found, wind = at.scalp, at.gap, [], 1 - look.get("falls", 0.0)
    (first, last), off, back = lean, look.get("off", 0.27), look.get("back", 0.0)
    for layer, (name, many, start, end, late, out, reach, broad, strip) in enumerate(look.get("layers", LAYERS)):
        turns = np.linspace(start, end, many) + random.uniform(-0.35, 0.35, many) * (end - start) / many
        spots = [(side, turn, False) for side in (1, -1) for turn in np.radians(turns + random.uniform(-3, 3, many))]
        spots += [(np.sign(turn), np.radians(180 - abs(turn)), True) for turn in (() if name == "inner" else (4.0, -24.0, 31.0) if name == "main" else (-9.0, 17.0))]
        for number, (side, turn, over_it) in enumerate(spots):
            share = np.clip((np.degrees(turn) - 88) / 92, 0, 1)
            tilt = first + (last - first) * (min(1.45 * share, 1) + random.uniform(-0.07, 0.07)) if not over_it else last - np.radians(random.uniform(16, 34))
            root = unit(np.array([(line_at(side) + side * random.uniform(-0.06, 0.06) + side * 0.22 * np.sin(turn) * (share > 0.35)) * gap / 9, np.sin(tilt), np.cos(tilt)]))
            level = at.round_it(turn, 0.1) + off * (0.80 + 0.20 * min(2.5 * share, 1)) * out * gap
            goal = np.array([side * np.sin(turn) * level, -np.cos(turn) * level, at.level(0.25)])
            aim = unit(goal)
            angle, t = np.arccos(np.clip(root @ aim, -1, 1)), np.linspace(late, 1, 9)[:-1]
            ways = (np.sin((1 - t) * angle)[:, None] * root + np.sin(t * angle)[:, None] * aim) / np.sin(angle)
            # (Beside the head they do not take the shortest way down but are combed back over it, the lower the steeper.)
            ways = unit(ways + (0.16 * (1 - share) * np.sin(np.pi * t))[:, None] * np.array([0.0, 1.0, 0.0]))
            lift = (0.07 + (0.08 + 0.03 * layer) * min(0.35 + 2.2 * share, 1) * np.sin(np.pi * np.clip(1.15 * t, 0, 1)) ** 0.8 + 0.07 * layer * ramp(0.0, 0.6, t) + 0.05 * over_it * (1 - t) + 0.04 * t) * gap
            top = ways * (scalp.skin(ways)[0] + lift)[:, None]
            # Down to where it ends, the ones behind deeper; the farther out it lies the more it stands off the nape.
            deep = (hem * (1 + 0.14 * share) + 0.25) * random.uniform(*reach) - 0.25
            heights = np.linspace(0.05, -max(deep, 0.20), 22)
            fall = goal[None, :2] * (1 + look.get("spread", 0.06) * ramp(-0.4, -1.9, heights))[:, None]
            fall = fall + np.array([0.0, 1.0]) * ((0.50 * wind * (1 - share) * ramp(0.10, -1.7, heights) + (0.6 + 0.35 * layer) * wind * back * max(-np.cos(turn), 0.0) * ramp(0.3, -1.6, heights)) * gap)[:, None]
            found.append((np.concatenate([top, np.column_stack([fall, at.level(heights)])]), random.uniform(*broad), strip, side, 100 + 20 * layer + number, 1.0 + 0.35 * random.random()))
    return found


def parted_waves(scalp, look):
    """Told in gaps between the eyes: `edge`, how high the lower edge is over the forehead, `broad`, half of how broad a lock is, `hem_at`, how far under the eyes they end, `fronts`, how many a side fall before the ear, from a place `first` of the way from the eyes to
    the ear on, `near`, how far aside of the middle the first one hangs, and `far` the last of them, `spread` how much farther they are at the hem, `wave` how long a wave is, `swing` how far to each side, `flick` how far the tips turn out, `off` how far off the head those behind hang,
    `back` how much farther behind they are at the hem, `bare` half of how broad the bare triangle at the parting is, `layers`, what comes after those before the ear, in layers one over the other (LAYERS), `dome`, how much higher the hair is in the middle over the crown than beside it (what lies there is of one height on both sides then), `crown`, how far behind the top of the head they part, in degrees, `loose`, how unlike one another the locks are (0: all alike), `falls`, how plainly those beside and behind the head fall down (0: they are swept back as by a wind), `fan`, how much nearer to each other they begin at the parting than they are at the temple, `flat`, how much lower their backs are over the head."""
    scalp.close_notch()
    at, sheet, random = Places(scalp), Sheet(look), np.random.default_rng(look.get("seed", 11))
    gap, edge, broad, hem, parting, bare = at.gap, look.get("edge", 0.85), look.get("broad", 0.125), look.get("hem_at", 2.5), look.get("parting", 0.0) / at.gap, look.get("bare", 0.0)
    fronts, first, near, far = look.get("fronts", 6), look.get("first", 0.13), look.get("near", 1.36), look.get("far", 1.52)
    rings, spread, loose, wind, fan = look.get("steps", 48), look.get("spread", 0.06), look.get("loose", 1.0), 1 - look.get("falls", 0.0), look.get("fan", 0.0)
    drifts = np.array([-0.10, -0.12, 0.0, 0.70, 0.90]) * [1, 1, 1, wind, wind]
    grooved(sheet, 5, (1.0, 0.90, 0.80, 2.4), 0.15, band=0.42)
    found, reach, swept_by = [], at.ear - at.front, np.random.default_rng(look.get("seed", 11) + 1)

    def lying(places, turned, much):
        """Places of the skin carried back over the head by an angle, and so far out of the skin."""
        x, y, z = np.asarray(places).T
        # (`fan`: at the parting they begin the nearer to each other the more of it: like the ribs of a fan they run back and aside, and do not lie over the forehead like steps.)
        turned = turned * (1 - fan * np.linspace(1, 0, len(x)) ** 0.8) if len(x) > 1 else turned * (1 - fan)
        ways = unit(np.stack([x, y * np.cos(turned) + z * np.sin(turned), z * np.cos(turned) - y * np.sin(turned)], axis=1))
        return ways * (scalp.skin(ways)[0] + np.asarray(much) * gap)[:, None]

    def hung(x, y, start, bottom, drift=0.0, close=0.0, count=24, back=0.0):
        """The part that hangs: straight down from the height `start` at a place, on the shoulder drifting back or ahead."""
        heights = np.linspace(start, -bottom, count)
        # (Close at the temple, and from the eyes down farther out: there one sees the hair of the neck between them and the cheek.)
        x = np.sign(x) * gap * (np.abs(x) - close * ramp(0.05, 0.42, heights)) * (1 + spread * ramp(-0.4, -1.9, heights))
        return np.stack([x, y + drift * gap * ramp(-0.8, -1.7, heights) + (back + loose * wind * 0.42 * np.clip((y - at.front) / reach - 0.2, 0, 0.8)) * gap * ramp(0.3, -1.6, heights), at.level(heights)], axis=1)

    # From lock to lock on the parting: each lies on a third of the one before.
    row = look.get("row", 0.185) / 1.25
    for side in (1, -1):
        middle = parting - 0.03 * side
        up = edge + 0.85 * broad
        line = [at.ahead(middle + side * bare, up - 0.02 + 0.6 * bare)] + [at.ahead(parting * (1 - share) + side * aside, up + more) for share, aside, more in ((0.4, 0.17 + 0.5 * bare, 0.035), (0.8, 0.40, 0.045), (1, 0.62, 0.02), (1, 0.78, -0.05))]
        # (The edge over the forehead: a small notch in the middle, beside it one blunt point that hangs lower, then up again and round the corner.)
        lower = [line[0]] + [at.ahead(parting * (1 - part) + side * aside, up + more) for part, aside, more in ((0.4, 0.20 + 0.5 * bare, -0.045), (0.8, 0.42, 0.005), (1, 0.62, 0.015), (1, 0.78, -0.045))]
        corner = at.beside(0.16, 0.74, side)
        edge_lean = np.arctan2(line[0][1], line[0][2]) + (fronts - 0.5) * row * (1 - fan)
        for number in range(fronts):
            share = number / max(fronts - 1, 1)
            top = lying([*(line if number else lower), corner], number * row, [0.06 + 0.05 * share, 0.10 + 0.16 * share, 0.11 + 0.10 * share, 0.10 + 0.06 * share, 0.10 + 0.05 * share, 0.10 + 0.05 * share])
            if number and loose and not bare:
                # (By turns the one begins a little on the other side of the parting: no straight groove.)
                top[0] = lying([at.ahead(middle - side * (0.13 if (number + (side > 0)) % 2 else -0.05), up)], number * row, [0.10 if look.get("dome") else 0.13 if (number + (side > 0)) % 2 else 0.07])[0]
            if number and bare:
                top[0] = lying([at.ahead(middle, up)], number * row, [0.06])[0]
            x, y = side * (near + (far - near) * share ** 0.8), at.front + reach * (first + 0.90 * share)
            # (Those after the first two end higher or lower, one over the other.)
            deep = hem * (0.84 + 0.20 * random.random()) - (0.10 * hem if number == 1 else 0)
            if number > 1:
                deep *= 1 - loose * (0.34 if number % 2 else 0.12) * random.uniform(0.6, 1.0)
            # (And they are swept back, the farther from the face the more, no two alike: beside each other and straight down they looked like a curtain of strings.)
            swept = loose * wind * (number > 0) * (0.10 + 0.34 * share) * swept_by.uniform(0.5, 1.5)
            fall = hung(x + side * loose * (number > 0) * swept_by.uniform(-0.05, 0.08), y, 0.40 - 0.10 * share, deep, drifts[min(int(round(4 * share)), 4)] + swept, 0.24 * (1 - 0.6 * share), back=0.8 * swept)
            found.append((np.concatenate([top, fall]), 1.0 + loose * (0.35 * share if number % 2 else 0.12 * share), 0, side, number, 1.0))
            if number < fronts - 1:
                # Under each two of them another, a little nearer to the head: one does not look through between them.
                top = lying([*line, corner], (number + 0.5) * row, [0.02, 0.04, 0.05, 0.05, 0.05, 0.05])
                fall = hung(x - side * 0.09, y + 0.09 * reach, 0.40 - 0.10 * share, hem * random.uniform(0.86, 1.06), drifts[min(int(round(4 * share)), 4)], 0.20 * (1 - 0.6 * share))
                found.append((np.concatenate([top, fall]), 1.05, 1, side, number + 0.5, 1.0))
    found += layered(at, look, random, line_at=lambda side: parting - 0.03 * side, lean=(edge_lean, np.radians(look.get("crown", 34))), hem=hem, far=far, begin=at.front + reach * (first + 0.90))
    ways, meta = [], []
    for way, much, strip, side, number, swings in found:
        dense = smoothed(evenly(way, 120), 26)
        away, high = np.linalg.norm(dense, axis=1), dense[:, 2] > at.level(-0.2)
        dense = np.where(high[:, None], unit(dense) * np.maximum(away, scalp.skin(unit(dense))[0] + 0.05 * gap)[:, None], dense)
        ways.append(evenly(dense, rings, 0.86))
        meta.append((much, strip, side, number, swings))
    ways = np.array(ways)
    much, strip, side, number, swings = np.array(meta).T
    count, along, heights = len(ways), np.linspace(0, 1, rings) ** 0.86, (ways[..., 2] - at.eyes) / gap
    before = number < fronts
    # (`dome`: how much higher places are for it.)
    hill = lambda places: look.get("dome", 0.0) * gap * np.clip(1 - ((places[..., 0] / gap - parting) / 1.12) ** 2, 0, 1) * ramp(1.05, 1.75, (places[..., 2] - at.eyes) / gap)
    # A broad low arch, seen from the front, and no tent: between the crown and the temple they go outward and up, not at the parting and not below the eyes, and the first ones, that make the edge over the forehead, less.
    aside = np.abs(ways[..., 0] / gap - parting)
    lifted = look.get("arch", 0.18) * gap * ramp(0.15, 0.62, aside) * ramp(0.0, 0.50, heights) * np.clip(0.30 + 0.35 * number, 0, 1)[:, None]
    ways = ways + lifted[..., None] * np.stack([0.75 * side, 0 * side, 0 * side + 0.66], axis=1)[:, None]
    if look.get("dome"):
        # Between the two arches there was a valley, and the head flat on top: a round hill over the middle, from behind the edge over the forehead to the back of the crown.
        ways = ways + hill(ways)[..., None] * unit(ways)
    out = unit(ways * np.stack([np.ones_like(heights), np.ones_like(heights), ramp(-0.1, 0.9, heights)], axis=-1))
    # (Beside the face their backs look to the front as well.)
    out = unit(out + ((before * (1 - 0.6 * number / fronts))[:, None] * 0.9 * ramp(0.75, 0.0, heights))[..., None] * np.array([0, -1, 0]))
    _, across, _ = frame(ways, out)
    # One long soft wave by the height. It drifts slowly from lock to lock, a tenth of a turn from one to the next: out of step they cross and look like plaits.
    # (Behind the ears by the azimuth, and there each a little out of step and with a wave of its own length, one layer half a wave after the other: from the side one saw nothing but equal lines.)
    low = np.abs(heights + 0.2).argmin(axis=1)
    round_it = np.arctan2(np.abs(ways[np.arange(count), low, 0]), -ways[np.arange(count), low, 1])
    order = np.where(before, 2 * number, 2 * fronts - 1 + 4.5 * (round_it - 1.6) + 0.8 * (number // 20)) + loose * random.uniform(-1.0, 1.0, count) * np.where(before, 1.5 * (number > 0), 2.2)
    own = 1 + loose * random.uniform(-0.12, 0.20, count) * np.where(before, 1.2 * (number > 0), 1.0)
    # (Counted along each lock from the height of the temple, so that it goes on over the head up to the parting, low there, and grows evenly down to the chin.)
    gone = np.concatenate([np.zeros((count, 1)), np.cumsum(np.linalg.norm(np.diff(ways, axis=1), axis=2), axis=1)], axis=1) / gap
    temple = gone[np.arange(count), np.abs(heights - 0.35).argmin(axis=1)]
    turn = -2 * np.pi * (gone - temple[:, None]) / (look.get("wave", 0.90) * own[:, None]) + 0.2 * np.pi * order[:, None]
    swing = look.get("swing", 0.05) * (0.50 + 0.50 * ramp(0.6, -1.1, heights)) * gap * ramp(0.06, 0.20, along) * swings[:, None] * (1 + loose * np.where(before & (number > 0), swept_by.uniform(-0.1, 0.7, count), 0))[:, None]
    over_head = ramp(0.35, 0.75, heights)[..., None]
    away = unit(ways * (1, 1, 0))
# (Of the tips every second one turns outward more: they spread like fingers.)
    flick = (look.get("flick", 0.17) * np.where(np.arange(count) % 2 == 0, 0.15, 1.0) * random.uniform(0.6, 1.2, count))[:, None] * gap * ramp(0.74, 1.0, along)
    ways = ways + (np.sin(turn) * swing)[..., None] * ((0.55 * away + 0.85 * across * side[:, None, None]) * (1 - over_head) + (0.20 if look.get("dome") else 0.70) * out * over_head) + flick[..., None] * away
    ways = on_the_clothes(scalp, ways, heights < -0.6, 0.85 * broad * gap * np.maximum(much, 1.0))
    # Flat bands, the one beside the face the broadest, that keep their breadth down to the last fifth and run out into a point there.
    taper = np.where(before, look.get("taper", 0.80), random.uniform(0.60, 0.80, count))
    half = broad * gap * much[:, None] * np.where(number == 0, 1.18, np.where(before, 1 + loose * swept_by.uniform(-0.34, 0.26, count), random.uniform(0.82, 1.10, count)))[:, None] * (1 + 0.22 * ramp(0.35, 0.90, heights)) * (0.80 + 0.20 * ramp(0.0, 0.05, along)) * (1 - 0.92 * ramp(0, 1, (along - taper[:, None]) / (1 - taper[:, None])) ** np.where(before, 1.3, 1.9)[:, None])
    down = np.clip(0.18 * along / 0.3, 0, 0.18) + 0.80 * ramp(0.9, -0.92 * hem, heights)
    down = np.maximum.accumulate(np.clip(down, 0, 1), axis=1)
    # (As many pieces as each is long.)
    pieces = np.clip(np.round(rings * gone[:, -1] / np.percentile(gone[:, -1], 90) / 4) * 4, 12, rings).astype(int)
    # (Of those that lie under others, before the ear and behind, one sees little: they are made of less.)
    hidden = (before & (strip == 1)) | (~before & (strip == 2))
    pieces = np.where(hidden, np.maximum(np.round(0.7 * pieces / 4) * 4, 12), pieces).astype(int)
    # (`flat`: so much lower their backs are over the head, those before the ear; the others only a little, they cover the crown.)
    thick = 0.55 * (1 - look.get("flat", 0.0) * np.where(before, 1.0, 0.2)[:, None] * ramp(0.45, 0.95, heights))
    for many in np.unique(pieces):
        for some, points in ((before & ~hidden, 5), (before & hidden, 4), (~before & ~hidden, 4), (~before & hidden, 3)):
            some = np.flatnonzero(some & (pieces == many))
            if len(some):
                step = np.unique(np.linspace(0, rings - 1, many).round().astype(int))
                locks(sheet, ways[some][:, step], half[some][:, step], (thick * half)[some][:, step], out[some][:, step], strip[some].astype(int), down[some][:, step], top=points)
    # The hair of the neck, in the shade: one sheet from beside the one cheek round behind the neck to the other.
    turns = np.radians(np.linspace(-1, 1, 33) * (180 - look.get("neck_from", 84))) + np.pi
    levels = np.linspace(0.35, -min(hem - 0.18, 2.15), 16)
    neck = np.array([[(np.sin(one), -np.cos(one), 0) for _ in levels] for one in turns])
    neck = neck * np.array([at.round_it(one, 0.1) * 1.0 + 0.04 * gap * np.sin(9 * one) for one in turns])[:, None, None] * (1 + 0.03 * np.sin(2 * np.pi * levels / 0.5 + 0.8 * np.arange(33)[:, None]) * ramp(0.2, -0.3, levels))[..., None]
    # (It ends in points, one shorter and one longer.)
    ragged = np.array([0.0, 0.16, 0.05, 0.20])[np.arange(33) % 4]
    neck[..., 2] = at.level(levels + ragged[:, None] * ramp(0.6, 1.0, np.linspace(0, 1, 16)))
    neck = on_the_clothes(scalp, neck, np.broadcast_to(levels < -0.9, neck.shape[:2]), np.full(33, 0.25))
    lappet(sheet, neck, 2, np.linspace(0.05, 0.75, 16))
    # And what is on the scalp under all of them, as light as they are: nowhere one looks through to something dark, nor under a `dome` to the sky.
    lines = lambda places: 0.90 + 0.20 * np.sin(60 * np.arctan2(places[:, 2] - at.eyes, places[:, 1]))
    cloud(sheet, NOWHERE, np.zeros((1, 3)), np.full(1, 0.9), look.get("grid", 15), scalp, round_off=1, swirl=0, lines=lines, colour=0.85, deep=0.1, tips=lambda places: 0 * places[:, 0], cover=lambda places, depth: 0.45 * ramp(0.2, 1.2, depth) + 1.22 * hill(places))
    # (Those that leave the parting; the ones under them begin on the way.)
    sheet.ribs = ways[strip < 2]
    return sheet


def on_the_clothes(scalp, ways, low, room):
    """Locks (n x steps x 3) laid over the shoulders and on the back where they are `low`, so far off them. What pushes one place of a lock out takes its neighbours along: else there is a kink over the shoulder."""
    if low.any():
        for turn in range(3):
            pushed = ways.copy()
            pushed[low] = scalp.off(ways[low], np.broadcast_to(room[:, None], low.shape)[low])
            step = pushed - ways
            for _ in range(10 if turn < 2 else 1):
                step[:, 1:-1] = 0.25 * step[:, :-2] + 0.5 * step[:, 1:-1] + 0.25 * step[:, 2:]
            ways = ways + step
    return ways


# ---- big curls on a dark cap

def crown_of_curls(scalp, look):
    """Told in gaps between the eyes: `low`, how high over the eyes the longest end (less than nothing: under them), `uneven`, how much shorter others are, `out`, how far aside of the middle they go where they are the broadest, at the height of the nose, `band`, half of how broad a
    curl is, `ribs`, about how many there are, `arc`, how long those on top are, `rise`, how high over the cap, and `tips_up`, how high every second one ends, `row_in`, how far inside the edge of the hair the front row begins (less than nothing: before it), `wave`, `swing` and `sweep` of those that hang, `mass`, how far aside the dark under them goes at the most, `lights`, the share of light ones: a few whole ones, or from 0.4 on by turns;
    which of them are light beside the head, `lights_beside`, higher up, `lights_over`, and next to the face, `lights_at_face`, counted from the face on, and how many `lights_on_top`, as far behind the middle as `lights_back`."""
    scalp.close_notch()
    at, sheet, random = Places(scalp), Sheet(look), np.random.default_rng(look.get("seed", 6))
    gap, lowest, band, full = at.gap, look.get("low", -1.25), look.get("band", 0.135), look.get("ribs", 120) / 120
    light = bool(look.get("streak_colours")) and look.get("lights", 0) > 0
    ridges = look.get("ridges", 3)
    grooved(sheet, ridges, (1.05, 0.88, 1.05, 1.05), 0.36, look.get("streak_colours") if light else None, whole=True, band=0.14)
    arc, rise, loops, bent = look.get("arc", 0.80), look.get("rise", 0.15), look.get("loops", 0.30), look.get("bent", 1.0)
    parts = []
    # The front row begins at the edge of the hair itself: up and back, and over backwards or aside. No tip points down over the forehead; their feet lie on the skin before the edge, one more and one less, so that this is no clean line.
    row = scalp.edge(look.get("on_edge", 0.165) * gap, look.get("row_in", -0.06) * gap, lambda some: (some.points[:, 1] < at.front + 0.75 * (at.ear - at.front)) & (some.points[:, 2] > at.level(0.42)))
    count = len(row.points)
    row.points = row.points + (random.uniform(-0.03, 0.045, count) * gap)[:, None] * unit(np.array([0, 0.4, 1.0]))
    side = np.sign(row.points[:, 0] + random.uniform(-0.10, 0.10, count) * gap)
    # (By turns the one more backwards and the other more aside: they lie across each other.)
    turn = side * (np.where(np.arange(count) % 2, 2.55, 1.85) + np.where(np.arange(count) % 2, 0.45, 0.75) * ramp(0.55, 0.15, np.abs(row.points[:, 0]) / gap) + random.uniform(-0.45, 0.45, count))
    sizes = random.uniform(0.62, 1.08, count)
    parts.append(("row", arcs(scalp, at, look, row.points, turn, arc * sizes, np.minimum(rise * np.where(np.arange(count) % 3 == 1, 2.0, 1.5) * random.uniform(0.9, 1.1, count), loops), 0.32, 0.25, random.uniform(0.06, 0.10, count) * bent * np.where(random.random(count) < 0.5, 1, -1))))
    # Between them short ones fall forward, the tip a little over the edge.
    fore = scalp.edge(3.0 * look.get("on_edge", 0.165) * gap, 0.26 * gap, lambda some: (some.points[:, 1] < at.front + 0.45 * (at.ear - at.front)) & (some.points[:, 2] > at.level(0.75)))
    count = len(fore.points)
    turn = np.arctan2(fore.points[:, 0], -fore.points[:, 1]) + random.uniform(0.35, 0.85, count) * np.where(random.random(count) < 0.5, 1, -1)
    if look.get("fore", True):
        parts.append(("fore", arcs(scalp, at, look, fore.points, turn, random.uniform(0.40, 0.50, count) * arc / 0.80, np.minimum(np.full(count, 0.13), loops), 0.40, -0.25, random.uniform(0.05, 0.08, count) * bent * np.where(random.random(count) < 0.5, 1, -1), stop=-0.02)))
    if look.get("along_edge"):
        # And low ones that lie along the edge over the forehead, by turns to the one side and the other: between the skin and the feet of the first row one saw the smooth dark cap, as a band.
        hem = scalp.edge(look["along_edge"] * gap, 0.085 * gap, lambda some: (some.points[:, 1] < at.front + 0.70 * (at.ear - at.front)) & (some.points[:, 2] > at.level(0.55)))
        count, laid = len(hem.points), np.random.default_rng(look.get("seed", 6) + 1)
        turn = np.where(np.arange(count) % 3 == 1, -1, 1) * np.where(hem.points[:, 0] < 0, -1, 1) * laid.uniform(1.62, 2.05, count)
        parts.append(("fore", arcs(scalp, at, look, hem.points, turn, laid.uniform(0.42, 0.66, count), laid.uniform(0.09, 0.15, count), 0.40, 0.25, laid.uniform(0.02, 0.04, count) * bent * np.where(laid.random(count) < 0.5, 1, -1), stop=0.045)))
    # On top arcs lie on the cap, fanning out from the middle to the sides, each with its end under the next one.
    top = scalp.sample(int(look.get("on_top", 46) * full), look.get("top_apart", 0.205) * gap, 0.20 * gap, 4, lambda some: some.points[:, 2] > at.level(0.85))
    count = len(top.points)
    away = np.arctan2(top.points[:, 0] + random.uniform(-0.12, 0.12, count) * gap, -(top.points[:, 1] - 0.15 * gap))
    # (Those before the middle of the head do not fall ahead: they go to the side.)
    turn = np.sign(away) * np.maximum(np.abs(away), 1.25) + random.uniform(-0.85, 0.85, count)
    # (Every second one near the middle goes across it: else a bare strip like a parting opens there.)
    turn = np.where((np.abs(top.points[:, 0]) < 0.50 * gap) & (np.arange(count) % 2 == 0), -turn, turn)
    high = np.where(np.arange(count) % 3 == 0, random.uniform(0.20, 0.30, count) * rise / 0.15, rise * random.uniform(0.6, 1.0, count))
    parts.append(("top", arcs(scalp, at, look, top.points, turn, arc * random.uniform(0.80, 1.12, count), np.minimum(high, loops), 0.45, -0.10, random.uniform(0.05, 0.10, count) * bent * np.where(random.random(count) < 0.5, 1, -1))))
    # Under them a second layer of low ones, in the shade: nowhere on the crown one looks onto the smooth cap.
    lower = scalp.sample(int(look.get("under_top", 34) * full), look.get("under_apart", 0.23) * gap, 0.16 * gap, 12, lambda some: some.points[:, 2] > at.level(0.70))
    count = len(lower.points)
    away = np.arctan2(lower.points[:, 0], -(lower.points[:, 1] - 0.15 * gap))
    turn = np.sign(away) * np.maximum(np.abs(away), 1.1) + random.uniform(-1.1, 1.1, count)
    parts.append(("low", arcs(scalp, at, look, lower.points, turn, arc * random.uniform(0.70, 0.95, count), np.full(count, 0.06), 0.45, -0.10, random.uniform(0.05, 0.09, count) * bent * np.where(random.random(count) < 0.5, 1, -1))))
    # At the sides and behind long ones hang over the cushion, in layers: the outermost is the broadest at the height of the nose; higher ones, shorter, make the round of the outline; inner ones fill the room to the neck.
    layers = (("thin", 3, 71, 80, (0.30, 0.46), 0.20, 0.20, 1.0), ("cheek", 3, 66, 84, (0.38, 0.52), 0.34, 0.28, 1.0), ("outer", 8, 80, 174, (0.42, 0.62), 1.00, 0.0, 1.0), ("upper", 7, 84, 172, (0.84, 1.00), 0.92, 0.60, 1.0), ("inner", 6, 92, 170, (0.10, 0.35), 0.52, -0.06, 0.9))
    # Or short tufts all the way down, in rows one over the other like tiles, each row between the ones of the row over it: `rows`, of each how high it begins, how long they are, how far out, and from which azimuth on.
    for number, (start, long, share, first) in enumerate(look.get("rows", ())):
        many = look.get("per_row", 8)
        for side in (1, -1):
            turns = np.radians(np.linspace(first, 172, many) + (4 if number % 2 else -4) + random.uniform(-3, 3, many))
            begin = start + random.uniform(-0.07, 0.07, many)
            parts.append(("tuft", hanging(scalp, at, look, random, side * turns, begin, begin - long * random.uniform(0.80, 1.20, many), share)))
    for name, many, first, last, starts, share, higher, less in () if look.get("rows") else layers:
        if not look.get("before_ear", True):
            # (Nothing over the cheek.)
            if name in ("thin", "cheek"):
                continue
            first = max(first, 90)
        many = max(int(round(many * full * look.get("sides", 1.0))), 2)
        for side in (1, -1):
            turns = np.radians(np.linspace(first, last, many) + random.uniform(-2.5, 2.5, many))
            begin = random.uniform(*starts, many)
            # (Those beside the face reach the chin, some of the others end sooner.)
            end = lowest + higher + look.get("uneven", 0.45) * random.uniform(0, 1, many) ** 1.4 * (np.arange(many) != 1)
            parts.append((name, hanging(scalp, at, look, random, side * turns, begin, np.minimum(end, begin - 0.45), share)))
    # And short tips out of the lower edge of the cushion, all the way round: it ends in curls and not in a straight line.
    parts.append(("tip", tips_below(scalp, at, look, random)))
    kinds = np.concatenate([np.full(len(some[0]), name) for name, some in parts])
    path, out = (np.concatenate([some[k] for _, some in parts]) for k in (0, 1))
    lengths = np.linalg.norm(np.diff(path, axis=1), axis=2).sum(axis=1)
    count, strip = len(path), np.isin(kinds, ("inner", "low", "tip")).astype(int)
    tuft = kinds == "tuft"
    if look.get("mixed"):
        # Two tones of the one colour, by chance.
        strip = np.where(kinds == "low", 1, random.integers(0, 2, count))
    if light and look["lights"] >= 0.4:
        # (`dark_edge`: over the forehead they begin in the colour of the roots.)
        strip = np.where((random.random(count) < look["lights"]) & (kinds != "low") & ~((kinds == "row") & bool(look.get("dark_edge"))), 2 + np.arange(count) % 2, strip)
    elif light:
        # Whole curls: two long ones at each side of the face, and two of the arcs on top.
        for side in (1, -1):
            for kind, which in (("outer", look.get("lights_beside", (0, 2))), ("cheek", look.get("lights_at_face", ())), ("upper", look.get("lights_over", ()))):
                mine = np.flatnonzero((kinds == kind) & (side * path[:, 5, 0] > 0))
                strip[mine[[one for one in which if one < len(mine)]]] = 2 + (kind == "upper")
        free = np.flatnonzero(np.isin(kinds, ("row", "top", "fore")) & (path[:, 30, 1] < look.get("lights_back", 0.4) * gap))
        spots = path[free, 30]
        # (The one before aside of the middle: there it was a stripe.)
        begins = path[free, 0]
        chosen = [int((np.abs(begins[:, 0] - 0.42 * gap) + 0.5 * np.maximum(begins[:, 1] - at.front, 0)).argmin())]
        for _ in range(look.get("lights_on_top", 2) - 1):
            chosen.append(int(np.linalg.norm(spots[:, None] - spots[chosen], axis=2).min(axis=1).argmax()))
        strip[free[chosen]] = 3
    broad = band * gap * random.uniform(0.90, 1.12, count) * np.where(np.isin(kinds, ("row", "top", "fore", "low")), 1.0, 0.90) * np.where(kinds == "thin", 0.60, 1.0) * np.where(kinds == "tip", 0.75, 1.0) * np.where(np.isin(kinds, ("outer", "upper", "cheek", "inner")), look.get("thick_sides", 1.0), 1.0)
    lying, plain = np.isin(kinds, ("row", "top", "fore")), np.isin(kinds, ("low", "tip", "thin", "inner"))
    hangs, sorts = ~lying & ~plain, [(np.flatnonzero(lying), look.get("arc_steps", 11), 0.45, True)]
    sorts += [(np.flatnonzero(tuft), 9, 0.46, True)]
    sorts += [(np.flatnonzero(hangs & ~tuft & (lengths >= low * gap) & (lengths < high * gap)), steps, 0.48, True) for low, high, steps in ((0, 1.1, 14), (1.1, 1.6, 19), (1.6, 99, 23))]
    # (What lies in the shade or is small has no strands in relief and fewer pieces.)
    sorts += [(np.flatnonzero(kinds == "low"), 7, 0.45, False), (np.flatnonzero(kinds == "tip"), 6, 0.50, False), (np.flatnonzero(np.isin(kinds, ("thin", "inner"))), 18, 0.50, False)]
    for some, steps, thick, fine in sorts:
        if not len(some):
            continue
        t = np.linspace(0, 1, steps)
        ways = np.array([evenly(path[one], steps) for one in some])
        faces = unit(np.array([np.stack([np.interp(t, np.linspace(0, 1, path.shape[1]), out[one][:, k]) for k in range(3)], axis=1) for one in some]))
        # The arcs are blunt at both ends, which are hidden; the hanging ones run out into a point over their last quarter.
        # (`pointed`: those too, where one sees them end.)
        blunt = thick < 0.47 and not look.get("pointed", False)
        half = broad[some][:, None] * ((0.40 + 0.60 * ramp(0, 0.30, t)) if thick < 0.47 else (0.70 + 0.30 * ramp(0, 0.15, t))) * (1 - (0.45 * ramp(0.75, 1.0, t) if blunt else 0.90 * ramp(0.62 if thick < 0.47 else 0.72, 1.0, t)))
        locks(sheet, ways, half, thick * half, faces, strip[some], np.broadcast_to(t, half.shape), top=2 * ridges + 1 if fine else 4, relief=0.48 if fine else 0.0)
    cap_of_hair(sheet, scalp, at, look)
    sheet.ribs = path
    return sheet


def arcs(scalp, at, look, roots, turn, long, high, crest, up=-0.10, bend_aside=0.0, stop=0.13, fine=60):
    """Curls that lie on the cap: from their `roots` on along it to an azimuth `turn` (and `up`), so `long`, in one round bend whose highest place is so `high` over it, at the share `crest` of the way; the end goes a little under the others. On its way it bends to and fro by `bend_aside`, and it goes on until so far (`stop`) from the edge of the hair, less than none over it. (n x 60 x 3) and where their backs look."""
    gap, t = at.gap, np.linspace(0, 1, fine)
    way, found, outs = unit(roots), [], []
    tips = np.where(np.arange(len(turn)) % 2, look.get("tips_up", -0.05), -0.05)
    goal = np.stack([np.sin(turn), -np.cos(turn), np.full(len(turn), up)], axis=1)
    bend = np.where(t < crest, np.sin(0.5 * np.pi * np.clip(t / crest, 0, 1)), np.cos(0.5 * np.pi * np.clip((t - crest) / (1 - crest), 0, 1)) ** 0.9)
    for k in range(fine):
        far, depth = scalp.skin(way)
        body = cushion(at, look, way * far[:, None], depth)
        found.append(way * (far + (body + high * bend[k] + tips * ramp(0.7, 1.0, t[k])) * gap)[:, None])
        outs.append(way)
        going = unit(goal - way * (goal * way).sum(axis=1, keepdims=True))
        on = unit(way + going * (long * gap / (fine - 1) / far)[:, None])
        # (None goes out over the edge of the hair: it ends there, a little shorter.)
        way = np.where((scalp.skin(on)[1] < (np.minimum(stop * gap, depth) if stop > 0 else stop * gap))[:, None], way, on)
    path, outs = np.stack(found, axis=1), np.stack(outs, axis=1)
    # (One that could go nowhere is left out: it would be a knot.)
    free = np.linalg.norm(path[:, -1] - path[:, 0], axis=1) > 0.60 * long * gap
    path, outs = path[free], outs[free]
    along = unit(np.gradient(path, axis=1) + 1e-9)
    aside = np.broadcast_to(bend_aside, len(free))[free]
    path = path + (np.sin(2 * np.pi * t) * ramp(0.0, 0.15, t) * aside[:, None] * gap)[..., None] * unit(cross(along, outs))
    along = unit(np.gradient(path, axis=1) + 1e-9)
    return path, unit(outs - along * (outs * along).sum(axis=2, keepdims=True))


def hanging(scalp, at, look, random, turns, begin, end, share, fine=60):
    """Long curls at azimuths `turns`, from the height `begin` on the cap out over it and down to the height `end`; `share`: how far out they are, 1 as far as the outline is. All of them are round waves, two to three in all."""
    gap, count, t = at.gap, len(turns), np.linspace(0, 1, fine)
    wave, swing, reach = look.get("wave", 0.62), look.get("swing", 0.085), look.get("out", 1.90) - 0.80
    found, outs = [], []
    for number, (turn, first, last) in enumerate(zip(turns, begin, end)):
        flat = np.array([np.sin(turn), -np.cos(turn), 0.0])
        beside = abs(np.sin(turn))
        base = at.round_it(turn, 0.1) / gap
        # Out of the cap, over a round shoulder, and down along the outline.
        start = flat * at.round_it(turn, first)
        start[2] = at.level(first)
        skin, depth = scalp.skin(unit(start[None]))
        start = unit(start) * (skin[0] + 0.7 * cushion(at, look, start, depth[0]) * gap)
        shoulder = unit(start) * (np.linalg.norm(start) + 0.26 * gap)
        levels = np.linspace(first - 0.16, last, 20)
        far = base + share * reach * np.interp(levels, (-1.5, -1.0, -0.45, 0.1, 0.5, 0.9), (0.72, 0.90, 1.0, 0.93, 0.74, 0.46)) * (0.68 + 0.32 * beside)
        line = np.concatenate([[start, shoulder], flat * (far * gap)[:, None] + UP * at.level(levels)[:, None]])
        line = evenly(smoothed(evenly(line, 80), 40), fine)
        heights = (line[:, 2] - at.eyes) / gap
        gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]) / gap
        phase = 2 * np.pi * (gone / wave + 0.23 * number) + random.uniform(-0.5, 0.5)
        much = swing * gap * random.uniform(0.85, 1.15) * ramp(0.10, 0.45, gone) * (1 - 0.35 * ramp(0.8, 1.0, t))
        across = np.array([-flat[1], flat[0], 0.0])
        line = line + (np.sin(phase) * much)[:, None] * across + (0.8 * np.cos(phase) * much)[:, None] * unit(flat + 0.25 * UP)
        line = line + (look.get("tips_out", 0.0) * gap * ramp(0.72, 1.0, t))[:, None] * flat
        # (`sweep`: how much farther behind its end is than where it would hang straight down: the whole of such a head falls back from the face, those right beside it the least.)
        line = line + (look.get("sweep", 0.0) * (0.25 + 0.75 * ramp(-0.15, 0.55, flat[1])) * gap * ramp(0.10, 1.0, t))[:, None] * np.array([0.0, 1.0, 0.0])
        # (Where it goes over the shoulder it stays over the cap.)
        away = np.linalg.norm(line, axis=1)
        skin, depth = scalp.skin(unit(line))
        least = skin + (0.75 * cushion(at, look, line, depth) + 0.05) * gap * ramp(0.0, 0.12, t)
        line = np.where((heights > -0.55)[:, None], unit(line) * np.maximum(away, least)[:, None], line)
        found.append(line)
        # (Beside the face their broad side looks to the front as well: from there one saw them on edge.)
        outs.append(np.tile(flat, (fine, 1)) + UP * ramp(0.35, 0.0, gone)[:, None] + ramp(0.45, -0.1, flat[1]) * np.array([0, -0.9, 0]) * ramp(0.1, 0.5, gone)[:, None])
    path, outs = np.array(found), unit(np.array(outs))
    low = path[..., 2] < at.level(-0.55)
    if low.any():
        path[low] = scalp.off(path[low], np.full(low.sum(), 0.09 * gap))
    along = unit(np.gradient(path, axis=1))
    return path, unit(outs - along * (outs * along).sum(axis=2, keepdims=True) + 1e-6)


def mass_of(at, look, turn, level):
    """How far from the upright line through the middle the outline of the dark mass beside the head is at an azimuth and a height, and the height its lower edge has (in gaps)."""
    wide = min(look.get("mass", 1.52), look.get("out", 1.90) - 0.30)
    far = at.round_it(abs(turn), 0.1) / at.gap + (wide - 0.98) * (0.72 + 0.28 * np.sin(abs(turn))) * float(np.interp(level, (-0.8, -0.3, 0.2, 0.6), (0.80, 1.0, 1.0, 0.75)))
    return far, max(look.get("low", -1.25) + 0.42, -0.82)


def tips_below(scalp, at, look, random, fine=60):
    """Short curls out of the lower edge of the dark mass beside the head, from the cheek round to the nape: their ways (n x 60 x 3) and where their backs look."""
    gap, t, found, outs, longest = at.gap, np.linspace(0, 1, fine), [], [], look.get("tips_long")
    for side in (1, -1):
        for turn in side * np.radians(np.arange(80, 178, look.get("tips_apart", 6.0))):
            turn = turn + np.radians(random.uniform(-2, 2))
            far, low = mass_of(at, look, turn, look.get("low", -1.25) + 0.5)
            flat, across = np.array([np.sin(turn), -np.cos(turn), 0.0]), np.array([np.cos(turn), np.sin(turn), 0.0])
            # (Some a good deal longer than the others, those with a whole wave: they do not end in one line.)
            long = random.uniform(0.15, 0.30) if random.random() < (0.55 if longest else 0.75) else random.uniform(0.32, longest or 0.45)
            begin = low + 0.02 + random.uniform(-0.03, 0.05)
            bend = random.uniform(0.05, 0.09) * (1 if random.random() < 0.5 else -1)
            place = (far - random.uniform(0.06, 0.26) + 0.16 * long * t ** 2)[:, None] * flat + (bend * np.sin((1.4 + (2.6 * max(long - 0.30, 0) if longest else 0)) * np.pi * t))[:, None] * across
            place[:, 2] = begin - (long + 0.16) * t
            found.append(np.stack([place[:, 0] * gap, place[:, 1] * gap, at.level(place[:, 2])], axis=1))
            outs.append(np.tile(unit(flat + 0.5 * ramp(0.45, -0.1, flat[1]) * np.array([0, -1.0, 0])), (fine, 1)))
    path, outs = np.array(found), np.array(outs)
    path = scalp.off(path.reshape(-1, 3), np.full(len(path) * fine, (0.12 if longest else 0.05) * gap)).reshape(path.shape)
    # (On a head whose dark mass is thin they would begin in it.)
    away = np.linalg.norm(path, axis=2)
    path = np.where((path[..., 2] > at.level(-0.75))[..., None], unit(path) * np.maximum(away, scalp.skin(unit(path))[0] + 0.06 * gap)[..., None], path)
    along = unit(np.gradient(path, axis=1))
    return path, unit(outs - along * (outs * along).sum(axis=2, keepdims=True))


def cushion(at, look, places, depth):
    """How thick the dark body under the curls is over the scalp, in gaps: a finger at its edge, `over` (and `fuller`) over the crown, `beside` at the sides and behind."""
    thick, beside, on_top = look.get("cap", 0.05), look.get("beside", 0.45), look.get("over", 0.22)
    # (Fuller only from a way behind the forehead on: at the edge one saw a dark smooth roll under the first curls.)
    on_top = on_top + look.get("fuller", 0.0) * ramp(0.15, 0.80, depth / at.gap)
    high = ramp(0.85, 1.35, (places[..., 2] - at.eyes) / at.gap)
    return thick * ramp(-0.02, 0.04, depth / at.gap) + (beside * (1 - high) + on_top * high - thick) * ramp(0.0, 0.42 - 0.20 * (1 - high), depth / at.gap)


def cap_of_hair(sheet, scalp, at, look):
    """The cap under the curls, thin at its edge. It ends at the hairline of the neck."""
    gap = at.gap
    # (Fine strands on it, from the middle outwards, in the colour of the dark edge of the curls.)
    lines = lambda places: 1.0 + 0.13 * np.sin(64 * np.arctan2(places[:, 0], places[:, 1] - 0.2 * gap) + 1.5 * np.sin(0.7 * places[:, 2])) + 0.08 * np.sin(23 * np.arctan2(places[:, 0], places[:, 1] - 0.2 * gap) + 1)
    # Between the crown and the long curls, from the temple out and down to the height of the mouth, a soft uneven mass that they lie on: one saw the background between them.
    random, balls = np.random.default_rng(8), [NOWHERE]
    for level in np.arange(0.55, mass_of(at, look, 1.5, 0)[1], -0.16):
        for side in (1, -1):
            # (Its front edge goes to and fro a little.)
            first = (74 if level > 0.05 else 82) + random.uniform(-4, 4)
            for turn in np.radians(np.append(first, np.arange(first + 10, 180, 10.0))):
                far = (mass_of(at, look, turn, level)[0] - 0.20 + random.uniform(-0.05, 0.05)) * gap
                balls.append([side * np.sin(turn) * far, -np.cos(turn) * far, at.level(level + random.uniform(-0.07, 0.07))])
    cloud(sheet, NOWHERE, np.array(balls), np.append(0.16 * gap, random.uniform(0.17, 0.23, len(balls) - 1) * gap), look.get("grid", 17), scalp, round_off=2, swirl=0, lines=lines, colour=look.get("cap_colour", 0.74), deep=0.15,
          tips=lambda places: 0 * places[:, 0], cover=lambda places, depth: np.where(depth > 0.02 * gap, cushion(at, look, places, depth) * gap, 0))
