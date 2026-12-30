"""Legs and feet of somebody who shows them, drawn by measure.

License information: data/licenses/makehuman_license.txt

The shape step (`toon_body.shaped`) gives a leg the width and the depth its build has at each level, and leaves the form of the section, the knee and the
foot as the base had them: a tube, with a foot under it that belonged to another leg. Here a leg gets a form of its own. Of the build come measures only: how far a
leg reaches to its four sides at some levels, how long, how wide and how high a foot is (`toon_shape_legs`, a private table that need not be there; who is not in it keeps the
legs of the step before). What lies between them, the cap of the knee and the hollows beside it, the two heads of the calf, the edge of the shin, is drawn here (STROKES).

All of it is numpy alone. Lengths are thousandths of the stature, angles degrees about the line of the leg, 0 ahead and positive outwards.
"""

import importlib

import numpy as np

SIDES = (("Left", 1.0), ("Right", -1.0))
# The levels of a leg that are measured: 0 the joint of the hip, 1 the knee, 2 the ankle; closer round the knee, where a cap is a twentieth high.
LEG_LEVELS = np.round(np.concatenate([np.arange(0.30, 0.849, 0.05), np.arange(0.85, 1.199, 0.025), np.arange(1.20, 1.851, 0.05)]), 3)
# A foot is measured at these heights over the floor (thousandths), and at these shares of its length from the heel.
FOOT_HEIGHTS = np.array([4.0, 9, 15, 22, 30, 39, 49, 60, 72, 85, 100])
FOOT_SHARES = np.array([0.03, 0.09, 0.17, 0.27, 0.38, 0.50, 0.61, 0.71, 0.80, 0.88, 0.94, 0.98])
# Up to which height the print of a foot is read (thousandths): the sole and the ball, and no ankle.
PRINT_UP_TO = 14.0
# From this share of the length on, the ball, a foot is as much wider as it is there: before it lie the toes, and how far each of them comes out on its side says nothing of the foot.
BALL = 0.71
# The hollow under the instep: between which shares of the length it lies, and how much of its height goes. How much the toes are evened with the rest of a foot,
# which loses its hollows and strings, in so many rounds.
ARCH, ARCH_LESS, SOFT, SOFT_ROUNDS = (0.12, 0.30, 0.52, 0.70), 0.5, 0.6, 10
# Up to which share of the length, and over which way before it, the hollows of an ankle are filled, in so many rounds.
ANKLE, ANKLE_ROUNDS = (0.44, 0.12), 24
# Between which levels the form drawn here takes over from the leg as it was, and between which it gives way to the foot.
TAKES_OVER = 0.36, 0.62

# The form of a leg over the ellipse of its width and depth: name: (level, angle, how far along the leg, how far round it, how high in hundredths of
# the half width). The levels of the knee are those of a leg that stands.
STROKES = {
    "hollow inside the cap": (1.03, -72, 0.12, 34, -6.0),
    "hollow outside the cap": (1.02, 72, 0.12, 32, -5.0),
    "muscle over the knee, inside": (0.84, -52, 0.13, 40, 5.0),
    "muscle over the knee, outside": (0.76, 58, 0.18, 40, 3.0),
    "head of the shin": (1.165, 6, 0.06, 26, 2.5),
    "edge of the shin": (1.42, 24, 0.40, 26, 4.0),
    "flat of the shin": (1.42, -42, 0.40, 34, -6.0),
    "calf, inner head": (1.31, -128, 0.24, 46, 3.0),
    "calf, outer head": (1.23, 132, 0.24, 46, 5.0),
    "between the heads": (1.40, 180, 0.18, 22, -3.0),
    "string of the knee, inside": (0.97, -128, 0.14, 24, 5.0),
    "string of the knee, outside": (0.97, 126, 0.14, 24, 6.0),
    "beside the heel's string, inside": (1.78, -142, 0.20, 26, -5.0),
    "beside the heel's string, outside": (1.78, 142, 0.20, 26, -5.0),
}
# The cap of the knee: a plate with round corners. Its middle and half its size (level, angle), how high it lies on the knee (hundredths of the half width), and how much farther out from its middle it has
# fallen off (in shares of its size): over it, beside it and under it, where its edge is the clearest. `front`: between which levels the measured front of a knee stands upright, which is its cap, and how
# far it comes out over that, and draws in right over it and under it (thousandths).
CAP = dict(middle=(1.0375, 0.0), half=(0.0505, 34.0), high=6.0, rim=(0.95, 0.65, 0.42), corner=3.0, front=(1.0, 1.0765), out=0.4, notch=(0.4, 0.8))
# The net of a skin has a ring of places every twelve thousandths there and every thirty round a calf: a small form shows on it only if they lie on its edges. How far out from the middle of the cap a place lies (in shares of its
# size), and where it goes; and behind, by level, how far down the rings go to have two of them round the crest of the calf and not one on it.
CAP_NET = np.array([[0, 0.8, 1.02, 1.25, 2.0, 2.5, 3.2], [0, 0.82, 1.0, 1.07, 1.43, 2.25, 3.2]])
CALF_NET = np.array([[1.04, 1.137, 1.223, 1.338, 1.477], [0, 0.050, 0.066, 0.033, 0]])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def measures_of(person):
    """The rows of somebody ({"leg", "foot"}), or None. Loaded by hand, as `toon_face.table_of` does it and for the same reason."""
    try:
        return getattr(importlib.import_module("toon_shape_legs"), "LEGS", {}).get(person)
    except ImportError:
        return None


def fronts_of(turns):
    """Which way thigh, shin and foot look in a pose, degrees outwards ({"Left": (3), "Right": (3)}), by how it turns the bones ({bone: 3 x 3}): at rest they all look ahead."""
    ahead = lambda side, sign, part: turns[side + part] @ (0.0, -1.0, 0.0) * (sign, 1, 1)
    return {side: tuple(float(np.degrees(np.arctan2(way[0], -way[1]))) for way in (ahead(side, sign, part) for part in ("UpLeg", "Leg", "Foot"))) for side, sign in SIDES}


def curve(levels, rows):
    """`at(level)`: the columns of those rows between their levels, along a curve without corners (the slopes of Catmull and Rom, for uneven steps)."""
    levels, rows = np.asarray(levels, float), np.asarray(rows, float)
    gap, step = np.diff(levels), np.diff(rows, axis=0) / np.diff(levels)[:, None]
    inner = (step[:-1] * gap[1:, None] + step[1:] * gap[:-1, None]) / (gap[:-1] + gap[1:])[:, None]
    slope = np.concatenate([step[:1], inner, step[-1:]])

    def at(level):
        level = np.clip(np.asarray(level, float), levels[0], levels[-1])
        k = np.clip(np.searchsorted(levels, level, side="right") - 1, 0, len(gap) - 1)
        t, g = ((level - levels[k]) / gap[k])[:, None], gap[k][:, None]
        return ((1 + 2 * t) * rows[k] + t * g * slope[k]) * (1 - t) ** 2 + ((3 - 2 * t) * rows[k + 1] - (1 - t) * g * slope[k + 1]) * t ** 2

    return at


def cut_level(triangles, height):
    """Where a level plane cuts the edges of those triangles (m x 2)."""
    over, found = triangles[:, :, 2] - height, []
    for one, two in ((0, 1), (1, 2), (2, 0)):
        cut = (over[:, one] < 0) != (over[:, two] < 0)
        part = (over[cut, one] / (over[cut, one] - over[cut, two]))[:, None]
        found.append(triangles[cut, one, :2] + part * (triangles[cut, two, :2] - triangles[cut, one, :2]))
    return np.concatenate(found)


def reach(places):
    """How far places (m x 2: outwards, ahead) go to the four sides: inside, outside, ahead, behind."""
    return np.array([places[:, 0].min(), places[:, 0].max(), places[:, 1].max(), places[:, 1].min()]) if len(places) > 5 else np.full(4, np.nan)


def filled(levels, rows):
    """Rows by level, a gap (nan) filled from the levels beside."""
    rows = np.array(rows, float)
    there = ~np.isnan(rows).any(axis=1)
    return np.stack([np.interp(levels, np.asarray(levels)[there], column[there]) for column in rows.T], axis=1)


class Line:
    """The line of the joints of one leg of somebody who stands, and which way it looks by level. `hip`, `knee`, `ankle`: places in metres, `fronts`: which way the thigh, the
    shin and the foot look (degrees outwards)."""

    def __init__(self, hip, knee, ankle, sign, unit, fronts=(0.0, 0.0, 0.0)):
        self.hip, self.knee, self.ankle, self.sign, self.unit, self.fronts = (*(np.asarray(place, float) for place in (hip, knee, ankle)), sign, unit, fronts)

    def level(self, heights):
        return np.where(heights > self.knee[2], (self.hip[2] - heights) / (self.hip[2] - self.knee[2]), 1 + (self.knee[2] - heights) / (self.knee[2] - self.ankle[2]))

    def height(self, levels):
        return np.interp(levels, (-1, 0, 1, 2, 3), (2 * self.hip[2] - self.knee[2], self.hip[2], self.knee[2], self.ankle[2], 2 * self.ankle[2] - self.knee[2]))

    def middle(self, levels):
        return np.stack([np.interp(levels, (0, 1, 2), (self.hip[axis], self.knee[axis], self.ankle[axis])) for axis in (0, 1)], axis=1)

    def ways(self, levels):
        """Outwards and ahead at a level, each n x 2 along the floor. The shin takes over from the thigh round the knee, as the skin does."""
        turn = np.radians(self.fronts[0] + (self.fronts[1] - self.fronts[0]) * smooth((np.asarray(levels, float) - 0.86) / 0.28))
        ahead = np.stack([self.sign * np.sin(turn), -np.cos(turn)], axis=1)
        return np.stack([self.sign * np.cos(turn), np.sin(turn)], axis=1), ahead

    def seen(self, points, levels):
        """Places (n x 3) from the line at their level: outwards and ahead, in thousandths."""
        out, ahead = self.ways(levels)
        off = (points[:, :2] - self.middle(levels)) / self.unit
        return np.stack([(off * out).sum(axis=1), (off * ahead).sum(axis=1)], axis=1)

    def back(self, seen, levels):
        out, ahead = self.ways(levels)
        return self.middle(levels) + self.unit * (seen[:, :1] * out + seen[:, 1:] * ahead)


def leg_rows(triangles, line, levels=LEG_LEVELS):
    """How far a leg reaches to its four sides at those levels, off the line of its joints (`reach`)."""
    rows = []
    for level in levels:
        cut = cut_level(triangles, float(line.height(level)))
        cut = line.seen(cut, np.full(len(cut), level))
        rows.append(reach(cut[np.linalg.norm(cut, axis=1) < 160]))
    return filled(levels, rows)


def heading(points, ankle, floor):
    """Which way a foot points on the floor (a unit way): the long axis of its lowest fifth of the way to the ankle and what lies over it."""
    low = points[points[:, 2] < floor + 0.35 * (ankle[2] - floor)][:, :2]
    ways = np.linalg.eigh(np.cov((low - low.mean(axis=0)).T))[1][:, 1]
    return ways if ways[1] < 0 else -ways


def foot_rows(points, triangles, ankle, way, sign, floor, unit):
    """A foot by measure, from the joint of its ankle along the way it points: {"ends": (heel, tip), "up": at FOOT_HEIGHTS how far it reaches inwards, outwards, ahead and back, "print":
    at FOOT_SHARES of its length how far its sole does inwards and outwards, "top": how high it is there}."""
    across = np.array([-way[1], way[0]]) * (1 if -way[1] * sign > 0 else -1)
    seen = lambda places: np.stack([(places[..., :2] - ankle[:2]) @ across, (places[..., :2] - ankle[:2]) @ way], axis=-1) / unit
    flat = np.concatenate([seen(triangles), (triangles[..., 2:] - floor) / unit], axis=-1)
    low = flat[flat[:, :, 2].max(axis=1) < 45].reshape(-1, 3)
    heel, tip = low[:, 1].min(), low[:, 1].max()
    up = []
    for height in FOOT_HEIGHTS:
        cut = cut_level(flat, height)
        up.append(reach(cut[np.abs(cut[:, 0]) < 110]))
    prints, top = [], []
    # Cut upright, across the foot: the same cut as a level one with the length for the height.
    turned = flat[:, :, [0, 2, 1]]
    for share in FOOT_SHARES:
        cut = cut_level(turned, heel + share * (tip - heel))
        cut = cut[cut[:, 1] < 110]
        sole = cut[cut[:, 1] < PRINT_UP_TO]
        prints.append((sole[:, 0].min(), sole[:, 0].max()) if len(sole) > 3 else (np.nan, np.nan))
        top.append(cut[:, 1].max() if len(cut) else np.nan)
    return {"ends": (heel, tip), "up": filled(FOOT_HEIGHTS, up), "print": filled(FOOT_SHARES, prints), "top": np.array(top)}


# ---- the leg

def from_the_cap(level, angle):
    """How far a place lies from the middle of the cap of the knee, 1 at its rim."""
    along, round_ = (np.abs((np.asarray(at, float) - middle) / half) for at, middle, half in zip((level, angle), CAP["middle"], CAP["half"]))
    return (along ** CAP["corner"] + round_ ** CAP["corner"]) ** (1 / CAP["corner"])


def on_the_cap(level, angle):
    """How much of its height the cap of the knee has at a place (0..1)."""
    far = from_the_cap(level, angle)
    down = np.clip((level - CAP["middle"][0]) / CAP["half"][0] / np.maximum(far, 1e-9), -1, 1)
    return 1 - smooth((far - 1) / np.interp(down, (-1, 0, 1), CAP["rim"]))


def form_of(strokes=None, cap=True):
    """`at(levels, angles)`: where the skin of a leg lies in a section, outwards and ahead (n x 2), with 1 where the section reaches farthest to each side: an ellipse with the
    STROKES and the CAP on it."""
    levels, turns = np.arange(0.2, 2.2, 0.01), np.arange(-180, 180, 4.0)
    level, turn = np.meshgrid(levels, turns, indexing="ij")
    high = np.ones(level.shape)
    for middle, angle, long, wide, rise in (STROKES if strokes is None else strokes).values():
        way = np.hypot((level - middle) / long, ((turn - angle + 180) % 360 - 180) / wide)
        high += rise / 100 * np.clip(1 - way ** 2, 0, None) ** 2
    if cap:
        high += CAP["high"] / 100 * on_the_cap(level, turn)
    places = np.stack([high * np.sin(np.radians(turn)), high * np.cos(np.radians(turn))], axis=2)
    low, top = places.min(axis=1, keepdims=True), places.max(axis=1, keepdims=True)
    places = (places - (low + top) / 2) / ((top - low) / 2)

    def at(level, angle):
        row, column = np.clip((level - levels[0]) / 0.01, 0, len(levels) - 1.001), ((np.asarray(angle, float) + 180) % 360) / 4.0
        i, j = row.astype(int), column.astype(int) % len(turns)
        s, t, k = (row - i)[:, None], (column - np.floor(column))[:, None], (j + 1) % len(turns)
        return (1 - s) * ((1 - t) * places[i, j] + t * places[i, k]) + s * ((1 - t) * places[i + 1, j] + t * places[i + 1, k])

    return at


def netted(level, angle):
    """Where the places of the net go on the leg, by level and angle: onto the edges of what is drawn there (CAP_NET, CALF_NET)."""
    far = from_the_cap(level, angle)
    times = np.where((far > 0) & (far < CAP_NET[0, -1]), np.interp(far, *CAP_NET) / np.maximum(far, 1e-9), 1.0)
    middle, turn = CAP["middle"]
    behind = smooth((np.abs((angle + 180) % 360 - 180) - 70) / 50)
    return middle + (level - middle) * times + behind * np.interp(level, *CALF_NET), turn + (angle - turn) * times


def fronted(rows):
    """`at(levels)`: the measured rows of a leg between their levels, with the cap where the net has its rings: there the front of a knee stands upright, over it and under it it draws in."""
    middle, half, (top, end) = CAP["middle"][0], CAP["half"][0], CAP["front"]
    knots = np.array([[0.90, middle - half, middle + half, 1.18], [0.90, top, end, 1.18]])
    plain = curve(LEG_LEVELS, rows)

    def at(level):
        out, ahead = plain(level), plain(np.where((level > knots[0, 0]) & (level < knots[0, -1]), np.interp(level, *knots), level))[:, 2]
        far = (np.asarray(level, float) - middle) / half
        there, notch = on_the_cap(level, 0.0), np.where(far < 0, *CAP["notch"])
        out[:, 2] = ahead + CAP["out"] * there - notch * (1 - there) * (1 - smooth((np.abs(far) - 1.4) / 1.4))
        return out

    return at


def halves(rows):
    """Middle and half size, across and along, of what reaches so far (n x 4: inside, outside, ahead, behind)."""
    return np.stack([rows[:, 0] + rows[:, 1], rows[:, 2] + rows[:, 3]], axis=1) / 2, np.stack([rows[:, 1] - rows[:, 0], rows[:, 2] - rows[:, 3]], axis=1) / 2


def leg_laid(points, triangles, line, wanted, form, net=False):
    """The places of one leg (n x 3) on its form: as wide and as deep to each side as `wanted(level)` at the level it lies at, whatever it was. With `net` its places move on it to where the form has its edges."""
    level = line.level(points[:, 2])
    held = np.clip(level, LEG_LEVELS[0], LEG_LEVELS[-1])
    middle, half = halves(curve(LEG_LEVELS, leg_rows(points[triangles], line))(held))
    at = (line.seen(points, level) - middle) / np.maximum(half, 1e-6)
    angle = np.degrees(np.arctan2(at[:, 0], at[:, 1]))
    if net:
        held, angle = netted(held, angle)
        level = np.where((level > LEG_LEVELS[0]) & (level < LEG_LEVELS[-1]), held, level)
    middle, half = halves(wanted(held))
    return np.column_stack([line.back(middle + half * form(held, angle), level), line.height(level)])


# ---- the foot

def bent(marks, goes, stiff=1e-3):
    """`at(places)`: the sheet through those marks (m x 2) to where each goes that bends least (a thin plate, Bookstein 1989, DOI 10.1109/34.24792)."""
    size = np.ptp(marks, axis=0).max()
    kernel = lambda far: np.where(far > 1e-9, far ** 2 * np.log(np.maximum(far, 1e-9)), 0.0)
    way = lambda one: np.linalg.norm(one[:, None] / size - marks[None] / size, axis=2)
    count = len(marks)
    system = np.zeros((count + 3, count + 3))
    system[:count, :count] = kernel(way(marks)) + stiff * np.eye(count)
    system[:count, count:] = np.column_stack([np.ones(count), marks / size])
    system[count:, :count] = system[:count, count:].T
    found = np.linalg.solve(system, np.concatenate([goes - marks, np.zeros((3, 2))]))
    return lambda places: places + kernel(way(places)) @ found[:count] + np.column_stack([np.ones(len(places)), places / size]) @ found[count:]


def side_view(rows, top_of_all, count=9):
    """The outline of a foot seen from its side, as marks (m x 2: ahead of the ankle, over the floor) that are the same places on any foot: down the front of the shin to where it bends into the
    instep, over that to the tip of the toes, back along the sole and up behind the heel."""
    heel, tip = rows["ends"]
    front, behind = (curve(FOOT_HEIGHTS, rows["up"][:, [k]]) for k in (2, 3))
    fine = np.arange(FOOT_HEIGHTS[-1], 24, -0.5)
    ahead = front(fine)[:, 0]
    # The bend: where the front falls no steeper than one to one for the first time, going down.
    steep = np.gradient(ahead, -fine)
    bend = float(fine[np.argmax(steep > 1.0)]) if (steep > 1.0).any() else float(fine[-1])
    x = heel + FOOT_SHARES * (tip - heel)
    over = [(a, h) for a, h in zip(ahead[fine <= bend], fine[fine <= bend])]
    over += [(a, h) for a, h in zip(x, rows["top"]) if a > over[-1][0] + 1 and h < over[-1][1] and a < tip - 1] + [(tip, 0.45 * rows["top"][-1])]
    over = np.array(over)
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(over, axis=0), axis=1))])
    instep = np.stack([np.interp(np.linspace(0, long[-1], count), long, column) for column in over.T], axis=1)
    shin = np.linspace(bend, top_of_all, 5)[1:]
    heights = np.array([5.0, 12, 20, 30, 42, 56, 72, 90, 110, top_of_all])
    up_to = lambda at, heights: at(np.minimum(heights, FOOT_HEIGHTS[-1]))[:, 0]
    sole = np.linspace(heel + 6, tip - 6, 7)
    return np.concatenate([np.column_stack([up_to(front, shin), shin]), instep, np.column_stack([sole, np.zeros(7)]), np.column_stack([up_to(behind, heights), heights])]), bend


def neighbours(edges, count):
    """`mean(values)`: of each place the mean of those beside it."""
    ends = np.concatenate([edges, edges[:, ::-1]])
    many = np.maximum(np.bincount(ends[:, 0], minlength=count), 1)
    return lambda values: np.stack([np.bincount(ends[:, 0], column[ends[:, 1]], minlength=count) for column in values.T], axis=1) / many[:, None]


def outwards(places, triangles):
    """The normal of the surface at each place (n x 3), of length 1."""
    one, two, three = (places[triangles[:, k]] for k in range(3))
    way, out = np.cross(two - one, three - one), np.zeros_like(places)
    for k in range(3):
        for axis in range(3):
            out[:, axis] += np.bincount(triangles[:, k], way[:, axis], minlength=len(places))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Foot:
    """How the places of one foot go to a foot as long, as wide and as high as `wanted` says, turned as that is off the way its bone looks (`front`, degrees outwards). `sole`: how high the lowest place of
    the foot stands now, `stands`: where it is to stand (metres)."""

    def __init__(self, points, triangles, ankle, sign, unit, wanted, sole, stands, front):
        self.ankle, self.unit, self.sole, self.stands = np.asarray(ankle, float), unit, sole, stands
        # In the frame of the foot (`seen`) one side is the image of the other in a mirror: its faces go the other way round.
        self.triangles = triangles[:, ::-1] if sign > 0 else triangles
        way, turn = heading(points, self.ankle, sole), np.radians(front + wanted["turn"])
        self.had = foot_rows(points, points[triangles], self.ankle, way, sign, sole, unit)
        self.gets = {name: np.array(wanted[name], float) for name in ("ends", "up", "print", "top")}
        across = np.array([-way[1], way[0]]) * (1 if -way[1] * sign > 0 else -1)
        self.was, self.now = np.stack([across, way]), np.array([[sign * np.cos(turn), np.sin(turn)], [sign * np.sin(turn), -np.cos(turn)]])
        (marks, self.bent_had), (goes, self.bends) = side_view(self.had, 130.0), side_view(self.gets, 130.0)
        self.sheet = bent(marks, goes)
        self.rows = [[curve(at, rows[name]) for rows in (self.had, self.gets)] for at, name in ((FOOT_SHARES, "print"), (FOOT_HEIGHTS, "up"))]

    def share(self, ahead, rows):
        return (ahead - rows["ends"][0]) / np.ptp(rows["ends"])

    def seen(self, places):
        """Places from the ankle over the sole: across, ahead, up (thousandths)."""
        return np.column_stack([(places[:, :2] - self.ankle[:2]) @ self.was.T, places[:, 2] - self.sole]) / self.unit

    def back(self, seen):
        return np.column_stack([self.ankle[:2] + self.unit * seen[:, :2] @ self.was, self.sole + self.unit * seen[:, 2]])

    def tidy(self, places, edges):
        """The foot without what makes it bony: the strings and hollows of the instep and the ankle evened, half of the hollow under it."""
        seen = self.seen(places)
        share, mean = self.share(seen[:, 1], self.had), neighbours(edges, len(seen))
        much = ((SOFT + (1 - SOFT) * smooth((0.76 - share) / 0.16)) * (1 - smooth((seen[:, 2] - self.bent_had - 10) / 30)))[:, None]
        for _ in range(SOFT_ROUNDS):
            # A step in and one out, so that nothing gets thinner (Taubin 1995, DOI 10.1145/218380.218473).
            for step in (0.55, -0.58):
                seen = seen + step * much * (mean(seen) - seen)
        # The hollows behind the bones of the ankle, beside the string of the heel, are filled till the skin runs straight over them; what stands out stays.
        much = smooth((ANKLE[0] - share) / ANKLE[1]) * smooth((seen[:, 2] - 10) / 10) * (1 - smooth((seen[:, 2] - self.bent_had - 25) / 30))
        for _ in range(ANKLE_ROUNDS):
            out = outwards(seen, self.triangles)
            seen = seen + 0.6 * (much * np.maximum(((mean(seen) - seen) * out).sum(axis=1), 0))[:, None] * out
        hollow = smooth((share - ARCH[0]) / (ARCH[1] - ARCH[0])) * smooth((ARCH[3] - share) / (ARCH[3] - ARCH[2]))
        seen[:, 2] *= 1 - ARCH_LESS * hollow * (1 - smooth((seen[:, 2] - 8) / 14))
        return self.back(seen)

    def __call__(self, places, floor=None):
        """Where places on the foot go. With `floor` (metres) what lies under the sole of the foot, the sole of a shoe, gets as thick as there is room for it."""
        seen = self.seen(places)
        under, seen[:, 2] = np.minimum(seen[:, 2], 0), np.maximum(seen[:, 2], 0)
        new, over, across = self.sheet(seen[:, 1:]), smooth((seen[:, 2] - 12) / 22), 0
        for (had, gets), much, (old_at, new_at) in zip(self.rows, (1 - over, over), ((np.minimum(self.share(seen[:, 1], self.had), BALL), np.minimum(self.share(new[:, 0], self.gets), BALL)), (seen[:, 2], new[:, 1]))):
            old, now = had(old_at)[:, :2], gets(new_at)[:, :2]
            across = across + much * (now.mean(axis=1) + (seen[:, 0] - old.mean(axis=1)) * np.ptp(now, axis=1) / np.maximum(np.ptp(old, axis=1), 1e-6))
        high = self.stands + self.unit * (new[:, 1] + under)
        if floor is not None:
            share = -self.unit * under / max(self.sole - floor, 1e-6)
            high = np.where(share > 0, (1 - share) * (self.stands + self.unit * new[:, 1]) + share * floor, high)
        return np.column_stack([self.ankle[:2] + self.unit * np.column_stack([across, new[:, 0]]) @ self.now, high])

    def joint(self, place):
        """A joint of the foot keeps its share of the length and of the width, and its height over the sole: how a clip rolls the foot over its ball stays as it was."""
        aside, ahead = self.was @ (place[:2] - self.ankle[:2]) / self.unit
        ahead, times = self.gets["ends"][0] + self.share(ahead, self.had) * np.ptp(self.gets["ends"]), np.ptp(self.gets["print"][:, :2]) / np.ptp(self.had["print"][:, :2])
        return np.append(self.ankle[:2] + self.unit * np.array([aside * times, ahead]) @ self.now, self.stands + place[2] - self.sole)


# ---- both

# How much wider to one side the outline of a leg gets at the most for what a net cuts off it (thousandths).
SHORT_MOST = 2.5
# How high the sole of a foot stands over the floor, in whatever shoe (thousandths): as thin as the sole of a slide, where the measures have no `stands` of their own. How often leg and foot are drawn.
STANDS, ROUNDS = 3.5, 2


class Legs:
    """Both legs of somebody who stands, drawn by `rows` (`measures_of`). `points` (n x 3), `faces`, `edges`: the skin, each place once, `follows`: how much each goes with each leg ({"LeftUpLeg": n, ...}),
    `places`: the joints, `floor`: metres, `unit`: a thousandth of the stature, `fronts`: which way thigh, shin and foot look in this pose ({"Left": degrees outwards x 3, ...}).
    `points` and `joints` hold what comes out, `goes` takes what stands about the feet, the shoes of the file, along."""

    def __init__(self, points, faces, edges, follows, places, floor, unit, rows, fronts):
        out, self.joints, self.floor, self.unit, self.feet, form = np.array(points, float), dict(places), floor, unit, [], form_of()
        wanted, stands = fronted(np.array(rows["leg"], float)), floor + rows.get("stands", STANDS) * unit
        for side, sign in SIDES:
            ankle = np.array([*places[side + "Foot"][:2], stands + rows["ankle"] * unit])
            line = Line(places[side + "UpLeg"], places[side + "Leg"], ankle, sign, unit, fronts[side])
            mine = (follows[side + "UpLeg"] > 0.5) & (line.level(out[:, 2]) > 0.2)
            some, at = np.flatnonzero(mine), np.full(len(out), -1)
            at[some] = np.arange(len(some))
            near, beside, skin = at[faces[mine[faces].all(axis=1)]], at[edges[mine[edges].all(axis=1)]], out[some]
            for turn in range(ROUNDS):
                foot = Foot(skin, near, ankle, sign, unit, rows, skin[:, 2].min(), stands, fronts[side][2])
                if not turn:
                    self.feet.append(foot)
                    self.joints.update({side + name: foot.joint(places[side + name]) for name in ("Foot", "ToeBase")})
                    skin = foot.tidy(skin, beside)
                    foot = Foot(skin, near, ankle, sign, unit, rows, skin[:, 2].min(), stands, fronts[side][2])
                low = 1 - smooth(((skin[:, 2] - foot.sole) / unit - foot.bent_had) / 60)
                skin = skin + low[:, None] * (foot(skin) - skin)
                leg, high = leg_laid(skin, near, line, wanted, form, turn == ROUNDS - 1), (skin[:, 2] - stands) / unit
                if turn == ROUNDS - 1:
                    # Between two of its columns a net runs straight, inside of the outline: by as much as it falls short of its measures so, it is laid on a wider one.
                    way = np.array([-1.0, 1.0, 1.0, -1.0])
                    short = curve(LEG_LEVELS, way * np.clip(way * (wanted(LEG_LEVELS) - leg_rows(leg[near], line)), 0, SHORT_MOST))
                    leg = leg_laid(leg, near, line, lambda level: wanted(level) + short(np.clip(level, LEG_LEVELS[0], LEG_LEVELS[-1])), form)
                much = smooth((line.level(skin[:, 2]) - TAKES_OVER[0]) / np.ptp(TAKES_OVER)) * smooth((high - foot.bends - 4) / 22)
                skin = skin + much[:, None] * (leg - skin)
            out[some] = skin
        self.points = out

    def goes(self, points, followed):
        """Where what is about a foot goes with it, up to where the foot bends into the leg; higher up it stays where it was told to be (`followed`)."""
        out, middle = np.array(followed, float), np.mean([foot.ankle[0] for foot in self.feet])
        for foot, (_, sign) in zip(self.feet, SIDES):
            low = (1 - smooth(((points[:, 2] - foot.sole) / self.unit - foot.bent_had) / 60)) * ((points[:, 0] - middle) * sign > 0)
            some = low > 0
            out[some] += low[some, None] * (foot(points[some], self.floor) - out[some])
        return out
