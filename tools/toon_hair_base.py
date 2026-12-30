"""
    License information: data/licenses/makehuman_license.txt

    What every style of sculpted hair of the pilot needs, in plain numpy (no Blender here, so it is tested without it): the head
    measured from the points of the scene (`Head`), a volume that stands off the skull (`Volume`), one lock grown along a path
    (`lock`), many of them made one mesh (`Mass`), and the maps of the strands painted from one field (`strand_maps`).

    Everything is made on the MakeHuman head that is in the scene, measured each time: a head the body step made bigger gets a bigger
    hair. Sizes of a style are shares of the head (chin to crown), never metres. Metres, z up, the face to -y, the character's right
    is -x. A direction round the head is an azimuth in degrees: 0 the face, 90 the character's left, -90 the right, 180 the back.
"""
from types import SimpleNamespace

import numpy as np

# Where the middle the skull is measured from stands above the eyes, and how far above them its axis is taken (shares of the head).
MIDDLE_UP, AXIS_UP = 0.10, 0.28


def smooth_step(x, start=0.0, end=1.0):
    x = np.clip((np.asarray(x, float) - start) / (end - start), 0, 1)
    return x * x * (3 - 2 * x)


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def through(knots, values, at):
    """A smooth curve through `values` (k x ...) at `knots` (k), read at `at` (m): (m x ...)."""
    knots, values, at = np.asarray(knots, float), np.asarray(values, float), np.asarray(at, float)
    slope = np.gradient(values, knots, axis=0)
    left = np.clip(np.searchsorted(knots, at, side="right") - 1, 0, len(knots) - 2)
    shape = (len(at),) + (1,) * (values.ndim - 1)
    width = (knots[left + 1] - knots[left]).reshape(shape)
    x = np.clip((at - knots[left]).reshape(shape) / width, 0, 1)
    return ((1 + 2 * x) * (1 - x) ** 2 * values[left] + x * (1 - x) ** 2 * width * slope[left] + x * x * (3 - 2 * x) * values[left + 1]
            + x * x * (x - 1) * width * slope[left + 1])


def round_table(values, at):
    """A table given every 45 degrees from -180 (8 x ...), read at any azimuths (m): smooth all the way round."""
    values = np.asarray(values, float)
    x = (np.asarray(at, float) + 180) / 45
    base = np.floor(x).astype(int)
    x = (x - base).reshape((-1,) + (1,) * (values.ndim - 1))
    p0, p1, p2, p3 = (values[(base + step) % 8] for step in (-1, 0, 1, 2))
    return p1 + 0.5 * x * (p2 - p0 + x * (2 * p0 - 5 * p1 + 4 * p2 - p3 + x * (3 * (p1 - p2) + p3 - p0)))


def evened(table, rounds):
    """A grid (azimuths, all the way round, x other) evened out by its neighbours."""
    for _ in range(rounds):
        table = (np.roll(table, 1, 0) + 2 * table + np.roll(table, -1, 0)) / 4
        table = np.concatenate([table[:, :1], (table[:, :-2] + 2 * table[:, 1:-1] + table[:, 2:]) / 4, table[:, -1:]], axis=1)
    return table


class Head:
    """The head the hair grows on, from the points and the triangles of the skin (n x 3, t x 3), the middle between the eyes, the
    chin and the crown (as `toon_pilot.Scene.marks` gives them). It is measured down to `down` of the head under the chin: hair that
    hangs lower asks for more."""

    def __init__(self, points, triangles, eyes, chin, crown, seed=7, down=0.3):
        self.size = float(crown[2] - chin[2])
        self.eyes, self.chin, self.crown = (np.asarray(mark, float) for mark in (eyes, chin, crown))
        corners = np.asarray(points, float)[np.asarray(triangles)]
        corners = corners[corners[:, :, 2].mean(axis=1) > self.chin[2] - (down + 0.05) * self.size]
        # The skin as an even cloud of places: its points stand far apart on the skull and close on the ears.
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        random = np.random.default_rng(seed)
        picked = corners[random.choice(len(corners), 120000, p=area / area.sum())]
        u, v = random.random((2, len(picked)))
        over = u + v > 1
        u[over], v[over] = 1 - u[over], 1 - v[over]
        self.skin = picked[:, 0] + u[:, None] * (picked[:, 1] - picked[:, 0]) + v[:, None] * (picked[:, 2] - picked[:, 0])
        level = self.eyes[2] + AXIS_UP * self.size
        band = self.skin[np.abs(self.skin[:, 2] - level) < 0.02 * self.size]
        self.axis = np.array([self.eyes[0], (band[:, 1].min() + band[:, 1].max()) / 2])
        self.middle = np.array([*self.axis, self.eyes[2] + MIDDLE_UP * self.size])
        self.low, self.high = self.chin[2] - down * self.size, self.crown[2]
        self._dome, self._side = self._measure()

    def _measure(self):
        """The skull as a distance from its middle by azimuth and by angle from the top (72 x 25, to 120 degrees), and what stands
        out furthest from the axis by azimuth and height (72 x 48, from `low` to the crown)."""
        away = self.skin - self.middle
        flat = np.hypot(away[:, 0], away[:, 1])
        column = np.round((np.degrees(np.arctan2(away[:, 0], -away[:, 1])) + 180) / 5).astype(int) % 72
        fall = np.round(np.degrees(np.arctan2(flat, away[:, 2])) / 5).astype(int)
        height = np.round((self.skin[:, 2] - self.low) / (self.high - self.low) * 47).astype(int)
        grids = []
        for row, count, value in ((fall, 25, np.linalg.norm(away, axis=1)), (height, 48, flat)):
            good = (row >= 0) & (row < count)
            grid = np.zeros((72, count))
            np.maximum.at(grid, (column[good], row[good]), value[good])
            if row is fall:
                grid[:, 0] = grid[:, 0].max()
            while (grid == 0).any() and grid.any():
                wide = np.pad(grid, ((0, 0), (1, 1)))
                near = np.maximum(np.maximum(np.roll(grid, 1, 0), np.roll(grid, -1, 0)), np.maximum(wide[:, :-2], wide[:, 2:]))
                grid = np.where(grid == 0, near, grid)
            grids.append(evened(grid, 3))
        return grids

    def _read(self, grid, azimuth, row):
        x, row = (np.asarray(azimuth, float) + 180) / 5, np.clip(np.asarray(row, float), 0, grid.shape[1] - 1.001)
        i, j = np.floor(x).astype(int), row.astype(int)
        fx, fy = x - i, row - j
        i0, i1 = i % 72, (i + 1) % 72
        return (grid[i0, j] * (1 - fx) + grid[i1, j] * fx) * (1 - fy) + (grid[i0, j + 1] * (1 - fx) + grid[i1, j + 1] * fx) * fy

    def dome(self, azimuth, fall):
        """How far the skin is from the middle of the skull, `fall` degrees down from the top."""
        return self._read(self._dome, azimuth, np.asarray(fall, float) / 5)

    def reach(self, azimuth, height):
        """How far the skin (ears, jaw, neck) stands from the axis of the head at that height."""
        return self._read(self._side, azimuth, (np.asarray(height, float) - self.low) / (self.high - self.low) * 47)


class Volume:
    """The outside of a mass of hair round a head, as one sheet from the crown down to the ends. A place on it is a pair in a flat
    plan of the head seen from above: x to the character's left, y to the face, 0 at the crown, distance 1 at the ends of the hair
    (`place` makes it from an azimuth and that distance). The tables give, every 45 degrees from the back round by the right (-180,
    -135 ... 135), in shares of the head: `lift` (5 rows) how far the hair stands over the skull at each of FALLS, `wide` (4 rows) how
    far from the axis at each of the levels under it, and `levels` (4 rows) how high those are over the chin, the last one the ends."""
    FALLS = (0, 24, 48, 72, 95)

    def __init__(self, head, lift, wide, levels, columns=144, rows=140):
        self.head, size = head, head.size
        self.columns, self.rows = columns, rows
        azimuth = np.arange(columns) * 360 / columns - 180
        lift, wide, levels = (round_table(np.asarray(table, float).T, azimuth) * size for table in (lift, wide, levels))
        out, skin = np.zeros((columns, 9, 2)), np.zeros((columns, 9, 2))
        for k, fall in enumerate(self.FALLS):
            base = head.dome(azimuth, np.full(columns, float(fall)))
            turn = np.array([np.sin(np.radians(fall)), np.cos(np.radians(fall))])
            out[:, k], skin[:, k] = (base + lift[:, k])[:, None] * turn, base[:, None] * turn
        out[:, 0], skin[:, 0] = out[:, 0].mean(axis=0), skin[:, 0].mean(axis=0)
        for k in range(4):
            height = head.chin[2] + levels[:, k]
            reach = head.reach(azimuth, height)
            skin[:, 5 + k] = np.stack([reach, height - head.middle[2]], axis=1)
            out[:, 5 + k] = np.stack([np.maximum(wide[:, k], reach + 0.03 * size), height - head.middle[2]], axis=1)
        # One set of marks along the sheet for every azimuth, by the lengths at the sides.
        side = np.linalg.norm(np.diff(out[[columns // 4, 3 * columns // 4]].mean(axis=0), axis=0), axis=1)
        self.knots = np.concatenate([[0], np.cumsum(side)]) / side.sum()
        at, other = np.linspace(0, 1, rows), np.roll(np.arange(columns), columns // 2)
        self.sheets = []
        for lines in (out, skin):
            # Over the crown the line goes on down the other side, so the sheet lies flat there.
            full = np.concatenate([(lines[other, 1] * (-1, 1))[:, None], lines], axis=1)
            self.sheets.append(np.stack([through(np.concatenate([[-self.knots[1]], self.knots]), full[k], at) for k in range(columns)]))

    @staticmethod
    def place(azimuth, along):
        turn = np.radians(azimuth)
        return np.stack([np.sin(turn) * along, np.cos(turn) * along], axis=-1)

    def _sheet(self, grid, places):
        along, turn = np.hypot(places[..., 0], places[..., 1]), np.arctan2(places[..., 0], places[..., 1])
        x, y = (np.degrees(turn) + 180) / 360 * self.columns, np.clip(along, 0, 1) * (self.rows - 1)
        i, j = np.floor(x).astype(int), np.minimum(y.astype(int), self.rows - 2)
        fx, fy = (x - i)[..., None], (y - j)[..., None]
        i0, i1 = i % self.columns, (i + 1) % self.columns
        flat = (grid[i0, j] * (1 - fx) + grid[i1, j] * fx) * (1 - fy) + (grid[i0, j + 1] * (1 - fx) + grid[i1, j + 1] * fx) * fy
        # Past the ends the sheet goes on the way it was going.
        beyond = np.clip(along - 1, 0, None)[..., None] * (self.rows - 1)
        flat = flat + beyond * ((grid[i0, -1] - grid[i0, -2]) * (1 - fx) + (grid[i1, -1] - grid[i1, -2]) * fx)
        return self.head.middle + np.stack([np.sin(turn) * flat[..., 0], -np.cos(turn) * flat[..., 0], flat[..., 1]], axis=-1)

    def outside(self, places):
        return self._sheet(self.sheets[0], np.asarray(places, float))

    def skin(self, places):
        return self._sheet(self.sheets[1], np.asarray(places, float))

    def between(self, places, share):
        """The point `share` of the way from the skull (0) to the outside of the hair (1)."""
        low = self.skin(places)
        return low + np.asarray(share, float)[..., None] * (self.outside(places) - low)

    def normal(self, places, step=0.012):
        places = np.asarray(places, float)
        across = self.outside(places + (step, 0)) - self.outside(places - (step, 0))
        along = self.outside(places + (0, step)) - self.outside(places - (0, step))
        found = unit(np.cross(along, across))
        away = self.outside(places) - self.head.middle
        return found * np.where((found * away).sum(axis=-1, keepdims=True) < 0, -1, 1)


def bend(start, ahead, before, end, count=64):
    """A path in the plan from `start` to `end` that leaves toward `ahead` and arrives from `before` (a cubic curve)."""
    x = np.linspace(0, 1, count)[:, None]
    return (1 - x) ** 3 * np.asarray(start) + 3 * x * (1 - x) ** 2 * np.asarray(ahead) + 3 * x * x * (1 - x) * np.asarray(before) + x ** 3 * np.asarray(end)


def even(path, count, *more, bends=0.0, ends=0.0):
    """The path (n x 3) again with `count` points evenly apart, and any other rows (n x ...) read at the same places. With `bends`
    the points draw together where the path turns: that many times closer at its sharpest turn, for a round outline. With `ends` they
    draw together toward its end too, where a lock narrows to a point."""
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    near = (np.cumsum(step) - step / 2) / max(step.sum(), 1e-12)
    if bends:
        ahead = unit(np.gradient(path, axis=0))
        turn = np.linalg.norm(np.diff(ahead, axis=0), axis=1) / np.maximum(step, 1e-12)
        for _ in range(4):
            turn = np.convolve(np.pad(turn, 2, mode="edge"), np.ones(5) / 5, "valid")
        step = step * (1 + bends * turn / max(turn.max(), 1e-12))
    if ends:
        step = step * (1 + ends * smooth_step(near, 0.80, 0.97))
    along = np.concatenate([[0], np.cumsum(step)])
    at = np.linspace(0, along[-1], count)
    pick = lambda rows: np.stack([np.interp(at, along, column) for column in np.asarray(rows, float).reshape(len(path), -1).T], axis=1)
    return (pick(path), *(pick(rows) for rows in more)) if more else pick(path)


# How wide a lock is along its length, 1 its widest: it leaves the parting narrow and ends in a point.
WIDTHS = ((0, 0.42), (0.10, 0.66), (0.28, 0.96), (0.50, 1.0), (0.70, 0.86), (0.86, 0.52), (0.95, 0.22), (1.0, 0.02))


def lock(path, normal, wide, thick, stations=16, across=8, under=2, roll=0.0, twist=0.0, grooves=2, deep=0.22, phase=0.0, widths=WIDTHS, ends=0.0):
    """One lock along `path` (n x 3), its outside to `normal` (n x 3): a closed tapered body, lens-shaped, `wide` from the middle to
    an edge and `thick` over the path at its fullest, with `grooves` soft furrows `deep` (one number, or one at the root and one at the
    tip), turned about its length by `roll` degrees at the root and `twist` more at the tip, so that one edge goes under the next lock.
    Gives points, faces, the map of each corner (u across, v from 1 at the root to 0 at the tip) and, by face, whether it is the
    under side."""
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    points, facing, along = even(path, stations, normal, length / length[-1], bends=1.5, ends=ends)
    along = along[:, 0]
    ahead = unit(np.gradient(points, axis=0))
    up = unit(facing - ahead * (facing * ahead).sum(axis=1, keepdims=True))
    side, turn = np.cross(ahead, up), np.radians(roll + twist * along)[:, None]
    side, up = np.cos(turn) * side + np.sin(turn) * up, np.cos(turn) * up - np.sin(turn) * side
    share = np.clip(through(*(np.array(row, float) for row in zip(*widths)), along), 0.015, None)
    ring_x, ring_h = lens(along, across, under, grooves, deep, phase)
    ring = points[:, None] + side[:, None] * (ring_x[None, :, None] * (wide * share)[:, None, None]) + up[:, None] * (ring_h * (thick * fullness(share))[:, None])[:, :, None]
    return closed(ring, points[0] - up[0] * 0.1 * thick, points[-1], along, (ring_x + 1) / 2, across)


def fullness(share):
    """How thick a lock is where it has that share of its breadth."""
    return np.sqrt(share) * np.clip(share * 1.6, 0, 1)


def lens(along, across, under, grooves, deep, phase):
    """The cut across a lock at each place of it: how far to the side each point of the ring stands (-1..1; `across` + 1 on the outside,
    which stand closer at the edges, where the lens turns, then `under` on the under side), and how high (a row for each place)."""
    x = np.sin(np.linspace(-1, 1, across + 1) * np.pi / 2 * 0.86) / np.sin(np.pi / 2 * 0.86)
    furrow = 0.5 - 0.5 * np.cos(np.pi * (grooves + 1) * (x + 1) + 2 * np.pi * phase) if grooves else np.ones_like(x)
    deep = np.interp(along, (0.1, 0.9), np.broadcast_to(deep, 2))
    top = np.clip(1 - np.abs(x) ** 2.4, 0, 1) ** 0.75 * (1 - deep[:, None] * (1 - furrow))
    low_x = np.linspace(1, -1, under + 2)[1:-1]
    return np.concatenate([x, low_x]), np.concatenate([top, np.tile(-0.32 * (1 - low_x ** 2), (len(along), 1))], axis=1)


def closed(ring, start, end, along, ring_u, across):
    """The skin of a lock through its rings (stations x points of a ring x 3; the first `across` + 1 of a ring are the outside, from one
    edge to the other), closed at `start` and to a point at `end`: as `lock` gives it. The under side has edges of its own, so that the
    light of the outside does not turn away there: two locks laid edge to edge look like one."""
    stations, count = ring.shape[:2]
    ring = np.concatenate([ring, ring[:, [across, 0]]], axis=1)
    order = [(k, k + 1, False) for k in range(across)]
    below = [count, *range(across + 1, count), count + 1]
    order += [(a, b, True) for a, b in zip(below, below[1:])]
    ring_u = np.concatenate([ring_u, ring_u[[across, 0]]])
    wide = ring.shape[1]
    vertices = np.concatenate([ring[:-1].reshape(-1, 3), end[None], end[None], start[None], start[None]])
    tips, roots = len(vertices) - 4, len(vertices) - 2
    faces, maps, beneath = [], [], []
    for i in range(stations - 1):
        here, there = 1 - along[i], 1 - along[i + 1]
        for a, b, below in order:
            if i < stations - 2:
                faces.append((i * wide + a, i * wide + b, (i + 1) * wide + b, (i + 1) * wide + a))
                maps.append(((ring_u[a], here), (ring_u[b], here), (ring_u[b], there), (ring_u[a], there)))
            else:
                faces.append((i * wide + a, i * wide + b, tips + below))
                maps.append(((ring_u[a], here), (ring_u[b], here), ((ring_u[a] + ring_u[b]) / 2, 1 - along[-1])))
            beneath.append(below)
    for a, b, below in order:
        faces.append((b, a, roots + below))
        maps.append(((ring_u[b], 1 - along[0]), (ring_u[a], 1 - along[0]), ((ring_u[a] + ring_u[b]) / 2, 1 - along[0])))
        beneath.append(True)
    return vertices, faces, maps, beneath


class Mass:
    """Many pieces made one mesh. The map holds upright strips side by side, one tone of hair each, and a last narrow one, all dark, for
    the under sides and the cap: each piece takes its strip, and its corners move there. `strips` says how wide each is next to the
    others: a broad lock needs a broad one, or its strands come out as thick as cords."""
    DARK, MARGIN = 0.045, 0.06

    def __init__(self, strips):
        self.edges, self.points, self.faces, self.maps, self.tag, self.piece, self.count = self.sides(strips), [], [], [], [], [], 0

    @classmethod
    def sides(cls, strips):
        """Where each strip begins, and the last one ends (n + 1 shares of the map)."""
        return np.concatenate([[0], np.cumsum(strips)]) / np.sum(strips) * (1 - cls.DARK)

    def corner(self, u, v, strip, dark):
        if dark:
            return 1 - self.DARK * (0.75 - 0.5 * u), v
        left, right = self.edges[strip], self.edges[strip + 1]
        margin = self.MARGIN * (self.edges[1:] - self.edges[:-1]).min()
        return left + margin + (right - left - 2 * margin) * u, v

    def add(self, piece, strip=0, flip=False, dark=False, tag=0):
        points, faces, maps, beneath = piece
        self.points.append(points)
        for face, corners, below in zip(faces, maps, beneath):
            self.faces.append(tuple(self.count + number for number in face))
            self.maps.append([self.corner(1 - u if flip else u, v, strip, dark or below) for u, v in corners])
        self.tag.append(np.full(len(points), tag))
        self.piece.append(np.full(len(points), len(self.piece)))
        self.count += len(points)

    def made(self):
        """`points` (n x 3), `faces`, `uv` (one row per corner of the faces), of each point the `tag` it was added with and the number of
        its `piece`, `triangles` (how many)."""
        return SimpleNamespace(points=np.concatenate(self.points), faces=self.faces, uv=np.array([corner for corners in self.maps for corner in corners]), tag=np.concatenate(self.tag), piece=np.concatenate(self.piece),
                               triangles=sum(len(face) - 2 for face in self.faces))


def streaks(length, width, along, across, random):
    """A soft random field (length x width values, spread about 1 round 0): bumps some `along` rows long and `across` columns wide."""
    def spread(count, scale):
        """How much each of the rows (or columns) takes from each knot: a smooth curve through random knots."""
        x = np.arange(count) / scale
        base = np.floor(x).astype(int)
        f, table = x - base, np.zeros((count, int(base[-1]) + 4))
        for k, share in enumerate(((1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3)):
            table[np.arange(count), base + k] = share / 6
        return table
    rows, columns = spread(length, along), spread(width, across)
    field = rows @ random.normal(0, 1, (rows.shape[1], columns.shape[1])) @ columns.T
    return field / field.std()


def strand_maps(palette, tones, size=1024, seed=3, contrast=1.0, bump=1.0, strips=None, rim=None, under=(0.30, 0.72)):
    """The colour map (size x size x 3, sRGB, rows from the bottom) and the normal map (the same, 0..1) of a mass of hair, both from one
    field of strands. `palette` is a list of (place from the root 0 to the tip 1, sRGB colour); `tones` how light each strip is, and
    `strips` how wide next to the others (`Mass`), all alike if it is not given. `rim`: how light a lock is along the edge where its map
    begins and along the other one (not given: dark along both). `under`: of what place of the palette the under sides are, and how
    light."""
    random = np.random.default_rng(seed)
    strips = np.ones(len(tones)) if strips is None else np.asarray(strips, float)
    edges = Mass.sides(strips)
    colour, normal = np.zeros((size, size, 3)), np.zeros((size, size, 3))
    along = np.linspace(1, 0, size)  # The bottom row is the tip.
    base = np.stack([np.interp(along, [stop for stop, _ in palette], [shade[k] for _, shade in palette]) for k in range(3)], axis=1)
    for strip, times in enumerate(strips / strips.min()):
        left, right = (int(round(edge * size)) for edge in edges[strip:strip + 2])
        width, one = right - left, (right - left) / times
        u = np.linspace(0, 1, width)
        # Strands of every width, from a third of the lock to a hair or two, none as wide as the next and none the whole way down.
        tufts, strands, hairs = (streaks(size, width, size / down, max(one * over, 1.0), random) for down, over in ((2.2, 0.17), (3.5, 0.055), (6.0, 0.016)))
        light = 1 + contrast * (0.075 * tufts + 0.075 * strands + 0.045 * hairs)
        # Darker toward the edges of a lock, where it goes under the next one.
        if rim is None:
            light = light * (0.46 + 0.54 * smooth_step(np.minimum(u, 1 - u) * times, 0.0, 0.17))[None]
        else:
            light = light * (1 + (rim[0] - 1) * (1 - smooth_step(u, 0.0, 0.30)) + (rim[1] - 1) * smooth_step(u, 0.55, 0.92))[None]
        colour[:, left:right] = base[:, None] * np.clip(light, 0.3, 1.6)[:, :, None] * tones[strip]
        # How far the strands turn the light to the sides: a few degrees.
        height = 0.17 * tufts + 0.055 * strands + 0.010 * hairs
        across, down = np.gradient(height, axis=1) * one, np.gradient(height, axis=0) * one
        normal[:, left:right] = unit(np.stack([-across * 0.16 * bump, -down * 0.16 * bump, np.ones_like(height)], axis=2))
    dark = int(round(edges[-1] * size))
    # The under sides lie in the shade of the rest already: painted as dark as the roots they come out black.
    colour[:, dark:] = base[int(size * (1 - under[0]))] * under[1] * (1 + 0.06 * streaks(size, size - dark, size / 4, 3, random))[:, :, None]
    normal[:, dark:] = (0, 0, 1)
    return np.clip(colour, 0, 1).astype(np.float32), (normal * 0.5 + 0.5).astype(np.float32)
