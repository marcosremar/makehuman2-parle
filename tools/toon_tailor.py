"""
    License information: data/licenses/makehuman_license.txt

    What cutting, laying flat, painting and hanging any garment needs: the library of the clothes step (`toon_clothes`). Numpy alone, no file is read.

    A garment is a `Cloth`: a few clean grids of threads, its pieces, that share the places of the seams between them. Its way from the body to the file:
      - Measures come off the old garment and the skin, as the steps before left them: `rounds` tells how far a surface stands from an axis by the height and
        the angle, `Rounds` gives places on it; `near`, `laid_on` and `off_skin` lay places on a surface, `over_skin` lifts the cloth off it.
      - The pieces are cut (`toon_tops`, `toon_legs`, `toon_shoes`), their edges folded in (`turned_in`) and laid flat in metres along the grain (`flattened`,
        `rolled`), so that a stripe is a straight line on the map and level on the body.
      - They lie apart on one map (`Sheet`); colour, seams, folds and shade are painted there by rule (`bands`, `seam_on`, `stitched`, `creased`, `shaded`).
      - `follows` tells how much each place goes with each bone, `tucked` which skin goes in under the cloth, and `mesh_of` gives points, faces, map and weights.

    The modules of all the garments stand on this one, and more than one person sews: after a change here the tests of every one of them have to run
    (`python tools/toon_tests.py toon_tailor toon_tops toon_legs toon_shoes toon_clothes toon_outfits`).
"""
from types import SimpleNamespace

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    # Blender's Python has numpy alone. What comes out is the same.
    cKDTree = None

# ---- numbers

UP, FRONT = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
FLIP = np.array([-1.0, 1.0, 1.0])


def dot(a, b):
    return (a * b).sum(axis=-1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def eased(x):
    """0 up to 0, 1 from 1 on, soft at both ends."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def axes_of(along, front=FRONT):
    """The axes of a limb as rows: across, front, along. For the trunk (along up) across is the character's left."""
    along = unit(np.asarray(along, float))
    front = unit(front - (front @ along) * along)
    return np.stack([np.cross(along, front), front, along])


def even_steps(line, count):
    """`count` points at even steps along a line of points (n x 3), its ends included."""
    gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    wanted = np.linspace(0.0, gone[-1], count)
    return np.stack([np.interp(wanted, gone, line[:, axis]) for axis in range(line.shape[1])], axis=1)


def bent(line, steps=24):
    """A line of a few places drawn as a soft curve through them (Catmull-Rom)."""
    line = np.asarray(line, float)
    held = np.concatenate([[2 * line[0] - line[1]], line, [2 * line[-1] - line[-2]]])
    out = []
    for number in range(len(line) - 1):
        a, b, c, d = held[number:number + 4]
        t = np.linspace(0, 1, steps, endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(out + [line[-1:]])


def curve(start, end, away, into, count):
    """Lines of places from `start` to `end` (k x 3 each) that leave along `away` and arrive along `into`: (count x k x 3)."""
    t = np.linspace(0, 1, count)[:, None, None]
    long = np.linalg.norm(end - start, axis=1, keepdims=True)
    return (2 * t ** 3 - 3 * t ** 2 + 1) * start + (t ** 3 - 2 * t ** 2 + t) * long * away + (3 * t ** 2 - 2 * t ** 3) * end + (t ** 3 - t ** 2) * long * into


def no_wider(far, most, soft=0.003):
    """`far` where it is well under `most`, and `most` where it would go over it, with a soft bend from one to the other."""
    return most - soft * np.logaddexp(0, (most - far) / soft)


def closest(points, corners):
    """The nearest place of a triangle (... x 3 x 3) to a point (... x 3), as the shares of its three corners, and how far it is, squared."""
    a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]
    ab, ac, ap = b - a, c - a, points - a
    aa, bb, cc, p, q = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)
    size = np.where(np.abs(aa * cc - bb * bb) < 1e-18, 1e-18, aa * cc - bb * bb)
    v, w = (cc * p - bb * q) / size, (aa * q - bb * p) / size
    shares = np.stack([1 - v - w, v, w], axis=-1)
    gap = points - (shares[..., None] * corners).sum(axis=-2)
    best = np.where((shares >= 0).all(axis=-1), dot(gap, gap), np.inf)
    for one, two in ((0, 1), (1, 2), (2, 0)):
        side = corners[..., two, :] - corners[..., one, :]
        t = np.clip(dot(points - corners[..., one, :], side) / np.maximum(dot(side, side), 1e-18), 0, 1)
        gap = points - corners[..., one, :] - t[..., None] * side
        far, edge = dot(gap, gap), np.zeros(shares.shape)
        edge[..., one], edge[..., two] = 1 - t, t
        nearer = far < best
        shares, best = np.where(nearer[..., None], edge, shares), np.where(nearer, far, best)
    return shares, best


# What `ready` keeps of the surfaces asked last, and of how many.
READY, READY_MOST = {}, 8


def ready(surface):
    """What the search for the nearest triangle needs of a surface: its corners, the middles, one corner of each and the two sides that leave it, the products of
    these. It is kept, for while a garment is cut the same skin is asked hundreds of times; and it is known by what it holds, for the cloth moves in between."""
    points, triangles = np.ascontiguousarray(surface.points, dtype=float), np.ascontiguousarray(surface.triangles)
    key = hash((points.shape, triangles.shape, points.tobytes(), triangles.tobytes()))
    if key in READY:
        READY[key] = READY.pop(key)
        return READY[key]
    corners = points[triangles]
    a = corners[:, 0]
    ab, ac = corners[:, 1] - a, corners[:, 2] - a
    aa, bb, cc = dot(ab, ab), dot(ab, ac), dot(ac, ac)
    size = aa * cc - bb * bb
    READY[key] = SimpleNamespace(corners=corners, middle=corners.mean(axis=1), a=a, ab=ab, ac=ac, products=np.stack([aa, bb, cc, np.where(np.abs(size) < 1e-18, 1e-18, size)]),
                                 tree=None, heaps=None)
    while len(READY) > READY_MOST:
        READY.pop(next(iter(READY)))
    return READY[key]


def nearest_of(points, known, tried):
    """Which of the triangles `tried` for each point (n x k numbers) is the nearest to it. It asks what `closest` asks, but only how far each is, and that follows from three products
    of the way to a corner with the two sides that leave it: a tenth of the time."""
    way = points[:, None] - known.a[tried]
    p, q, far = (np.einsum("nkx,nkx->nk", way, other) for other in (known.ab[tried], known.ac[tried], way))
    aa, bb, cc, size = known.products[:, tried]
    v, w = (cc * p - bb * q) / size, (aa * q - bb * p) / size
    t = np.clip(p / np.maximum(aa, 1e-18), 0, 1)
    best = far + t * (t * aa - 2 * p)
    t = np.clip(q / np.maximum(cc, 1e-18), 0, 1)
    best = np.fmin(best, far + t * (t * cc - 2 * q))
    # The third side leaves the second corner.
    r, long = q - p - bb + aa, aa - 2 * bb + cc
    t = np.clip(r / np.maximum(long, 1e-18), 0, 1)
    best = np.fmin(best, far - 2 * p + aa + t * (t * long - 2 * r))
    best = np.where((v >= 0) & (w >= 0) & (v + w <= 1), far - v * p - w * q, best)
    return np.where(np.isnan(best), np.inf, best).argmin(axis=1)


def heaps(places, cube):
    """Places by the cubes, `cube` metres wide, that they lie in: their numbers heap after heap, where in those each heap starts and how many it has, the middle of each heap, and how
    far its farthest place is from that."""
    cell = np.floor(np.nan_to_num(places) / cube).astype(np.int64)
    cell -= cell.min(axis=0)
    many = cell.max(axis=0) + 1
    cell = cell @ (1, many[0], many[0] * many[1])
    order = np.argsort(cell, kind="stable")
    start = np.flatnonzero(np.diff(cell[order], prepend=-1))
    count = np.diff(np.append(start, len(places)))
    middle = np.add.reduceat(places[order], start) / count[:, None]
    wide = np.maximum.reduceat(np.linalg.norm(places[order] - np.repeat(middle, count, axis=0), axis=1), start)
    return order, start, count, middle, wide


def nearest_few(points, surface, among=24, cubes=(0.08, 0.03)):
    """The `among` triangles of a surface whose middles are nearest to each point (n x among numbers). They are looked for only in the heaps of triangles that may hold them, for
    all points of a heap at once: to ask every triangle took nine tenths of the time of a whole garment. `cubes`: how wide the heaps of points and those of triangles are."""
    points, known = np.asarray(points, float), ready(surface)
    middle = known.middle
    among = min(among, len(middle))
    tried = np.zeros((len(points), among), np.int64)
    if not len(points):
        return tried
    if cKDTree is not None:
        if known.tree is None:
            known.tree = cKDTree(np.where(np.isfinite(middle), middle, 1e6))
        return known.tree.query(np.nan_to_num(points), among)[1].reshape(tried.shape)
    if known.heaps is None or known.heaps[0] != cubes[1]:
        known.heaps = cubes[1], heaps(middle, cubes[1])
    (asked, first, many, here, wide), (heaped, _, count, there, high) = heaps(points, cubes[0]), known.heaps[1]
    middle = middle[heaped]
    size = (middle ** 2).sum(axis=1)
    apart = np.sqrt(np.maximum((here ** 2).sum(axis=1)[:, None] - 2 * here @ there.T + (there ** 2).sum(axis=1), 0))
    # Seen from the middle of a heap of points, as many as are wanted lie so near; and what lies farther than that and twice the way to its farthest point is for none of them.
    order = np.argsort(apart + high, axis=1)
    enough = (np.cumsum(count[order], axis=1) >= among).argmax(axis=1)
    row = np.arange(len(first))
    limit = (apart + high)[row, order[row, enough]] + 2 * wide + 1e-6
    for start, end, wanted in zip(first, first + many, apart - high <= limit[:, None]):
        may = np.flatnonzero(np.repeat(wanted, count))
        theirs, size_ = middle[may].T, size[may]
        for begin in range(start, end, 400):
            own = asked[begin:min(begin + 400, end)]
            # The square of how far they are, but for what is the same for all triangles.
            far = size_ - 2 * points[own] @ theirs
            tried[own] = heaped[may[np.argpartition(far, among - 1, axis=1)[:, :among]]]
    return tried


def nearest_by_tree(points, surface):
    """The triangle of a surface nearest to each point (n x 1 numbers) by the tree that Blender has, or None outside of Blender. It is exact where triangles are large, and for
    thousands of points many times as quick as their middles; for a few it is not, as the tree is made anew."""
    try:
        from mathutils.bvhtree import BVHTree
    except ImportError:
        return None
    tree = BVHTree.FromPolygons(np.asarray(surface.points, float).tolist(), np.asarray(surface.triangles).tolist(), all_triangles=True)
    # (A place that no triangle uses, such as those left over at the end of a cord, may be nowhere: the tree finds nothing for it.)
    return np.array([tree.find_nearest(point)[2] or 0 for point in points.tolist()], np.int64).reshape(-1, 1)


def near(points, surface, among=24, tried=None):
    """The nearest place of a surface to each point: the triangle, the shares of its corners and the place. Only the `among` triangles whose middles are nearest are looked at:
    those of a garment are small beside how far apart things lie here. Who asks again and again for points that hardly move gives the ones to be `tried` (see `nearest_few`)."""
    points, known = np.asarray(points, float), ready(surface)
    if tried is None:
        tried = nearest_by_tree(points, surface) if len(points) > 1500 else None
        tried = nearest_few(points, surface, among) if tried is None else tried
    triangle, shares, place = np.zeros(len(points), np.int64), np.zeros((len(points), 3)), np.zeros((len(points), 3))
    for start in range(0, len(points), 2000):
        part = slice(start, start + 2000)
        best = nearest_of(points[part], known, tried[part])
        triangle[part] = tried[part][np.arange(len(best)), best]
        corners = known.corners[triangle[part]]
        shares[part] = closest(points[part], corners)[0]
        place[part] = (shares[part][:, :, None] * corners).sum(axis=1)
    return triangle, shares, place


def normals_of(points, triangles, place=None):
    """The normal of each point; of the points at one place, given their numbers, the same one."""
    place = np.arange(len(points)) if place is None else place
    corners = points[triangles]
    face, total = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), np.zeros((int(place.max()) + 1, 3))
    for corner in range(3):
        np.add.at(total, place[triangles[:, corner]], face)
    return unit(total)[place]


def beside(points, line, reach):
    """Which points lie within `reach` metres of a line of places, how far each of them is from it and how far along it (0..1)."""
    line = np.asarray(line, float)
    some = np.flatnonzero(((points > line.min(axis=0) - reach) & (points < line.max(axis=0) + reach)).all(axis=1))
    points = points[some]
    long = np.linalg.norm(np.diff(line, axis=0), axis=1)
    far, along, gone = np.full(len(some), np.inf), np.zeros(len(some)), 0.0
    for one, two, size in zip(line[:-1], line[1:], long):
        # How far it is, squared, from the way to the first end and its share along the piece of the line.
        way = points - one
        on_it = way @ (two - one)
        t = np.clip(on_it / max(size, 1e-9) ** 2, 0, 1)
        away = np.einsum("nx,nx->n", way, way) + t * (t * size ** 2 - 2 * on_it)
        nearer = away < far
        far, along = np.where(nearer, away, far), np.where(nearer, gone + t * size, along)
        gone += size
    return some, np.sqrt(np.maximum(far, 0)), along / gone


def samples(surface, fine=4):
    """Points spread over the triangles of a surface."""
    a, b = np.meshgrid(np.arange(fine + 1), np.arange(fine + 1))
    inside = a + b <= fine
    shares = np.stack([a[inside], b[inside], fine - a[inside] - b[inside]], axis=1) / fine
    return np.einsum("sc,tcx->stx", shares, surface.points[surface.triangles]).reshape(-1, 3)


# ---- a body in rounds: how far a surface stands from an axis, by the height along it and the angle about it

ANGLES = np.linspace(-np.pi, np.pi, 96, endpoint=False)

# What is no neck in a round of one (see `but_the_chin`): what lies so many times as far off as most of it.
CHIN = 1.25


def rounds(surface, origin, axes, heights, angles=ANGLES, outer=True):
    """(heights x angles) metres from the axis to the surface, the angle from the front (0) towards across; NaN where a ray meets nothing.
    With `outer` the last thing it meets counts, else the first."""
    corners = ((surface.points - origin) @ axes.T)[surface.triangles]
    way, out = np.stack([np.sin(angles), np.cos(angles)], axis=1)[:, None], np.full((len(heights), len(angles)), np.nan)
    low, high = corners[:, :, 2].min(axis=1), corners[:, :, 2].max(axis=1)
    for row, height in enumerate(heights):
        cut = corners[(low <= height) & (high > height)]
        if not len(cut):
            continue
        above, number = cut[:, :, 2] > height, np.arange(len(cut))
        alone = np.where(above.sum(axis=1) == 1, above.argmax(axis=1), (~above).argmax(axis=1))
        one, ends = cut[number, alone], []
        for other in (1, 2):
            two = cut[number, (alone + other) % 3]
            ends.append((one + ((height - one[:, 2]) / (two[:, 2] - one[:, 2]))[:, None] * (two - one))[:, :2])
        start, side = ends[0], ends[1] - ends[0]
        turn = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        size = turn(way, side[None])
        t = -turn(way, start[None]) / np.where(np.abs(size) < 1e-12, np.nan, size)
        far = dot(way, start[None] + t[..., None] * side[None])
        far = np.where((t >= -1e-6) & (t <= 1 + 1e-6) & (far > 0), far, np.nan)
        met = np.isfinite(far).any(axis=1)
        out[row, met] = (np.nanmax if outer else np.nanmin)(far[met], axis=1)
    return out


def but_the_chin(far):
    """Rounds of a neck without the chin (NaN there): a full one comes down before a short neck, and a ray to the front goes on to it."""
    with np.errstate(invalid="ignore"):
        return np.where(far > CHIN * np.nanmedian(far), np.nan, far)


def filled(radius):
    """Rounds with their holes closed from what lies beside: round the axis first, then from the heights above and below."""
    out, count = radius.copy(), radius.shape[1]
    whole = np.isfinite(radius).mean(axis=1) > 0.3
    if not whole.any():
        raise ValueError("no round of the body was met: the axis lies outside of it")
    for row in np.flatnonzero(whole):
        there = np.flatnonzero(np.isfinite(radius[row]))
        out[row] = np.interp(np.arange(count), there, radius[row, there], period=count)
    for angle in range(count):
        out[~whole, angle] = np.interp(np.flatnonzero(~whole), np.flatnonzero(whole), out[whole, angle])
    return out


def softened(radius, waves, rows=0.0, even=True):
    """Rounds evened out: of the forms round the axis only the big ones stay (`waves` of them, fading), over the heights a mean of
    `rows` to each side; `even` makes the two sides of the body the same."""
    count = radius.shape[1]
    if even:
        radius = (radius + radius[:, -np.arange(count) % count]) / 2
    kept = np.exp(-0.5 * (np.arange(count // 2 + 1) / waves) ** 2)
    out = np.fft.irfft(np.fft.rfft(radius, axis=1) * kept, count, axis=1)
    if rows:
        steps = np.arange(-int(3 * rows), int(3 * rows) + 1)
        share = np.exp(-0.5 * (steps / rows) ** 2)
        # Past the first and the last height the line goes on as it was going, else the ends would be drawn in.
        ends = lambda line: np.concatenate([2 * line[0] - line[1:steps.max() + 1][::-1], line, 2 * line[-1] - line[-steps.max() - 1:-1][::-1]])
        out = np.stack([np.convolve(ends(out[:, angle]), share / share.sum(), "valid") for angle in range(count)], axis=1)
    return out


def spanned(radius, angles=ANGLES):
    """Rounds as cloth lies on them: it touches what stands out and goes straight over the hollows between (the hull of each round)."""
    turned = np.cos(angles[:, None] - angles[None, :])
    reach = (radius[:, None, :] * turned[None]).max(axis=2)
    return np.where(turned > 0.05, reach[:, None, :] / np.maximum(turned, 0.05)[None], np.inf).min(axis=2)


def carried_up(heights, met):
    """The rounds of shorts or trousers over their upper edge too, which is lower in front than behind: at each way round the body the line goes on as it was a
    little under its own edge, and is not filled from the sides. Also the row of that place for each angle, -1 where nothing was met."""
    out, last = np.full(met.shape, np.nan), np.full(met.shape[1], -1)
    for angle in range(met.shape[1]):
        seen = np.flatnonzero(np.isfinite(met[:, angle]))
        if len(seen):
            last[angle] = row = max(seen[-1] - 2, seen[0])
            out[:, angle] = np.interp(heights, heights[seen], met[seen, angle])
            out[row:, angle] = out[row, angle]
    return out, last


class Rounds:
    """Rounds one can ask at any height and angle, and turn back into places."""

    def __init__(self, origin, axes, heights, radius):
        self.origin, self.axes, self.heights, self.radius = np.asarray(origin, float), axes, np.asarray(heights, float), radius

    def far(self, height, angle):
        row = np.clip(np.interp(height, self.heights, np.arange(len(self.heights))), 0, len(self.heights) - 1.000001)
        column = (np.asarray(angle) + np.pi) / (2 * np.pi) * self.radius.shape[1]
        r, c = np.floor(row).astype(int), np.floor(column).astype(int)
        s, t = row - r, column - c
        wide, down = self.radius.shape[1], np.minimum(r + 1, len(self.heights) - 1)
        return ((1 - s) * ((1 - t) * self.radius[r, c % wide] + t * self.radius[r, (c + 1) % wide])
                + s * ((1 - t) * self.radius[down, c % wide] + t * self.radius[down, (c + 1) % wide]))

    def at(self, height, angle, more=0.0):
        height, angle = np.broadcast_arrays(np.asarray(height, float), np.asarray(angle, float))
        far = self.far(height, angle) + more
        return self.origin + np.stack([far * np.sin(angle), far * np.cos(angle), height], axis=-1) @ self.axes

    def normal(self, height, angle):
        """The way out of the surface there, from the places beside."""
        up = self.at(np.asarray(height) + 0.001, angle) - self.at(np.asarray(height) - 0.001, angle)
        round_ = self.at(height, np.asarray(angle) + 0.02) - self.at(height, np.asarray(angle) - 0.02)
        return unit(np.cross(round_, up))

    def angle(self, points):
        local = (points - self.origin) @ self.axes.T
        return np.arctan2(local[..., 0], local[..., 1])

    def height(self, points):
        return (points - self.origin) @ self.axes[2]


# ---- a garment while it is cut

class Cloth:
    """A garment being cut. `at` holds its places (n x 3); a piece is a grid of numbers of places, rows from the hem up and columns to the
    right as one looks at the cloth from outside, -1 where the grid has no cloth. Two pieces sewn together share the places of the seam. What is in
    `hidden` has no pattern: it lies on a plain patch of the map, the ground colour of the garment or the one `plain` names for it."""

    def __init__(self):
        self.at, self.pieces, self.twin, self.hidden, self.plain = np.zeros((0, 3)), {}, np.zeros(0, np.int64), set(), {}
        # What is sewn on flat, a band, a pocket, by the piece it lies on: it shares that one's place on the map (its `uv` is in the metres of the other).
        self.upon = {}
        # What goes in every pose as other places do: (places, those others (k x m), the share of each (k x m)).
        self.like = []

    def more(self, count):
        """Numbers of `count` new places."""
        first = len(self.at)
        self.at = np.concatenate([self.at, np.full((count, 3), np.nan)])
        self.twin = np.concatenate([self.twin, np.arange(first, first + count)])
        return np.arange(first, first + count)

    def piece(self, name, grid, there=None, **about):
        """A piece from a grid; the places it does not share yet (-1) are made, where `there` says that the grid has cloth."""
        grid = np.asarray(grid).copy()
        fresh = (grid < 0) & (True if there is None else there)
        grid[fresh] = self.more(int(fresh.sum()))
        self.pieces[name] = SimpleNamespace(name=name, grid=grid, uv=None, **about)
        return grid

    def pair(self, one, two):
        """Tells which places are the same one on the other side of the body."""
        one, two = np.ravel(one), np.ravel(two)
        good = (one >= 0) & (two >= 0)
        self.twin[one[good]], self.twin[two[good]] = two[good], one[good]

    def quads(self, *names):
        """The faces (q x 4 numbers of places, seen from outside), of some pieces or of all."""
        out = []
        for name in names or self.pieces:
            g = self.pieces[name].grid
            some = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], axis=-1).reshape(-1, 4)
            out.append(some[(some >= 0).all(axis=1)])
        return np.concatenate(out)

    def triangles(self, *names):
        quads = self.quads(*names)
        return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

    def edges(self, *names):
        """The threads of the grids as pairs (a place, a neighbour of it), each thread twice, once from each of its ends."""
        quads = self.quads(*names)
        sides = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
        once = np.unique(np.sort(sides[sides[:, 0] != sides[:, 1]], axis=1), axis=0)
        return np.concatenate([once, once[:, ::-1]])

    def normals(self, *names):
        return normals_of(self.at, self.triangles(*names))

    def mean(self, values, edges):
        """For each place the mean of its neighbours."""
        total, count = np.zeros(values.shape), np.bincount(edges[:, 0], minlength=len(values)).astype(float)
        np.add.at(total, edges[:, 0], values[edges[:, 1]])
        return np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], values)

    def evened(self, weight, rounds, edges, volume=True):
        """The places evened out by `weight` (n, 0..1): with `volume` the small forms go and the big ones stay (Taubin 1995)."""
        for _ in range(rounds):
            for step in (0.5, -0.53) if volume else (0.5,):
                self.at = self.at + step * weight[:, None] * (self.mean(self.at, edges) - self.at)

    def mirrored(self):
        """Both sides of the body made the same."""
        self.at = (self.at + self.at[self.twin] * FLIP) / 2


def places_of(points):
    """The number of the place of each point: the file splits a point at every seam of the map."""
    return np.unique(np.round(points / 1e-4).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def unfolded(surface, gives, most=42.0, tight=0.015, rounds=60):
    """How far the points of a skin that `gives` holds go (n x 3) until no two faces there meet in a fold: what an old collar hid lies in small ones, and a lower neckline
    shows them. A fold is a bend of more than `most` degrees that is `tight`, so narrow that a round of that radius would do it: large faces round a neck meet at such an
    angle too, and there it is the shape. Only the points of a fold and those beside them move, each towards the middle of its neighbours; the edge of the skin stays."""
    place = places_of(surface.points)
    some = gives[surface.triangles].any(axis=1)
    faces = place[surface.triangles[some]]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    first = np.unique(place, return_index=True)[1]
    was = surface.points[first]
    if not len(faces):
        return np.zeros(surface.points.shape)
    sides = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort(sides.T)
    sides, owner = sides[order], owner[order]
    twin = np.flatnonzero((sides[1:] == sides[:-1]).all(axis=1))
    single = np.ones(len(sides), bool)
    single[twin] = single[twin + 1] = False
    free = np.zeros(len(was), bool)
    free[place[gives]] = True
    free[sides[single]] = False
    lines = np.unique(sides, axis=0)
    count = np.maximum(np.bincount(lines.ravel(), minlength=len(was)), 1)
    at = was.copy()
    for _ in range(rounds):
        corner = at[faces]
        normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        area = np.linalg.norm(normal, axis=1)
        one, two = owner[twin], owner[twin + 1]
        bend = np.arccos(np.clip(dot(unit(normal)[one], unit(normal)[two]), -1, 1))
        # From the middle of one face to that of the other, square to the side they share.
        apart = (area[one] + area[two]) / 3 / np.maximum(np.linalg.norm(at[sides[twin, 0]] - at[sides[twin, 1]], axis=1), 1e-9)
        sharp = (bend > np.radians(most)) & (apart < tight * bend)
        fold = np.zeros(len(was))
        fold[np.concatenate([sides[twin[sharp]].ravel(), faces[one[sharp]].ravel(), faces[two[sharp]].ravel()])] = 0.5
        if not (fold[free] > 0).any():
            break
        beside = np.zeros(len(was))
        np.maximum.at(beside, lines.ravel(), 0.5 * fold[lines[:, ::-1]].ravel())
        middle = np.stack([np.bincount(lines.ravel(), at[lines[:, ::-1]].reshape(-1, 3)[:, axis], minlength=len(was)) for axis in range(3)], axis=1) / count[:, None]
        at += (np.maximum(fold, beside) * free)[:, None] * (middle - at)
    return (at - was)[place]


def notches_filled(surface, near, longest=0.045, widest=np.radians(115)):
    """Triangles (n x 3 numbers of points) that close the notches in the open edge of the skin. Under the old clothes the file threw the skin away face by face, and here and
    there a gap goes up from its edge to where a new neckline is. They are laid between the points there are, the sharpest corner of the edge first; `near` (a bool a point)
    says which corners may be closed."""
    points, place = surface.points, places_of(surface.points)
    normal = normals_of(points, surface.triangles, place)
    sides = surface.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    there = set(map(tuple, place[sides].tolist()))
    # The open edge as steps from place to place, the skin on the left hand; with the points of the face each step belongs to, for their spot on the map.
    ahead = {}
    for one, two in sides[[one != two and (two, one) not in there for one, two in place[sides].tolist()]].tolist():
        ahead.setdefault(place[one], []).append((one, two))
    back = {}
    for steps in ahead.values():
        for one, two in steps:
            back.setdefault(place[two], []).append((one, two))

    def corner(middle):
        """How sharp the edge turns at a place and the triangle that would close it, if it may be closed."""
        if len(back.get(middle, ())) != 1 or len(ahead.get(middle, ())) != 1 or not near[back[middle][0][1]]:
            return None
        (before, at_), (_, after) = back[middle][0], ahead[middle][0]
        one, two = points[before] - points[at_], points[after] - points[at_]
        flat = np.cross(points[at_] - points[after], points[before] - points[after])
        turn = np.arccos(np.clip(unit(one) @ unit(two), -1, 1))
        if place[before] == place[after] or np.linalg.norm(one - two) > longest or turn > widest or unit(flat) @ normal[at_] < 0.3:
            return None
        return turn, (after, at_, before)

    found, waiting = [], {middle: corner(middle) for middle in list(ahead)}
    while True:
        open_ = [(found_[0], middle) for middle, found_ in waiting.items() if found_]
        if not open_:
            return np.array(found, dtype=np.int64).reshape(-1, 3)
        middle = min(open_)[1]
        after, at_, before = waiting[middle][1]
        found.append((after, at_, before))
        first, last = place[before], place[after]
        ahead[first].remove(next(step for step in ahead[first] if place[step[1]] == middle))
        back[last].remove(next(step for step in back[last] if place[step[0]] == middle))
        ahead.pop(middle), back.pop(middle)
        closing = next((step for step in ahead.get(last, ()) if place[step[1]] == first), None)
        if closing:
            # The last corner of a hole: nothing is open there any more.
            ahead[last].remove(closing), back[first].remove(closing)
        else:
            ahead[first].append((before, after)), back[last].append((before, after))
        waiting.pop(middle)
        for beside_ in (first, last):
            waiting[beside_] = corner(beside_)


def spots_beside(points, faces, spots, maps, new, wide=2.5):
    """Where on the map the corners of `new` faces lie (m x 3 numbers of `points`), and which face each goes on from: (m x 3 x 2, m). The `faces` there are (n x 3) have the
    `spots` of their corners (n x 3 x 2) and the number of their map in `maps` (n). A corner of the torn skin may belong to another island than the next one, and a face from one
    to the other lies right across the map, over the face of the person too. So a new face takes the spots of one island only: those its corners have if they lie together, or
    those of a neighbour, whose part of the map goes on over it; and where another face lies there already, or the map ends, a small spot inside of the neighbour."""
    area = lambda flat: (flat[..., 1, 0] - flat[..., 0, 0]) * (flat[..., 2, 1] - flat[..., 0, 1]) - (flat[..., 1, 1] - flat[..., 0, 1]) * (flat[..., 2, 0] - flat[..., 0, 0])
    sides = lambda some: np.linalg.norm(some - np.roll(some, -1, axis=-2), axis=-1)
    faces, spots, maps, place, first = faces.copy(), np.array(spots, float), np.array(maps), places_of(points), len(faces)
    usual = np.median(sides(spots).max(axis=1) / np.maximum(sides(points[faces]).max(axis=1), 1e-9))
    # Ten spots well inside a triangle, as shares of its corners.
    inner = 0.06 + 0.82 * np.array([(a, b, 3 - a - b) for a in range(4) for b in range(4 - a)]) / 3
    # What a point has in the file, and which face has which side.
    has, beside = np.full((len(points), 2), np.nan), {}
    has[faces.ravel()] = spots.reshape(-1, 2)
    for number, step in enumerate(place[faces].tolist()):
        for turn in range(3):
            beside[step[turn], step[(turn + 1) % 3]] = number, turn

    def free(flat, number):
        """Whether a triangle of the map may be taken by a new face beside the face `number`: it is no longer than its sides ask for, turned as that one, and nothing lies there."""
        if (flat < 0).any() or (flat > 1).any() or area(flat) * area(spots[number]) <= 0:
            return False
        near_ = np.flatnonzero((maps == maps[number]) & (spots.min(axis=1) < flat.max(axis=0)).all(axis=1) & (spots.max(axis=1) > flat.min(axis=0)).all(axis=1))
        asked, there = (inner @ flat)[None], spots[near_]
        turned = np.sign(area(there))[:, None]
        cross = lambda one, two: (two[:, None, 0] - one[:, None, 0]) * (asked[..., 1] - one[:, None, 1]) - (two[:, None, 1] - one[:, None, 1]) * (asked[..., 0] - one[:, None, 0])
        return not np.all([cross(there[:, turn], there[:, (turn + 1) % 3]) * turned > 0 for turn in range(3)], axis=0).any()

    found, own = [], []
    for corners in np.asarray(new):
        at, tried = points[corners], []
        for turn in range(3):
            one, two, three = np.roll(np.arange(3), -turn)
            number, start = beside.get((place[corners[two]], place[corners[one]]), (None, 0))
            if number is None:
                continue
            # Its side from `two` to `one`, and its third corner.
            to_two, to_one, to_last = np.roll(np.arange(3), -start)
            flat, solid = spots[number], points[faces[number]]
            long = np.linalg.norm(at[two] - at[one])
            way = (at[two] - at[one]) / max(long, 1e-9)
            along = lambda some: (some - at[one]) @ way
            high = lambda some: np.linalg.norm(some - at[one] - along(some) * way)
            side = (flat[to_two] - flat[to_one]) / max(long, 1e-9)
            up = (flat[to_last] - flat[to_one] - along(solid[to_last]) * side) / max(high(solid[to_last]), 1e-9)
            spot = np.zeros((3, 2))
            spot[[one, two, three]] = flat[to_one], flat[to_two], flat[to_one] + along(at[three]) * side - high(at[three]) * up
            tried.append((number, spot))
        if not tried:
            raise ValueError("a new face touches none of the others")
        fits = lambda flat: (sides(flat) < wide * usual * sides(at)).all()
        chosen = next(((number, flat) for number, flat in [(tried[0][0], has[corners])] + tried if fits(flat) and free(flat, number)), None)
        if chosen is None:
            number = max(tried, key=lambda some: abs(area(spots[some[0]])))[0]
            middle = spots[number].mean(axis=0)
            chosen = number, middle + 0.25 * min(1.0, usual * sides(at).max() / max(sides(spots[number]).max(), 1e-9)) * (spots[number] - middle)
        number, flat = chosen
        found.append(flat), own.append(number if number < first else own[number - first])
        for turn in range(3):
            beside[place[corners[turn]], place[corners[(turn + 1) % 3]]] = len(faces), turn
        faces, spots, maps = np.concatenate([faces, corners[None]]), np.concatenate([spots, flat[None]]), np.append(maps, maps[number])
    return np.array(found).reshape(-1, 3, 2), np.array(own, dtype=np.int64)


def open_rings(surface):
    """The open edges of a garment (collar, sleeves, hem), each as the places on it (n x 3), the longest first."""
    place = places_of(surface.points)
    corner = place[surface.triangles]
    sides = np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), axis=1)
    found, seen = np.unique(sides[sides[:, 0] != sides[:, 1]], axis=0, return_counts=True)
    rim = found[seen == 1]
    ring = np.arange(place.max() + 1)
    while True:
        low = np.minimum(ring[rim[:, 0]], ring[rim[:, 1]])
        was = ring.copy()
        np.minimum.at(ring, rim[:, 0], low)
        np.minimum.at(ring, rim[:, 1], low)
        if (was == ring).all():
            break
    at = np.zeros((place.max() + 1, 3))
    at[place] = surface.points
    on = np.unique(rim)
    return sorted((at[on[ring[on] == number]] for number in np.unique(ring[on])), key=len, reverse=True)


def pieces_of(surface):
    """The number of the piece each point belongs to: what hangs together by its triangles."""
    piece = np.arange(len(surface.points))
    while True:
        low = piece[surface.triangles].min(axis=1)
        was = piece.copy()
        for corner in range(3):
            np.minimum.at(piece, surface.triangles[:, corner], low)
        piece = piece[piece]
        if (was == piece).all():
            return np.unique(piece, return_inverse=True)[1].ravel()


def met_from_the_front(surface, x, z):
    """The first place of a surface one meets going straight into it from in front, at each (x, z)."""
    corners = surface.points[surface.triangles]
    a, b, c = (corners[:, end][:, [0, 2]] for end in range(3))
    turn = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    size = turn(b - a, c - a)
    flat = np.abs(size) < 1e-10
    away = np.stack([np.ravel(x), np.ravel(z)], axis=1)[:, None] - a[None]
    s = turn(away, (c - a)[None]) / np.where(flat, 1, size)
    t = turn((b - a)[None], away) / np.where(flat, 1, size)
    inside = (s > -1e-6) & (t > -1e-6) & (s + t < 1 + 1e-6) & ~flat
    deep = corners[None, :, 0, 1] * (1 - s - t) + corners[None, :, 1, 1] * s + corners[None, :, 2, 1] * t
    deep = np.where(inside, deep, np.inf).min(axis=1)
    out = np.stack([np.ravel(x), deep, np.ravel(z)], axis=1)
    lost = ~np.isfinite(deep)
    if lost.any():
        out[lost, 1] = np.min(out[~lost, 1]) if (~lost).any() else 0.0
        out[lost] = near(out[lost], surface)[2]
    return out


def met_near(surface, places, behind=0.03):
    """The place of a surface one meets going into it from in front at each of some places. Beside a neck one meets nothing, or the back of the shoulders: where it lies more than
    `behind` metres behind the place that asks, the nearest place of the surface counts instead."""
    places = np.asarray(places, float)
    flat = places.reshape(-1, 3)
    met = met_from_the_front(surface, flat[:, 0], flat[:, 2])
    lost = (np.abs(met - flat)[:, [0, 2]] > 1e-6).any(axis=1) | (met[:, 1] > flat[:, 1] + behind)
    if lost.any():
        met[lost] = near(flat[lost], surface)[2]
    return met.reshape(places.shape)


def laid_on(surface, points, lift):
    """Points set down on the nearest place of a garment, `lift` metres off it."""
    if not hasattr(surface, "normals"):
        surface.normals = normals_of(surface.points, surface.triangles, places_of(surface.points))
    triangle, shares, place = near(points, surface)
    return place + lift * unit((shares[:, :, None] * surface.normals[surface.triangles[triangle]]).sum(axis=1))


def missing(skin, points, gap):
    """How far points are from standing `gap` metres (one number, or one a point) over the nearest place of the skin (0 for those that do), and which way is out of it."""
    triangle, shares, place = near(points, skin)
    normal = unit((shares[:, :, None] * skin.normals[skin.triangles[triangle]]).sum(axis=1))
    over = dot(points - place, normal)
    # Beside the torn edge of the skin the nearest place is that edge, and the way to it goes aside: nothing lies under the point there.
    beside = np.linalg.norm(points - place - over[:, None] * normal, axis=1) > 0.004
    return np.where(beside, 0, np.clip(gap - over, 0, 0.012)), normal


def off_skin(skin, points, gap):
    """Points moved out of the skin until they stand `gap` metres (one number, or one a point) over the nearest place of it."""
    far, normal = missing(skin, points, gap)
    return points + far[:, None] * normal


def no_less(line, soft=1.2):
    """A round of numbers (the last beside the first) made even without being less anywhere: what has to be somewhere is there, and it comes and goes gently."""
    step = np.arange(-2, 3)
    share = np.exp(-0.5 * (step / soft) ** 2)
    most = np.stack([np.roll(line, move) for move in step]).max(axis=0)
    return sum(part * np.roll(most, move) for part, move in zip(share / share.sum(), step))


def over_skin(cloth, skin, weight, gap, *names):
    """Lifts the cloth off the skin under it: wherever a point of the skin stands less than `gap` (one for all, or one for each) under a face, the corners of
    the face go up. It is the skin that is asked, not the cloth: the edge of the skin is torn, and it came through between two places of it."""
    faces = cloth.triangles(*names)
    surface = SimpleNamespace(points=cloth.at, triangles=faces)
    low, high = cloth.at[np.unique(faces)].min(axis=0) - 0.01, cloth.at[np.unique(faces)].max(axis=0) + 0.01
    some = ((skin > low) & (skin < high)).all(axis=1)
    skin, gap = skin[some], np.broadcast_to(gap, len(skin))[some]
    if not len(skin):
        return
    triangle, shares, place = near(skin, surface, 12)
    normal = unit((shares[:, :, None] * cloth.normals(*names)[faces[triangle]]).sum(axis=1))
    away = skin - place
    over = dot(away, normal)
    # Past the neckline the skin is in the open: there the nearest place of the cloth is its edge and the way to it goes aside.
    under = (np.linalg.norm(away - over[:, None] * normal, axis=1) < 0.002) & (over > -gap) & (over < 0.03)
    lift = np.zeros(len(cloth.at))
    np.maximum.at(lift, faces[triangle[under]].ravel(), np.repeat((over + gap)[under], 3))
    cloth.at += (lift * (weight > 0))[:, None] * cloth.normals(*names)


def stands_at(look, share):
    """The height at a share of how tall somebody is, from the soles (0) to the crown (1). The soles are not at 0 on who has got shorter or longer legs; and whose skin is not `whole`
    has no feet in the old shoes, so there these tell."""
    low = min(part.points[:, 2].min() for part in (look.skin, None if getattr(look, "whole", True) else getattr(look, "shoes", None)) if part)
    return low + share * (look.skin.points[:, 2].max() - low)


def coons(bottom, top, left, right, fade=1.0):
    """A sheet stretched in a frame of four lines of places. How its two sides bend is felt all the way across, or with a greater `fade` only near them: below a low
    neckline the sheet stood up over it, for the armholes beside it go on to the shoulder."""
    u, v = np.linspace(0, 1, len(bottom))[None, :, None], np.linspace(0, 1, len(left))[:, None, None]
    bends = [side[:, None] - (1 - v) * bottom[end] - v * top[end] for side, end in ((left, 0), (right, -1))]
    return (1 - v) * bottom[None] + v * top[None] + (1 - u) ** fade * bends[0] + u ** fade * bends[1]


def turned_in(cloth, name, ring, above, thick, deep):
    """The edge of a garment folded in: from `ring` (places of the open edge, to the right as seen from outside) round a lip `thick` metres
    wide and `deep` metres up on the inside. `above` are the places next to the ring up the cloth."""
    closed = ring[0] == ring[-1]
    normal = cloth.normals(*[piece for piece in cloth.pieces if piece not in cloth.hidden])[ring]
    down = unit(cloth.at[ring] - cloth.at[above])
    normal = unit(normal - dot(normal, down)[:, None] * down)
    grid = np.full((4, len(ring)), -1)
    grid[3] = ring
    if closed:
        grid[:, :-1] = cloth.piece(name, grid[:, :-1])
        grid[:, -1] = grid[:, 0]
    grid = cloth.piece(name, grid)
    at = cloth.at[ring]
    # (Thick cloth comes round its edge in a roll that stands a little out before the rest, as what is folded and sewn does; thin cloth lies flat.)
    roll = np.clip((thick - 0.0036) / 0.0030, 0, 1)
    cloth.at[grid[2]] = at - (0.45 - 0.25 * roll) * thick * normal + (0.42 + 0.14 * roll) * thick * down
    cloth.at[grid[1]] = at - thick * normal + 0.05 * thick * down
    cloth.at[grid[0]] = at - (thick + 0.0006) * normal - deep * down
    cloth.hidden.add(name)
    return grid


# ---- the pieces laid flat, in metres, along the grain

def least(count, one, two, step, weight, pins, level=0.0):
    """The numbers (count) whose differences over the pairs (one, two) are nearest to `step`, each pair as strong as its `weight`; the
    mean of those in `pins` is set down at `level`, each strongly. Found step by step along the pairs (conjugate gradients): a table of every place against every
    other took half the time of the clothes, for the same numbers."""
    gathered = lambda values: np.bincount(two, values, count) - np.bincount(one, values, count)
    held = np.full(count, 1e-9)
    held[pins] += 1e4
    aim = gathered(weight * step)
    aim[pins] += 1e4 * level
    own = held + np.bincount(one, weight, count) + np.bincount(two, weight, count)
    out, rest = np.zeros(count), aim
    way = rest / own
    left = rest @ way
    goal = 1e-26 * left
    for _ in range(20 * count):
        if left <= goal:
            break
        pull = gathered(weight * (way[two] - way[one])) + held * way
        far = left / (way @ pull)
        out, rest = out + far * way, rest - far * pull
        scaled = rest / own
        left, before = rest @ scaled, left
        way = scaled + left / before * way
    return out


LEVEL, HANGS = 300.0, 5.0


def flattened(cloth, names, up, pins, middle, level=LEVEL):
    """Lays pieces flat: gives each place of their grids a (u, v) in metres, v up the cloth along the way `up[name]` (a vector, or one for each
    place of the grid) and u to the right, so that a stripe drawn at one v runs level over the body and straight on over the seams between
    these pieces, which share v, and a thread at one u hangs straight. Lengths give way first: the cloth stretches a little over the
    chest and the line stays level; a cloth without lines may have its true lengths instead, with a small `level`. `pins` are the places where v is 0,
    `middle[name]` the column of the grid where u is."""
    place = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in names]))
    place = place[place >= 0]
    number = np.full(len(cloth.at), -1)
    number[place] = np.arange(len(place))
    threads = {}
    for name in names:
        piece = cloth.pieces[name]
        grid = piece.grid
        cell = np.arange(grid.size).reshape(grid.shape)
        pairs = np.concatenate([np.stack([cell[:, :-1].ravel(), cell[:, 1:].ravel()], 1), np.stack([cell[:-1].ravel(), cell[1:].ravel()], 1)])
        flat = grid.ravel()
        pairs = pairs[(flat[pairs] >= 0).all(axis=1)]
        normal = cloth.normals(name)[flat]
        way = np.broadcast_to(np.asarray(up[name], float), (grid.size, 3)) if np.ndim(up[name]) == 1 else np.asarray(up[name], float).reshape(-1, 3)
        n, w = unit(normal[pairs[:, 0]] + normal[pairs[:, 1]]), way[pairs].mean(axis=1)
        rise = unit(w - dot(w, n)[:, None] * n)
        aside = np.cross(rise, n)
        step = cloth.at[flat[pairs[:, 1]]] - cloth.at[flat[pairs[:, 0]]]
        long = np.maximum(dot(step, step), 1e-12)
        dv, du = dot(step, rise), dot(step, aside)
        threads[name] = pairs, flat, du, dv, 1 + level * du ** 2 / long, 1 + HANGS * dv ** 2 / long
    one, two = (np.concatenate([number[threads[name][1][threads[name][0][:, end]]] for name in names]) for end in (0, 1))
    v = least(len(place), one, two, np.concatenate([threads[name][3] for name in names]), np.concatenate([threads[name][4] for name in names]), number[np.unique(pins)])
    for name in names:
        pairs, flat, du, _, _, weight = threads[name]
        cell = np.arange(flat.size).reshape(cloth.pieces[name].grid.shape)
        pin = cell[:, middle[name]]
        u = least(flat.size, pairs[:, 0], pairs[:, 1], du, weight, pin[flat[pin] >= 0])
        cloth.pieces[name].uv = np.stack([np.where(flat >= 0, u, np.nan), np.where(flat >= 0, v[number[flat]], np.nan)], axis=1).reshape(cell.shape + (2,))


def rolled(cloth, name):
    """A long narrow piece laid flat by its lengths alone: u along it, v across."""
    grid = cloth.pieces[name].grid
    along, across = (np.linalg.norm(np.diff(cloth.at[grid], axis=axis), axis=2).mean(axis=1 - axis) for axis in (1, 0))
    u, v = np.append(0.0, np.cumsum(along)), np.append(0.0, np.cumsum(across))
    cloth.pieces[name].uv = np.stack(np.meshgrid(u, v), axis=-1)


# ---- the map: where each piece lies on it, and what is painted

SIZE, EDGE_PX = 1024, 5


def packed(sizes, size=SIZE, edge=EDGE_PX):
    """Pieces of (wide, tall) metres on one map: the scale (points a metre) and the lower left corner of each (points), the tallest first,
    in rows. The scale is the largest at which they all lie on it."""
    order = np.argsort([-tall for _, tall in sizes])

    def laid(scale):
        corners, x, y, row = [None] * len(sizes), 0, 0, 0
        for number in order:
            wide, tall = (int(np.ceil(part * scale)) + 2 * edge for part in sizes[number])
            if x + wide > size:
                x, y, row = 0, y + row, 0
            if x + wide > size or y + tall > size:
                return None
            corners[number], x, row = (x + edge, y + edge), x + wide, max(row, tall)
        return corners

    low, high = 1.0, size / max(max(part) for part in sizes)
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if laid(middle) else (low, middle)
    return low, laid(low)


class Sheet:
    """The map of a garment while it is painted: `colour` (rows from the bottom, sRGB 0..1), `bump` (metres the cloth stands up),
    `relief` (metres the mesh stands up in its folds: only the shade needs it). `part(name)` gives the box of a piece with u and v, in metres, at the middle of each point of it."""

    def __init__(self, cloth, plain, others=None, plain_px=20, size=SIZE):
        self.cloth, self.size = cloth, size
        shown = [name for name in cloth.pieces if name not in cloth.hidden and name not in cloth.upon]
        low = {name: np.nanmin(cloth.pieces[name].uv, axis=(0, 1)) for name in shown}
        wide = {name: np.nanmax(cloth.pieces[name].uv, axis=(0, 1)) - low[name] for name in shown}
        # What is never seen but from below shares one small plain square; so does all of a colour without a pattern, like the buttons.
        others = {None: plain, **(others or {})}
        self.scale, corners = packed([tuple(wide[name]) for name in shown] + [(plain_px / 900.0, plain_px / 900.0)] * len(others), size)
        self.low, self.wide, self.corner = low, wide, dict(zip(shown, corners))
        self.plain = dict(zip(others, corners[len(shown):]))
        self.colour = np.empty((size, size, 3), np.float32)
        self.colour[:] = plain
        for word, (x, y) in self.plain.items():
            self.colour[y - EDGE_PX:y + plain_px, x - EDGE_PX:x + plain_px] = others[word]
        self.bump, self.relief = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)
        # Who takes the paint apart (`toon_clothes.taken_apart`) wants the shade along seams and edges by itself (a map): how much of it is seen hangs on the colour under it.
        self.lines = None
        self.texel = 1.0 / self.scale

    def uv(self, name):
        """The place on the map (0..1) of each place of the grid of a piece."""
        piece = self.cloth.pieces[name]
        if name in self.cloth.hidden:
            rows, columns = piece.grid.shape
            y, x = np.mgrid[0:rows, 0:columns]
            return (np.stack([x / max(columns - 1, 1), y / max(rows - 1, 1)], axis=-1) * 12 + self.plain[self.cloth.plain.get(name)]) / self.size
        name = self.cloth.upon.get(name, name)
        return ((piece.uv - self.low[name]) * self.scale + self.corner[name]) / self.size

    def part(self, name):
        x0, y0 = (np.array(self.corner[name]) - EDGE_PX).astype(int)
        x1, y1 = np.minimum(np.ceil(np.array(self.corner[name]) + self.wide[name] * self.scale).astype(int) + EDGE_PX, self.size)
        u = (np.arange(x0, x1) + 0.5 - self.corner[name][0]) * self.texel + self.low[name][0]
        v = (np.arange(y0, y1) + 0.5 - self.corner[name][1]) * self.texel + self.low[name][1]
        u, v = np.meshgrid(u, v)
        return SimpleNamespace(name=name, box=(slice(y0, y1), slice(x0, x1)), u=u, v=v, px=self.texel)

    def normal_map(self):
        """The bump as a normal map (0..1), the way glTF wants it: red to the right, green up."""
        right = (np.roll(self.bump, -1, axis=1) - np.roll(self.bump, 1, axis=1)) / (2 * self.texel)
        up = (np.roll(self.bump, -1, axis=0) - np.roll(self.bump, 1, axis=0)) / (2 * self.texel)
        normal = np.stack([-right, -up, np.ones_like(right)], axis=-1)
        return 0.5 + 0.5 * normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def spread(sheet, values, half=2, names=None):
    """Values of the places (n x k) over the map, or over some pieces of it (`names`), at one point in `half` each way: (rows x columns x k), and past the edge of a piece
    what lies nearest inside it, so that a fold drawn from them runs on under the seam."""
    cloth, size = sheet.cloth, sheet.size // half
    out, there = np.zeros((size * size, values.shape[1]), np.float32), np.zeros((size, size), bool)
    for name, piece in cloth.pieces.items():
        if name in cloth.hidden or name in cloth.upon or names and name not in names:
            continue
        g, at = piece.grid, sheet.uv(name) * size - 0.5
        row, column = np.nonzero((g[:-1, :-1] >= 0) & (g[:-1, 1:] >= 0) & (g[1:, 1:] >= 0) & (g[1:, :-1] >= 0))
        # Two triangles to each square, one after the other, and of each the points of the map in the box about it, row after row.
        rows, columns = (np.stack([start[:, None] + way for way in ways], axis=1).reshape(-1, 3) for start, ways in ((row, ((0, 0, 1), (0, 1, 1))), (column, ((0, 1, 1), (0, 1, 0)))))
        corners, own = at[rows, columns], values[g[rows, columns]]
        low, high = np.maximum(np.floor(corners.min(axis=1)).astype(int), 0), np.minimum(np.ceil(corners.max(axis=1)).astype(int) + 1, size)
        a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        wide, tall = np.maximum(high - low, 0).T
        many = np.where(np.abs(area) < 1e-9, 0, wide * tall)
        if not many.sum():
            continue
        which = np.repeat(np.arange(len(many)), many)
        step = np.arange(len(which)) - np.repeat(np.cumsum(many) - many, many)
        x, y = low[which, 0] + step % wide[which], low[which, 1] + step // wide[which]
        right, up, ab, ac, area = x - a[which, 0], y - a[which, 1], ab[which], ac[which], area[which]
        s, t = (right * ac[:, 1] - up * ac[:, 0]) / area, (ab[:, 0] * up - ab[:, 1] * right) / area
        inside = np.flatnonzero((s >= -0.02) & (t >= -0.02) & (s + t <= 1.02))
        point, number = (y * size + x)[inside], np.full(size * size, -1)
        # Where two of them touch the later one counts.
        np.maximum.at(number, point, inside)
        point = np.flatnonzero(number >= 0)
        inside = number[point]
        s, t, own = s[inside][:, None], t[inside][:, None], own[which[inside]]
        out[point] = (1 - s - t) * own[:, 0] + s * own[:, 1] + t * own[:, 2]
        there.reshape(-1)[point] = True
    out = out.reshape(size, size, -1)
    for _ in range(EDGE_PX):
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            row, column = np.nonzero(np.roll(there, step, axis) & ~there)
            out[row, column] = out[(row - step) % size, column] if axis == 0 else out[row, (column - step) % size]
            there[row, column] = True
    return out, there


def larger(values, half=2):
    """A map drawn at one point in `half`, at its full size, evenly between its points."""
    size = values.shape[0]
    at = np.clip((np.arange(size * half) + 0.5) / half - 0.5, 0, size - 1)
    low = np.minimum(at.astype(int), size - 2)
    t = (at - low).astype(np.float32)
    rows = values[low] * (1 - t)[:, None] + values[low + 1] * t[:, None]
    return rows[:, low] * (1 - t) + rows[:, low + 1] * t


def heights_on(sheet, part, way=UP, start=(0.0, 0.0, 0.0), places=None):
    """How far along a way of the world each point of a piece of the map lies (metres), and how much of it one point of the map spans there."""
    far = larger(((sheet.places if places is None else places) - np.asarray(start, np.float32)) @ np.asarray(way, np.float32))[part.box]
    return far, np.maximum(np.hypot(*np.gradient(far)), 0.12 * part.px)


def lifted(sheet, part):
    """How much higher the cloth lies when the person stands than at rest, at each point of a piece of the map (metres)."""
    return larger(sheet.stood[..., 2] - sheet.places[..., 2])[part.box]


def levelled(part, up, line, steps=12):
    """A line of the map (k x 2, metres) moved to where it runs, on who stands, as it was drawn: lower where the cloth comes up (`up`, see `lifted`)."""
    line = np.asarray(line, float)
    line = np.concatenate([np.linspace(one, two, steps, endpoint=False) for one, two in zip(line[:-1], line[1:])] + [line[-1:]])
    row, column = (np.clip(np.searchsorted(way, line[:, axis]), 0, len(way) - 1) for way, axis in ((part.v[:, 0], 1), (part.u[0], 0)))
    return line - np.stack([np.zeros(len(line)), up[row, column]], axis=1)


# ---- folds

def on(cloth, name, shares, what="at"):
    """Places on a piece from shares of its grid, (column 0..1 to the right, row 0..1 up): in the world, or on the map ("uv", metres)."""
    piece = cloth.pieces[name]
    values = cloth.at[piece.grid] if what == "at" else piece.uv
    values = np.where((piece.grid >= 0)[..., None], values, np.nan)
    rows, columns = piece.grid.shape
    shares = np.asarray(shares, float)
    c, r = shares[:, 0] * (columns - 1), shares[:, 1] * (rows - 1)
    i, j = np.minimum(c.astype(int), columns - 2), np.minimum(r.astype(int), rows - 2)
    s, t = (c - i)[:, None], (r - j)[:, None]
    return (1 - t) * ((1 - s) * values[j, i] + s * values[j, i + 1]) + t * ((1 - s) * values[j + 1, i] + s * values[j + 1, i + 1])


# How much deeper and broader every fold of every table is drawn, the one rule for all garments: `toon_clothes` sets it for one of our own figures, whose cloth is thick and falls in few large folds.
FOLDED = [1.0, 1.0]


def fold_lines(cloth, table, both=True):
    """The folds of a table, (piece, shares, high, wide, words), as lines on the body; with `both` each is there on the other side too, but for those with the word
    "alone": no cloth falls the same on both sides. The word "pulled" is for a fold that begins tight where something holds the cloth (see `folds`). Or the last word is the
    way (x, y, z) to which a crease sinks: it is there on the one side only. One that is drawn from a seam at the side goes on a little past it, and one that falls to the hem
    past that: it ends in neither."""
    out, (deep, broad) = [], FOLDED
    if hasattr(cloth, "fallen") or hasattr(cloth, "sculpted"):
        # (It has folds of its own: `toon_drape`, `toon_sculpt`.)
        return out
    for name, shares, high, wide, *words in table:
        # The small ones gain the most; one that is a centimetre deep already stays as it is, or a shirt crumples.
        gain = np.clip((0.012 - high) / 0.007, 0, 1)
        high, wide = (1 + (deep - 1) * gain) * high, (1 + (broad - 1) * gain) * wide
        if words and not isinstance(words[-1], str):
            shares = np.asarray(shares, float)
            line = bent(on(cloth, name, shares), 6)
            long, past = np.linalg.norm(np.diff(line, axis=0), axis=1).sum(), np.linspace(0, 1, 6)[1:, None]
            if shares[-1, 1] <= 0.01:
                line = np.concatenate([line, line[-1] + 0.5 * long * past * unit(line[-1] - line[-4])])
            if not 0.1 < shares[0, 0] < 0.9:
                line = np.concatenate([(line[0] + 0.050 * past * unit(line[0] - line[2]))[::-1], line])
            out.append((line, high, wide, np.asarray(words[-1], float)))
            continue
        shares, more = np.asarray(shares, float), ("pulled",) if "pulled" in words else ()
        out.append((bent(on(cloth, name, shares), 6), high, wide, *more))
        if both and "alone" not in words:
            other = {"left": "right", "right": "left"}.get(name, name)
            out.append((bent(on(cloth, other, shares * (-1, 1) + (1, 0)), 6), high, wide, *more))
    return out


def crease(t):
    """The profile of cloth that is drawn along: it comes up slowly on the one side of a line, is highest on it, and sinks beyond in a narrow hollow. After `crease` in
    src/clothing/sand-finish.js of Humanoit (commit ab8ca9c, MIT: data/licenses/humanoit_license.txt)."""
    return np.exp(-t ** 2) - 0.44 * np.exp(-((t - 1.31) / 0.72) ** 2)


def folds(places, there, lines):
    """How high the cloth stands (metres) at each place (... x 3) for folds drawn on the body: each is (points of a line (k x 3), how high it is
    in the middle of it, how wide). A fold is a soft ridge with a little hollow on both sides, and dies out at its ends. One that is "pulled" (a fourth word) begins
    narrow and high, and grows wide and flat as it goes: the others, which end as they begin, look drawn where no pattern hides them."""
    out = np.zeros(there.shape, np.float32)
    rows, columns = np.nonzero(there)
    points = places[rows, columns]
    for line, high, wide, *pulled in lines:
        if pulled and not isinstance(pulled[0], str):
            some, far, along = beside(points, line, 3.6 * wide)
            gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
            on_it = np.stack([np.interp(along * gone[-1], gone, line[:, axis]) for axis in range(3)], axis=1)
            side = np.where(dot(points[some] - on_it, pulled[0]) > 0, 1.0, -1.0)
            share = eased(along / 0.25) * eased((1 - along) / 0.45) ** 0.8
            out[rows[some], columns[some]] += high * share * crease(side * far / (wide * (0.85 + 0.5 * along)))
            continue
        some, far, along = beside(points, line, 3.2 * wide * (1.7 if pulled else 1.0))
        # Strongest a third of the way: a fold is pulled at its beginning and dies out in the cloth.
        share = np.sin(np.pi * np.clip(along, 0.0, 1.0) ** 0.72) ** 0.8
        if pulled:
            share, wide = (0.4 + 0.6 * eased(along / 0.22)) * (1 - along) ** 1.15 * 1.25, wide * (0.75 + 0.95 * along)
        out[rows[some], columns[some]] += high * share * (np.exp(-0.5 * (far / wide) ** 2) - 0.45 * np.exp(-0.5 * (far / (1.9 * wide)) ** 2))
    return out


def creased(sheet, cloth, table, high=0.34, wide=0.60):
    """The folds of a table on the map: how high the mesh stands in them, for the shade (`relief`), and in the bump the finer crease on the back of
    each that the mesh is too coarse for."""
    lines = fold_lines(cloth, table)
    sheet.relief += larger(folds(sheet.places, sheet.there, lines))
    sheet.bump += larger(folds(sheet.places, sheet.there, [(line, high * tall, wide * across, *words) for line, tall, across, *words in lines]))


# ---- paint

def cover(distance, px):
    """How much of a point of the map lies inside an edge, from how far its middle is outside of it."""
    return np.clip(0.5 - distance / px, 0.0, 1.0)


def bands(along, period, wide, px, start=0.0):
    """Stripes `wide` across every `period`, the first with its middle at `start`, their edges as soft as a point of the map."""
    away = np.abs((along - start + period / 2) % period - period / 2) - wide / 2
    return cover(away, px)


def far_from(line, part, reach):
    """How far each point of a piece is from a line drawn on it (n x 2, metres), and how far along it: inf beyond `reach`."""
    far, along, gone = np.full(part.u.shape, np.inf), np.zeros(part.u.shape), 0.0
    left, low = part.u[0, 0], part.v[0, 0]
    for one, two in zip(line[:-1], line[1:]):
        side = two - one
        long = float(np.hypot(*side))
        if long < 1e-9:
            continue
        a, b = np.minimum(one, two) - reach, np.maximum(one, two) + reach
        columns = slice(max(int((a[0] - left) / part.px), 0), max(int((b[0] - left) / part.px) + 2, 0))
        rows = slice(max(int((a[1] - low) / part.px), 0), max(int((b[1] - low) / part.px) + 2, 0))
        u, v = part.u[rows, columns] - one[0], part.v[rows, columns] - one[1]
        t = np.clip((u * side[0] + v * side[1]) / long ** 2, 0, 1)
        away = np.hypot(u - t * side[0], v - t * side[1])
        nearer = away < far[rows, columns]
        far[rows, columns] = np.where(nearer, away, far[rows, columns])
        along[rows, columns] = np.where(nearer, gone + t * long, along[rows, columns])
        gone += long
    far[far > reach] = np.inf
    return far, along


def ridge(far, wide):
    """A soft ridge about a line: 1 on it, gone at `wide`."""
    return eased(1 - np.minimum(far / wide, 1))


def mixed(colour, other, share):
    return colour + (np.asarray(other, np.float32) - colour) * share[..., None]


def mottled(shape, seed, grain):
    """Soft uneven patches (about -1..1): `grain` are how many points of the map they are tall and wide."""
    chance = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    for size, share in ((1, 0.6), (3, 0.4)):
        rows, columns = (max(int(np.ceil(side / (g * size))) + 3, 4) for side, g in zip(shape, grain))
        small = chance.normal(size=(rows, columns)).astype(np.float32)
        y, x = np.arange(shape[0]) / (grain[0] * size), np.arange(shape[1]) / (grain[1] * size)
        i, j = y.astype(int), x.astype(int)
        s, t = eased(y - i).astype(np.float32), eased(x - j).astype(np.float32)
        left, right = small[i][:, j], small[i][:, j + 1]
        low, high = small[i + 1][:, j], small[i + 1][:, j + 1]
        out += share * ((1 - s)[:, None] * ((1 - t) * left + t * right) + s[:, None] * ((1 - t) * low + t * high))
    return out


def calmer(sheet, colour):
    """How much is left of a shade that is drawn along a seam or an edge: all of it on a dark cloth, and the less the lighter that is by what the sheet is told (`calm`). A line one hardly
    sees on navy is a dark one on white."""
    return 1 - getattr(sheet, "calm", 0.0) * np.clip(colour.mean(axis=-1), 0, 1) ** 2


def seam_on(sheet, part, line, deep=0.0009, wide=0.0022, thread=None, away=0.0, colour_deep=0.10):
    """A seam along a line of the map (metres): a groove with cloth a little puffed beside it, a little shade in it, and, `away` from it, a row of stitches of
    the colour `thread`."""
    far, along = far_from(line, part, 0.02)
    # Only the points of the map beside the line are looked at: they are a tenth of the piece.
    beside_it = np.nonzero(np.isfinite(far))
    bump, colour, away_ = sheet.bump[part.box], sheet.colour[part.box], far[beside_it]
    bump[beside_it] += (0.35 * deep * ridge(away_, 5 * wide) - deep * ridge(away_, wide)).astype(np.float32)
    dark = colour_deep * ridge(away_, 1.6 * wide)
    if sheet.lines is None:
        own = colour[beside_it]
        colour[beside_it] = own * (1 - dark * calmer(sheet, own))[:, None].astype(np.float32)
    else:
        lines = sheet.lines[part.box]
        lines[beside_it] = 1 - (1 - lines[beside_it]) * (1 - dark.astype(np.float32))
    if thread is not None:
        stitched(sheet, part, far, along, away, thread)


def stitched(sheet, part, far, along, away, thread, long=0.0042, gap=0.0016, wide=0.0011):
    """A row of stitches `away` from a line, from how far and how far along it each point is. (`sheet.faint`: how much of the thread's own colour one sees, 0..1.)"""
    off, drawn = np.abs(far - away), 0.003
    row = np.nonzero(off < max(drawn, (wide + part.px) / 2))
    off, along = off[row], np.broadcast_to(along, far.shape)[row]
    on_ = cover(off - wide / 2, part.px) * cover(np.abs((along % (long + gap)) - long / 2) - long / 2, part.px)
    bump, colour, thread, seen = sheet.bump[part.box], sheet.colour[part.box], np.asarray(thread), 0.9 * getattr(sheet, "faint", 1.0) * on_
    colour[row] = mixed(colour[row], thread[row] if thread.ndim > 1 else thread, seen)
    if sheet.lines is not None:
        # The thread lies on the shade of the seam.
        lines = sheet.lines[part.box]
        lines[row] *= (1 - seen).astype(np.float32)
    # The thread draws the cloth in along its whole row and stands on it.
    bump[row] += (-0.0005 * ridge(off, drawn) + 0.0005 * on_).astype(np.float32)


def under_edge(sheet, line, deep=0.34, wide=0.011):
    """The shade an edge that lies over the cloth throws on it: darker along a line of places in the world, gone at `wide` metres from it."""
    rows, columns = np.nonzero(sheet.there)
    some, far, _ = beside(sheet.places[rows, columns], line, wide)
    dark = np.zeros(sheet.there.shape, np.float32)
    dark[rows[some], columns[some]] = deep * eased(1 - far / wide)
    if sheet.lines is None:
        sheet.colour *= 1 - (larger(dark) * calmer(sheet, sheet.colour))[..., None]
    else:
        sheet.lines = 1 - (1 - sheet.lines) * (1 - larger(dark))


def open_sky(places, normals, around, ways=48, cell=0.007, slack=0.012):
    """How much of the light from above and around reaches each place (0..1): for every way the light may come, what stands highest over a cell of
    a grid across it shades the rest. `around` are points on everything that gives shade."""
    step = np.arange(ways)
    height = 1 - 1.45 * (step + 0.5) / ways
    turn = np.pi * (3 - 5 ** 0.5) * step
    light = np.stack([np.sqrt(1 - height ** 2) * np.cos(turn), np.sqrt(1 - height ** 2) * np.sin(turn), height], axis=1)
    total, most = np.zeros(len(places)), np.zeros(len(places))
    # Each coordinate in one piece of memory: strewn among the two others, the least and the greatest of them took half the time of this.
    around, places, normals = (np.ascontiguousarray(np.asarray(some, float).T) for some in (around, places, normals))
    for way in light:
        axes = axes_of(way, FRONT if abs(way[1]) < 0.9 else UP)
        flat, own = axes @ around, axes @ places
        low = flat[:2].min(axis=1) - cell
        size = ((flat[:2].max(axis=1) - low) / cell).astype(int) + 2
        column = lambda points, axis: np.clip(((points[axis] - low[axis]) / cell).astype(np.int64), 0, size[axis] - 1)
        number = lambda points: column(points, 0) * size[1] + column(points, 1)
        top = np.full(size[0] * size[1], -np.inf)
        np.maximum.at(top, number(flat), flat[2])
        facing = np.maximum(way @ normals, 0)
        total += facing * (top[number(own)] < own[2] + slack)
        most += facing
    return total / np.maximum(most, 1e-9)


def blurred(values, wide):
    """A map evened out by about `wide` points each way."""
    for _ in range(2):
        for axis in (0, 1):
            total = np.cumsum(np.concatenate([np.repeat(np.take(values, [0], axis), wide + 1, axis), values, np.repeat(np.take(values, [-1], axis), wide, axis)], axis),
                              axis=axis, dtype=np.float64)
            count = values.shape[axis]
            values = ((np.take(total, np.arange(2 * wide + 1, 2 * wide + 1 + count), axis) - np.take(total, np.arange(count), axis)) / (2 * wide + 1)).astype(np.float32)
    return values


def shaded(sheet, light, tint, deep=0.42, hollow=0.15, back=1.0):
    """The colour made darker where little light comes (`light`, a map 0..1) and in the hollows of the folds, lighter on their backs (by the share `back` of that: on
    plain cloth a light line looks painted): a phone draws neither, and flat colours need it. `tint` says how much of each colour goes."""
    dark = deep * np.clip(1 - light, 0, 1) ** 1.3
    form = sheet.bump - blurred(sheet.bump, 14)
    dark = dark - hollow * np.clip(form / 0.0022, -1, 0.5 * back) - 1.7 * hollow * np.clip((sheet.relief - blurred(sheet.relief, 40)) / 0.0036, -1, 0.6 * back)
    sheet.colour *= np.clip(1 - dark[..., None] * np.asarray(tint, np.float32), 0, 1.12).astype(np.float32)


# ---- what hangs on what, and the skin under it

def below_the_head(look, much=0.10):
    """The triangles of the skin a top may ask how to go: all but those that go with the head by more than `much`. A round chin over a short neck is nearer to the front of a top than any
    skin under it, and a neckline that went with the chin was dragged down the chest whenever somebody looked at their hands."""
    head = look.skin.weights[:, [bone.startswith("Head") for bone in look.bones]].sum(axis=1)
    return look.skin.triangles[(head[look.skin.triangles] <= much).all(axis=1)]


def follows(cloth, look, kind):
    """The weights of a new garment (places x bones). Where there is skin under the cloth it goes as that skin does, so neither comes through the
    other in any pose; from there on more and more as the old garment. The trunk asks the skin of the neck and the old trunk, a sleeve the arm and
    the old sleeve: beside an armpit both lie as near."""
    old = look.top if kind == "top" else look.bottom
    part = old.part if kind == "top" else np.zeros(len(old.points), int)
    neck = np.abs(look.skin.points[:, 0]) < 0.62 * look.joints["LeftArm"][0]
    groups = [(None, np.zeros(len(old.points), bool) | True, np.ones(len(neck), bool))]
    sleeves = [name for name in ("left", "right") if kind == "top" and name in cloth.pieces]
    if kind == "top" and not sleeves:
        # The armholes lie on the shoulders, so there all the skin counts; not that of the legs, for a skirt does not go with one of them.
        neck = look.skin.points[:, 2] > look.joints["LeftUpLeg"][2]
    if sleeves:
        side = look.skin.points[:, 0]
        groups = [(None, part == 0, neck), ("left", part == 1, ~neck & (side > 0)), ("right", part == 2, ~neck & (side < 0))]
    found = np.zeros((len(cloth.at), old.weights.shape[1]))
    flesh_of = below_the_head(look) if kind == "top" else look.skin.triangles
    for name, mine, skin in groups:
        names = [piece for piece in cloth.pieces if (piece.split(" ")[0] == name if name else not sleeves or piece.split(" ")[0] not in ("left", "right"))]
        some = np.unique(np.concatenate([cloth.pieces[piece].grid.ravel() for piece in names]))
        some = some[some >= 0]
        garment = SimpleNamespace(points=old.points, triangles=old.triangles[mine[old.triangles].all(axis=1)], weights=old.weights)
        body = SimpleNamespace(points=look.skin.points, triangles=flesh_of[skin[flesh_of].all(axis=1)], weights=look.skin.weights)
        take = lambda surface: (lambda t, shares, place: ((shares[:, :, None] * surface.weights[surface.triangles[t]]).sum(axis=1),
                                                          np.linalg.norm(cloth.at[some] - place, axis=1)))(*near(cloth.at[some], surface, 8))
        # Over an old top without sleeves a new sleeve goes with the arm alone, which is bare there.
        if len(garment.triangles) and len(body.triangles):
            own, (flesh, far) = take(garment)[0], take(body)
            # (`full`: how far a quilted cloth stands off by itself. Its cuffs went half as the short sleeves of the old top, and the wrist came through them.)
            share = eased(1 - (far - 0.014 - getattr(cloth, "full", 0.0)) / 0.045)[:, None]
            own = (1 - share) * own + share * flesh
        else:
            own = take(garment if len(garment.triangles) else body)[0]
        # A sleeve comes last: the places of the armhole are its own, for there the skin of the arm is nearer than any of the trunk.
        found[some] = own if name is None else np.where(found[some].any(axis=1)[:, None], (found[some] + own) / 2, own)
    more = None
    if kind == "top":
        trunk = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in ("front", "back")]))
        holes = [cloth.pieces[name].grid[-1] for name in sleeves] or [cloth.pieces[f"band {name}"].grid[0] for name in ("left", "right") if f"band {name}" in cloth.pieces]
        if holes:
            holes, more = cloth.at[np.concatenate(holes)], np.zeros(len(cloth.at), bool)
            more[trunk[trunk >= 0]] = np.linalg.norm(cloth.at[trunk[trunk >= 0]][:, None] - holes[None], axis=2).min(axis=1) < 0.05
    found = evened_weights(cloth, found, rounds=getattr(cloth, "rounds", 5), more=more)
    if hasattr(cloth, "clings"):
        # Rows of places that lie close round bare skin go with that skin itself, each as it and the two beside it do.
        triangle, shares, _ = near(cloth.at[cloth.clings.ravel()], look.skin)
        own = (shares[:, :, None] * look.skin.weights[look.skin.triangles[triangle]]).sum(axis=1).reshape(cloth.clings.shape + (-1,))
        beside = np.pad(own, ((0, 0), (1, 1), (0, 0)), "edge")
        found[cloth.clings] = (beside[:, :-2] + own + beside[:, 2:]) / 3
        # What falls from the first of them (from its free edge up) goes with that row the more the nearer it is: a stand that went with the neck came out through its leaf.
        share = np.linspace(0, 1, len(cloth.falls) + 1)[:-1, None, None]
        found[cloth.falls] = (1 - share) * found[cloth.falls] + share * found[cloth.clings[:1]]
    if getattr(look, "whole", False) and "band" in cloth.pieces:
        found = beside_bare_skin(cloth, look, found, cloth.pieces["band"].grid[0])
    return alike(cloth, lying_on(cloth, found) if {"collar", "lapel"} & set(cloth.pieces) else found)


def beside_bare_skin(cloth, look, found, ring, reach=(0.030, 0.080)):
    """The weights `found` for a top whose neckline lies on whole skin (`ring`: the places of its edge). Right past that edge the skin is in sight, and what is mixed evenly along the
    cloth let it out there by some millimetres: nearer than the first of `reach` the cloth goes with the skin under it, weight for weight, past the second as cloth does."""
    some = np.unique(np.concatenate([part.grid.ravel() for name, part in cloth.pieces.items() if name.split(" ")[0] in ("front", "back", "left", "right", "band")]))
    some = some[some >= 0]
    far = np.linalg.norm(cloth.at[some][:, None] - cloth.at[ring][None], axis=2).min(axis=1)
    some, far = some[far < reach[1]], far[far < reach[1]]
    faces = below_the_head(look)
    triangle, shares, _ = near(cloth.at[some], SimpleNamespace(points=look.skin.points, triangles=faces))
    own = (shares[:, :, None] * look.skin.weights[faces[triangle]]).sum(axis=1)
    share = eased((reach[1] - far) / (reach[1] - reach[0]))[:, None]
    found[some] = (1 - share) * found[some] + share * own
    return found


def alike(cloth, follow):
    """Weights of places that go as others do, (places, the others (k x m), their shares): two layers of cloth that lie one in the other and go each its own way come one
    through the other as soon as the arms hang."""
    for places, others, shares in cloth.like:
        follow[places] = (shares[:, :, None] * follow[others]).sum(axis=1)
        follow[places] = strongest(follow[places])
    return follow


def strongest(follow, among=4):
    """The strongest four weights of each place: more a file does not hold."""
    np.put_along_axis(follow, np.argsort(follow, axis=1)[:, :-among], 0.0, axis=1)
    return follow / np.maximum(follow.sum(axis=1, keepdims=True), 1e-9)


def lying_on(cloth, follow, names=("collar", "collar edge", "lapel", "lapel edge"), near_=0.0065, soft=0.016):
    """What lies on the trunk goes as the place of the trunk right under it: the leaf of a collar, that else dips into the shoulder when it turns."""
    trunk = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back"))
    some = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in names if name in cloth.pieces]
                                    + [cloth.pieces[name].grid.ravel() for name in cloth.pieces if name.startswith(("button", "pen"))]))
    some, trunk.weights = some[some >= 0], follow
    follow = follow.copy()
    follow[some] = carried(cloth.at[some], follow[some], trunk, near_, soft)
    return strongest(follow)


def carried(places, follow, under, near_, soft):
    """The weights of places that lie on a surface (with `weights`): up to `near_` over it they go as what is right under them, less and less so over the next `soft` metres."""
    triangle, shares, place = near(places, under, 12)
    share = eased(1 - (np.linalg.norm(places - place, axis=1) - near_) / soft)[:, None]
    return (1 - share) * follow + share * (shares[:, :, None] * under.weights[under.triangles[triangle]]).sum(axis=1)


def evened_weights(cloth, follow, rounds=5, among=4, more=None):
    """Weights evened out over the cloth, the strongest four of each place kept: more a file does not hold. The places `more` (a bool each) are evened out
    three times as long: beside an armhole the bones change within two threads, and a stripe there came out in steps."""
    edges = cloth.edges()
    for number in range(rounds if more is None else 3 * rounds):
        some = 1.0 if number < rounds else more[:, None]
        follow = follow + 0.5 * some * (cloth.mean(follow, edges) - follow)
    return strongest(follow, among)


def standing(points, follow, look, inward=2.5):
    """Where places of the clothes are when the person stands: at rest the legs are apart, in every clip they hang a little `inward` (degrees); and at rest the arms
    are half up, in the clips they hang, and the shoulders turn with them (`look.turns`, see `arm_turns`). What must be straight and level on the body, like a pocket
    or a stripe, is drawn on these places."""
    out, taken, turns = np.zeros(points.shape), np.zeros(len(points)), getattr(look, "turns", {})
    about = lambda bone, turn, places: look.joints[bone] + (places - look.joints[bone]) @ turn.T
    for name, side in (("Left", 1.0), ("Right", -1.0)):
        hip, knee = look.joints[name + "UpLeg"], look.joints[name + "Leg"]
        turn = np.arctan2(side * (knee - hip)[0], -(knee - hip)[2]) + np.radians(inward)
        c, s_ = np.cos(turn), side * np.sin(turn)
        moved = {("UpLeg", "Leg", "Foot", "Toe"): about(name + "UpLeg", np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]), points)}
        shoulder, arm = name + "Shoulder", name + "Arm"
        if shoulder in turns or arm in turns:
            # The arm turns about its own joint and then goes with the shoulder.
            both = [turns.get(bone, np.eye(3)) for bone in (shoulder, arm)]
            moved[("Shoulder",)] = about(shoulder, both[0], points)
            moved[("Arm", "ForeArm", "Hand")] = about(shoulder, both[0], about(arm, both[1], points))
        for words, places in moved.items():
            share = follow[:, [bone.startswith(tuple(name + word for word in words)) for bone in look.bones]].sum(axis=1)
            out += share[:, None] * places
            taken += share
    return out + (1 - taken)[:, None] * points


def reach_under(skin, faces, held, surface, normals, rim, clear=0.0008, most=0.004, beside_rim=0.009):
    """How far under a cloth (metres, for each point of the skin) the covered corners (`held`, a bool per point) of faces that reach out from under it must go, so that no
    part of these flat faces stands over the round of the cloth. `rim` are places on its edge: beside them, where a binding is rolled, nothing is asked."""
    parts = np.array([(a, b, 8 - a - b) for a in range(9) for b in range(9 - a)]) / 8.0
    points = np.einsum("sk,tkx->tsx", parts, skin.points[faces]).reshape(-1, 3)
    triangle, shares, place = near(points, surface, 12)
    normal = unit((shares[:, :, None] * normals[surface.triangles[triangle]]).sum(axis=1))
    height = dot(points - place, normal)
    beside = np.linalg.norm(points - place - height[:, None] * normal, axis=1)
    inside = (beside < 0.001) & (np.abs(height) < 0.01) & (np.sqrt(((points[:, None] - rim[None]) ** 2).sum(axis=-1)).min(axis=1) > beside_rim)
    need = np.where(inside, np.maximum(height + clear, 0), 0).reshape(len(faces), len(parts))
    share = parts[None] * held[faces][:, None]
    each = need[:, :, None] * share / np.maximum((share ** 2).sum(axis=2, keepdims=True), 1e-9)
    out = np.zeros(len(skin.points))
    np.maximum.at(out, faces.ravel(), each.max(axis=1).ravel())
    return np.minimum(out, most)


# How far from an open edge skin can be in sight at all. In the crease of an armpit there is some that lies under no cloth for `tucked`, right behind the seam, but nobody sees it.
IN_SIGHT = 0.045


def tucked(cloths, skin, deep=0.007, start=0.004, over=0.012, more=0.007, gives=None):
    """How far each point of the skin goes in (n x 3) where cloth covers it: from `start` metres inside an open edge on, over the next `over`
    metres, up to `deep`, and by `more` farther in, where the skin of the arm ends torn and swings with it. Nobody sees it, and in no pose does it
    come through any more. `cloths`: (points, triangles, places on open edges, and True if those edges lie on bare skin: there a point that shares a face with one in
    sight goes only as far as `reach_under` asks, or the skin would sink beside them; and True for whole skin: that looks the way the cloth over it does, and what looks the other
    way is the trunk beside a sleeve, or the arm beside the trunk, which must not be drawn into those;
    and True for cloth that has fallen).
    What `gives` holds (a bool per point: the skin of neck and shoulders) also goes in where it stands over the cloth, as far as it takes."""
    step = np.zeros(skin.points.shape)
    for points, triangles, edge, *said in cloths:
        bare, whole, fallen = (*said, False, False, False)[:3]
        surface = SimpleNamespace(points=points, triangles=triangles)
        normals = normals_of(points, triangles)
        # Only the places of the faces: one that lies in none may have no coordinates, and beside it no skin at all would be near.
        used = points[np.unique(triangles)]
        close = np.flatnonzero(((skin.points > used.min(axis=0) - 0.02) & (skin.points < used.max(axis=0) + 0.02)).all(axis=1))
        triangle, shares, place = near(skin.points[close], surface, 12)
        normal = unit((shares[:, :, None] * normals[triangles[triangle]]).sum(axis=1))
        gap = skin.points[close] - place
        height = dot(gap, normal)
        # Cloth that has fallen (`toon_drape`) may have gone in at a crease more than any other does.
        few, side = (0.009, 0.007) if fallen else (0.003, 0.004)
        most = few if gives is None else np.where(gives[close], 0.030, few)
        # High over the cloth the way back to it is not quite along its normal.
        aside = side if gives is None else np.where(gives[close], np.maximum(0.004, 0.5 * height), side)
        # Where shoulders and neck lift the cloth in the clips, what gives stays farther under it, the most what stood out most: it goes with other bones than the cloth over it.
        clear = 0.004 if gives is None else np.where(gives[close], 0.006 + 0.4 * np.clip(height, 0, 0.015), 0.004)
        under = (height < most) & (height > -0.03) & (np.linalg.norm(gap - height[:, None] * normal, axis=1) < aside)
        if whole:
            under &= dot(skin.normals[close], normal) > 0
        some = close[under]
        rim = np.concatenate([np.linspace(edge[:-1], edge[1:], 4)[:-1].reshape(-1, 3), edge[-1:]]) if len(edge) < 400 else edge
        far = np.concatenate([np.sqrt(((part[:, None] - rim[None]) ** 2).sum(axis=-1)).min(axis=1)
                              for part in np.array_split(skin.points[some], max(len(some) // 500, 1))]) if len(some) else np.zeros(0)
        goes = eased((far - start) / over)
        mine = -skin.normals[some] * np.maximum(deep * goes + more * eased((far - start - over) / 0.02), (height + clear)[under] * np.minimum(2 * goes, 1))[:, None]
        # Where the skin ends torn its normals look aside, and a point that went in along one was still over the cloth: from there it goes straight under it.
        still = (height + clear)[under] + dot(mine, normal[under])
        mine -= (np.maximum(still, 0) * np.minimum(2 * goes, 1))[:, None] * normal[under]
        if bare:
            place = places_of(skin.points)
            sight, stays = np.ones(place.max() + 1, bool), np.zeros(place.max() + 1, bool)
            sight[place[some]] = False
            faces = place[skin.triangles]
            out = sight[faces].any(axis=1)
            stays[faces[out]] = True
            stay = stays[place[some]] & (far < IN_SIGHT)
            held = np.zeros(len(skin.points), bool)
            held[some[stay & (far > 0.009)]] = True
            out &= held[skin.triangles].any(axis=1)
            need = np.zeros(len(sight))
            if out.any():
                np.maximum.at(need, place, reach_under(skin, skin.triangles[out], held, surface, normals, rim))
            mine[stay] = -need[place[some[stay]]][:, None] * normal[under][stay]
        deeper = np.linalg.norm(mine, axis=1) > np.linalg.norm(step[some], axis=1)
        step[some[deeper]] = mine[deeper]
    return step


# ---- the mesh

def mesh_of(cloth, sheet, follow):
    """The garment as a mesh: points, faces (lists of 3 or 4), the place of each point on the map (0..1), how much each follows each bone. A piece
    keeps its own points along its seams: there the map is cut."""
    if hasattr(cloth, "modelled"):
        import toon_sculpt_tops
        return toon_sculpt_tops.mesh_of(cloth, sheet, follow)
    if hasattr(cloth, "sculpted"):
        import toon_lighter
        return toon_lighter.legs(cloth, sheet, follow)
    if hasattr(cloth, "finer"):
        import toon_finer
        return toon_finer.finer(cloth, sheet, follow)
    points, faces, uv, weights, start = [], [], [], [], 0
    for name, piece in cloth.pieces.items():
        flat = piece.grid.ravel()
        number = np.full(flat.size, -1)
        number[flat >= 0] = np.arange(int((flat >= 0).sum())) + start
        number = number.reshape(piece.grid.shape)
        corners = lambda grid: np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=-1).reshape(-1, 4)
        some = corners(number)
        good = (some >= 0).all(axis=1)
        some, at = some[good], cloth.at[corners(piece.grid)[good]]
        # Where a round closes in one place (the middle of a sole, of a button) two corners of a face are one.
        same = np.linalg.norm(at - np.roll(at, -1, axis=1), axis=2) < 1e-6
        for face, one in zip(some.tolist(), same):
            if one.sum() <= 1:
                faces.append([corner for corner, drop in zip(face, one) if not drop])
        flat = flat[flat >= 0]
        points.append(cloth.at[flat])
        weights.append(follow[flat])
        uv.append(sheet.uv(name)[piece.grid >= 0])
        start += len(flat)
    # A corner that was dropped may leave a place no face stands on.
    used, own = np.unique(np.concatenate(faces), return_inverse=True)
    ends = np.cumsum([len(face) for face in faces])[:-1]
    faces = [face.tolist() for face in np.split(own.ravel(), ends)]
    return np.concatenate(points)[used], faces, np.concatenate(uv)[used], np.concatenate(weights)[used]


def in_triangles(faces):
    """Faces of 3 or 4 corners as triangles (t x 3)."""
    return np.array([[face[0], face[k], face[k + 1]] for face in faces for k in range(1, len(face) - 1)], np.int64)
