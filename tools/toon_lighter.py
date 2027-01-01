"""A mesh of cloth with fewer triangles (numpy only): many stay where it is folded and few where it is flat. The packer of the game cuts every piece above a number of triangles down to it, knows no hem from a back, and left
chips in the hems; a garment that comes light enough goes through it untouched.

Points are only taken away, each drawn into a neighbour of its own piece: what stays keeps its place, its spot on the map and its weights, and a seam stays shut, since a point on it goes along it and in both its pieces at once."""
from types import SimpleNamespace

import numpy as np

import toon_tailor
from toon_tailor import in_triangles

# How much an open rim, and the seam of two pieces, count beside the planes of the cloth: the line of a hem is seen against what is behind it.
RIM, SEAM = 12.0, 3.0
# How long an edge may get (metres): longer, and the cloth no longer bends with who wears it. How far the plane of a triangle may turn in one step (cosine). And how much a point that goes costs for its way alone, so that flat cloth gets even triangles.
LONGEST, TURNED, EVEN = 0.055, 0.80, 1e-7


# How much a slip of what is printed on the cloth counts beside one of the cloth itself: without it stripes were ragged.
PRINT = 0.5
# And how far (metres) cloth goes astray that follows another bone than it did, when who wears it sits down: as far as it lies from the middle of a knee.
BENDS = 0.12
# How many triangles are left of trousers and shorts with folds in their mesh (`toon_sculpt`): above 4500 the packer would cut them itself. How long their edges may get, and how much more their hems, cuffs and bands count than the rest.
MANY, STEPS, HEMS = 4450, 0.045, 4.0


def measured(at, along, size):
    """What tells the squared distance of a place to some flat thing through `at`, times `size`: (matrix, vector, number). The matrices `along` take out the ways it may go there for nothing."""
    some = size[:, None, None] * along
    b = -np.einsum("nij,nj->ni", some, at)
    return some, b, -np.einsum("ni,ni->n", b, at)


def about(three):
    """The same for triangles of places with any number of numbers (here five: where it is, and where on the map)."""
    one = three[:, 1] - three[:, 0]
    one /= np.maximum(np.linalg.norm(one, axis=1), 1e-12)[:, None]
    two = three[:, 2] - three[:, 0]
    two = two - (two * one).sum(axis=1)[:, None] * one
    two /= np.maximum(np.linalg.norm(two, axis=1), 1e-12)[:, None]
    return np.eye(three.shape[2]) - one[:, :, None] * one[:, None] - two[:, :, None] * two[:, None]


def far(q, at):
    return np.einsum("ni,nij,nj->n", at, q[0], at) + 2 * (q[1] * at).sum(axis=1) + q[2]


def fewer(weights, least=0.01):
    """Places as far from one another as these weights are, told by as few numbers as do it."""
    off = weights - weights.mean(axis=0)
    size, ways = np.linalg.eigh(off.T @ off / len(off))
    return off @ ways[:, size > least ** 2]


def crossed(at, three):
    a, b, c = (at[three[..., k]] for k in range(3))
    return np.cross(b - a, c - a)


def lengths(ends):
    """The longest edge of each triangle."""
    return np.sqrt(np.maximum.reduce([((ends[..., k, :] - ends[..., k - 1, :]) ** 2).sum(axis=-1) for k in range(3)]))


def listed(whose, what, count):
    """What belongs to each of `count`, as rows filled up with -1."""
    order = np.argsort(whose, kind="stable")
    whose, what = whose[order], what[order]
    many = np.bincount(whose, minlength=count)
    rows = np.full((count, max(int(many.max()), 1)), -1)
    rows[whose, np.arange(len(whose)) - (np.cumsum(many) - many)[whose]] = what
    return rows


def lighter(points, faces, uv, weights, many, care=None, longest=LONGEST, bends=0.0):
    """The mesh with no more than `many` triangles, if that can be: (points, triangles, uv, weights). `care`: how much more than 1 a fault counts at each point (without end: it stays); `longest`: how long an edge may get there; `bends`: how much a change of what the cloth follows counts (`BENDS`),
    or 0: where a leg bends rows of threads went that held its form only then, and seated the trousers were slit over the knees."""
    corners = in_triangles(faces)
    _, first, place = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
    place, at, n = place.ravel(), points[first], len(first)
    corners = corners[(place[corners] != place[np.roll(corners, 1, axis=1)]).all(axis=1)]
    care = np.ones(n) if care is None else np.maximum.reduceat(care[np.argsort(place, kind="stable")], np.flatnonzero(np.diff(np.sort(place), prepend=-1)))
    longest = np.broadcast_to(longest, len(points))[first]
    # What each point is held by: the planes about it, and those that stand on the rims and the seams.
    wide = crossed(at, place[corners])
    size = np.linalg.norm(wide, axis=1)
    normal = wide / np.maximum(size, 1e-12)[:, None]
    on = uv[corners]
    flat = np.abs((on[:, 1, 0] - on[:, 0, 0]) * (on[:, 2, 1] - on[:, 0, 1]) - (on[:, 2, 0] - on[:, 0, 0]) * (on[:, 1, 1] - on[:, 0, 1]))
    printed = np.concatenate([points, PRINT * np.sqrt(np.median(size) / max(np.median(flat), 1e-12)) * uv, *([bends * fewer(weights)] if bends else [])], axis=1)
    m = len(points)
    many_ = printed.shape[1]
    q = np.zeros((m, many_, many_)), np.zeros((m, many_)), np.zeros(m)

    def holds(whose, held):
        for sums, more in zip(q, held):
            np.add.at(sums, whose, more * care[place[whose]].reshape((-1,) + (1,) * (more.ndim - 1)))

    care, kept = np.where(np.isfinite(care), care, 1.0), care
    held = measured(printed[corners[:, 0]], about(printed[corners]), size / 6)
    for k in range(3):
        holds(corners[:, k], held)
    one, two = corners.ravel(), np.roll(corners, -1, axis=1).ravel()
    for a, b, share in ((place[one], place[two], RIM), (one, two, SEAM)):
        _, same, times = np.unique(np.minimum(a, b) * m + np.maximum(a, b), return_inverse=True, return_counts=True)
        rim = np.flatnonzero(times[same.ravel()] == 1)
        along = points[two[rim]] - points[one[rim]]
        long = np.linalg.norm(along, axis=1)
        side = np.zeros((len(rim), many_))
        side[:, :3] = np.cross(along / np.maximum(long, 1e-12)[:, None], normal[rim // 3])
        held = measured(printed[one[rim]], side[:, :, None] * side[:, None], share * long ** 2)
        holds(one[rim], held)
        holds(two[rim], held)
    first = normal
    for _ in range(400):
        if len(corners) <= many:
            break
        step = going(at, printed, place, corners, first, q, longest, kept, max(int((len(corners) - many + 1) // 2), 1))
        if step is None:
            break
        goes = np.flatnonzero(step != np.arange(m))
        for sums in q:
            np.add.at(sums, step[goes], sums[goes])
        corners = step[corners]
        whole = (place[corners] != place[np.roll(corners, 1, axis=1)]).all(axis=1)
        corners, first = corners[whole], first[whole]
    used, own = np.unique(corners, return_inverse=True)
    return points[used], own.reshape(-1, 3).tolist(), uv[used], weights[used]


def going(at, printed, place, corners, first, q, longest, care, most):
    """One step (`first`: which way each triangle looked at first): for each corner the one it becomes, of points that go, none beside another. None when none can go any more."""
    n, m = len(at), len(place)
    faces = place[corners]
    a = corners[:, [0, 1, 1, 2, 2, 0]].ravel()
    b = corners[:, [1, 0, 2, 1, 0, 2]].ravel()
    u, v = place[a], place[b]
    # A point may go to a neighbour that each of its pieces knows, and knows once.
    ways, back, sides = np.unique(u * n + v, return_inverse=True, return_counts=True)
    pairs = np.unique(np.stack([back.ravel(), a, b], axis=1), axis=0)
    own = np.bincount(place[np.unique(a)], minlength=n)
    known = np.bincount(pairs[:, 0], minlength=len(ways))
    u, v = ways // n, ways % n
    single = np.bincount(np.unique(pairs[:, :2], axis=0)[:, 0], minlength=len(ways))
    good = (known == own[u]) & (single == known)
    # (Where three pieces meet is a corner: it stays, as what is not to go.)
    good &= (own[u] < 3) & np.isfinite(care[u])
    # One on a rim goes along the rim.
    rim = np.zeros(n, bool)
    rim[u[sides == 1]] = True
    good &= ~rim[u] | (sides == 1)
    # Neighbours of both are the tips of their common triangles, and no more.
    beside = listed(u, v, n)
    some = np.flatnonzero(good)
    near = beside[u[some]]
    at_ = np.minimum(np.searchsorted(ways, near * n + v[some][:, None]), len(ways) - 1)
    good[some] = ((near >= 0) & (ways[at_] == near * n + v[some][:, None])).sum(axis=1) == sides[some]
    pairs = pairs[good[pairs[:, 0]]]
    faults = np.bincount(pairs[:, 0], far([sums[pairs[:, 1]] + sums[pairs[:, 2]] for sums in q], printed[pairs[:, 2]]), minlength=len(ways))
    some = np.flatnonzero(good)
    u_, v_ = u[some], v[some]
    cost = faults[some] + EVEN * np.linalg.norm(at[u_] - at[v_], axis=1) ** 2
    # Looked at are the four cheapest ways of each point, and only the points that cost least.
    best = np.full(n, np.inf)
    np.minimum.at(best, u_, cost)
    few = best[u_] <= np.quantile(best[np.isfinite(best)], 0.35 if len(corners) > 1000 else 1.0)
    u_, v_, cost = u_[few], v_[few], cost[few]
    order = np.lexsort((cost, u_))
    u_, v_, cost = u_[order], v_[order], cost[order]
    rank = np.arange(len(u_)) - np.searchsorted(u_, u_)
    keep = rank < 4
    u_, v_, cost = u_[keep], v_[keep], cost[keep]
    # No triangle may turn over, be a splinter, or get too long.
    whose = listed(faces.ravel(), np.repeat(np.arange(len(faces)), 3), n)[u_]
    three = faces[np.maximum(whose, 0)]
    stays = (whose >= 0) & ~(three == v_[:, None, None]).any(axis=2)
    was = crossed(at, three)
    now = np.where(three == u_[:, None, None], v_[:, None, None], three)
    then = crossed(at, now)
    ends = at[now]
    long = lengths(ends)
    flat = (was * then).sum(axis=2) < TURNED * np.linalg.norm(was, axis=2) * np.linalg.norm(then, axis=2)
    # (Nor by little and little away from how it lay at first: at a hem such a one stood out as a torn tooth.)
    flat |= (first[np.maximum(whose, 0)] * then).sum(axis=2) < 0.60 * np.linalg.norm(then, axis=2)
    thin = np.linalg.norm(then, axis=2) < 0.10 * long ** 2
    was_thin = np.linalg.norm(was, axis=2) < 0.12 * lengths(at[three]) ** 2
    bad = stays & (flat | (thin & ~was_thin) | (long > np.minimum(longest[u_], longest[v_])[:, None]))
    fine = ~bad.any(axis=1)
    u_, v_, cost = u_[fine], v_[fine], cost[fine]
    if not len(u_):
        return None
    begins = np.flatnonzero(np.diff(u_, prepend=-1))
    u_, v_, cost = u_[begins], v_[begins], cost[begins]
    # The cheapest of these, and of two near one another the cheaper.
    price = np.full(n + 1, np.inf)
    price[u_] = np.argsort(np.argsort(cost, kind="stable"), kind="stable")
    least = np.minimum(price[:n], price[beside].min(axis=1))
    least = np.minimum(least, np.append(least, np.inf)[beside].min(axis=1))
    some = np.flatnonzero((price[u_] <= least[u_]) & (price[u_] < max(0.5 * len(u_), 8)))
    some = some[np.argsort(price[u_[some]])][:most]
    u_, v_ = u_[some], v_[some]
    to = np.full(n, -1)
    to[u_] = v_
    where = np.arange(m)
    hit = to[place[a]] == place[b]
    where[a[hit]] = b[hit]
    return where


def legs(cloth, sheet, follow):
    """Trousers or shorts with folds in their net as a mesh, as `toon_tailor.mesh_of` gives it, and light."""
    care = np.ones(len(cloth.at))
    for name, piece in cloth.pieces.items():
        some = piece.grid[piece.grid >= 0]
        if name in ("left", "right"):
            # (Three threads up from the hem: what is turned in lies close behind them.)
            ends = piece.grid[:4]
            care[ends[ends >= 0]] = HEMS
        elif not name.endswith("inside"):
            care[some] = np.maximum(care[some], HEMS)
    apart = SimpleNamespace(at=cloth.at, pieces=cloth.pieces)
    points, faces, uv, weights = toon_tailor.mesh_of(apart, sheet, np.concatenate([follow, care[:, None]], axis=1))
    return lighter(points, faces, uv, weights[:, :-1], MANY, weights[:, -1], STEPS, BENDS)
