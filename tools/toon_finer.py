"""A garment with more faces than it was cut with (numpy only): between every two places of its grids comes a new one, on a smooth line through those beside it, so that a neckline, an elbow or
the fold of a coat is round where it had corners. It is done last, when the cloth is cut, hung and painted, which all go by the grids as they are. Only a cloth with `finer` is treated so
(`toon_drape` gives it to one that has fallen): {piece: (how many faces a square has up, across)}."""
from types import SimpleNamespace

import numpy as np

import toon_tailor

# The pieces that are parted, by how they are seen: a sleeve is round every way, a trunk is wide and its rows lie far apart; what lies round the neck has its corners along the edge.
PARTED = {"front": (2, 1), "back": (2, 1), "left": (2, 2), "right": (2, 2), "band": (1, 2), "leaf": (1, 2), "collar": (1, 2), "lapel": (1, 2)}
# A line that turns by more than this from one thread to the next has a corner there, that stays (the cosine).
CORNER = 0.60


def parted(cloth, wanted=None):
    """How each piece is parted: those of `PARTED`, and what is sewn to one of them the same way along the seam, or there was a slit between them."""
    how = {name: [1, 1] for name in cloth.pieces}
    for name, (up, across) in (wanted or PARTED).items():
        if name in how:
            how[name] = [up, across]
    if "back" not in cloth.pieces:
        # (Legs are round one way only, and many are their faces.)
        how.update({name: [1, 2] for name in ("left", "right") if name in how})
    chosen = {name for name in (wanted or PARTED) if name in how}
    changed = True
    while changed:
        changed, split = False, set()
        for name, piece in cloth.pieces.items():
            split |= edges_of(piece.grid, *how[name])
        for name, piece in cloth.pieces.items():
            if name in chosen:
                continue
            for axis in (0, 1):
                if how[name][axis] == 1 and split & edges_of(piece.grid, *((2, 1) if axis == 0 else (1, 2))):
                    how[name][axis], changed = 2, True
    return {name: tuple(two) for name, two in how.items()}


def edges_of(grid, up, across):
    """The threads of a grid that are parted, as pairs of places."""
    out = set()
    for much, a, b in ((up, grid[:-1], grid[1:]), (across, grid[:, :-1], grid[:, 1:])):
        if much > 1:
            good = (a >= 0) & (b >= 0) & (a != b)
            out |= set(map(tuple, np.sort(np.stack([a[good], b[good]], axis=1), axis=1).tolist()))
    return out


def between(at, grid, axis):
    """The places midway between those of a grid along an axis, on a smooth line through the two on either side (Dyn 1987); straight between two where there is a corner."""
    g = np.moveaxis(grid, axis, 0)
    here = np.where((g >= 0)[..., None], at[g], np.nan)
    one, two = here[:-1], here[1:]
    # (A round that closes goes on where it began.)
    closed = (g[0] == g[-1]) & (g[0] >= 0)
    before = np.concatenate([np.where(closed[None, :, None], here[-2:-1], np.nan), here[:-2]])
    after = np.concatenate([here[2:], np.where(closed[None, :, None], here[1:2], np.nan)])
    middle, way = (one + two) / 2, two - one
    size = np.linalg.norm(way, axis=-1)
    out = middle.copy()
    for step, turn in ((one - before, 1), (after - two, -1)):
        # The line leaves each place midway between the ways of the two threads that meet there.
        long = np.linalg.norm(step, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            round_ = ((step * way).sum(axis=-1) > CORNER * long * size) & (long > 0.15 * size)
            lean = turn * (step * (size / long)[..., None] - way) / 16
        out += np.where(round_[..., None], np.nan_to_num(lean), 0)
    return np.moveaxis(out, 0, axis)


def parted_places(cloth, how):
    """The places of every piece with the new ones between, {piece: rows x columns x 3}. A seam lies in the same place for both that share it."""
    seams, own = {}, {}
    for name, piece in cloth.pieces.items():
        g = piece.grid
        for axis in (0, 1):
            pairs = np.stack([g[:-1], g[1:]], axis=-1) if axis == 0 else np.stack([g[:, :-1], g[:, 1:]], axis=-1)
            own[name, axis] = pairs, between(cloth.at, g, axis)
    for (name, axis), (pairs, middle) in own.items():
        g = cloth.pieces[name].grid
        full = np.pad((g[:-1, :-1] >= 0) & (g[:-1, 1:] >= 0) & (g[1:, 1:] >= 0) & (g[1:, :-1] >= 0), 1)
        beside = full[1:-1, :-1].astype(int) + full[1:-1, 1:] if axis == 0 else full[:-1, 1:-1].astype(int) + full[1:, 1:-1]
        rim = beside == 1
        for row, column in zip(*np.nonzero(rim & (pairs >= 0).all(axis=-1))):
            key = tuple(sorted(pairs[row, column].tolist()))
            is_parted = how[name][axis] > 1
            seams.setdefault(key, []).append((middle[row, column], is_parted))
    # Where one of the two is not parted there, the other keeps to the straight thread.
    seams = {key: np.mean([place for place, _ in all_], axis=0) if all(good for _, good in all_) else (cloth.at[key[0]] + cloth.at[key[1]]) / 2 for key, all_ in seams.items()}
    out = {}
    for name, piece in cloth.pieces.items():
        g, (up, across) = piece.grid, how[name]
        middles = []
        for axis in (0, 1):
            pairs, middle = own[name, axis]
            for row, column in zip(*np.nonzero((pairs >= 0).all(axis=-1))):
                key = tuple(sorted(pairs[row, column].tolist()))
                if key in seams:
                    middle[row, column] = seams[key]
            middles.append(middle)
        here = np.where((g >= 0)[..., None], cloth.at[g], np.nan)
        rows, columns = (g.shape[0] - 1) * up + 1, (g.shape[1] - 1) * across + 1
        fine = np.full((rows, columns, 3), np.nan)
        fine[::up, ::across] = here
        if up > 1:
            fine[1::2, ::across] = middles[0]
        if across > 1:
            fine[::up, 1::2] = middles[1]
        if up > 1 and across > 1:
            corners = (here[:-1, :-1] + here[:-1, 1:] + here[1:, 1:] + here[1:, :-1]) / 4
            fine[1::2, 1::2] = (middles[1][:-1] + middles[1][1:] + middles[0][:, :-1] + middles[0][:, 1:]) / 2 - corners
        out[name] = fine
    return out


def spread_out(values, up, across):
    """What the places of a grid have (rows x columns x k), and the even share of it midway."""
    for axis, much in ((0, up), (1, across)):
        if much > 1:
            values = np.moveaxis(values, axis, 0)
            more = np.empty((2 * len(values) - 1, *values.shape[1:]), values.dtype)
            more[::2], more[1::2] = values, (values[:-1] + values[1:]) / 2
            values = np.moveaxis(more, 0, axis)
    return values


def evenly(values, up, across):
    """Values of a grid with `up` and `across` steps between its places, evenly from one to the next."""
    for axis, much in ((0, up), (1, across)):
        if much > 1:
            values = np.moveaxis(values, axis, 0)
            t = np.arange((len(values) - 1) * much + 1) / much
            low = np.minimum(t.astype(int), len(values) - 2)
            t = (t - low).reshape(-1, *[1] * (values.ndim - 1))
            values = np.moveaxis((1 - t) * values[low] + t * values[low + 1], 0, axis)
    return values


def finer(cloth, sheet, follow):
    """The garment as a mesh, as `toon_tailor.mesh_of` gives it, with the new places: points, faces, the place of each on the map, how much each follows each bone (four bones at the most)."""
    how = cloth.finer
    places = parted_places(cloth, how)
    pieces, at, uv, weights, start, extra = {}, [], {}, [], 0, getattr(cloth, "off_the_line", {})
    for name, piece in cloth.pieces.items():
        fine = places[name] + (extra[name] if name in extra else 0)
        good = np.isfinite(fine).all(axis=-1)
        # (Midway of a square with a corner missing there is no cloth.)
        grid = np.full(good.shape, -1)
        grid[good] = np.arange(int(good.sum())) + start
        up, across = how[name]
        g = piece.grid
        pieces[name] = SimpleNamespace(grid=grid)
        at.append(fine[good])
        share = spread_out(np.where((g >= 0)[..., None], follow[g], np.nan), up, across)[good]
        weights.append(share)
        uv[name] = spread_out(np.where((g >= 0)[..., None], sheet.uv(name), np.nan), up, across)
        start += int(good.sum())
    weights = toon_tailor.strongest(np.nan_to_num(np.concatenate(weights)))
    apart = SimpleNamespace(at=np.concatenate(at), pieces=pieces)
    return sewn(*toon_tailor.mesh_of(apart, SimpleNamespace(uv=lambda name: uv[name]), weights))


def sewn(points, faces, uv, weights):
    """The same mesh, where a face that has a seam with two smaller ones has their place too, as three triangles: it lies on its thread as one stands, but once the bones moved there was a slit."""
    a = np.array([corner for face in faces for corner in face])
    b = np.array([corner for face in faces for corner in face[1:] + face[:1]])
    own = np.repeat(np.arange(len(faces)), [len(face) for face in faces])
    _, same = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    pairs = np.sort(np.stack([same.ravel()[a], same.ravel()[b]], axis=1), axis=1)
    _, number, times = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    rim = np.flatnonzero((times[number.ravel()] == 1) & (pairs[:, 0] != pairs[:, 1]))
    if not len(rim):
        return points, faces, uv, weights
    places = np.unique(np.concatenate([a[rim], b[rim]]))
    middle = (points[a[rim]] + points[b[rim]]) / 2
    far = np.concatenate([np.linalg.norm(part[:, None] - points[places][None], axis=2) for part in np.array_split(middle, len(middle) // 500 + 1)])
    # (An edge no longer than a few of these distances has its own ends for the nearest.)
    found = np.flatnonzero((far.min(axis=1) < 2e-6) & (np.linalg.norm(points[a[rim]] - points[b[rim]], axis=1) > 1e-4))
    faces, more, extra = [list(face) for face in faces], [], {}
    for one in found:
        edge, twin = rim[one], places[far[one].argmin()]
        extra.setdefault(own[edge], {})[int(a[edge])] = len(points) + len(more)
        more.append((points[twin], (uv[a[edge]] + uv[b[edge]]) / 2, weights[twin]))
    for number, new in extra.items():
        around = []
        for corner in faces[number]:
            around += [corner, new[corner]] if corner in new else [corner]
        # From the first new place on, so that no triangle lies along its edge alone.
        at = around.index(next(iter(new.values())))
        around = around[at:] + around[:at]
        faces[number] = [around[0], around[1], around[2]]
        faces += [[around[0], around[k], around[k + 1]] for k in range(2, len(around) - 1)]
    if more:
        points, uv, weights = (np.concatenate([old, np.array([one[k] for one in more])]) for k, old in enumerate((points, uv, weights)))
    return points, faces, uv, weights


def put_between(cloth, fallen):
    """What the new places have to go off the smooth line to lie where the fine cloth fell: {piece: rows x columns x 3} for the pieces of `fallen` ({piece: where they lie, at rest}), and the same for
    whatever is sewn along them."""
    how, seams, out = cloth.finer, {}, {}
    places = parted_places(cloth, how)
    for name, there in fallen.items():
        (up, across), g = how[name], cloth.pieces[name].grid
        off = np.nan_to_num(there - places[name])
        off[::up, ::across] = 0
        out[name] = off
        for axis, much in ((0, up), (1, across)):
            if much > 1:
                pairs, some = (np.stack([g[:-1], g[1:]], axis=-1), off[1::2, ::across]) if axis == 0 else (np.stack([g[:, :-1], g[:, 1:]], axis=-1), off[::up, 1::2])
                for row, column in zip(*np.nonzero((pairs >= 0).all(axis=-1))):
                    seams[tuple(sorted(pairs[row, column].tolist()))] = some[row, column]
    # A seam one side of which is not parted stays on the straight thread, and both sides of any other take the same way.
    straight = set()
    for name, piece in cloth.pieces.items():
        straight |= edges_of(piece.grid, 1 if how[name][0] > 1 else 2, 1 if how[name][1] > 1 else 2)
    seams = {key: off * (key not in straight) for key, off in seams.items()}
    for name, piece in cloth.pieces.items():
        (up, across), g = how[name], piece.grid
        off = out[name] if name in out else np.zeros(places[name].shape)
        for axis, much in ((0, up), (1, across)):
            if much > 1:
                pairs, some = (np.stack([g[:-1], g[1:]], axis=-1), off[1::2, ::across]) if axis == 0 else (np.stack([g[:, :-1], g[:, 1:]], axis=-1), off[::up, 1::2])
                for row, column in zip(*np.nonzero((pairs >= 0).all(axis=-1))):
                    some[row, column] = seams.get(tuple(sorted(pairs[row, column].tolist())), 0)
        out[name] = off
    cloth.off_the_line = out
