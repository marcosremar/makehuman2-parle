"""Folds that come from the cloth itself (numpy only): a garment that is cut and hung is woven anew as a fine net of threads, a little longer than the way they have to go, and falls on who
stands until it lies still (position based dynamics: Mueller 2007). What it did the garment takes over: the large forms in its mesh, which keeps its number of faces, and what that is too coarse
for in its bump. Only a cut with the word `simulated` (how much, 1 for all) is treated so; the folds of the tables are not drawn on it."""
from types import SimpleNamespace

import numpy as np

import toon_finer

from toon_tailor import blurred, eased, larger, near, normals_of, spread, standing, unit

# How many threads run in each square of a grid, up and across, and how far they may come off the way they were cut (metres), and how far out.
FINE, FARTHEST, PROUD = (4, 4), 0.024, 0.009
# Which pieces fall by themselves; whatever else lies on them holds them, and goes along.
FALLING = ("front", "back", "left", "right")
STEPS, PULLS = 70, 12


def woven(cloth, names, at, normals, rest, rest_normals):
    """The fine net over some pieces: `at` standing and `rest` as cut, both rounded between the places of the grids (each point drawn to the planes of its corners: Boubekeur 2008); `of`, the four
    corners and their shares of each point; the grids of the net, with the shares of the way across and up."""
    corner, share, grids, start = [], [], {}, 0
    for name in names:
        g = cloth.pieces[name].grid
        up, across = FINE
        rows, columns = (g.shape[0] - 1) * up + 1, (g.shape[1] - 1) * across + 1
        r, c = np.mgrid[0:rows, 0:columns]
        good = (g[:-1, :-1] >= 0) & (g[:-1, 1:] >= 0) & (g[1:, 1:] >= 0) & (g[1:, :-1] >= 0)
        grid, chosen = np.full((rows, columns), -1), np.zeros((rows, columns, 2), int)
        # A point on a thread of the grid belongs to any square beside it that is there.
        for low, left in ((0, 0), (1, 0), (0, 1), (1, 1)):
            i, j = r // up - low * (r % up == 0), c // across - left * (c % across == 0)
            inside = (i >= 0) & (j >= 0) & (i < good.shape[0]) & (j < good.shape[1])
            there = inside & (grid < 0)
            there[there] = good[i[there], j[there]]
            grid[there], chosen[there] = 0, np.stack([i, j], axis=-1)[there]
        rr, cc = np.nonzero(grid >= 0)
        i, j = chosen[rr, cc].T
        t, s = rr / up - i, cc / across - j
        corner.append(np.stack([g[i, j], g[i, j + 1], g[i + 1, j + 1], g[i + 1, j]], axis=1))
        share.append(np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], axis=1))
        grid[rr, cc] = np.arange(len(rr)) + start
        grids[name] = SimpleNamespace(grid=grid, rows=rows, columns=columns)
        start += len(rr)
    corner, share = np.concatenate(corner), np.concatenate(share)

    def rounded(places, out):
        flat = (share[..., None] * places[corner]).sum(axis=1)
        off = ((flat[:, None] - places[corner]) * out[corner]).sum(axis=-1, keepdims=True)
        return flat - 0.75 * (share[..., None] * off * out[corner]).sum(axis=1)

    now, before = rounded(at, normals), rounded(rest, rest_normals)
    # Points of a seam are one: two pieces have them both.
    named = np.where(share > 1e-9, corner, -1)
    order = np.argsort(named, axis=1, kind="stable")
    key = np.concatenate([np.take_along_axis(named, order, 1), np.round(1e4 * np.take_along_axis(np.maximum(share, 0), order, 1)).astype(int)], axis=1)
    _, first, same = np.unique(key, axis=0, return_index=True, return_inverse=True)
    same = same.ravel()
    for piece in grids.values():
        piece.own = piece.grid
        piece.grid = np.where(piece.grid >= 0, same[piece.grid], -1)
    return SimpleNamespace(at=now[first], rest=before[first], corner=corner[first], share=share[first], grids=grids)


def threads(net, up, across):
    """Pairs of points `up` rows and `across` columns apart, over all pieces."""
    out = []
    for piece in net.grids.values():
        g = piece.grid
        a = g[:g.shape[0] - up, max(-across, 0):g.shape[1] - max(across, 0)]
        b = g[up:, max(across, 0):g.shape[1] + min(across, 0)]
        good = (a >= 0) & (b >= 0) & (a != b)
        out.append(np.stack([a[good], b[good]], axis=1))
    pairs = np.sort(np.concatenate(out), axis=1)
    return np.unique(pairs, axis=0)


def faces_of(net):
    out = []
    for piece in net.grids.values():
        g = piece.grid
        four = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], axis=-1).reshape(-1, 4)
        four = four[(four >= 0).all(axis=1)]
        out += [four[:, [0, 1, 2]], four[:, [0, 2, 3]]]
    return np.concatenate(out)


def uneven(places, seed, wide):
    """A quiet field over the places (-1..1), whose waves are about `wide` metres long: no two sides of a garment are cut to a hair the same."""
    chance = np.random.default_rng(seed)
    out = np.zeros(len(places))
    for _ in range(7):
        out += np.sin(places @ (unit(chance.normal(size=3)) * 2 * np.pi / (wide * chance.uniform(0.7, 1.5))) + chance.uniform(0, 7))
    return out / 3.0


def fallen(net, more, held, under, slack, lean, pull=1.0, bend=0.10, thick=3, seed=5):
    """How the net lies once it has fallen (n x 3). `more(kind, middle, pairs)` says how much longer the threads "up" and "across", and those askew one way and the other, are than their way; `held` how far each point
    may go from where it was (metres); `under(places)` the nearest place on what is worn below and the way out of it, and how far off that the cloth stays; `lean` where it hangs in flutes (0..1); `slack` how much of
    the length it had as it was cut it keeps where standing pushed it together. How often it is evened out in each step (`thick`) says how broad the folds are."""
    def longer(kind, middle, pairs):
        # (Those askew have to be as long as the two they run between allow, or no fold could rise.)
        return more(kind, middle, pairs) if kind in ("up", "across") else more(kind, middle, pairs) + (more("up", middle, pairs) + more("across", middle, pairs)) / 2 - 1

    at, start, count = net.at.copy(), net.at, len(net.at)
    kinds = []
    for kind, up, across, stiff in (("up", 1, 0, 1.0), ("across", 0, 1, 1.0), ("askew", 1, 1, 0.45), ("askance", 1, -1, 0.45), ("up", 3, 0, -bend), ("across", 0, 3, -bend)):
        pairs = threads(net, up, across)
        now, cut = (np.linalg.norm(places[pairs[:, 0]] - places[pairs[:, 1]], axis=1) for places in (start, net.rest))
        long = np.clip(cut, now, (1 + slack[pairs].mean(axis=1)) * now) * longer(kind, (start[pairs[:, 0]] + start[pairs[:, 1]]) / 2, pairs)
        kinds.append((pairs, long, stiff))
    pairs, long = np.concatenate([one[0] for one in kinds]), np.concatenate([one[1] for one in kinds])
    stiff = np.concatenate([np.full(len(one[0]), one[2]) for one in kinds])
    bends, stiff = stiff < 0, np.abs(stiff)
    a, b = pairs.T
    both = np.concatenate([a, b])
    weight = np.maximum(np.bincount(both, np.tile(stiff, 2), count), 1e-6)
    faces = faces_of(net)
    at += (0.0012 * uneven(start, seed, 0.09) + 0.0035 * uneven(start * (1, 1, 0.12), seed + 1, 0.075) * lean)[:, None] * normals_of(start, faces) * (held > 0.002)[:, None]
    way_out = normals_of(start, faces)
    speed, time = np.zeros_like(at), 1 / 50
    near_ = pairs[:len(kinds[0][0]) + len(kinds[1][0])]
    near_ = np.concatenate([near_, near_[:, ::-1]])
    many = np.maximum(np.bincount(near_[:, 0], minlength=count), 1)[:, None]
    mean = lambda off: np.stack([np.bincount(near_[:, 0], off[near_[:, 1], axis], count) for axis in range(3)], axis=1) / many
    for step in range(STEPS):
        if step % 14 == 0:
            foot, out, gap = under(at)
        before = at.copy()
        speed[:, 2] -= pull * time
        at = at + time * speed
        for turn in range(PULLS):
            way = at[b] - at[a]
            size = np.sqrt(np.einsum("nx,nx->n", way, way)) + 1e-12
            lack = (size - long) / size
            # (A thread bent sharply straightens; one that is stretched over a bend is left to the short ones.)
            lack[bends] = np.minimum(lack[bends] + 0.04, 0)
            move = (0.5 * stiff * lack)[:, None] * way
            for axis in range(3):
                at[:, axis] += 1.5 * np.bincount(both, np.concatenate([move[:, axis], -move[:, axis]]), count) / weight
            at += lacking(at, foot, out, gap)[:, None] * out
            off = at - start
            # Folds go in more than out: a garment grows no wider by them.
            off -= np.maximum(dot3(off, way_out) - PROUD, 0)[:, None] * way_out
            far = np.linalg.norm(off, axis=1)
            at = start + off * np.minimum(1, held / np.maximum(far, 1e-9))[:, None]
            # (What hangs in flutes hangs from a waist: it does not slide down.)
            at[:, 2] = np.where(lean > 0, start[:, 2] + np.clip(at[:, 2] - start[:, 2], -0.006, 0.006), at[:, 2])
            if turn % (PULLS // 2) == 0:
                # Thick cloth makes no small folds: what it did is evened out again and again, so that only the broad ones grow.
                for _ in range(thick):
                    off = at - start
                    small = off - mean(off)
                    at = at - 0.5 * (held > 0)[:, None] * (small - mean(small))
        speed = 0.90 * (at - before) / time
    # A flute runs down unbroken to the hem: what crosses it is evened out along the threads.
    if (lean > 0.01).any():
        a, b = kinds[0][0].T
        ends, number = np.concatenate([a, b]), np.maximum(np.bincount(kinds[0][0].ravel(), minlength=count), 1)[:, None]
        others, much = np.concatenate([b, a]), 0.5 * np.clip(lean, 0, 1)[:, None] * (lean > 0.01)[:, None]
        off = at - start
        for _ in range(60):
            along = np.stack([np.bincount(ends, off[others, axis], count) for axis in range(3)], axis=1) / number
            off = off + much * (along - off)
        at = start + off
    # The last ripples, narrower than a finger, are none of cloth.
    off = at - start
    for _ in range(6):
        off = 0.5 * (off + mean(off))
    # (What lies under a button or at a seam's end goes along with the cloth about it: held where it was by itself it stood up as a dent. Only where much of it is held, under a belt, and
    # beside what lies round the neck does it stay.)
    firm = np.repeat((held <= 0).astype(float)[:, None], 3, axis=1)
    for _ in range(12):
        firm = np.where(net.fast[:, None], 1.0, mean(firm))
    return over(start + (1 - firm) * off, under, kinds[0][0])


def lacking(at, foot, out, gap):
    """How much nearer places lie to what is under them than they may. (Beside the nearest place and well off it, as before the fold between two thighs, nothing is lacking: counted along the way out alone
    it was, and the cloth got dents there.)"""
    way = at - foot
    high = dot3(way, out)
    return np.where((high > 0) & (np.sqrt(dot3(way, way)) > gap + 0.003), 0, np.maximum(gap - high, 0))


def over(at, under, pairs, times=4, slope=0.0005):
    """Places that lie no nearer to what is worn below than they may: evened out, a sleeve had gone in at the elbow, and the arm showed. What lies about a place that is lifted is lifted with it, less and
    less, as cloth over a seam: lifted alone, places made dents."""
    count = len(at)
    ends, others = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
    number, start = np.maximum(np.bincount(ends, minlength=count), 1), at
    for _ in range(times):
        foot, out, gap = under(at, False)
        # (What lacks more than a finger's breadth is no floor but something beside it: a coat was lifted right over its own sleeve.)
        lift = lacking(at, foot, out, gap)
        lift = np.where(lift > 0.012, 0, lift)
        ways = lift[:, None] * out
        # (The lift goes with its way, for beside it there may be nothing below.)
        for _ in range(24):
            near_by = np.stack([np.bincount(ends, ways[others, axis], count) for axis in range(3)], axis=1)
            most = lift.copy()
            np.maximum.at(most, ends, lift[others] - slope)
            ways = np.where((most > lift)[:, None], unit(near_by) * most[:, None], ways)
            lift = most
        for _ in range(4):
            even = np.stack([np.bincount(ends, ways[others, axis], count) for axis in range(3)], axis=1) / number[:, None]
            ways = 0.5 * (ways + even)
        off = at + ways - start
        at = start + off * np.minimum(1, FARTHEST / np.maximum(np.linalg.norm(off, axis=1), 1e-9))[:, None]
    return at


def simulated(cloth, cut, how, follow, look, others, belt=None):
    """A garment that has fallen: its places are moved, and `cut.fallen` keeps what its map has to tell (`told_on`). `others`: (places, triangles) of what is worn under it, as one stands; `belt`: how
    high the belt goes that it is tucked in under."""
    names = [name for name in FALLING if name in cloth.pieces]
    faces = cloth.triangles(*names)
    stood = standing(cloth.at, follow, look)
    stood = np.where(np.isfinite(stood), stood, 0)
    rest = np.where(np.isfinite(cloth.at), cloth.at, 0)
    main = np.unique(faces)
    net = woven(cloth, names, stood, normals_of(stood, faces), rest, normals_of(rest, faces))
    held, more, slack, flutes, edge, arms = room(cloth, how, look, net, stood, names, cut, belt)
    skin = SimpleNamespace(points=standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
    points, triangles, first = [skin.points], [skin.triangles], len(skin.points)
    for places, corners in others:
        points.append(places)
        triangles.append(corners + first)
        first += len(places)
    body = SimpleNamespace(points=np.concatenate(points), triangles=np.concatenate(triangles))
    ways = normals_of(body.points, body.triangles)
    outward = normals_of(net.at, faces_of(net))

    def foot(places):
        triangle, shares, place = near(places, body)
        out = unit((shares[:, :, None] * ways[body.triangles[triangle]]).sum(axis=1))
        # (What lies nearest may be the other side of something, a hand beside the coat: there is no floor.)
        out = np.where((dot3(out, outward) > 0.2)[:, None], out, 0)
        return place, out, None

    place, out, _ = foot(net.at)
    off = dot3(net.at - place, out)
    # (A sleeve bends most, and its faces are the largest beside what they go round.)
    gap = np.where(arms & (held > 0.004) & (off > -0.004), np.clip(off, 0.0065, 0.0085), np.minimum(off, 0.0045))

    def under(places, exact=True):
        place, out, _ = foot(places)
        return place, out, np.where((out != 0).any(axis=1), gap - (0 if exact else np.where(arms, 0, 0.001)), -1.0)

    at = fallen(net, more, held, under, slack, flutes, seed=5 + sum(map(ord, "".join(names))))
    # (What is tucked in stays tucked in, as it was cut.)
    out_of_it = eased((net.at[:, 2] - belt) / 0.015)[:, None] if belt is not None else 1.0
    moved = out_of_it * (at - net.at)
    # The mesh takes what it can hold, each place the mean of what lies about it; the rest is told by the map.
    edges = np.concatenate([threads(net, 1, 0), threads(net, 0, 1)])
    both = np.concatenate([edges, edges[:, ::-1]])
    many = np.bincount(both[:, 0], minlength=len(at))[:, None]
    calm = moved.copy()
    for _ in range(4):
        total = np.stack([np.bincount(both[:, 0], calm[both[:, 1], axis], len(at)) for axis in range(3)], axis=1)
        calm = 0.5 * calm + 0.5 * total / np.maximum(many, 1)
    calm = out_of_it * (over(net.at + calm, under, edges) - net.at)
    step = np.zeros_like(cloth.at)
    own = np.flatnonzero(net.share.max(axis=1) > 0.999)
    step[net.corner[own, net.share[own].argmax(axis=1)]] = calm[own]
    # What lies on it goes along.
    every = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for piece in cloth.pieces.values()]))
    rest_of = np.setdiff1d(every, main)
    if len(rest_of):
        triangle, shares, place = near(stood[rest_of], SimpleNamespace(points=stood, triangles=faces))
        there = eased((0.030 - np.linalg.norm(stood[rest_of] - place, axis=1)) / 0.015)
        step[rest_of] = there[:, None] * (shares[:, :, None] * step[faces[triangle]]).sum(axis=1)
    # The lining has few threads: it keeps well inside of the folds, or it cut through them in dark spots.
    for name in cloth.pieces:
        if name.endswith("inside") and not name.startswith("floor"):
            some = np.unique(cloth.pieces[name].grid[1:])
            own = cloth.triangles(name.split()[0])
            now = SimpleNamespace(points=stood + step, triangles=own)
            triangle, shares, place = near(now.points[some], now)
            out = unit((shares[:, :, None] * normals_of(now.points, own)[own[triangle]]).sum(axis=1))
            step[some] -= np.maximum(dot3(now.points[some] - place, out) + 0.013, 0)[:, None] * out
    # The mesh is parted, and its new places lie on the fallen net as well.
    cloth.finer = toon_finer.parted(cloth)
    coarse, lies = np.zeros_like(moved), {}
    for name, piece in net.grids.items():
        parts, g, own = cloth.finer[name], cloth.pieces[name].grid, piece.grid
        went = np.where((g >= 0)[..., None], step[g], 0)
        much = tuple(FINE[axis] // parts[axis] for axis in (0, 1))
        some = own[::much[0], ::much[1]]
        now = np.where((some >= 0)[..., None], calm[some], 0)
        now[::parts[0], ::parts[1]] = went
        lies[name] = np.where((some >= 0)[..., None], net.at[some] + now, np.nan)
        smooth = toon_finer.evenly(now, *much)
        there = own >= 0
        coarse[own[there]] = smooth[there]
    # (At an edge the mesh is all there is: a step in the bump there drew a dark line.)
    inner = np.where(edge, 0.0, 1.0)
    for _ in range(5):
        least = np.full(len(at), 1.0)
        np.minimum.at(least, both[:, 0], inner[both[:, 1]])
        inner = np.minimum(inner, least + 0.2)
    net.fine, net.high = inner * dot3(moved - coarse, outward), inner * dot3(moved, outward)
    if not how.get("long"):
        # (A short sleeve is no wider than the arm: what the net crumples there near its hem looked like a tear.)
        net.fine, net.high = (np.where(arms, 0.15 * told, told) for told in (net.fine, net.high))
    aim, places = stood[every] + step[every], cloth.at[every]
    for _ in range(12):
        places = places + aim - standing(places, follow[every], look)
    cloth.at[every] = places
    rest_of_them = {}
    for name, stands in lies.items():
        grid = cloth.pieces[name].grid
        good = np.isfinite(stands).all(axis=-1)
        ways_ = toon_finer.spread_out(np.where((grid >= 0)[..., None], follow[grid], np.nan), *cloth.finer[name])
        good &= np.isfinite(ways_).all(axis=-1)
        aim, places, goes = stands[good], stands[good].copy(), ways_[good]
        for _ in range(12):
            places = places + aim - standing(places, goes, look)
        rest_of_them[name] = np.full(stands.shape, np.nan)
        rest_of_them[name][good] = places
    toon_finer.put_between(cloth, rest_of_them)
    cloth.fallen = net
    return net


def dot3(a, b):
    return np.einsum("nx,nx->n", a, b)


def room(cloth, how, look, net, stood, names, cut, belt=None):
    """How far each point of the net may go, and how much longer than their way its threads are. Cloth is held where something is sewn to it or lies on it, and at the edges it ends on."""
    much = float(how["simulated"])
    skirt = "left" not in names
    x, y, z = net.at.T
    away = np.full(len(net.at), 1.0)
    edge = np.zeros(len(net.at), bool)
    for piece in net.grids.values():
        g = np.pad(piece.grid, 1, constant_values=-1) >= 0
        rim = ~(g[:-2, 1:-1] & g[2:, 1:-1] & g[1:-1, :-2] & g[1:-1, 2:]) & (piece.grid >= 0)
        edge[piece.grid[rim]] = True
    # (An edge two pieces share is a seam and none.)
    seen = np.zeros(len(net.at), int)
    for piece in net.grids.values():
        seen[np.unique(piece.grid[piece.grid >= 0])] += 1
    edge &= seen < 2
    net.fast = np.zeros(len(net.at), bool)
    for name, piece in cloth.pieces.items():
        if name in names or name.endswith(("hem", "inside", "cuff")) or "button" in name or name.startswith(("belt end", "buckle")):
            continue
        some = piece.grid[piece.grid >= 0]
        lines = stood[np.unique(some)]
        if name in ("belt", "band"):
            low, high = lines[:, 2].min(), lines[:, 2].max()
            if name == "belt" or skirt:
                away = np.minimum(away, np.where(z > high, z - high, np.maximum(low - z, 0)))
                continue
        for part in np.array_split(np.arange(len(net.at)), max(len(net.at) // 1500, 1)):
            far = np.sqrt(((net.at[part][:, None] - lines[None]) ** 2).sum(axis=2).min(axis=1)) - 0.008
            away[part] = np.minimum(away[part], far)
            if name.split(" ")[0] in ("band", "collar", "leaf", "lapel"):
                net.fast[part] |= far <= 0
    if belt is not None:
        away = np.minimum(away, np.maximum(z - belt - 0.004, 0))
    tucked = belt is not None
    held = FARTHEST * eased(np.clip(away, 0, 1) / 0.045)
    top, none = z.max(), np.zeros(len(z))
    if "back" not in names:
        much *= 0.65
        # Trousers: they hang from the hips, and their hems lie on the shoes.
        fork, low, waist = cut.crotch[2], z.min(), top
        held *= eased((waist - 0.035 - z) / 0.10) * (0.12 + 0.88 * eased((z - low) / 0.060)) * (1 - 0.85 * np.exp(-0.5 * ((z - fork) / 0.045) ** 2 - 0.5 * (x / 0.05) ** 2))
        knee = look.joints["LeftLeg"][2]
        bump = lambda height, wide: np.exp(-0.5 * ((height - knee) / wide) ** 2)

        def more(kind, middle, pairs):
            height, side = middle[:, 2], np.sign(middle[:, 0])
            own = 0.5 + 0.5 * uneven(middle, 3, 0.30)
            if kind == "up":
                return 1 + much * (0.030 + 0.130 * own * bump(height, 0.07) + 0.065 * eased((low + 0.24 - height) / 0.14) + 0.030 * np.exp(-0.5 * ((height - fork + 0.04) / 0.05) ** 2))
            if kind == "across":
                return 1 + much * (0.012 + 0.012 * own)
            lean = side * (0.110 * own * bump(height, 0.13) + 0.080 * np.exp(-0.5 * ((height - fork + 0.03) / 0.06) ** 2))
            return 1 + much * (lean * (1 if kind == "askew" else -1))
        # (Right over the hem nothing slides down: the threads there lie too far apart to hang over it, and showed the inside.)
        return held, more, none, np.where(z < low + 0.055, 1e-6, 0), edge, none > 0
    hem = np.where(edge, 1.0 if skirt else 0.0, 1.0)
    held *= hem
    arms = np.zeros(len(net.at), bool)
    for name in ("left", "right"):
        if name in net.grids:
            arms[np.unique(net.grids[name].grid[net.grids[name].grid >= 0])] = True
    if skirt:
        waist, low = top, z.min()

        def more(kind, middle, pairs):
            down = np.clip((waist - middle[:, 2]) / (waist - low), 0, 1)
            own = 0.6 + 0.4 * uneven(middle * (1, 1, 0), 7, 0.22)
            if kind == "across":
                return 1 + much * own * (0.120 * np.exp(-down / 0.12) + 0.280 * eased(down / 0.8))
            return np.full(len(middle), 1 + much * 0.008 * (kind == "up"))
        return held, more, none, eased((waist - z) / 0.08), edge, none > 0
    belt = [stood[np.unique(cloth.pieces[name].grid)][:, 2].mean() for name in ("belt",) if name in cloth.pieces]
    waist = belt[0] if belt else getattr(cut, "waist_at", None) or z[~arms].min()
    low = z[~arms].min()
    if belt:
        # The edge it closes with stays closed.
        held *= np.where(~arms & (y < np.median(y)), 0.10 + 0.90 * eased((np.abs(x) - 0.015) / 0.045), 1.0)
    if belt and not tucked:
        held[edge & ~arms] = 0.010
    held *= np.where(arms, 1.0, eased((look.pit + 0.06 - z) / 0.10) * 0.65 + 0.35)
    # Sleeves stay as they were cut: what little of a short one could fall only curled its hem, and a long one got lumps at the elbow.
    held[arms], net.fast[arms] = 0, True
    # (And the trunk little beside them: its folds went up into the armhole and stood out of it in shards.)
    if arms.any():
        line = net.at[arms & (seen > 1)]
        if len(line):
            far = np.concatenate([np.linalg.norm(part[:, None] - line[None], axis=2).min(axis=1) for part in np.array_split(net.at, len(net.at) // 1500 + 1)])
            held *= eased((far - 0.010) / 0.050)
            net.fast |= far <= 0.010

    def more(kind, middle, pairs):
        out, on_arm = np.ones(len(middle)), arms[pairs].all(axis=1)
        own = 0.5 + 0.5 * uneven(middle, 11, 0.20)
        height = middle[:, 2]
        # The sleeves are longer than the arm: they lie in folds at the elbow and over the cuff.
        sleeve = net.grids.get("left")
        if sleeve is not None:
            points = net.at[np.unique(sleeve.grid[sleeve.grid >= 0])]
            up, down = points[:, 2].max(), points[:, 2].min()
            along = np.clip((up - height) / max(up - down, 1e-6), 0, 1)
            long = (up - down) > 0.20
            if long:
                fold = 0.055 * own * np.exp(-0.5 * ((along - 0.55) / 0.13) ** 2) + 0.045 * eased((along - 0.70) / 0.2) + 0.015
                askew = 0.030 * np.exp(-0.5 * ((along - 0.45) / 0.18) ** 2) * np.sign(middle[:, 0])
            else:
                fold, askew = np.full(len(middle), 0.025), 0.020 * np.sign(middle[:, 0])
            arm = {"up": fold, "across": 0.018 + 0 * fold, "askew": askew, "askance": -askew}[kind]
        else:
            arm = np.zeros(len(middle))
        # The trunk blouses a little over what gathers it at the waist, and falls from there in flutes.
        near_waist, below = np.exp(-np.abs(height - waist) / 0.05) * bool(belt or tucked), eased((waist - height) / max(waist - low, 0.05)) if belt else 0 * height
        trunk = {"up": 0.010 + 0.055 * near_waist * (height > waist), "across": 0.020 + 0.130 * near_waist * own + 0.200 * below * own}.get(kind, 0 * height)
        return out + much * np.where(on_arm, arm, trunk)
    return held, more, 0.04 * eased((z - look.pit + 0.10) / 0.06) * (z > look.pit - 0.12) + 0.03 * arms, np.where(arms, 0, eased((waist - 0.02 - z) / 0.06) if belt else 0 if tucked else 1e-6), edge, arms


def told_on(sheet, cloth):
    """What the mesh of a garment that has fallen is too coarse for, in the bump, once the shade is painted; and a breath of shade of its own."""
    net = cloth.fallen
    pieces = {}
    for name, piece in net.grids.items():
        uv, up, across = cloth.pieces[name].uv, *FINE
        rows, columns = np.mgrid[0:piece.rows, 0:piece.columns]
        i, j = np.minimum(rows // up, uv.shape[0] - 2), np.minimum(columns // across, uv.shape[1] - 2)
        t, s = (rows / up - i)[..., None], (columns / across - j)[..., None]
        parts = [((1 - s) * (1 - t), uv[i, j]), (s * (1 - t), uv[i, j + 1]), (s * t, uv[i + 1, j + 1]), ((1 - s) * t, uv[i + 1, j])]
        pieces[name] = SimpleNamespace(grid=piece.grid, uv=sum(np.where(share > 0, share * np.where(share > 0, value, 0), 0) for share, value in parts))
    place = lambda name: ((pieces[name].uv - sheet.low[name]) * sheet.scale + sheet.corner[name]) / sheet.size
    fake = SimpleNamespace(cloth=SimpleNamespace(pieces=pieces, hidden=set(), upon={}), size=sheet.size, uv=place)
    drawn, there = spread(fake, np.stack([net.fine, net.high], axis=1))
    drawn = np.where(there[..., None], drawn, 0)
    sheet.bump += larger(np.clip(drawn[..., 0], -0.0045, 0.0045))
    # (Painted darker as well, as the folds of the tables are, their hollows looked like stains: these have a form that takes the light by itself.)
    shade = larger(drawn[..., 1])
    sheet.colour *= (1 + np.clip(18.0 * (shade - blurred(shade, 40)), -0.06, 0.05))[..., None].astype(np.float32)
