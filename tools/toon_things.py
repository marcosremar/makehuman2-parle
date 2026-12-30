"""
The things people hold, take and put down in our movements, in their real sizes, as small meshes made here: {"points": [[x, y, z]], "faces": [[a, b, c]], "color": "#rrggbb"}.
A thing is a list of such pieces in its own axes (as told in `toon_grip`); where it is over time is a track [[x, y, z, qx, qy, qz, qw]], one a frame.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def piece(points, faces, color, at=(0, 0, 0)):
    return {"points": np.round(np.asarray(points, float) + np.asarray(at, float), 5).tolist(), "faces": np.asarray(faces, int).tolist(), "color": color}


def box(size, at=(0, 0, 0), color="#777777"):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.array(size, float) / 2
    return piece(v, [t for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)) for t in ((a, b, c), (a, c, d))], color, at)


def fine(clip, names, most=.05):
    """The movement with the things of those names in small triangles: surfaces are looked for near the middle of a triangle, and a table top of two is nowhere near."""
    def cut(q):
        p, f = np.array(q["points"], float), np.array(q["faces"], int)
        for _ in range(24):
            e = np.stack([np.linalg.norm(p[f[:, (k + 1) % 3]] - p[f[:, k]], axis=1) for k in range(3)], 1); long = e.max(1) > most
            if not long.any():
                break
            g = f[long]; k = e[long].argmax(1); r = np.arange(len(g)); a, b, c = g[r, k], g[r, (k + 1) % 3], g[r, (k + 2) % 3]; m = len(p) + r; p = np.concatenate([p, (p[a] + p[b]) / 2]); f = np.concatenate([f[~long], np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        p, back = np.unique(p.round(6), axis=0, return_inverse=True); return {**q, "points": p.tolist(), "faces": back.reshape(-1)[f].tolist()}
    return {**clip, "props": {k: {**v, "pieces": [cut(q) for q in v["pieces"]]} if k in names and "pieces" in v else v for k, v in clip.get("props", {}).items()}}


def lathe(profile, color, at=(0, 0, 0), sides=28, axis="y"):
    """A round thing: (half as wide, how high) from below to above on its outside; the ends on the axis close it."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False); v = np.array([[r * np.sin(x), y, r * np.cos(x)] for r, y in profile for x in a]); f = []
    for i in range(len(profile) - 1):
        for j in range(sides):
            k = (j + 1) % sides; p, q, r, s = i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j; f += [(p, q, r), (p, r, s)]
    v = v if axis == "y" else v[:, [1, 0, 2]] * [1, -1, 1] if axis == "x" else v[:, [0, 2, 1]] * [1, -1, 1]; return piece(v, f, color, at)


def tube(radius, long, at=(0, 0, 0), color="#777777", axis="y"):
    return lathe([(1e-5, -long / 2), (radius, -long / 2), (radius, long / 2), (1e-5, long / 2)], color, at, 24, axis)


def ball(radius, at=(0, 0, 0), color="#777777", low=0.0, high=1.0):
    t = np.linspace(low * np.pi, high * np.pi, 19)[::-1]; return lathe([(max(1e-5, radius * np.sin(x)), radius * np.cos(x)) for x in t], color, at, 32)


def plate(size, color, corner=.0032, at=(0, 0, 0), bow=0.0):
    """A thin flat thing with round corners in x and z (a card, a phone); `bow`: how far its middle stands out."""
    w, t, h = np.array(size, float) / 2; a = np.linspace(0, np.pi / 2, 5); c = min(corner, w, h); ring = np.concatenate([np.stack([sx * (w - c) + c * np.cos(a + q), sz * (h - c) + c * np.sin(a + q)], 1) for q, sx, sz in ((0, 1, 1), (np.pi / 2, -1, 1), (np.pi, -1, -1), (3 * np.pi / 2, 1, -1))]); n = len(ring)
    v = np.concatenate([np.stack([ring[:, 0], np.full(n, y), ring[:, 1]], 1) for y in (-t, t)] + [[[0, -t, 0], [0, t, 0]]]); f = []
    for i in range(n):
        j = (i + 1) % n; f += [(i, n + i, n + j), (i, n + j, j), (2 * n, i, j), (2 * n + 1, n + j, n + i)]
    return piece(v, f, color, at)


def sheet(size, color, bow=0.0, at=(0, 0, 0), rows=8):
    """A piece of paper, seen from both sides, a little bent along its length."""
    w, _, h = np.array(size, float) / 2; z = np.linspace(-h, h, rows + 1); y = bow * (1 - (z / h) ** 2); v = np.array([[x, y[i] + e, z[i]] for e in (.00012, -.00012) for i in range(rows + 1) for x in (-w, w)]); f = []; m = 2 * (rows + 1)
    for i in range(rows):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2; f += [(a, d, c), (a, c, b), (m + a, m + b, m + c), (m + a, m + c, m + d)]
    return piece(v, f, color, at)


def pipe(way, radius, color, sides=10):
    """A thin round thing along places (a straw, a handle)."""
    way = np.array(way, float); d = np.gradient(way, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); up = np.array([.2, .1, 1.0]); a = np.cross(d, up); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(d, a); t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    v = np.concatenate([p + radius * (np.outer(np.cos(t), x) + np.outer(np.sin(t), y)) for p, x, y in zip(way, a, b)]); f = []
    for i in range(len(way) - 1):
        for j in range(sides):
            k = (j + 1) % sides; p, q, r, s = i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j; f += [(p, q, r), (p, r, s)]
    return piece(v, f, color)


def rows(place, turn):
    """A track of a thing: places (T, 3) and turns (T, 3, 3), or one of each."""
    p = np.atleast_2d(place); q = Rotation.from_matrix(np.asarray(turn, float).reshape(-1, 3, 3)).as_quat(); q = np.repeat(q, len(p), 0) if len(q) < len(p) else q; flip = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)
    return np.round(np.concatenate([p, q * np.concatenate([[1.0], np.cumprod(flip)])[:, None]], 1), 4).tolist()


# ---- the things
def card():
    return [plate((.054, .0009, .0856), "#2b3fa0"), box((.011, .0011, .009), (0, 0, -.024), "#d9b84c"), box((.030, .0011, .006), (-.004, 0, .030), "#dfe3ee")]


def identity():
    return [plate((.060, .0009, .0880), "#dfe9e2"), box((.050, .0011, .026), (0, 0, -.026), "#6fa287"), box((.022, .0012, .028), (.012, 0, .018), "#54707f")]


def note(bow=.004):
    return [sheet((.065, 0, .142), "#7fb08a", bow), sheet((.040, 0, .050), "#a9cdb0", bow * .15, (0, bow * .9 + .0003, 0))]


def wad():
    return [box((.065, .0040, .142), (0, 0, 0), "#e6efe4"), box((.0652, .0003, .1422), (0, .0020, 0), "#7fb08a"), box((.0652, .0003, .1422), (0, -.0020, 0), "#7fb08a"), box((.040, .0004, .050), (0, .0021, 0), "#a9cdb0")]


def glass(size, full=.72, liquid="#d9962f"):
    """Hollow, a little wider at the rim, with something in it."""
    low, high, tall = size; w = .0014; h = tall / 2; at = lambda y: low + (high - low) * (y + h) / tall; top = -h + full * tall
    return [lathe([(1e-5, -h), (low, -h), (high, h), (high - w, h), (at(-h + .006) - w, -h + .006), (1e-5, -h + .006)], "#dbe9ee"), lathe([(1e-5, -h + .0065), (at(-h + .0065) - 1.3 * w, -h + .0065), (at(top) - 1.3 * w, top), (1e-5, top)], liquid)]


def coconut(radius, straw):
    """Green, its top cut open, a straw that bends to who drinks. `straw`: its places."""
    return [ball(radius, color="#4a9440", low=.17), lathe([(radius * .51, radius * .85), (radius * .50, radius * .90), (radius * .30, radius * .91), (radius * .28, radius * .80), (1e-5, radius * .78)], "#f4f0e2"), pipe(straw, .0030, "#f2f2f2")]


def watch(wide, deep, middle=(0, 0)):
    """Round a wrist that runs along z: the strap, and the dial on the side of -y. `wide`, `deep`: half the wrist across and through."""
    a = np.linspace(0, 2 * np.pi, 37)[:-1]; t = .0022; h = .009; ring = lambda e, z: np.stack([(wide + e) * np.sin(a) + middle[0], -(deep + e) * np.cos(a) + middle[1], np.full(36, z)], 1); v = np.concatenate([ring(.0006, -h), ring(t, -h), ring(t, h), ring(.0006, h)]); f = []
    for i in range(4):
        for j in range(36):
            p, q, r, s = i * 36 + j, i * 36 + (j + 1) % 36, ((i + 1) % 4) * 36 + (j + 1) % 36, ((i + 1) % 4) * 36 + j; f += [(p, r, q), (p, s, r)]
    y = middle[1] - deep - t; face = lambda r, d, c: lathe([(1e-5, 0), (r, 0), (r, d), (1e-5, d)], c)
    def dial(r, d, off, c):
        q = face(r, d, c); p = np.array(q["points"]) * [1, -1, 1]; return piece(p + [middle[0], y - off, 0], [x[::-1] for x in q["faces"]], c)
    return [piece(v, np.array(f)[:, ::-1], "#3a2c22"), dial(.0175, .006, -.0005, "#c9ced3"), dial(.0150, .0006, .0056, "#f5f6f7"), box((.0016, .0006, .0105), (middle[0], y - .0066, .0045), "#1c1f24"), box((.0080, .0006, .0018), (middle[0] + .0035, y - .0066, 0), "#1c1f24")]
