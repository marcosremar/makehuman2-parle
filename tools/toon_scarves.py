"""
    License information: data/licenses/makehuman_license.txt

    What is worn over the clothes, for the pilot (`toon_pilot`): a scarf round the neck with its two ends hanging down in front, and a sash round the waist with an end at the side. `toon_worn.apply` puts
    them on, over whatever top somebody wears, collar and lapels and all.

    In the words of a person (`worn`, see `toon_people`), each with a `cloth`, that is a colour or a pattern (`toon_people.stripes`...), as a garment has it:

      scarf   `long` how far the longer end hangs, as a share of the trunk (0.55), `thick` how full it is wound (1), `fringe` the colour of the fringe, or False for none; `tucked`: no ends, they are under the coat;
              `small`: a kerchief of silk, tied close to the neck, with two short tips
      sash    `high` how broad it is (metres, 0.085), `at` how far its middle lies over the hips, as a share of the way to the armpit (0.30), `end` how far its end hangs down (metres, 0.26; 0 for none), `side` 1 or -1;
              `buckle`: a colour, for a belt, which has no end

    How they are made:
      - Both are told round the trunk or the neck by rays from outside (`met_round`): how far out the skin and the clothes come at every angle and height. The cloth lies on the farthest of these, spanned over the hollows as cloth is.
      - The ends hang from there: straight down from what stands out farthest over them (`hanging`), never into it.
      - Every point goes with the bones of what it lies on, evened out along the cloth, for that is stiffer than skin.
      - The cloth is painted in metres by `toon_patterns`, as that of the garments is, with the shade of its folds.

    Metres, z up, the face to -y, the character's left at +x. Only numpy above `apply`: the shapes can be tested without Blender.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_patterns  # noqa: E402
from toon_hair_base import smooth_step, unit  # noqa: E402
from toon_jewels import Surface, held_by  # noqa: E402
from toon_worn import first_hit  # noqa: E402

NAMES = {"scarf": "Acc_Cachecol", "sash": "Acc_Faixa", "shawl": "Acc_Xale"}
TRIANGLES_MOST = {"scarf": 3000, "sash": 2100, "shawl": 6300}
SCARF = dict(long=0.55, thick=1.0, fringe=None, tucked=False, small=False)
SASH = dict(high=0.085, at=0.30, end=0.26, side=1, buckle=None)
SHAWL = dict(long=0.24, back=0.20, front=0.15, fringe=None)
# How far off what it lies on the under side of a cloth is, and how wide the map is, in points.
OFF, SIZE = 0.0022, 1024


# ---- what they lie on

def met_round(points, faces, middles, turn, away=0.45):
    """How far from an axis (`middles`, one for each level: n x 3) a mesh comes at the angles `turn` (0 to the front, more to the left), met from outside: levels x angles, NaN where nothing is."""
    ways = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    out = np.full((len(middles), len(turn)), np.nan)
    for row, middle in enumerate(middles):
        high = points[:, 2][faces]
        near = faces[(high.min(axis=1) <= middle[2] + 1e-6) & (high.max(axis=1) >= middle[2] - 1e-6)]
        if len(near):
            far = first_hit(points, near, middle + away * ways, -ways)
            out[row] = np.where(np.isfinite(far) & (far < away), away - far, np.nan)
    return out


def without_spikes(far, beside=2):
    """Rounds without what stands out at a few angles only, the torn edge of a sleeve that hangs beside the trunk: each place no farther out than the least within reach of it, taken back out as far as it was."""
    pick = lambda grid, how: how.reduce([np.roll(grid, step, axis=1) for step in range(-beside, beside + 1)])
    return np.minimum(far, pick(pick(far, np.minimum), np.maximum) + 0.010)


def mended(far):
    """What no ray met, from its neighbours round and then along."""
    far = far.copy()
    for row in range(len(far)):
        there = np.isfinite(far[row])
        if there.any() and not there.all():
            at = np.arange(far.shape[1])
            far[row] = np.interp(at, at[there], far[row][there], period=far.shape[1])
    there = np.isfinite(far).all(axis=1)
    if not there.any():
        raise ValueError("no ray met anything")
    at = np.arange(len(far))
    return np.stack([np.interp(at, at[there], column) for column in far[there].T], axis=1)


def spanned(far, turn, over=0.6):
    """Cloth over the hollows of a round: each place at least as far out as the straight line between any two others not farther than `over` radians beside it."""
    out, step = far.copy(), turn[1] - turn[0]
    reach = int(over / step)
    for a in range(1, reach + 1):
        for b in range(1, reach + 1):
            one, two = np.roll(far, a, axis=-1), np.roll(far, -b, axis=-1)
            # The chord between a place `a` steps before and one `b` steps after, met by the ray between them.
            out = np.maximum(out, one * two * np.sin((a + b) * step) / np.maximum(one * np.sin(a * step) + two * np.sin(b * step), 1e-9))
    return out


def smoothed(grid, rounds, round_=True):
    """Values (rows x columns) evened out both ways; the columns go round, or end."""
    for _ in range(rounds):
        beside = np.roll(grid, 1, axis=1) + np.roll(grid, -1, axis=1) if round_ else np.concatenate([grid[:, :1], grid[:, :-1]], axis=1) + np.concatenate([grid[:, 1:], grid[:, -1:]], axis=1)
        grid = (2 * grid + beside) / 4
        up = np.concatenate([grid[:1], grid[:-1]]) + np.concatenate([grid[1:], grid[-1:]])
        grid = (2 * grid + up) / 4
    return grid


# ---- the mesh

class Mesh:
    """Closed pieces of cloth, each told by its rings, with places on a map that is laid out in metres: every piece has a strip of it."""

    def __init__(self):
        self.points, self.faces, self.uv, self.strips, self.count, self.top = [], [], [], [], 0, 0.0

    def strip(self, name, wide, tall):
        """A piece of the map, `wide` x `tall` metres: gives its lower edge."""
        low = self.top
        self.strips.append(SimpleNamespace(name=name, low=low, wide=wide, tall=tall))
        self.top += tall + 0.006
        return low

    def add(self, points, faces, uv):
        self.points.append(np.asarray(points, float))
        self.faces += [tuple(int(self.count + one) for one in face) for face in faces]
        self.uv += uv
        self.count += len(points)

    def ringed(self, name, rings, along, across):
        """A closed cloth out of closed rings (n x m x 3), the last joined to the first (a wound scarf, a sash). `along` (n + 1): metres round, `across` (m + 1): metres round a ring."""
        n, m = rings.shape[:2]
        low = self.strip(name, along[-1], across[-1])
        faces = [(i * m + j, i * m + (j + 1) % m, (i + 1) % n * m + (j + 1) % m, (i + 1) % n * m + j) for i in range(n) for j in range(m)]
        uv = [[(along[i], low + across[j]), (along[i], low + across[j + 1]), (along[i + 1], low + across[j + 1]), (along[i + 1], low + across[j])] for i in range(n) for j in range(m)]
        self.add(rings.reshape(-1, 3), *outwards(rings.reshape(-1, 3), faces, uv))

    def sheet(self, name, upper, under, along, across):
        """A cloth with two sides and an edge, out of the grids of both (rows x columns x 3). Both sides have the same place on the map, for a pattern is woven through."""
        rows, columns = upper.shape[:2]
        low = self.strip(name, across[-1], along[-1])
        at = lambda r, c: (across[c], low + along[-1] - along[r])
        number = lambda side, r, c: side * rows * columns + r * columns + c
        faces, uv = [], []
        for r in range(rows - 1):
            for c in range(columns - 1):
                corners = [(r, c), (r + 1, c), (r + 1, c + 1), (r, c + 1)]
                faces += [tuple(number(0, *one) for one in corners), tuple(number(1, *one) for one in corners[::-1])]
                uv += [[at(*one) for one in corners], [at(*one) for one in corners[::-1]]]
        rim = [(r, 0) for r in range(rows)] + [(rows - 1, c) for c in range(1, columns)] + [(r, columns - 1) for r in range(rows - 2, -1, -1)] + [(0, c) for c in range(columns - 2, 0, -1)]
        for one, two in zip(rim, rim[1:] + rim[:1]):
            faces.append((number(0, *one), number(1, *one), number(1, *two), number(0, *two)))
            uv.append([at(*one), at(*one), at(*two), at(*two)])
        points = np.concatenate([upper.reshape(-1, 3), under.reshape(-1, 3)])
        self.add(points, *outwards(points, faces, uv))

    def made(self):
        wide = max(max(strip.wide for strip in self.strips), self.top)
        self.scale = wide
        uv = np.array([place for corners in self.uv for place in corners]) / wide
        return SimpleNamespace(points=np.concatenate(self.points), faces=self.faces, uv=np.clip(uv, 0, 1), wide=wide, strips=self.strips, triangles=sum(len(face) - 2 for face in self.faces))


def outwards(points, faces, uv):
    """The faces of a closed piece turned so that it looks outwards."""
    corners = np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)])
    a, b, c = (points[corners[:, k]] - points.mean(axis=0) for k in range(3))
    if (a * np.cross(b, c)).sum() < 0:
        return [face[::-1] for face in faces], [one[::-1] for one in uv]
    return faces, uv


def gone(points):
    """How far along a line of places each is."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


# ---- the scarf

def coiled(share, lobes):
    """The outline of cloth wound round a neck, over its height (0..1, from below up): how full it is, in soft lobes one over the other."""
    whole = np.clip(1 - (2 * share - 1) ** 2, 0, 1) ** 0.45
    return whole * (0.52 + 0.48 * np.abs(np.sin(np.pi * np.clip(lobes, 0, None))) ** 0.55)


def foot_of_the_neck(points, faces, foot, head):
    """`base`: the middle of the neck where it goes over into the shoulders, 1.35 times as wide as where it is thinnest; with the joints `foot` and `head`."""
    turn = 2 * np.pi * np.arange(24) / 24
    shares = np.linspace(0.75, -0.6, 28)
    middles = foot + shares[:, None] * (head - foot)
    far = met_round(points, faces, middles, turn, 0.16)
    # (Aside only: before and behind are the jaw and the nape.)
    wide = np.nanmedian(far[:, [5, 6, 7, 17, 18, 19]], axis=1)
    thin = int(np.nanargmin(wide))
    over = np.flatnonzero((np.arange(len(shares)) > thin) & ~(wide < 1.35 * wide[thin]))
    base = middles[over[0]] if len(over) else foot
    return SimpleNamespace(base=np.asarray(base, float), foot=np.asarray(foot, float), head=np.asarray(head, float))


def neck_round(neck, chest, style):
    """The rings of the cloth round the neck: (angles x round the cloth x 3), and how high it is over what it lies on for the shade."""
    points, faces = chest
    small = style["small"]
    # (On a broad neck its foot is far down on the shoulders: a cloth is wound where the neck is, or a high collar stood out over it.)
    up = max(neck.foot[2] - 0.004 - neck.base[2], 0.0)
    neck = SimpleNamespace(**{**vars(neck), "base": neck.base + (neck.head - neck.foot) * up / (neck.head[2] - neck.foot[2])})
    high, full = (0.052, 0.0115) if small else (0.098, 0.026)
    if not small:
        # On a short neck it is wound flatter: as high as on a long one it stood up to the ears.
        high = float(np.clip(1.15 * (neck.head[2] - neck.base[2]), 0.070, 0.098))
        full *= (high / 0.098) ** 0.6
    full *= style["thick"]
    turn = 2 * np.pi * np.arange(44) / 44
    # It leans with the neck: before the throat it lies lower than at the nape.
    lean = 0.42
    levels = np.linspace(-0.016 if small else -0.026, high - (0.016 if small else 0.026), 11)
    axis = (neck.head - neck.foot) / (neck.head[2] - neck.foot[2])
    # (Behind only a little: on a broad neck it stood up there like the brim of a hat, far off the nape.)
    ways = unit(np.stack([np.sin(turn), -np.cos(turn), -np.where(np.cos(turn) > 0, lean, 0.30 * lean) * np.cos(turn)], axis=1))
    far = []
    for level in levels:
        middle = neck.base + axis * level
        near = first_hit(points, faces, middle + 0.30 * ways, -ways)
        far.append(np.where(np.isfinite(near) & (near < 0.29), 0.30 - near, np.nan))
    far = mended(np.array(far))
    # On the shoulders a level runs out over the flat: there the cloth keeps to the neck and lies on them.
    slim = np.median(far[len(levels) // 2:], axis=0)
    if not small:
        # (Not by the jaw of a heavy head: as wide as that all the way down, it stood off the neck like a tyre.)
        slim = np.minimum(slim, 1.10 * np.min(far, axis=0) + 0.006)
    under = spanned(np.minimum(far, slim * 1.42), turn, 0.5)
    # From above down it never comes in again, but for a little.
    for row in range(len(levels) - 2, -1, -1):
        under[row] = np.maximum(under[row], under[row + 1] - 0.0015)
    under = smoothed(under, 2) + OFF
    lift = np.maximum(far + OFF - under, 0)
    share = (levels - levels[0]) / (levels[-1] - levels[0])
    many = 13
    rows = np.linspace(0.02, 0.98, many)
    rings, crease = [], []
    for column, angle in enumerate(turn):
        lobes = (2.0 if small else 2.45) * rows + 0.42 * np.sin(angle + 0.6) + 0.20 * np.sin(2 * angle)
        out = full * coiled(rows, lobes) * (1 + 0.10 * np.sin(2 * angle + 1.0) + 0.10 * np.cos(angle))
        base = np.interp(rows, share, under[:, column])
        at = np.interp(rows, share, levels)
        # Where the shoulder comes up under it, the cloth rides on it.
        ride = np.interp(rows, share, np.minimum(lift[:, column], 0.030)) * 0.55
        place = lambda r, z: neck.base + axis * z + ways[column] * r
        outer = [place(b + o, z + k) for b, o, z, k in zip(base, out, at, ride)]
        inner = [place(b - 0.0015, z + k) for b, z, k in zip(base[::-1][[1, 6, 11]], at[::-1][[1, 6, 11]], ride[::-1][[1, 6, 11]])]
        rings.append(outer + inner)
        crease.append(np.concatenate([coiled(rows, lobes) / np.maximum(np.clip(1 - (2 * rows - 1) ** 2, 0, 1) ** 0.45, 0.3), np.full(3, 0.5)]))
    return np.array(rings), np.array(crease), turn


def hanging(points, faces, columns, top, long, rows, spread=None):
    """A cloth that hangs down in front: `columns` where its threads are aside (x), `top` where they begin (y, z for each), `long` how far down. It lies on what stands out farthest over each place."""
    down = np.linspace(0, 1, rows)
    out = np.zeros((rows, len(columns), 3))
    for column, x in enumerate(columns):
        z = top[column, 1] - down * long
        aside = x if spread is None else x + spread * down * (column / (len(columns) - 1) - 0.5)
        aside = np.broadcast_to(aside, z.shape)
        met = first_hit(points, faces, np.stack([aside, np.full(rows, -0.8), z], axis=1), (0, 1, 0)) - 0.8
        met = np.where(np.isfinite(met), met, np.inf)
        y = np.minimum.accumulate(np.minimum(met - OFF - 0.0015, np.where(down < 0.001, top[column, 0], np.inf)))
        y = np.where(np.isfinite(y), y, top[column, 0])
        out[:, column] = np.stack([aside, y, z], axis=1)
    # A cloth is stiffer than what it lies on: its threads go together.
    y = out[..., 1]
    for _ in range(3):
        y = np.minimum(y, smoothed(y, 1, round_=False))
    out[..., 1] = y
    return out


def thickened(grid, thick):
    """Both sides of a cloth whose under side lies on a grid (rows x columns x 3): it is round at its edges."""
    way = unit(np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0)))
    way = way * np.where(way[..., 1:2] > 0, -1, 1)
    columns = np.linspace(-1, 1, grid.shape[1])
    return grid + way * thick * (0.45 + 0.55 * (1 - np.abs(columns) ** 4))[None, :, None], grid


def scarf(neck, chest, trunk, style):
    """A scarf round a neck (`foot_of_the_neck`), over the skin and the clothes (`chest`: points, faces); `trunk`: how long the trunk is, from the hips to the neck."""
    mesh, (points, faces) = Mesh(), chest
    rings, crease, turn = neck_round(neck, chest, style)
    line = rings[:, 5]
    along = np.append(gone(line), 0)
    along[-1] = along[-2] + np.linalg.norm(line[0] - line[-1])
    ring = rings[0]
    across = np.append(gone(ring), 0)
    across[-1] = across[-2] + np.linalg.norm(ring[0] - ring[-1])
    mesh.ringed("round", rings, along, across)
    shades = {"round": crease}
    if not style["tucked"]:
        half, small = (0.030, True) if style["small"] else (0.043, False)
        front = rings[[0, 1, 2, -1, -2]].reshape(-1, 3)
        low, ahead = front[:, 2].min(), front[:, 1].min()
        longer = 0.075 if small else style["long"] * trunk
        proud = []
        for name, middle, long, lean in (("under", -0.007 if small else -0.011, 0.78 * longer, -0.043 if small else -0.055), ("over", 0.008 if small else 0.007, longer, 0.038)):
            wide = np.linspace(-1, 1, 8)
            columns = middle + half * wide * 0.92
            # They come out from under the last coil.
            start = np.stack([np.full(8, ahead + (0.013 if not small else 0.006)), np.full(8, low + (0.014 if not small else 0.007))], axis=1)
            grid = hanging(points, faces, columns, start, long + 0.03, 15, spread=0.024 if not small else -0.040)
            down = np.linspace(0, 1, 15)[:, None]
            grid[..., 0] += lean * down
            # Gathered where the coil holds them, and in soft folds from there down.
            pinch = 1 - (0.50 if small else 0.60) * (1 - smooth_step(down, 0.08, 0.50))
            grid[..., 0] = middle + lean * down + (grid[..., 0] - middle - lean * down) * pinch
            wave = np.cos(np.pi * (1.6 * wide + (0.3 if name == "over" else -0.5)))[None] * (0.35 + 0.65 * (1 - down))
            thick = 0.0042 if small else 0.0085 * style["thick"]
            grid[..., 1] -= (0.0035 if small else 0.0075) * (0.5 + 0.5 * wave)
            if name == "over":
                grid[..., 1] -= thick * smooth_step(0.7 - np.abs(wide - 0.0), 0.0, 0.2)[None] * 0 + thick * 1.05
            if small:
                # The tips of a kerchief run out in a point.
                shape = 1 - 0.85 * smooth_step(down, 0.35, 1.0)
                grid[..., 0] = grid[:, :1, 0] * 0 + middle + lean * down + (grid[..., 0] - middle - lean * down) * shape
            upper, under = thickened(grid, thick)
            proud.append(upper[(upper[..., 2] > low - 0.020) & (upper[..., 2] < low + 0.016)][:, 1].min())
            tall, flat = gone(grid[:, 4]), gone(grid[-3 if not small else 6])
            mesh.sheet(name, upper, under, tall, flat)
            shades[name] = 0.5 + 0.5 * wave
            if style["fringe"] is not False and not small:
                fringed(mesh, upper[-1], under[-1], 0.030, name)
        shades["knot"] = tied(mesh, np.array([0.0, min(proud), low + (0.002 if small else 0.002)]), *((0.0155, 0.0115, 0.0075) if small else (0.0290, 0.0215, 0.0130)))
    made = mesh.made()
    made.shades, made.kind = shades, "scarf"
    made.found = f"{100 * along[-1]:.0f} cm round, {1000 * np.ptp(rings[..., 2]):.0f} mm high"
    return made


def tied(mesh, middle, wide, tall, thick, rows=7, columns=9):
    """The knot that holds both ends: the cloth once round them, a soft cushion before `middle` with its folds running across and a little up. Gives its shade."""
    up, aside = np.meshgrid(np.linspace(1, -1, rows), np.linspace(-1, 1, columns), indexing="ij")
    # Full at its middle, round at its corners.
    x, z = aside * np.sqrt(1 - 0.36 * up ** 2), up * np.sqrt(1 - 0.42 * aside ** 2)
    full = np.clip(1 - np.maximum(np.abs(x) ** 2.6 + np.abs(z) ** 2.6, 0), 0, 1) ** 0.5
    fold = np.cos(np.pi * (1.5 * up + 0.35 * aside + 0.2))
    under = middle + np.stack([wide * x, 0.012 * np.abs(x) ** 2 + 0.004, tall * z + 0.10 * wide * x], axis=-1)
    upper = under - np.stack([0 * x, thick * full * (1 + 0.12 * fold) + 0.0045, 0 * x], axis=-1)
    mesh.sheet("knot", upper, under, gone(upper[:, columns // 2]), gone(upper[rows // 2]))
    return 0.62 + 0.38 * fold


def fringed(mesh, upper, under, long, name, count=9):
    """Little tassels along the end of a cloth."""
    places = np.linspace(0.04, 0.96, count) * (len(upper) - 1)
    take = lambda line, at: line[int(min(at, len(line) - 1.001))] * (1 - at % 1 if at < len(line) - 1 else 0) + line[int(min(at, len(line) - 1.001)) + 1] * (at % 1 if at < len(line) - 1 else 1)
    wide = np.linalg.norm(upper[-1] - upper[0]) / count
    low = mesh.strip(f"fringe {name}", 0.02, 0.034)
    for number, at in enumerate(places):
        middle = (take(upper, at) + take(under, at)) / 2
        aside = unit((upper[-1] - upper[0])[None])[0]
        rings = [middle + (0, 0, 0.003), middle - (0, 0, 0.45 * long), middle - (0, 0, long) + aside * 0.002 * (-1) ** number]
        points = [place + aside * x * wide * much + np.array([0, y * wide * much * 0.8, 0]) for place, much in zip(rings, (0.36, 0.46, 0.30)) for x, y in ((-1, 0), (0, -1), (1, 0), (0, 1))]
        faces = [(r * 4 + k, r * 4 + (k + 1) % 4, r * 4 + 4 + (k + 1) % 4, r * 4 + 4 + k) for r in range(2) for k in range(4)] + [(8, 9, 10, 11), (0, 3, 2, 1)]
        spot = lambda one: (0.005 + 0.01 * (one % 4) / 3, low + 0.032 - 0.028 * (one // 4) / 2)
        uv = [[spot(one) for one in face] for face in faces]
        mesh.add(np.array(points), *outwards(np.array(points), faces, uv))


# ---- the shawl

def shawl(neck, body, style):
    """A big cloth laid over the shoulders, as those who sing fado wear it: round the nape, over the upper arms, in a point down the back, and its two ends down before the chest; long fringes all along its edge.
    `long`: how far down it goes over the arms (metres, along the cloth), `back` and `front` how much farther behind and at its ends."""
    mesh, (points, faces) = Mesh(), body
    many, rows = 65, 15
    turn = 2 * np.pi * np.arange(72) / 72
    levels = np.linspace(0.014, -0.62, 80)
    top = neck.base
    far = mended(met_round(points, faces, top + np.array([(0, 0, one) for one in levels]), turn, 0.60))
    # It lies on what stands out and falls straight from there; on a line drawn tight over what is hollow.
    far = smoothed(spanned(np.maximum.accumulate(far, axis=0), turn, 0.5), 3)
    far = np.maximum.accumulate(np.maximum(far, np.maximum.accumulate(mended(met_round(points, faces, top + np.array([(0, 0, one) for one in levels]), turn, 0.60)), axis=0)), axis=0) + 2.0 * OFF
    share = np.linspace(0, 1, rows)
    grid, fold = np.zeros((rows, many, 3)), np.zeros((rows, many))
    for column, at in enumerate(np.linspace(0, 1, many)):
        # From one end in front round the back to the other; the opening widens downwards.
        aside = 1 - abs(2 * at - 1)
        angles = np.interp(at, (0, 1), (0.16, 2 * np.pi - 0.16)) + (0.10 * share * (1 - aside) ** 3) * (1 if at < 0.5 else -1)
        row = np.arange(len(levels))
        mean = angles.mean() / (2 * np.pi) * 72
        low = int(np.floor(mean)) % 72
        line = far[:, low] * (1 - mean % 1) + far[:, (low + 1) % 72] * (mean % 1)
        gone_ = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(line), np.diff(levels)))])
        long = style["long"] + style["back"] * smooth_step(np.array(aside), 0.45, 1.0) ** 1.2 + style["front"] * (1 - smooth_step(np.array(aside), 0.0, 0.42)) ** 1.2
        step = np.interp(share * long, gone_, row)
        r, z = np.interp(step, row, line), np.interp(step, row, levels)
        wave = np.cos(2 * np.pi * (11 * at + 0.35 * np.sin(5 * at))) * smooth_step(share, 0.15, 1.0)
        r = r + 0.0050 * (1 + wave)  * smooth_step(share, 0.05, 0.6)
        grid[:, column] = np.stack([top[0] + r * np.sin(angles), top[1] - r * np.cos(angles), top[2] + z], axis=1)
        fold[:, column] = 0.55 + 0.45 * wave
    way = unit(np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0)))
    way = way * np.where(((grid - top) * (1, 1, 0.3) * way).sum(axis=-1, keepdims=True) < 0, -1, 1)
    edge = np.minimum(np.minimum(share * 8, (1 - share) * 8)[:, None], np.minimum(np.arange(many), many - 1 - np.arange(many))[None]) .clip(0, 1)
    upper = grid + way * (0.0024 + 0.0022 * edge)[..., None]
    mesh.sheet("cloth", upper, grid, gone(grid[:, many // 2]), gone(grid[rows // 2]))
    for piece in range(8):
        some = slice(piece * 8, piece * 8 + 9)
        fringed(mesh, upper[-1, some], grid[-1, some], 0.062, f"low {piece}", 13)
    made = mesh.made()
    made.shades, made.kind = {"cloth": fold}, "shawl"
    made.found = f"{100 * np.ptp(grid[..., 0]):.0f} cm wide, {100 * np.ptp(grid[..., 2]):.0f} cm high"
    return made


# ---- the sash

def sash(waist, body, style):
    """A cloth or a belt round the waist: `waist`, the middle of it on the axis of the trunk, `body` (points, faces) without the arms."""
    mesh, (points, faces) = Mesh(), body
    belt, high = style["buckle"] is not None, style["high"]
    turn = 2 * np.pi * np.arange(52) / 52
    heights = np.linspace(-high / 2, high / 2, 7)
    far = mended(met_round(points, faces, waist + np.array([(0, 0, one) for one in heights]), turn))
    # (Of the levels one over the other too: the trunk is even there.)
    far = without_spikes(far)
    far = np.minimum(far, np.median(far, axis=0) + 0.030)
    far = np.maximum(smoothed(spanned(np.minimum(far, np.median(far) * 1.8), turn, 0.45), 1), far) + (1.6 if belt else 1.0) * OFF
    if belt:
        far = np.maximum(far, far.max(axis=0) - 0.004)
    share = np.linspace(0, 1, 9)
    ways = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    rings, crease = [], []
    for column, angle in enumerate(turn):
        z = np.interp(share, np.linspace(0, 1, 7), heights) + (0 if belt else 0.006 * np.sin(angle * style["side"] + 0.8))
        lobes = 3.0 * share + 0.35 * np.sin(angle) + 0.2 * np.sin(2 * angle + 1)
        fold = np.ones(9) if belt else 0.30 + 0.70 * np.abs(np.sin(np.pi * lobes)) ** 0.6
        out = (0.0050 if belt else 0.0085) * np.clip(1 - (2 * share - 1) ** (8 if belt else 4), 0, 1) ** 0.5 * fold
        base = np.interp(share, np.linspace(0, 1, 7), far[:, column])
        place = lambda r, up: waist + ways[column] * r + np.array([0, 0, up])
        rings.append([place(b + o, up) for b, o, up in zip(base, out, z)] + [place(b - 0.002, up) for b, up in zip(base[[6, 2]], z[[6, 2]])])
        crease.append(np.append(fold, (0.5, 0.5)))
    rings = np.array(rings)
    along = np.append(gone(rings[:, 4]), 0)
    along[-1] = along[-2] + np.linalg.norm(rings[0, 4] - rings[-1, 4])
    across = np.append(gone(rings[0]), 0)
    across[-1] = across[-2] + np.linalg.norm(rings[0, 0] - rings[0, -1])
    mesh.ringed("round", rings, along, across)
    shades = {"round": np.array(crease)}
    if belt:
        # A square buckle before the middle.
        front = rings[0, :9].mean(axis=0) + (0, -0.004, 0)
        a, b, d = 0.62 * high, 0.60 * high, 0.0035
        frame = [np.array([(x * w, y, z * h) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) + front for w, h, y in ((a, b, 0.003), (a, b, -d), (0.62 * a, 0.58 * b, -d), (0.62 * a, 0.58 * b, 0.003))]
        low = mesh.strip("buckle", 0.02, 0.02)
        ring = np.concatenate(frame)
        faces_ = [(r * 4 + k, r * 4 + (k + 1) % 4, (r + 1) % 4 * 4 + (k + 1) % 4, (r + 1) % 4 * 4 + k) for r in range(4) for k in range(4)]
        mesh.add(ring, *outwards(ring, faces_, [[(0.010, low + 0.010)] * 4 for _ in faces_]))
    elif style["end"]:
        at = int(round((0.085 if style["side"] > 0 else 0.915) * 52)) % 52
        knot = rings[at, 4] + ways[at] * 0.004
        wide = np.linspace(-1, 1, 6)
        for name, lean, long in (("end", 0.020 * style["side"], style["end"]), ("other", -0.012 * style["side"], 0.72 * style["end"])):
            start = np.stack([np.full(6, knot[1] - 0.002), np.full(6, knot[2])], axis=1)
            grid = hanging(points, faces, knot[0] + 0.030 * wide, start, long, 11, spread=0.016)
            down = np.linspace(0, 1, 11)[:, None]
            grid[..., 0] = knot[0] + lean * 2 * down + (grid[..., 0] - knot[0]) * (0.45 + 0.55 * smooth_step(down, 0, 0.35))
            wave = np.cos(np.pi * (1.5 * wide + (0.4 if name == "end" else -0.4)))[None] * (1 - 0.5 * down)
            grid[..., 1] -= 0.004 * (0.5 + 0.5 * wave) + (0.0055 if name == "end" else 0)
            upper, under = thickened(grid, 0.0042)
            mesh.sheet(name, upper, under, gone(grid[:, 3]), gone(grid[-1]))
            shades[name] = 0.5 + 0.5 * wave
            fringed(mesh, upper[-1], under[-1], 0.022, name)
    made = mesh.made()
    made.shades, made.kind = shades, "sash"
    made.found = f"{100 * along[-1]:.0f} cm round"
    return made


# ---- the map

def painted(made, cloth, style, size=SIZE):
    """The map of one of them (size x size x 3, rows from below): its cloth in metres, darker in the hollows between its folds."""
    about = cloth if isinstance(cloth, dict) else dict(pattern="plain", colours=dict(cloth=cloth), cut={})
    own = lambda colour: np.array(colour, np.float32) / 255
    out = np.ones((size, size, 3), np.float32) * own(about["colours"]["cloth"])
    weave = toon_patterns.woven(about["pattern"], about["colours"], about.get("cut"), size / made.wide) if about["pattern"] in toon_patterns.PATTERNS else None
    place = (np.arange(size) + 0.5) / size * made.wide
    for strip in made.strips:
        rows = np.flatnonzero((place > strip.low - 0.003) & (place < strip.low + strip.tall + 0.003))
        u, v = np.meshgrid(place, place[rows] - strip.low)
        if strip.name == "buckle":
            out[rows] = own(style["buckle"])
            continue
        # Round the neck the threads go round it, and on the ends down: a stripe that lies across the ends lies across the coil too.
        colour = weave(v, u) if weave and strip.name == "round" else weave(u, v) if weave else out[rows]
        colour = np.array(colour, np.float32)
        if strip.name.startswith("fringe"):
            colour[:] = own(style.get("fringe") or about["colours"].get("stripe") or about["colours"]["cloth"])
            colour = colour * (0.72 + 0.34 * np.clip(v / 0.034, 0, 1))[..., None]
        else:
            fold = np.asarray(made.shades[strip.name], float)
            if strip.name == "round":
                fold = np.concatenate([fold, fold[:1]])
                x, y = u / strip.wide * (fold.shape[0] - 1), np.clip(v / strip.tall, 0, 1) * (fold.shape[1] - 1)
                fold = np.pad(fold, ((0, 1), (0, 1)), mode="edge")
            else:
                fold = np.broadcast_to(fold, (max(len(fold), 2), fold.shape[1])).T
                x, y = np.clip(u / strip.wide, 0, 1) * (fold.shape[0] - 1), (1 - np.clip(v / strip.tall, 0, 1)) * (fold.shape[1] - 1)
                fold = np.pad(fold, ((0, 1), (0, 1)), mode="edge")
            x = np.clip(x, 0, fold.shape[0] - 1.001)
            i, j = x.astype(int), np.minimum(y.astype(int), fold.shape[1] - 2)
            a, b = x - i, y - j
            here = (fold[i, j] * (1 - a) + fold[i + 1, j] * a) * (1 - b) + (fold[i, j + 1] * (1 - a) + fold[i + 1, j + 1] * a) * b
            colour = colour * (0.66 + 0.36 * np.clip(here, 0, 1))[..., None]
            if style.get("buckle") is None:
                # The threads one just sees from near.
                colour = colour * (1 + 0.035 * np.sin(2 * np.pi * u / 0.0032) * np.sin(2 * np.pi * v / 0.0032))[..., None]
        out[rows] = colour
    return np.clip(out, 0, 1)


# ---- in the scene

def shares_on(made, surface, held, rounds=12, most=4):
    """How much each bone holds of each point: what it holds of the nearest place of what is under it, evened out over the cloth."""
    _, _, _, face, corners = surface.nearest(made.points)
    table = (held[surface.faces[face]] * corners[..., None]).sum(axis=1)
    edges = np.array([(face_[k], face_[(k + 1) % len(face_)]) for face_ in made.faces for k in range(len(face_))])
    many = np.bincount(edges.ravel(), minlength=len(table)).astype(float)
    for _ in range(rounds):
        total = np.zeros_like(table)
        np.add.at(total, edges[:, 0], table[edges[:, 1]])
        np.add.at(total, edges[:, 1], table[edges[:, 0]])
        table = 0.5 * table + 0.5 * total / np.maximum(many, 1)[:, None]
    table = np.where(table < np.sort(table, axis=1)[:, -most:].min(axis=1, keepdims=True), 0, table)
    return table / table.sum(axis=1, keepdims=True)


def dressed(scene, bones, without=()):
    """The skin and the clothes of a person as one mesh (points, faces) and what the bones hold of it, without what goes with some bones."""
    objects = [scene.body, *scene.garments]
    points = [scene.points(obj) for obj in objects]
    starts = np.cumsum([0] + [len(some) for some in points])
    faces = np.concatenate([scene.triangles(obj)[0] + start for obj, start in zip(objects, starts)])
    points, held = np.concatenate(points), held_by(scene, objects, bones)
    away = held[:, [any(word in bone for word in without) for bone in bones]].sum(axis=1) > 0.45 if without else np.zeros(len(points), bool)
    return points, faces[~away[faces].any(axis=1)], held


def apply(scene):
    """The scarf and the sash of a person, over what they wear."""
    from toon_hair_locks import take_off

    told = (getattr(scene, "who", None) or {}).get("worn") or {}
    joints, bones = scene.joints(), [bone.name for bone in scene.rig.data.bones]
    for kind, usual in (("scarf", SCARF), ("shawl", SHAWL), ("sash", SASH)):
        if kind not in told:
            continue
        start, style = time.time(), {**usual, **told[kind]}
        if kind == "scarf":
            points, faces, held = dressed(scene, bones, ("Arm", "Hand", "Head"))
            skin = scene.points(scene.body), scene.triangles(scene.body)[0]
            neck = foot_of_the_neck(*skin, joints["Neck"], joints["Head"])
            near = points[:, 2][faces].min(axis=1) > joints["Hips"][2] - 0.10
            made = scarf(neck, (points, faces[near]), joints["Neck"][2] - joints["Hips"][2], style)
        elif kind == "shawl":
            points, faces, held = dressed(scene, bones, ("ForeArm", "Hand", "Head"))
            skin = scene.points(scene.body), scene.triangles(scene.body)[0]
            near = points[:, 2][faces].min(axis=1) > joints["Hips"][2]
            made = shawl(foot_of_the_neck(*skin, joints["Neck"], joints["Head"]), (points, faces[near]), style)
        else:
            points, faces, held = dressed(scene, bones, ("Arm", "Hand", "Head", "Neck"))
            near = points[:, 2][faces].min(axis=1) > joints["LeftLeg"][2]
            high = joints["Hips"][2] + style["at"] * (joints["LeftArm"][2] - joints["Hips"][2])
            middle = points[np.abs(points[:, 2] - high) < 0.03]
            made = sash(np.array([0.0, (middle[:, 1].min() + middle[:, 1].max()) / 2, high]), (points, faces[near]), style)
        shares = shares_on(made, Surface(points, faces), held)
        take_off(scene, [obj for obj in scene.worn if obj.name.startswith(NAMES[kind])])
        obj = scene.add_mesh(NAMES[kind], made.points, made.faces, made.uv, scene.material(NAMES[kind].replace("Acc_", "Toon_"), roughness=0.55 if style.get("small") or style.get("buckle") else 0.93, two_sided=False,
                                                                                           shine=0.2 if style.get("small") else 0.0),
                             {bone: shares[:, number] for number, bone in enumerate(bones) if shares[:, number].any()})
        scene.write_map(obj, painted(made, style["cloth"], style), name=f"{kind}-colour")
        scene.say(f"{NAMES[kind]}: {made.triangles} triangles, {made.found} ({time.time() - start:.1f} s)")
