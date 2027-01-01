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
      - What they lie on is read as a relief round the neck or the trunk (`Solid`): how far out the skin and the clothes come at every angle and height, evened out, so that no lapel and no
        sleeve makes a tooth in the cloth.
      - A thick scarf is two loose rolls, one over the other (`rolled`), that settle on the shoulders and under the jaw (`settled`). A sash is three broad turns, each askew over the ones before
        (`band`), pressed into the shirt at their edges; no button is half covered by it. The ends come out from under the last turn, in pleats (`let_down`).
      - A shawl is laid smooth over the shoulders, with more cloth in it than it needs, and let fall (`fallen`): a small reckoning of threads, that folds where cloth would.
      - A fringe is many fine threads, none quite like the one beside it (`strands`); each goes with the hem where it hangs.
      - A kerchief and a belt are told round by rays from outside (`met_round`).
      - Every point goes with the bones of what it lies on, evened out along the cloth, for that is stiffer than skin.
      - The cloth is painted in metres by `toon_patterns`, as that of the garments is, with the shade of its folds; its threads and small creases are in the colour and in a relief (`creased`).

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
TRIANGLES_MOST = {"scarf": 4500, "sash": 4500, "shawl": 4500}
SCARF = dict(long=0.55, thick=1.0, fringe=None, tucked=False, small=False)
SASH = dict(high=0.085, at=0.30, end=0.26, side=1, buckle=None)
# (`flowers`: the colours of those stitched on it, see `flowered`.)
SHAWL = dict(falls=False, long=0.24, back=0.20, front=0.15, fringe=None, flowers=None)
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


def strewn(points, faces, step=0.0035):
    """Places all over a mesh, no farther apart than `step`: what a map of it is read from (`Solid`), quicker by far than by rays."""
    a, b, c = (points[faces[:, corner]] for corner in range(3))
    long = np.sqrt(np.max([((one - two) ** 2).sum(axis=1) for one, two in ((a, b), (b, c), (c, a))], axis=0))
    parts, out = np.clip(np.ceil(long / step), 1, 60).astype(int), [points[np.unique(faces)]]
    for many in np.unique(parts[parts > 1]):
        i, j = np.meshgrid(np.arange(many + 1), np.arange(many + 1), indexing="ij")
        i, j = (one[i + j <= many] / many for one in (i, j))
        some = parts == many
        out.append((a[some][:, None] * (1 - i - j)[:, None] + b[some][:, None] * i[:, None] + c[some][:, None] * j[:, None]).reshape(-1, 3))
    return np.concatenate(out)


class Solid:
    """What a cloth lies on, as how far out it comes round an axis at every height and angle, evened out: no torn edge and no lapel makes a tooth in the cloth. `places` (`strewn`) all over it,
    the axis through `middle` along `lean` (per metre up), heights from `low` to `high` over the middle."""

    def __init__(self, places, middle, low, high, lean=(0, 0, 1), reach=0.40, soft=2, turns=90, step=0.005):
        self.middle, self.lean, self.low, self.step, self.turns = np.asarray(middle, float), np.asarray(lean, float), low, step, turns
        self.rows = int(np.ceil((high - low) / step)) + 1
        self.far, self.reach, self.soft = np.full((self.rows, turns), np.nan), reach, soft
        self.add(places)

    def told(self, places):
        """Places as (far out, angle, height)."""
        off = places - self.middle
        up = off[..., 2]
        x, y = off[..., 0] - self.lean[0] * up, off[..., 1] - self.lean[1] * up
        return np.hypot(x, y), np.arctan2(x, -y), up

    def at(self, out, angle, up):
        out, angle, up = np.broadcast_arrays(out, angle, up)
        return self.middle + np.stack([out * np.sin(angle) + self.lean[0] * up, -out * np.cos(angle) + self.lean[1] * up, up], axis=-1)

    def add(self, places):
        """More to lie on: what was wound before."""
        out, angle, up = self.told(places)
        row, column = np.rint((up - self.low) / self.step).astype(int), np.rint(angle / (2 * np.pi) * self.turns).astype(int) % self.turns
        fine = (row >= 0) & (row < self.rows) & (out < self.reach)
        far = np.where(np.isfinite(self.far), self.far, -1.0)
        np.maximum.at(far, (row[fine], column[fine]), out[fine])
        self.far = mended(np.where(far < 0, np.nan, far))
        # (A single place that stands far out of all beside it is the torn edge of a sleeve.)
        self.even = without_spikes(self.far, 3)
        for _ in range(self.soft):
            self.even = np.maximum(self.even, smoothed(self.even, 1)) * 0.5 + 0.5 * smoothed(self.even, 1)
        self.slope = np.gradient(self.even, self.step, axis=0), (np.roll(self.even, -1, axis=1) - np.roll(self.even, 1, axis=1)) * self.turns / (4 * np.pi)

    def read(self, grid, angle, up):
        row, column = np.clip((up - self.low) / self.step, 0, self.rows - 1.001), (angle / (2 * np.pi) * self.turns) % self.turns
        i, j = row.astype(int), np.minimum(column.astype(int), self.turns - 1)
        a, b, k = row - i, column - j, (j + 1) % self.turns
        return (grid[i, j] * (1 - a) + grid[i + 1, j] * a) * (1 - b) + (grid[i, k] * (1 - a) + grid[i + 1, k] * a) * b

    def cleared(self, places, off, rounds=4, most=0.010):
        """The places, those that lie in it or nearer than `off` taken out the shortest way; and which these were."""
        places, touched = np.array(places, float), np.zeros(np.shape(places)[:-1], bool)
        for _ in range(rounds):
            out, angle, up = self.told(places)
            up_, round_ = np.clip(self.read(self.slope[0], angle, up), -6, 6), np.clip(self.read(self.slope[1], angle, up) / np.maximum(out, 0.02), -2, 2)
            size = np.sqrt(1 + up_ ** 2 + round_ ** 2)
            short = np.clip(off - (out - self.read(self.even, angle, up)) / size, 0, most)
            touched |= short > 0
            ahead, aside = np.stack([np.sin(angle), -np.cos(angle), 0 * angle], axis=-1), np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=-1)
            places += (short / size)[..., None] * (ahead - aside * round_[..., None] - np.array([0, 0, 1.0]) * up_[..., None])
        return places, touched


def turned(places, angle):
    """Places turned about the upright axis, so that what was at `angle` (0 the front, more to the left) is in front."""
    c, s = np.cos(angle), np.sin(angle)
    x, y = places[..., 0], places[..., 1]
    return np.stack([c * x + s * y, -s * x + c * y, places[..., 2]], axis=-1)


# ---- the mesh

class Mesh:
    """Closed pieces of cloth, each told by its rings, with places on a map that is laid out in metres: every piece has a strip of it."""

    def __init__(self):
        self.points, self.faces, self.uv, self.strips, self.count, self.top = [], [], [], [], 0, 0.0
        # Which point each goes with, when the character moves: itself, or of a fringe the hem it hangs from.
        self.follow = []

    def strip(self, name, wide, tall):
        """A piece of the map, `wide` x `tall` metres: gives its lower edge."""
        low = self.top
        self.strips.append(SimpleNamespace(name=name, low=low, wide=wide, tall=tall))
        self.top += tall + 0.006
        return low

    def add(self, points, faces, uv, follow=None):
        self.points.append(np.asarray(points, float))
        self.follow.append(np.arange(self.count, self.count + len(points)) if follow is None else np.asarray(follow))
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
        return SimpleNamespace(points=np.concatenate(self.points), faces=self.faces, follow=np.concatenate(self.follow), uv=np.clip(uv, 0, 1), wide=wide, strips=self.strips, triangles=sum(len(face) - 2 for face in self.faces))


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
    """The rings of a kerchief round the neck: (angles x round the cloth x 3), and how high it is over what it lies on, for the shade."""
    points, faces = chest
    # (On a broad neck its foot is far down on the shoulders: a cloth is wound where the neck is, or a high collar stood out over it.)
    up = max(neck.foot[2] - 0.004 - neck.base[2], 0.0)
    neck = SimpleNamespace(**{**vars(neck), "base": neck.base + (neck.head - neck.foot) * up / (neck.head[2] - neck.foot[2])})
    high, full = 0.052, 0.0115 * style["thick"]
    turn = 2 * np.pi * np.arange(44) / 44
    # It leans with the neck: before the throat it lies lower than at the nape.
    lean = 0.42
    levels = np.linspace(-0.016, high - 0.016, 11)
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
    if not style["small"]:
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
        lobes = 2.0 * rows + 0.42 * np.sin(angle + 0.6) + 0.20 * np.sin(2 * angle)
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
    return np.array(rings), np.array(crease)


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


def slow(values, keep=3):
    """What goes round a neck without its small turns: only the first `keep` waves of it."""
    waves = np.fft.rfft(values)
    waves[keep + 1:] = 0
    return np.fft.irfft(waves, len(values))


def from_behind(rings):
    """What goes round somebody, begun at the back: there its two ends meet on the map."""
    return np.roll(rings, len(rings) // 2, axis=0)


def settled(solid, far, up, turn, off, most=None):
    """Where the middle of a roll comes to lie: drawn to where it is told to lie, out of the solid by `off`, evened out round the neck, and nowhere higher than `most`."""
    to = far, up
    draw = lambda now, wish: now + np.clip(wish - now, -0.003, 0.003)
    for number in range(16):
        far, _, up = solid.told(solid.cleared(solid.at(draw(far, to[0]), turn, draw(up, to[1])), off)[0])
        far, up = slow(np.minimum(far, to[0] + 0.040 + 0.020 * np.cos(turn)), 6), slow(up, 4)
        if most is not None:
            up = slow(np.minimum(up, most), 6)
    return far, up


def rolled(solid, far, up, thick, high, turn, shift, many=15):
    """One loose turn of a scarf: a soft roll with its middle `far` out and `up` at each angle, half as `thick` and `high` as told, with folds that run slanting round it, out of what it lies on
    (`Solid`). The rings (angles x many x 3) and how open each place is, for the shade."""
    # (Closer together where one sees them than against the neck.)
    about = 2 * np.pi * np.arange(many) / many
    about = about - 0.45 * np.sin(about)
    # Four folds round it, that wander once over each other on the way round.
    fold = np.abs(np.sin(2 * about[None] + 1.5 * turn[:, None] + shift + 0.5 * np.sin(2 * turn[:, None] + shift))) ** 0.7
    full = 0.80 + 0.24 * fold
    breathe = (1 + 0.09 * np.sin(2 * turn + 2.1 * shift) + 0.06 * np.sin(3 * turn + shift))[:, None]
    # Flatter than round, and it leans outwards from its foot to its upper edge as cloth does that is laid over shoulders.
    out, over = thick * full * breathe * np.cos(about), high * full * np.sign(np.sin(about)) * np.abs(np.sin(about)) ** 0.9
    out = out - 0.22 * over
    rings, _ = solid.cleared(solid.at(far[:, None] + out, turn[:, None], up[:, None] + over), OFF)
    for _ in range(2):
        # What was pushed out goes even with what is beside it round the neck.
        rings = 0.5 * rings + 0.25 * (np.roll(rings, 1, axis=0) + np.roll(rings, -1, axis=0))
        rings, _ = solid.cleared(rings, OFF)
    return rings, fold


def wound(neck, chest, trunk, style):
    """A thick scarf, two loose turns of it one over the other on the shoulders, and its two ends hanging from under them."""
    mesh, turns = Mesh(), 46
    places = strewn(*chest)
    lean = (neck.head - neck.foot) / (neck.head[2] - neck.foot[2])
    turn = 2 * np.pi * np.arange(turns) / turns
    solid = Solid(places, neck.base, -0.02, 0.10, lean, reach=0.24)
    # (The joints of a neck lie behind its middle.)
    before, behind = solid.read(solid.even, np.array([0, np.pi]), np.array([0.03, 0.03]))
    solid = Solid(places, neck.base - np.array([0, (before - behind) / 2, 0]), -0.14, 0.10, lean, reach=0.24)
    room = float(np.clip((neck.head[2] - neck.base[2]) / 0.085, 0.72, 1.0))
    thick, high = 0.0185 * style["thick"] * room ** 0.5, 0.0270 * room * style["thick"] ** 0.5
    slim = slow(np.median([solid.read(solid.even, turn, np.full(turns, up)) for up in (0.030, 0.045, 0.060)], axis=0), 3)
    # Where the shoulders come up to under the middle of it.
    far = slim + thick + 0.006
    levels = np.linspace(0.05, -0.115, 90)
    under = np.array([next((up for up in levels if solid.read(solid.even, np.array(one), np.array(up)) >= out), levels[-1]) for one, out in zip(turn, far)])
    under = np.maximum(under, np.median(under) - 0.035)
    up = slow(under, 2)
    up = up + 0.6 * np.max(under - up) + 0.45 * high
    second = up + high * (0.86 - 0.34 * np.sin(turn + 0.35))
    pressed = second[0]
    if getattr(neck, "jaw", None) is not None:
        # Under the jaw both have to go lower, and the first farther out over the chest.
        out, angle, over = solid.told(neck.jaw)
        near = (out < 0.115) & (out > np.interp(angle % (2 * np.pi), np.append(turn, 2 * np.pi), np.append(slim, slim[0])) + 0.006) & (np.cos(angle) > -0.4)
        low = np.full(turns, 0.10)
        np.minimum.at(low, np.rint(angle[near] / (2 * np.pi) * turns).astype(int) % turns, over[near])
        low = np.min([np.roll(low, step) for step in range(-2, 3)], axis=0)
        front = smooth_step(np.cos(turn), 0.40, 0.90)
        most = smoothed((low - 1.0 * high + 0.20 * (1 - front))[None], 4)[0]
        # (Beside the cheeks it may touch them, but no more than half of what it stood up to them.)
        second = np.minimum(second, 0.5 * (second + smoothed((low - 0.5 * high + 0.3 * (np.cos(turn) < -0.3))[None], 4)[0]))
        second = np.minimum(second, most)
        up = np.minimum(up, second - 0.7 * high * front)
    else:
        most = np.full(turns, 1.0)
    # How far down the chin has it: so much farther out it goes round in front, before the ends and not behind them.
    pressed = pressed - second[0]
    shades, lines = {}, []
    ends = []
    if not style["tucked"]:
        top, ahead = second[0] - np.interp(pressed, (0, 0.02), (0.75, 0.35)) * high + solid.middle[2], solid.middle[1] - slim[0] - 0.4 * thick
        longer = style["long"] * trunk + 0.03
        for name, middle, long, lean_, half, shift in (("under", -0.020, 0.80 * longer, -0.040, 0.041, 0.3), ("over", 0.016, longer, 0.012, 0.045, 1.1)):
            ends.append((name, *let_down(places, middle, top, ahead, long, half, lean_, 0.0088 * style["thick"], 0.0085, shift)))
            places = np.concatenate([places, strewn(ends[-1][1].reshape(-1, 3), grid_faces(*ends[-1][1].shape[:2]))])
        # The rounds lie over the ends, not these on them.
        solid.add(places)
    far, up = settled(solid, far, up, turn, 0.85 * thick, most - 0.6 * high)
    lower, shades["round"] = rolled(solid, far, up, thick, high, turn, 0.4)
    solid.add(strewn(lower.reshape(-1, 3), quads(turns, lower.shape[1])))
    # The second lies on the first, higher on one side and down over it on the other.
    near = slim + thick
    if ends:
        # In front it lies over the ends where they come out.
        before = smooth_step(np.cos(turn), 0.45, 0.95)
        loose = np.clip(before * (max(np.median(solid.told(outer[1])[0]) for _, outer, _, _ in ends) + 0.30 * thick) - near, 0, 0.006 + 2.6 * pressed)
        near = near + loose
        # (And it hangs lower there.)
        lower_ = np.interp(pressed, (0, 0.02), (0.10, 0.45)) * high * before
        most, second = most - lower_, second - lower_
    second = settled(solid, near, np.maximum(second, up + 0.7 * high * (1 - np.cos(turn)) / 2), turn, (0.75 + np.interp(pressed, (0, 0.02), (-0.55, 0.35)) * smooth_step(np.cos(turn), 0.6, 0.9)) * thick, most)
    upper, shades["round 2"] = rolled(solid, *second, 0.94 * thick, 0.92 * high, turn, 1.7)
    for name, rings in (("round", lower), ("round 2", upper)):
        rings, shades[name] = from_behind(rings), from_behind(shades[name])
        along, across = np.append(gone(rings[:, 0]), 0), np.append(gone(rings[0]), 0)
        along[-1], across[-1] = along[-2] + np.linalg.norm(rings[0, 0] - rings[-1, 0]), across[-2] + np.linalg.norm(rings[0, 0] - rings[0, -1])
        mesh.ringed(name, rings, along, across)
        lines.append(along[-1])
    for name, outer, inner, fold in ends:
        sheet_of(mesh, name, outer, inner)
        shades[name] = fold
        if style["fringe"] is not False:
            # (As thick as this, or the cloth behind shows between them all the way and the fringe looks sunk in it.)
            strands(mesh, name, (outer[-1] + inner[-1]) / 2, 0.046, 15, 0.0072)
    made = mesh.made()
    made.shades, made.kind = shades, "scarf"
    made.found = f"{100 * sum(lines):.0f} cm in two turns, {1000 * (solid.told(mesh.points[1])[2].max() - solid.told(mesh.points[0])[2].min()):.0f} mm high"
    return made


def quads(n, m):
    """The triangles of `n` rings of `m` points, the last joined to the first."""
    i, j = (one.ravel() for one in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
    a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) % n * m + (j + 1) % m, (i + 1) % n * m + j
    return np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])


def grid_faces(rows, columns):
    """The triangles of a grid."""
    i, j = (one.ravel() for one in np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij"))
    a = i * columns + j
    return np.concatenate([np.stack([a, a + columns, a + columns + 1], axis=1), np.stack([a, a + columns + 1, a + 1], axis=1)])


def sheet_of(mesh, name, upper, under):
    middle = upper.shape[1] // 2
    mesh.sheet(name, upper, under, gone(upper[:, middle]), gone(upper[-2]))


def let_down(places, middle, top, ahead, long, half, lean, thick, deep, shift, rows=12, columns=10, pinch=0.52):
    """An end of a scarf that hangs down in front: gathered where it comes out (`middle` aside, at the height `top`, `ahead`), in pleats that open on the way down. It lies on what stands out
    farthest over each place of it (`places`), a hand's breadth of cloth taken together, so that no lapel comes through between its threads. Both sides of it and its shade."""
    down, wide = np.linspace(0, 1, rows)[:, None], np.linspace(-1, 1, columns)[None]
    open_ = pinch + (1 - pinch) * smooth_step(down, 0.02, 0.75)
    x = middle + lean * down ** 1.2 + half * open_ * wide + 0.0035 * np.sin(5.0 * down + shift)
    # (The end is cut askew, as cloth that was pulled at.)
    z = top - long * down * (1 + 0.030 * wide * np.cos(3 * shift) + 0.012 * np.cos(4 * wide + shift))
    cell = 0.006
    left, low = x.min() - 0.02, z.min() - 0.02
    size = int((x.max() + 0.02 - left) / cell) + 2, int((top - low) / cell) + 1
    i, k = np.floor((places[:, 0] - left) / cell).astype(int), np.floor((places[:, 2] - low) / cell).astype(int)
    fine = (i >= 0) & (i < size[0]) & (k >= 0) & (k < size[1])
    # (Never farther ahead than where it comes out by more than a chest is.)
    front = np.full((size[1], size[0]), np.inf)
    np.minimum.at(front, (k[fine], i[fine]), places[fine, 1])
    front = np.where(np.isfinite(front), front, 9.0)
    wider = np.pad(front, 2, constant_values=9.0)
    front = np.min([wider[2 + a:2 + a + size[1], 2 + b:2 + b + size[0]] for a in range(-2, 3) for b in range(-2, 3) if abs(a) + abs(b) < 4], axis=0)
    # From above down it never goes in again; and stiffer than what it lies on.
    front = np.minimum.accumulate(front[::-1], axis=0)[::-1]
    front = np.where(front > 8, ahead, front)
    y = front[np.clip(((z - low) / cell).astype(int), 0, size[1] - 1), np.clip(((x - left) / cell).astype(int), 0, size[0] - 1)] - OFF
    y[0] = np.minimum(y[0], ahead)
    y = np.minimum.accumulate(y, axis=0)
    for _ in range(4):
        y = np.minimum(y, smoothed(y, 1, round_=False))
    # Three pleats, deep where it is gathered, that run out one by one.
    wave = 0.5 + 0.5 * np.cos(np.pi * (2.6 * wide * (1 - 0.12 * down) + shift + 0.5 * down))
    wave = wave ** 0.8
    y = y - deep * wave * (0.10 + 0.90 * smooth_step(down, 0.03, 0.20)) * (1.0 - 0.72 * smooth_step(down, 0.05, 0.95))
    under = np.stack([x, y, z], axis=-1)
    way = unit(np.cross(np.gradient(under, axis=1), np.gradient(under, axis=0)))
    way = way * np.where(way[..., 1:2] > 0, -1, 1)
    return under + way * thick * (0.35 + 0.65 * (1 - np.abs(wide) ** 5))[..., None], under, wave


def strands(mesh, name, hem, long, count, thick, seed=5, solid=None, uneven=0.11):
    """A fringe along the `hem` of a cloth (a line of places): many fine threads, none quite as long nor as straight as the one beside it, each out of ten triangles."""
    rng = np.random.default_rng(seed + count)
    far = gone(hem)
    at = (np.arange(count) + 0.5 + rng.uniform(-0.28, 0.28, count)) / count * far[-1]
    root = np.stack([np.interp(at, far, hem[:, k]) for k in range(3)], axis=1)
    along = unit(np.stack([np.interp(at, far, column) for column in np.gradient(hem, axis=0).T], axis=1))
    ahead = unit(np.cross(along, (0, 0, 1.0)))
    much = long * (1 + uneven * rng.uniform(-1, 1, count))[:, None]
    # (Neighbours lean together, in tufts.)
    aside = (0.07 * np.sin(np.arange(count) * 0.9) + rng.normal(0, 0.045, count))[:, None]
    flat = unit(along * (1, 1, 0.0))
    middle = root + much * (0.5 * np.array([0, 0, -1.0]) + 0.5 * aside * flat)
    tip = root + much * (np.array([0, 0, -1.0]) + (1.0 * aside + rng.normal(0, 0.03, (count, 1))) * flat)
    if solid is not None:
        middle, tip = solid.cleared(middle, 0.003)[0], solid.cleared(tip, 0.003)[0]
    start = root + np.array([0, 0, 0.0025])
    three = [(np.cos(a), np.sin(a)) for a in 2 * np.pi * np.arange(3) / 3 + np.pi / 2]
    ring = lambda place, wide: np.stack([place + wide / 2 * (c * along + s * ahead) for c, s in three], axis=1)
    points = np.concatenate([ring(start, 0.85 * thick), ring(middle, thick), tip[:, None]], axis=1)
    faces = [(k, (k + 1) % 3, 3 + (k + 1) % 3, 3 + k) for k in range(3)] + [(3 + k, 3 + (k + 1) % 3, 6) for k in range(3)] + [(2, 1, 0)]
    low = mesh.strip(f"fringe {name}", 0.02, 0.034)
    spot = lambda one: (0.005 + 0.01 * (one % 3) / 2 if one < 6 else 0.010, low + (0.032 - 0.014 * (one // 3)))
    uv = [[spot(one) for one in face] for face in faces]
    faces, uv = outwards(points[0], faces, uv)
    known = np.concatenate(mesh.points)
    near = np.array([((known - place) ** 2).sum(axis=1).argmin() for place in root])
    follow = np.concatenate(mesh.follow)[near]
    every = [tuple(7 * number + one for one in face) for number in range(count) for face in faces]
    mesh.add(points.reshape(-1, 3), every, uv * count, np.repeat(follow, 7))


def scarf(neck, chest, trunk, style):
    """A scarf round a neck (`foot_of_the_neck`), over the skin and the clothes (`chest`: points, faces); `trunk`: how long the trunk is, from the hips to the neck."""
    return kerchief(neck, chest, style) if style["small"] else wound(neck, chest, trunk, style)


def kerchief(neck, chest, style):
    """A kerchief of silk, tied close to the neck, with two short tips."""
    mesh, (points, faces) = Mesh(), chest
    rings, crease = neck_round(neck, chest, style)
    # (The edge of a shirt's collar comes up between two rays: over that too.)
    solid = Solid(strewn(*chest), neck.base, -0.05, 0.09, (neck.head - neck.foot) / (neck.head[2] - neck.foot[2]), reach=0.12)
    wide = np.max([np.roll(solid.far, step, axis=1) for step in (-1, 0, 1)], axis=0)
    solid.even = smoothed(np.maximum(wide, np.concatenate([wide[1:], wide[-1:]])), 2)
    rings[:, :13] = solid.cleared(rings[:, :13], 1.3 * OFF, 4)[0]
    line, ring = rings[:, 5], rings[0]
    along, across = np.append(gone(line), 0), np.append(gone(ring), 0)
    along[-1], across[-1] = along[-2] + np.linalg.norm(line[0] - line[-1]), across[-2] + np.linalg.norm(ring[0] - ring[-1])
    mesh.ringed("round", rings, along, across)
    shades = {"round": crease}
    if not style["tucked"]:
        half, longer, thick, proud = 0.030, 0.075, 0.0042, []
        front = rings[[0, 1, 2, -1, -2]].reshape(-1, 3)
        low, ahead = front[:, 2].min(), front[:, 1].min()
        for name, middle, long, lean in (("under", -0.007, 0.78 * longer, -0.043), ("over", 0.008, longer, 0.038)):
            wide = np.linspace(-1, 1, 8)
            # They come out from under the last coil.
            start = np.stack([np.full(8, ahead + 0.006), np.full(8, low + 0.007)], axis=1)
            grid = hanging(points, faces, middle + half * wide * 0.92, start, long + 0.03, 15, spread=-0.040)
            down = np.linspace(0, 1, 15)[:, None]
            grid[..., 0] += lean * down
            # Gathered where the coil holds them, in soft folds from there down, and they run out in a point.
            pinch = (1 - 0.50 * (1 - smooth_step(down, 0.08, 0.50))) * (1 - 0.85 * smooth_step(down, 0.35, 1.0))
            grid[..., 0] = middle + lean * down + (grid[..., 0] - middle - lean * down) * pinch
            wave = np.cos(np.pi * (1.6 * wide + (0.3 if name == "over" else -0.5)))[None] * (0.35 + 0.65 * (1 - down))
            grid[..., 1] -= 0.0035 * (0.5 + 0.5 * wave) + (1.05 * thick if name == "over" else 0)
            upper, under = thickened(grid, thick)
            proud.append(upper[(upper[..., 2] > low - 0.020) & (upper[..., 2] < low + 0.016)][:, 1].min())
            mesh.sheet(name, upper, under, gone(grid[:, 4]), gone(grid[6]))
            shades[name] = 0.5 + 0.5 * wave
        shades["knot"] = tied(mesh, np.array([0.0, min(proud), low + 0.002]), 0.0155, 0.0115, 0.0075)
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


# ---- the shawl

def fallen(places, rest, solid, held, rounds=260):
    """A cloth (rows x columns x 3) let fall over somebody: pulled down, never longer between two of its threads than `rest` tells (along, across, and askew both ways), out of the `solid`, and kept
    at its places where it is `held` (rows x columns, 0 to 1)."""
    now, start = places.copy(), places.copy()
    before = now.copy()
    down, across, askew = rest

    def drawn(one, two, wish, stiff):
        # Two places too far apart come together, and too near ones hardly go apart: that is how cloth folds.
        way = now[two] - now[one]
        far = np.linalg.norm(way, axis=-1, keepdims=True)
        off = 1 - wish[..., None] / np.maximum(far, 1e-9)
        move = way * np.where(off > 0, stiff, 0.12 * stiff) * off * 0.5
        now[one] += move
        now[two] -= move

    every = slice(None)
    for number in range(rounds):
        speed = (now - before) * 0.93
        before = now.copy()
        now += speed
        now[..., 2] -= 0.00045
        for _ in range(4):
            for first in (0, 1):
                for axis, wish in ((0, down), (1, across)):
                    last = now.shape[axis] - 1
                    one, two = slice(first, last, 2), slice(first + 1, None, 2)
                    pick = lambda part: (part, every) if axis == 0 else (every, part)
                    drawn(pick(one), pick(two), wish[pick(one)], 1.0)
            for first in (0, 1):
                one, two = slice(first, now.shape[0] - 1, 2), slice(first + 1, None, 2)
                drawn((one, slice(None, -1)), (two, slice(1, None)), askew[one], 0.5)
                drawn((one, slice(1, None)), (two, slice(None, -1)), askew[one], 0.5)
            # It bends in soft folds, not in kinks.
            now[1:-1] += 0.03 * (now[2:] + now[:-2] - 2 * now[1:-1])
            now[:, 1:-1] += 0.015 * (now[:, 2:] + now[:, :-2] - 2 * now[:, 1:-1])
            now += held[..., None] * (start - now)
        now, touched = solid.cleared(now, 2.0 * OFF, 2)
        # Where it lies on something it hardly slides.
        before = np.where(touched[..., None], now - 0.35 * (now - before), before)
    return now


def lined(mesh, name, upper, solid, thin, every=(3, 4)):
    """A thin cloth (rows x columns x 3) as a closed piece: all its folds outside, and a plainer lining with a place at every so many rows and columns, close to what the cloth lies on. One sees
    the lining at the hem alone, and half of the triangles are saved."""
    rows, columns = upper.shape[:2]
    pick = [np.unique(np.append(np.arange(0, many, step), many - 1)) for many, step in zip((rows - 1, columns), every)]
    pick[0] = pick[0][pick[0] < rows - 1]
    out, angle, up = solid.told(upper)
    lies = solid.read(solid.even, angle, up)
    # The lining is always a little under the cloth and what is folded beside it: the more, the farther from the rim, but no farther in than the body.
    deep = np.min([np.roll(out, (a, b), axis=(0, 1)) for a in (-1, 0, 1) for b in (-2, 0, 2)], axis=0)
    rim = np.zeros((rows, columns), bool)
    rim[:, :2] = rim[:, -2:] = rim[0] = True
    inner = solid.at(np.where(rim, out - thin, np.maximum(np.minimum(deep, out) - 4 * thin, np.minimum(lies - 0.002, out - thin))), angle, up)[np.ix_(*pick)]
    r, c = inner.shape[:2]
    faces = [(i * columns + j, (i + 1) * columns + j, (i + 1) * columns + j + 1, i * columns + j + 1) for i in range(rows - 1) for j in range(columns - 1)]
    under = lambda i, j: rows * columns + i * c + j
    faces += [(under(i, j + 1), under(i + 1, j + 1), under(i + 1, j), under(i, j)) for i in range(r - 1) for j in range(c - 1)]
    outside = lambda i, j: i * columns + j

    def joined(edge, line):
        """The strip between an edge of the cloth and the lining's: `edge` numbers in their order with how far along each is, and the lining's likewise."""
        i = j = 0
        while i < len(edge) - 1 or j < len(line) - 1:
            if j == len(line) - 1 or i < len(edge) - 1 and edge[i + 1][1] <= line[j + 1][1] + 1e-9:
                faces.append((edge[i][0], line[j][0], edge[i + 1][0]))
                i += 1
            else:
                faces.append((edge[i][0], line[j][0], line[j + 1][0]))
                j += 1

    last = rows - 1
    joined([(outside(last, j), j) for j in range(columns - 1, -1, -1)][::-1], [(under(r - 1, k), pick[1][k]) for k in range(c)])
    joined([(outside(0, j), -j) for j in range(columns - 1, -1, -1)], [(under(0, k), -pick[1][k]) for k in range(c - 1, -1, -1)])
    joined([(outside(i, 0), i) for i in range(rows)], [(under(k, 0), pick[0][k]) for k in range(r)])
    joined([(outside(i, columns - 1), -i) for i in range(rows - 1, -1, -1)], [(under(k, c - 1), -pick[0][k]) for k in range(r - 1, -1, -1)])
    # Each of the four strips turned as its neighbour, the cloth, is.
    known = {(a, b) for face in faces[:(rows - 1) * (columns - 1) + (r - 1) * (c - 1)] for a, b in zip(face, face[1:] + face[:1])}
    faces = [face[::-1] if len(face) == 3 and any((a, b) in known for a, b in zip(face, face[1:] + face[:1])) else face for face in faces]
    faces = alike(faces)
    along, wide = gone(upper[:, columns // 2]), gone(upper[rows // 2])
    low = mesh.strip(name, wide[-1], along[-1])
    spot = lambda i, j: (wide[j], low + along[-1] - along[i])
    spots = [spot(i, j) for i in range(rows) for j in range(columns)] + [spot(i, j) for i in pick[0] for j in pick[1]]
    points = np.concatenate([upper.reshape(-1, 3), inner.reshape(-1, 3)])
    mesh.add(points, *outwards(points, faces, [[spots[one] for one in face] for face in faces]))


def alike(faces):
    """The faces of a closed piece, all turned the way the first is."""
    beside = {}
    for number, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            beside.setdefault((min(a, b), max(a, b)), []).append(number)
    out, todo, done = list(faces), [0], {0}
    while todo:
        face = out[todo.pop()]
        for a, b in zip(face, face[1:] + face[:1]):
            for other in beside[min(a, b), max(a, b)]:
                if other not in done:
                    done.add(other)
                    way = out[other]
                    if (a, b) in zip(way, way[1:] + way[:1]):
                        out[other] = way[::-1]
                    todo.append(other)
    return out


def shawl(neck, body, style):
    """A big cloth laid over the shoulders, as those who sing fado wear it: round the nape, over the upper arms, in a point down the back, and its two ends down before the chest; long fringes all along its edge.
    `long`: how far down it goes over the arms (metres, along the cloth), `back` and `front` how much farther behind and at its ends. It is laid smooth over what is there with more cloth in it
    the farther down, and let fall (`fallen`): so it folds where it would."""
    mesh, many, rows = Mesh(), 81, 14
    places = strewn(*body)
    # (Round the middle of the trunk, as far as that is still in the neck: the neck stands over the back.)
    trunk = places[(np.abs(places[:, 0]) < 0.04) & (np.abs(places[:, 2] - neck.base[2] + 0.12) < 0.03)][:, 1]
    middle = neck.base + np.array([0, np.clip((trunk.min() + trunk.max()) / 2 - neck.base[1], -0.030, 0.030), 0])
    solid = Solid(places, middle, -0.66, 0.030, reach=0.60, turns=100, step=0.0075, soft=2)
    # (Arms are no torn edges, so what stands out counts all of it; between an arm and the trunk it is spanned: no cloth falls in there.)
    whole = smoothed(solid.far, 1)
    solid.even = np.maximum(smoothed(np.maximum(whole, spanned(whole, 2 * np.pi * np.arange(100) / 100, 0.50)), 2), whole)
    solid.slope = np.gradient(solid.even, solid.step, axis=0), (np.roll(solid.even, -1, axis=1) - np.roll(solid.even, 1, axis=1)) * solid.turns / (4 * np.pi)
    share = np.linspace(0, 1, rows)
    levels = np.linspace(0.014, -0.64, 220)
    grid, at = np.zeros((rows, many, 3)), np.linspace(0, 1, many)
    aside = 1 - np.abs(2 * at - 1)
    long = style["long"] + style["back"] * smooth_step(aside, 0.45, 1.0) ** 1.2 + style["front"] * (1 - smooth_step(aside, 0.0, 0.42)) ** 1.2
    begin = np.interp(at, (0, 1), (0.17, 2 * np.pi - 0.17))
    for column in range(many):
        lean = 0.12 * (1 - aside[column]) ** 3 * (1 if at[column] < 0.5 else -1)
        line = solid.read(solid.even, np.full(len(levels), begin[column] + 0.5 * lean), levels)
        # (Over the arm it goes in again with it: hanging straight from its widest place it stood off like a shell.)
        line = np.maximum.accumulate(line - 1.1 * levels) + 1.1 * levels
        far = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(line), np.diff(levels)))])
        r, z = np.interp(share * long[column], far, line), np.interp(share * long[column], far, levels)
        grid[:, column] = solid.at(r + 2 * OFF, begin[column] + lean * share, z)
    down = np.linalg.norm(np.diff(grid, axis=0), axis=-1)
    # More cloth than the way round it, the more the farther down; little behind, where the point pulls it straight.
    fuller = 1 + smooth_step(share, 0.05, 0.9)[:, None] * (0.48 - 0.46 * smooth_step(aside[1:], 0.38, 0.62))
    across = np.linalg.norm(np.diff(grid, axis=1), axis=-1) * fuller
    askew = np.hypot((down[:, 1:] + down[:, :-1]) / 2, (across[1:] + across[:-1]) / 2)
    # The first waves, that its folds grow out of.
    wave = np.sin(2 * np.pi * (15 * at + 0.8 * np.sin(4.4 * at + 0.7))) + 0.6 * np.sin(2 * np.pi * 9.3 * at + 1.0)
    out, angle, up = solid.told(grid)
    grid = solid.at(out + 0.004 + 0.007 * wave * (1 - 0.8 * smooth_step(aside, 0.45, 0.75)) * smooth_step(share, 0.1, 0.8)[:, None], angle, up)
    held = np.zeros((rows, many))
    held[0], held[1] = 0.9, 0.25
    # Its two ends stay before the chest, as if a pin held them there.
    for near in (0, 1, 2):
        held[:, near] = held[:, -1 - near] = np.maximum(held[:, near], 0.30 * (1 - 0.7 * share))
    # (`falls`: let fall as cloth does. Off: whether clothes are to be simulated at all is not decided yet. Without it, it lies as it was laid, in the first waves.)
    cloth = fallen(grid, (down, across, askew), solid, held) if style.get("falls") else grid
    # Behind, where it is drawn tight to its point, it lies evener.
    behind = smooth_step(aside, 0.40, 0.65)[None, :, None]
    for _ in range(14):
        even = cloth.copy()
        even[:, 1:-1] = 0.5 * cloth[:, 1:-1] + 0.25 * (cloth[:, 2:] + cloth[:, :-2])
        even[1:-1] = 0.5 * even[1:-1] + 0.25 * (even[2:] + even[:-2])
        cloth = cloth + behind * (even - cloth)
    cloth = solid.cleared(cloth, 1.5 * OFF, 2)[0]
    way = unit(np.cross(np.gradient(cloth, axis=1), np.gradient(cloth, axis=0)))
    way = way * np.where(((cloth - solid.middle) * (1, 1, 0.3) * way).sum(axis=-1, keepdims=True) < 0, -1, 1)
    upper = cloth + 0.0022 * way
    lined(mesh, "cloth", upper, solid, 0.0032)
    # In the hollows of its folds it is darker.
    even = smoothed(solid.told(upper)[0], 6, round_=False)
    fold = np.clip(0.62 + 55 * (solid.told(upper)[0] - even), 0, 1)
    strands(mesh, "low", (upper[-1] + cloth[-1]) / 2, 0.074, 192, 0.0029, solid=solid, uneven=0.13)
    made = mesh.made()
    # (How many of the points are of the cloth: those of the fringe come after them.)
    made.shades, made.kind, made.cloth = {"cloth": fold}, "shawl", len(mesh.points[0])
    # (How long it is at each place across, of its longest: what is drawn on it is not to be squeezed over the arms.)
    made.long = long / long[many // 2]
    made.found = f"{100 * np.ptp(upper[..., 0]):.0f} cm wide, {100 * np.ptp(upper[..., 2]):.0f} cm high"
    return made


# ---- the sash

def little(points, faces, box):
    """What is small and by itself on a garment inside a `box` (two corners), as its buttons are: the middle of each."""
    low, high = np.asarray(box, float)
    inside = ((points > low) & (points < high)).all(axis=1)
    some = faces[inside[faces].any(axis=1)]
    if not len(some):
        return np.zeros((0, 3))
    label = np.arange(len(points))
    while True:
        least = label[some].min(axis=1)
        before = label[some].copy()
        np.minimum.at(label, some, least[:, None])
        if (label[some] == before).all():
            break
    out = []
    for one in np.unique(label[some]):
        mine = np.unique(some[label[some[:, 0]] == one])
        wide = np.ptp(points[mine], axis=0).max()
        if inside[mine].all() and 0.004 < wide < 0.022:
            out.append((points[mine].min(axis=0) + points[mine].max(axis=0)) / 2)
    return np.array(out).reshape(-1, 3)


def band(solid, turn, up, half, thick, shift, many=8):
    """One tight turn of a sash: broad cloth with its middle `up` at each angle, `half` as broad as told, that swells between its edges and has these pressed into what it lies on."""
    share = np.linspace(-1, 1, many)[None]
    share = np.sign(share) * np.abs(share) ** 0.85
    height = up[:, None] + half * share
    lies = np.stack([solid.read(solid.even, turn, height[:, k]) for k in range(many)], axis=1)
    # Stretched across: over a hollow it goes straight from edge to edge.
    lies = np.maximum(lies, 0.5 * lies + 0.25 * (np.concatenate([lies[:, :1], lies[:, :-1]], axis=1) + np.concatenate([lies[:, 1:], lies[:, -1:]], axis=1)))
    fold = np.abs(np.sin(np.pi * (0.95 * share + shift) + 1.5 * turn[:, None] + 0.7 * np.sin(2 * turn[:, None] + 3 * shift))) ** 0.8
    swell = np.clip(1 - np.abs(share) ** 3, 0, 1) ** 0.5
    outer = solid.at(lies + 0.0008 + swell * thick * (0.55 + 0.45 * fold), turn[:, None], height)
    inner = solid.at(lies[:, [5, 2]] - 0.0028, turn[:, None], height[:, [5, 2]])
    return np.concatenate([outer, inner], axis=1), np.concatenate([(0.35 + 0.65 * swell) * (0.45 + 0.55 * fold), np.full((len(turn), 2), 0.4)], axis=1)


def sash(waist, body, style):
    """A cloth or a belt round the waist: `waist`, the middle of it on the axis of the trunk, `body` (points, faces) without the arms."""
    return belt(waist, body, style) if style["buckle"] is not None else girded(waist, body, style)


def girded(waist, body, style):
    """A long cloth wound three times round the waist, each turn askew over the ones before, its end tucked in: it comes out from under the last."""
    mesh, turns, high, side = Mesh(), 52, style["high"], style["side"]
    turn, places = 2 * np.pi * np.arange(turns) / turns, strewn(*body)
    about = side * turn
    # The middle of each, how broad, how it slants, as shares of the whole.
    wound_ = [(-0.21 * high + 0.05 * high * np.sin(about + 0.8), 0.27 * high), (0.21 * high + 0.05 * high * np.sin(about + 2.7), 0.27 * high), (0.01 * high + 0.19 * high * np.sin(about - 0.10), 0.24 * high)]
    # No button is half under its edge: it moves up or down till each is all under it or all free.
    foremost = body[0][np.abs(body[0][:, 2] - waist[2]) < high][:, 1].min()
    ahead = little(*body, ((-0.03, foremost - 0.02, waist[2] - 0.62 * high - 0.05), (0.03, foremost + 0.06, waist[2] + 0.62 * high + 0.05)))
    edges = min(up[0] - half for up, half in wound_), max(up[0] + half for up, half in wound_)
    free = lambda moved: min([abs(waist[2] + moved + edge - one[2]) for edge in edges for one in ahead], default=1.0)
    moves = sorted(np.linspace(-0.040, 0.040, 41), key=abs)
    waist = waist + np.array([0, 0, next((moved for moved in moves if free(moved) > 0.0165), max(moves, key=free))])
    solid, shades = Solid(places, waist, -0.75 * high - 0.02, 0.75 * high + 0.02, soft=3), {}
    # (Pulled tight: what stands out by itself is pressed flat.)
    tight = lambda: np.minimum(solid.even, np.median(solid.even, axis=0) + 0.020)
    solid.even = tight()
    laid = []

    def lay(number):
        up, half = wound_[number]
        rings, fold = band(solid, turn, up, half, 0.0058, 0.35 * number)
        laid.append((rings, fold))
        solid.add(strewn(rings.reshape(-1, 3), quads(turns, rings.shape[1])))
        solid.even = tight()
        return rings

    first = [lay(0), lay(1)]
    ends = []
    if style["end"]:
        at = side * 0.55
        facing = turned(np.concatenate([places, *(strewn(rings.reshape(-1, 3), quads(turns, rings.shape[1])) for rings in first)]) - waist, at)
        top = np.interp(at % (2 * np.pi), turn, wound_[2][0])
        ahead = -solid.read(solid.even, np.array(at), np.array(top))
        for name, middle, lean, long, half, shift in (("other", -0.010 * side, -0.020 * side, 0.74 * style["end"], 0.030, 0.4), ("end", 0.008 * side, 0.014 * side, style["end"], 0.034, 1.3)):
            outer, inner, fold = let_down(facing, middle, top + 0.06 * high, ahead, long + 0.02, half, lean, 0.0036, 0.0060, shift, rows=10, columns=8, pinch=0.58)
            facing = np.concatenate([facing, strewn(outer.reshape(-1, 3), grid_faces(*outer.shape[:2]))])
            ends.append((name, *(turned(grid, -at) + waist for grid in (outer, inner)), fold))
        solid.add(np.concatenate([strewn(outer[:5].reshape(-1, 3), grid_faces(5, outer.shape[1])) for _, outer, _, _ in ends]))
        # The last lies over all of them, with no thread between two rays.
        wide = np.maximum.reduce([np.roll(solid.far, step, axis=1) for step in (-1, 0, 1)])
        here = np.cos(2 * np.pi * np.arange(solid.turns) / solid.turns - at) > 0.80
        solid.even = np.where(here, np.minimum(np.maximum(solid.even, smoothed(wide, 1)), np.median(solid.even, axis=0) + 0.030), solid.even)
    lay(2)
    lines = 0.0
    for number, (rings, fold) in enumerate(laid):
        rings, fold = from_behind(rings), from_behind(fold)
        along, across = np.append(gone(rings[:, 4]), 0), np.append(gone(rings[0]), 0)
        along[-1], across[-1] = along[-2] + np.linalg.norm(rings[0, 4] - rings[-1, 4]), across[-2] + np.linalg.norm(rings[0, 0] - rings[0, -1])
        name = f"round {number}"
        mesh.ringed(name, rings, along, across)
        shades[name], lines = fold, lines + along[-1]
    for name, outer, inner, fold in ends:
        sheet_of(mesh, name, outer, inner)
        shades[name] = fold
        strands(mesh, name, (outer[-1] + inner[-1]) / 2, 0.030, 15, 0.0022)
    made = mesh.made()
    # Which points hang free, from the ends of the turns on.
    made.hangs = np.arange(len(made.points)) >= sum(rings.shape[0] * rings.shape[1] for rings, _ in laid)
    made.shades, made.kind = shades, "sash"
    made.found = f"{100 * lines:.0f} cm in three turns"
    return made


def belt(waist, body, style):
    """A belt with its buckle, one smooth ring."""
    mesh, (points, faces) = Mesh(), body
    high = style["high"]
    turn = 2 * np.pi * np.arange(52) / 52
    heights = np.linspace(-high / 2, high / 2, 7)
    far = mended(met_round(points, faces, waist + np.array([(0, 0, one) for one in heights]), turn))
    # (Of the levels one over the other too: the trunk is even there.)
    far = without_spikes(far)
    far = np.minimum(far, np.median(far, axis=0) + 0.030)
    far = np.maximum(smoothed(spanned(np.minimum(far, np.median(far) * 1.8), turn, 0.45), 1), far) + 1.6 * OFF
    far = np.maximum(far, far.max(axis=0) - 0.004)
    share = np.linspace(0, 1, 9)
    ways = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], axis=1)
    z, out, rings = np.interp(share, np.linspace(0, 1, 7), heights), 0.0050 * np.clip(1 - (2 * share - 1) ** 8, 0, 1) ** 0.5, []
    for column in range(len(turn)):
        base = np.interp(share, np.linspace(0, 1, 7), far[:, column])
        place = lambda r, up: waist + ways[column] * r + np.array([0, 0, up])
        rings.append([place(b + o, up) for b, o, up in zip(base, out, z)] + [place(b - 0.002, up) for b, up in zip(base[[6, 2]], z[[6, 2]])])
    rings = np.array(rings)
    along = np.append(gone(rings[:, 4]), 0)
    along[-1] = along[-2] + np.linalg.norm(rings[0, 4] - rings[-1, 4])
    across = np.append(gone(rings[0]), 0)
    across[-1] = across[-2] + np.linalg.norm(rings[0, 0] - rings[0, -1])
    mesh.ringed("round", rings, along, across)
    shades = {"round": np.tile(np.append(np.ones(9), (0.5, 0.5)), (len(turn), 1))}
    # A square buckle before the middle.
    front = rings[0, :9].mean(axis=0) + (0, -0.004, 0)
    a, b, d = 0.62 * high, 0.60 * high, 0.0035
    frame = [np.array([(x * w, y, z * h) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) + front for w, h, y in ((a, b, 0.003), (a, b, -d), (0.62 * a, 0.58 * b, -d), (0.62 * a, 0.58 * b, 0.003))]
    low = mesh.strip("buckle", 0.02, 0.02)
    ring = np.concatenate(frame)
    faces_ = [(r * 4 + k, r * 4 + (k + 1) % 4, (r + 1) % 4 * 4 + (k + 1) % 4, (r + 1) % 4 * 4 + k) for r in range(4) for k in range(4)]
    mesh.add(ring, *outwards(ring, faces_, [[(0.010, low + 0.010)] * 4 for _ in faces_]))
    made = mesh.made()
    made.shades, made.kind = shades, "sash"
    made.found = f"{100 * along[-1]:.0f} cm round"
    return made


# ---- the map

RIB = 0.0115  # from one rib of a knitted scarf to the next, metres


def creased(made, style, size=SIZE):
    """How high the cloth is at each point of the map (metres, rows from below): its threads, and the creases it was pulled into. Round somebody they run along, a little askew, and down an end
    or a shawl they fall."""
    out, place, rng = np.zeros((size, size)), (np.arange(size) + 0.5) / size * made.wide, np.random.default_rng(11)
    fine = max(0.0034, 4.2 * made.wide / size)
    for strip in made.strips:
        rows = np.flatnonzero((place > strip.low - 0.003) & (place < strip.low + strip.tall + 0.003))
        if strip.name.startswith("fringe") or strip.name == "buckle" or style.get("buckle") is not None or not len(rows):
            continue
        u, v = np.meshgrid(place, place[rows] - strip.low)
        round_ = strip.name.startswith("round")
        here = np.zeros_like(u)
        knitted = made.kind == "scarf" and not style.get("small")
        if knitted:
            # Knitted of thick wool: ribs along it, and on each the stitches, one over the other like the ears of wheat.
            across, along = (v, u) if round_ else (u, v)
            phase = across / max(RIB, 1.8 * fine)
            rib = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
            stitch = 0.5 + 0.5 * np.cos(2 * np.pi * (along / max(0.52 * RIB, fine) + 0.8 * np.abs((phase + 0.5) % 1 - 0.5)))
            here += 0.00115 * rib ** 0.8 + 0.00040 * stitch * rib - 0.0008
        else:
            here += 0.00009 * np.sin(2 * np.pi * (u + 0.6 * v) / fine)
        many = int((420 if made.kind == "shawl" else 1900 if made.kind == "sash" else 260 if knitted else 900) * strip.wide * strip.tall)
        for _ in range(many):
            x, y = rng.uniform(0, strip.wide), rng.uniform(0, strip.tall)
            long, wide = rng.uniform(0.022, 0.060) * (1.8 if made.kind == "shawl" else 1), rng.uniform(0.0022, 0.0050) * (1.7 if made.kind == "shawl" else 1)
            slant = rng.uniform(0.04, 0.30) * (1 if rng.uniform() < 0.8 else -1) if round_ else np.pi / 2 + rng.normal(0, 0.16)
            bend = rng.uniform(-3, 3)
            away = u[0] - x
            if round_:
                away = (away + strip.wide / 2) % strip.wide - strip.wide / 2
            across = np.flatnonzero(np.abs(away) < 2 * long)
            box = np.ix_(np.flatnonzero(np.abs(v[:, 0] - y) < 2 * long), across)
            a, b = np.broadcast_to(away[across], v[box].shape), v[box] - y
            on, off = a * np.cos(slant) + b * np.sin(slant), b * np.cos(slant) - a * np.sin(slant)
            off = off - bend * on ** 2
            # A furrow with a ridge beside it.
            here[box] += rng.uniform(0.0004, 0.0011) * np.exp(-(on / long) ** 2 * 2) * (0.7 * np.exp(-((off - 1.5 * wide) / wide) ** 2) - np.exp(-(off / wide) ** 2))
        out[rows] = here
    return out


def bumps(high, texel):
    """A height as a normal map (0..1), red to the right and green up."""
    side, up = np.gradient(high, texel, axis=1), np.gradient(high, texel, axis=0)
    normal = np.stack([-side, -up, np.ones_like(side)], axis=-1)
    return (0.5 + 0.5 * normal / np.linalg.norm(normal, axis=-1, keepdims=True)).astype(np.float32)


def flowered(colour, u, v, told, seed=5):
    """Flowers stitched on a cloth (`colour`, at `u` across and `v` up from its hem, metres), as on the shawls of Portugal: a row of big ones along the hem with leaves between them, small ones over it, thinly strewn
    higher up. `told`: the colours of the petals (some, one after the other), of their hearts and of the leaves."""
    petals, heart, leaf = [np.array(some, np.float32) / 255 for some in told["petals"]], np.array(told["heart"], np.float32) / 255, np.array(told["leaf"], np.float32) / 255
    chance, wide, tall = np.random.default_rng(seed), float(u.max()), float(v.max())
    row = lambda step, up, shake, big: [(x + chance.uniform(-shake, shake), up + chance.uniform(-shake, shake), big * chance.uniform(0.88, 1.12)) for x in np.arange(0.5 * step, wide, step)]
    flowers = row(0.062, 0.036, 0.004, 0.0165) + [(x + 0.031, y, big) for x, y, big in row(0.062, 0.066, 0.005, 0.0085)]
    flowers += [one for up in np.arange(0.112, tall, 0.056) for one in row(0.094, up, 0.015, 0.0095)]
    out, pixel = colour.copy(), max(float(u[0, 1] - u[0, 0]), 1e-6)
    stitched = lambda box, share, ink: out.__setitem__(box, out[box] + share[..., None] * (ink - out[box]))
    for number, (x, y, big) in enumerate(flowers):
        across = np.flatnonzero(np.abs(u[0] - x) < 2.5 * big)
        rows = np.flatnonzero((np.abs(v[:, across] - y) < 2.5 * big).any(axis=1)) if len(across) else across
        if not len(rows):
            continue
        box = np.ix_(rows, across)
        a, b, turn = u[box] - x, v[box] - y, chance.uniform(0, 2 * np.pi)
        far, angle = np.hypot(a, b), np.arctan2(b, a)
        inside = lambda deep: np.clip(0.5 + deep / pixel, 0, 1)
        for way in turn + np.array([0.0, 2.3, 4.1]):
            on, off = a * np.cos(way) + b * np.sin(way) - 1.35 * big, b * np.cos(way) - a * np.sin(way)
            stitched(box, inside(0.34 * big * (1 - (on / (0.80 * big)) ** 2) - np.abs(off)), leaf * (0.86 + 0.28 * (off > 0))[..., None])
        # Five petals, darker to the middle, a second round of them inside.
        for part, dark in ((1.0, 0.0), (0.60, 0.16)):
            edge = part * big * (0.80 + 0.20 * np.abs(np.cos(2.5 * (angle - turn - 0.6 * (part < 1)))) ** 0.7)
            shade = (0.70 + 0.38 * np.clip(far / edge, 0, 1) - dark + 0.05 * np.sin(26 * angle))[..., None]
            stitched(box, inside(edge - far), np.clip(petals[number % len(petals)] * shade, 0, 1))
        stitched(box, inside(0.20 * big - far), heart)
    return out


def painted(made, cloth, style, size=SIZE, high=None):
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
        colour = weave(v, u) if weave and strip.name.startswith("round") else weave(u, v) if weave else out[rows]
        colour = np.array(colour, np.float32)
        if strip.name.startswith("fringe"):
            colour[:] = own(style.get("fringe") or about["colours"].get("stripe") or about["colours"]["cloth"])
            colour = colour * (0.72 + 0.34 * np.clip(v / 0.034, 0, 1))[..., None]
        else:
            if style.get("flowers") and hasattr(made, "long"):
                colour = flowered(colour, u, v * np.interp(u / strip.wide, np.linspace(0, 1, len(made.long)), made.long), style["flowers"])
            fold = np.asarray(made.shades[strip.name], float)
            if strip.name.startswith("round"):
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
            if high is not None and strip.name != "knot":
                # In a furrow it is darker, on a ridge the light catches it.
                colour = colour * np.clip(1 + (260 if made.kind != "scarf" else 180) * high[rows], 0.72, 1.35)[..., None]
        out[rows] = colour
    return np.clip(out, 0, 1)


# ---- in the scene

def shares_on(made, surface, held, rounds=12, most=4, lap=None):
    """How much each bone holds of each point: what it holds of the nearest place of what is under it, evened out over the cloth. `lap`: how much of each point (n) goes with one bone alone
    (its number): what hangs down before a thigh lies on it when somebody sits down, where a shirt has nothing to say."""
    _, _, _, face, corners = surface.nearest(made.points)
    table = (held[surface.faces[face]] * corners[..., None]).sum(axis=1)
    if lap is not None:
        table = table * (1 - lap[0][:, None])
        table[:, lap[1]] += lap[0]
    edges = np.array([(face_[k], face_[(k + 1) % len(face_)]) for face_ in made.faces for k in range(len(face_))])
    many = np.bincount(edges.ravel(), minlength=len(table)).astype(float)
    for _ in range(rounds):
        total = np.zeros_like(table)
        np.add.at(total, edges[:, 0], table[edges[:, 1]])
        np.add.at(total, edges[:, 1], table[edges[:, 0]])
        table = 0.5 * table + 0.5 * total / np.maximum(many, 1)[:, None]
    table = table[getattr(made, "follow", slice(None))]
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
            points, faces, held = dressed(scene, bones, ("Arm", "Hand"))
            skin = scene.points(scene.body), scene.triangles(scene.body)[0]
            neck = foot_of_the_neck(*skin, joints["Neck"], joints["Head"])
            # (The skin is the first of the meshes.)
            of_head = held[:len(skin[0]), bones.index("Head")] > 0.45
            neck.jaw = strewn(skin[0], skin[1][of_head[skin[1]].all(axis=1)], 0.006)
            # Not on the head, but on a high collar, though that goes with the head.
            faces = faces[~np.append(of_head, np.zeros(len(points) - len(of_head), bool))[faces].any(axis=1)]
            near = points[:, 2][faces].min(axis=1) > joints["Hips"][2] - 0.10
            made = scarf(neck, (points, faces[near]), joints["Neck"][2] - joints["Hips"][2], style)
        elif kind == "shawl":
            # (It lies over the elbows too, but goes with what is above them.)
            whole = dressed(scene, bones, ("Hand", "Head"))
            points, faces, held = dressed(scene, bones, ("ForeArm", "Hand", "Head"))
            skin = scene.points(scene.body), scene.triangles(scene.body)[0]
            near = whole[0][:, 2][whole[1]].min(axis=1) > joints["Hips"][2] - 0.35
            made = shawl(foot_of_the_neck(*skin, joints["Neck"], joints["Head"]), (whole[0], whole[1][near]), style)
        else:
            points, faces, held = dressed(scene, bones, ("Arm", "Hand", "Head", "Neck"))
            near = points[:, 2][faces].min(axis=1) > joints["LeftLeg"][2]
            high = joints["Hips"][2] + style["at"] * (joints["LeftArm"][2] - joints["Hips"][2])
            middle = points[np.abs(points[:, 2] - high) < 0.03]
            made = sash(np.array([0.0, (middle[:, 1].min() + middle[:, 1].max()) / 2, high]), (points, faces[near]), style)
        lap = None
        if hasattr(made, "hangs"):
            thigh = "LeftUpLeg" if style["side"] > 0 else "RightUpLeg"
            lap = made.hangs * smooth_step(joints[thigh][2] + 0.02 - made.points[:, 2], 0.0, 0.10), bones.index(thigh)
        shares = shares_on(made, Surface(points, faces), held, lap=lap)
        take_off(scene, [obj for obj in scene.worn if obj.name.startswith(NAMES[kind])])
        obj = scene.add_mesh(NAMES[kind], made.points, made.faces, made.uv, scene.material(NAMES[kind].replace("Acc_", "Toon_"), roughness=0.55 if style.get("small") or style.get("buckle") else 0.70 if kind != "scarf" else 0.93, two_sided=False,
                                                                                           shine=0.2 if style.get("small") or kind == "sash" and not style["buckle"] else 0.12 if kind == "shawl" else 0.0),
                             {bone: shares[:, number] for number, bone in enumerate(bones) if shares[:, number].any()})
        high = creased(made, style)
        scene.write_map(obj, painted(made, style["cloth"], style, high=high), name=f"{kind}-colour")
        if style.get("buckle") is None:
            scene.write_map(obj, bumps(high, made.wide / SIZE), "Normal", name=f"{kind}-relief")
        scene.say(f"{NAMES[kind]}: {made.triangles} triangles, {made.found} ({time.time() - start:.1f} s)")
