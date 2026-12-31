"""
    License information: data/licenses/makehuman_license.txt

    Jackets, for the clothes step (`toon_clothes`), on the trunk of `toon_tops` and the library `toon_tailor`: the suit of a man, closed over a shirt, and the open blazer
    and the white coat of a woman, over a blouse with a high neck. Numpy alone.

    A jacket is first cut like any other top, a closed trunk with long sleeves. Then it goes off the body, by what is worn under it (`set_off`), and its front is cut
    open (`opened`): up each side of the middle, from a round corner at the hem to the neck. One strip is sewn to that edge (`lapels_on`): a lapel turned back over each side of
    the chest, with its notch, and the collar that joins the two behind the neck. Of what is worn under it there is only what one sees, its front, its collar and its cuffs.

    What the others need of the cut has the names it has in `toon_tops`. But `hem` is as low as what is worn on the legs is in sight: under an open jacket that is higher
    than its own, `low`.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_legs  # noqa: E402
import toon_prints  # noqa: E402
from toon_prints import sewn_on  # noqa: E402
from toon_tailor import (  # noqa: E402
    ANGLES, FLIP, UP, Rounds, axes_of, bands, bent, coons, cover, curve, dot, eased, even_steps, filled, flattened, fold_lines, folds, laid_on, larger, met_from_the_front, met_near, mixed,
    near, no_less, normals_of, off_skin, on, over_skin, rolled, rounds, seam_on, stands_at, turned_in, unit)
from toon_tops import (  # noqa: E402
    ALL_OVER, BACK, DOWN, ELBOW_FOLDS, OVER, button_at, collar_on, cut_apart, cut_top, edges_of, into_the_armholes, lay_top, long_sleeves, measured, pressed, said, settled, sunk,
    taken_in, under_shirt, weave_on, without_arms)

# The measures, as in `toon_tops.TOPS`, and those only a jacket has: `over` how far it goes off the body for what is under it, `wider` how much wider its neckline is than that of a
# shirt. `closes` is how high the lapels end, as a share of the way from the hem to under the arm; `gap` how far from the middle the edge of each side is from there down (share of
# that way, metres: less than 0 is over the middle), `turn` how round the corner at the hem is. `lapel` is how broad the lapel is at its tip, in the notch and at the corner of the
# collar, `collar_wide` how far the collar lies over the back and `rise` how high it stands behind. `buttons` are (share of the same way, metres from the middle). `sleeve_ends` is how
# far the cuffs of the shirt come out of the sleeves. `flaps` are those of the pockets: (from the middle, as a share of half the jacket; share of the way up; half as wide as they are; how deep).
# `sign_at` is where a print on the breast lies: how far from the middle, how much higher than right under the arm.
# `blouse` is where the blouse ends under an open jacket, as a share of who wears it, None for a shirt that goes on down.
JACKETS = {
    "suit": {
        "male": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.007, arm_lean=6.0, close=0.0060, hem_at=0.475, neck="high", band=0.020, band_up=-0.006,
                     hang=(0.60, 0.0, 0.15), waist=0.060, fall=0.70, box=(0.98, 0.98, 0.97), drape=0.0, waves=6.0, thick=0.0040, folded=0.020, long=0.96, cuff=0.030, fuller=0.0,
                     over=0.0080, wider=0.013, open_from=53.0, closes=0.79, gap=((0.79, -0.008), (0.36, -0.008), (0.0, 0.010)), turn=0.034, bow=0.88,
                     lapel=(0.055, 0.032, 0.040), collar_wide=0.034, rise=0.019, buttons=((0.735, 0.001), (0.40, 0.001)), button=0.0088, sleeve_ends=0.015,
                     flaps=(0.68, 0.335, 0.046, 0.034), blouse=None, sign_at=(0.092, 0.0),
                     collar_from=9.0, collar_columns=26, stand=(0.018, 0.033), leaf=(0.034, 0.003), leaf_side=(0.015, 74.0, 106.0), leaf_folded=0.005, to_the_points=1.35,
                     leaf_rows=6, point_to=42.0, clear=0.0035, shirt_button=0.0060),
    },
    "blazer": {
        "female": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.007, arm_lean=6.0, close=0.0050, under_hips=0.060, neck="high", band=0.021, band_up=-0.004,
                       hang=(0.60, 0.25, 0.35), waist=0.075, fall=0.92, drape=0.002, waves=6.0, thick=0.0038, folded=0.018, long=0.72, cuff=0.030, fuller=0.0,
                       over=0.0070, wider=0.010, open_from=36.0, closes=0.60, gap=((0.60, 0.027), (0.40, 0.027), (0.0, 0.040)), turn=0.040, bow=1.5,
                       lapel=(0.050, 0.030, 0.038), collar_wide=0.034, rise=0.016, buttons=((0.56, 0.040), (0.39, 0.042), (0.21, 0.049)), button=0.0085, sleeve_ends=None,
                       flaps=None, blouse=0.615, sign_at=(0.080, 0.015)),
    },
}
# A coat for the few cold days: a blazer that goes down over the hips, with long sleeves and pockets with flaps, over a polo neck, on men and women alike.
JACKETS["coat"] = {sex: {**JACKETS["blazer"]["female"], "under_hips": 0.120, "long": 0.95, "cuff": 0.036, "thick": 0.0046, "over": 0.0085, "flaps": (0.62, 0.300, 0.050, 0.036)} for sex in ("female", "male")}
# Where the places of the edge stand along a lapel, from its lower end to the neck (shares), the last of them: its tip, the notch, the corner of the collar, and on to the neck.
NOTCH = (0.760, 0.776, 0.845, 0.895, 0.948, 1.0)
# A blouse goes this far down into the trousers (metres).
TUCKED = 0.028
# How much of the shade under a jacket stays on what is worn under it: deep in the opening, and yet a white shirt is white there.
IN_THE_OPENING = 0.35

# Few and soft: what a jacket shows from the front falls from the arms and goes round the button that holds it.
JACKET_FOLDS = [
    ("front", [(0.950, 0.600), (0.860, 0.420), (0.800, 0.200)], 0.0070, 0.0260, OVER), ("front", [(0.060, 0.580), (0.150, 0.400), (0.200, 0.180)], 0.0070, 0.0260, DOWN),
    ("back", [(0.060, 0.600), (0.180, 0.420), (0.250, 0.180)], 0.0080, 0.0280, BACK), ("back", [(0.945, 0.560), (0.840, 0.380), (0.780, 0.150)], 0.0070, 0.0270, BACK),
]


# ---- the shell

def set_off(cloth, m, look, how):
    """The trunk and the sleeves off the body, by what is worn under them, and at the hips outside of what is on the legs."""
    names = ("front", "back", "left", "right")
    place = np.unique(cloth.triangles(*names))
    cloth.at[place] += how["over"] * cloth.normals(*names)[place]
    trunk = np.unique(cloth.triangles("front", "back"))
    height, angle = m.body.height(cloth.at[trunk]), m.body.angle(cloth.at[trunk])
    heights = np.arange(m.hem - 0.01, m.hem + 0.62 * (look.pit - m.hem), 0.01)
    met = np.fmax.reduce([rounds(some, m.body.origin, m.body.axes, heights) for some in (without_arms(look), look.bottom) if some])
    if not (np.isfinite(met).mean(axis=1) > 0.3).any():
        # There is no skin under what they wore before: the hips are as the old top had them.
        return
    # A ray that met the stump of an arm close to the trunk goes much farther than those over and under it: the jacket got a spike there.
    met = np.where(met > np.nanmedian(met, axis=0) + 0.035, np.nan, met)
    hips = Rounds(m.body.origin, m.body.axes, heights, filled(met))
    far = np.linalg.norm((cloth.at[trunk] - m.body.origin)[:, :2], axis=1)
    more = np.maximum(hips.far(height, angle) + 0.019 - far, 0) * eased((heights[-1] - height) / 0.06)
    cloth.at[trunk, :2] += (more / far)[:, None] * (cloth.at[trunk] - m.body.origin)[:, :2]


def closed_to_the_neck(cloth, m, look, how):
    """The trunk and the sleeves as they are, and what the wider neckline leaves free round the neck: the surface that a shirt under the jacket is laid on."""
    neck = m.collar.at(how["band_up"], np.linspace(-np.pi, np.pi, 90), 0.0012)
    middles = look.top.points[look.top.triangles].mean(axis=1)
    strip = look.top.triangles[np.linalg.norm(middles[:, None] - neck[None], axis=2).min(axis=1) < how["wider"] + 0.004]
    points, triangles = np.concatenate([cloth.at, look.top.points]), np.concatenate([cloth.triangles("front", "back", "left", "right"), strip + len(cloth.at)])
    return SimpleNamespace(points=points, triangles=triangles, normals=normals_of(points, triangles))


def edge_line(how, m, top, rows):
    """The edge of the wearer's left side as one sees it from in front, (x, z) from the corner at the hem up to the neck at `top`; the hem beside the corner; how many of its rows are
    under the lapel; and where the others stand along it (shares)."""
    way = m.hole[0][2] - m.low
    height = lambda share: m.low + share * way
    shares, aside = (np.array(some)[::-1] for some in zip(*how["gap"]))
    at = lambda z: np.interp((z - m.low) / way, shares, aside)
    turn, first = how["turn"], int(round(how["closes"] * how["low"]))
    start, middle = height(how["closes"]), np.array([at(m.low + how["turn"]) + how["turn"], m.low + how["turn"]])
    # The corner is a quarter of a round, half of it on the edge and half on the hem.
    quarter = lambda angles: middle - turn * np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], axis=1)
    count = max(int(round(turn / (way / how["low"]))), 1) + 1
    upright = np.linspace(m.low + turn, start, first - count + 2)[1:]
    along_ = np.concatenate([np.linspace(0, NOTCH[0], rows - first - len(NOTCH) + 2)[1:-1], NOTCH])
    lapel = np.stack([at(start) + (top[0] - at(start)) * along_ ** how["bow"], start + (top[2] - start) * along_], axis=1)
    edge = np.concatenate([quarter(np.linspace(45, 0, count)), np.stack([at(upright), upright], axis=1), lapel])
    return edge, quarter(np.linspace(45, 90, 4)), first, np.append(0.0, along_)


def half(cloth, m, how, side):
    """One side of the front between its edge and the side seam: the numbers of its places (rows from the hem up, columns from the edge on) and where they lie on the map of the closed
    front. The threads beside the seams stay as they are; the others go evenly from there to the edge, on the map and so on the cloth that was there."""
    front, under, seam, across = cloth.pieces["front"], how["under"], how["seam"], how["across"]
    middle, rows = across // 2, len(front.grid) - 1
    old = front.grid[:, middle:] if side > 0 else front.grid[:, middle::-1]
    arm, neck, flip = middle - under, middle - under - seam, np.array([side, 1.0, 1.0])
    surface = SimpleNamespace(points=cloth.at * flip, triangles=cloth.triangles("front"))
    # Each place with its place on the map: (x, y, z, u, v).
    at = np.concatenate([surface.points, np.zeros((len(cloth.at), 2))], axis=1)
    at[front.grid[front.grid >= 0], 3:] = front.uv[front.grid >= 0]
    # Beside the neck a small face may lie folded over on the map: where the others are is enough.
    a, b, c = (at[surface.triangles[:, end], 3:] for end in range(3))
    size = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    map_ = SimpleNamespace(points=np.pad(at[:, 3:], ((0, 0), (0, 1))), triangles=surface.triangles[size * np.sign(size.sum()) > 0])
    among = lambda where, triangle, shares: (shares[:, :, None] * at[where.triangles[triangle]]).sum(axis=1)

    def seen_at(line):
        """Places of the front as one sees them from in front, with those on the map."""
        return among(surface, *near(met_from_the_front(surface, *line.T), surface)[:2])
    # The neckline from where the lapel ends to the shoulder.
    line = at[old[rows, :neck + 1]]
    turned = np.abs(m.collar.angle(line[:, :3] * flip))
    gone = np.linspace(np.radians(how["open_from"]), turned[-1], 60)
    fine = np.stack([np.interp(gone, turned, line[:, axis]) for axis in range(5)], axis=1)
    top = np.concatenate([even_steps(fine, neck - 1), at[old[rows, neck + 1:arm + 1]]])
    edge, turn, first, m.shares = edge_line(how, m, top[0], rows)
    edge = np.concatenate([seen_at(edge[:-1]), top[:1]])
    hem = at[old[0, :arm + 1]]
    beside = np.linspace(turn[-1][0], hem[-1][0], len(top) - len(turn) + 1)[1:]
    low = np.concatenate([seen_at(turn[:-1]), np.stack([np.interp(np.append(turn[-1][0], beside), hem[:, 0], hem[:, axis]) for axis in range(5)], axis=1)])
    low[-1] = hem[-1]
    flat = coons(low[:, 3:], top[:, 3:], edge[:, 3:], at[old[:, arm], 3:])
    # Evened out: the narrow steps round the neck went on down the chest.
    for _ in range(80):
        flat[1:-1, 1:-1] = (flat[:-2, 1:-1] + flat[2:, 1:-1] + flat[1:-1, :-2] + flat[1:-1, 2:]) / 4
    there = among(map_, *near(np.pad(flat.reshape(-1, 2), ((0, 0), (0, 1))), map_)[:2]).reshape(flat.shape[:2] + (5,))
    there[0], there[:, 0] = low, edge
    uv, there = there[..., 3:], there[..., :3]
    grid = np.full((rows + 1, len(top) + under), -1)
    grid[:, len(top) - 1:] = old[:, arm:]
    grid[rows, neck - 2:len(top)] = old[rows, neck:arm + 1]
    fresh = grid < 0
    fresh[:, len(top):] = False
    grid[fresh] = cloth.more(int(fresh.sum()))
    cloth.at[grid[:, :len(top)][fresh[:, :len(top)]]] = there[fresh[:, :len(top)]] * flip
    uv = np.concatenate([uv, np.where((old[:, arm + 1:] >= 0)[..., None], at[old[:, arm + 1:], 3:], np.nan)], axis=1)
    return grid, uv, first


def opened(cloth, m, how):
    """The closed front cut open: the piece `front` is both sides beside each other, with a column of no cloth between them. A man's left side lies over the right one."""
    (left, left_uv, first), (right, right_uv, _) = (half(cloth, m, how, side) for side in (1, -1))
    cloth.pair(left, right)
    none = np.full((len(left), 1), -1)
    # On the map there is a gap between them, too: where one lies over the other each has a place of its own.
    left_uv = left_uv + (0.030, 0.0)
    cloth.piece("front", np.concatenate([right[:, ::-1], none, left], axis=1), there=False)
    cloth.pieces["front"].uv = np.concatenate([right_uv[:, ::-1], np.full((len(left), 1, 2), np.nan), left_uv], axis=1)
    m.front, m.left_edge, m.right_edge, m.first = np.concatenate([right[:, ::-1], left], axis=1), left[:, 0], right[:, 0], first
    # The neckline from the end of the one lapel round behind to that of the other.
    back = m.back[-1][m.back[-1] >= 0]
    back = back[np.isin(back, m.neck)]
    shoulder = how["across"] // 2 - how["under"] - how["seam"] - 2
    m.nape = np.concatenate([left[-1, :shoulder + 1], back[1:-1], right[-1, shoulder::-1]])
    if min(aside for _, aside in how["gap"]) < 0:
        normals = cloth.normals("front", "back")
        for grid, out in ((left, 0.0012), (right, -0.0056)):
            some = np.unique(grid[grid >= 0])
            cloth.at[some] += (out * eased((0.034 - np.abs(cloth.at[some][:, 0]) * np.where(cloth.at[some][:, 0] * (1 if out > 0 else -1) > 0, 1, 0)) / 0.024)
                               * (cloth.at[some][:, 2] < cloth.at[left[first + 3, 0]][2]))[:, None] * normals[some]


# ---- what is sewn to it

def marched(outside, start, way, wide, steps=14):
    """Lines that go from places on a surface along it, each its own way and `wide` metres far: (steps x k x 3)."""
    at, path = start, []
    for _ in range(steps):
        triangle, shares, _ = near(at, outside)
        normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        at = laid_on(outside, at + unit(way - dot(way, normal)[:, None] * normal) * (wide / steps)[:, None], 0.0)
        path.append(at)
    return np.stack(path)


def lapels_on(cloth, m, how, outside, rows=5):
    """The lapels and the collar, one strip along the edge: from the lower end of the left lapel up to its tip, the notch, and on as the collar round behind the neck, where it stands
    before it falls, and down the right side."""
    left, right = m.left_edge[m.first:], m.right_edge[m.first:]
    line, long = np.concatenate([left, m.nape[1:-1], right[::-1]]), len(left)
    at, normal = cloth.at[line], outside.normals[line]
    front = np.abs(m.collar.angle(at))
    front[:long], front[-long:] = 0, 0
    # (`stands_from`: over a high collar of a shirt it lies flat until behind the shoulders, and only there it stands: from which angle on, and over how many degrees it comes up.)
    begins, within = how.get("stands_from", (how["open_from"], 75))
    behind = eased((front - np.radians(begins)) / np.radians(within))
    tip, notch, corner = how["lapel"]
    shape = lambda share: np.interp(share, (0, 0.10, 0.30, 0.55, *NOTCH[:3], 1.0), (0.002, 0.13 * tip, 0.38 * tip, 0.70 * tip, tip, notch, corner, how["collar_wide"]))
    wide = np.concatenate([shape(m.shares), np.full(len(line) - 2 * long, how["collar_wide"]), shape(m.shares)[::-1]])
    way = np.gradient(at, axis=0)
    for _ in range(2):
        way[1:-1] = (way[:-2] + 2 * way[1:-1] + way[2:]) / 4
    off = unit(np.cross(unit(way), normal))
    up = m.collar.axes[2]
    out = at - m.collar.origin
    out = unit(out - dot(out, up)[:, None] * up)
    stand = (how["rise"] * behind)[:, None]
    path = marched(outside, at, off, wide)
    # At its lower end a lapel comes out of the edge it is folded from.
    start = eased(np.concatenate([m.shares, np.ones(len(line) - 2 * long), m.shares[::-1]]) / 0.10)
    high = start * (how["thick"] + 0.0012) + (1 - start) * 0.0004
    edge = laid_on(outside, path[-1], high[:, None])
    b = behind[:, None]
    roll = at + stand * unit(up - how.get("leans", 0.18) * out) + (1 - b) * start[:, None] * (0.0036 * normal - 0.0014 * off) + b * 0.0030 * out
    leaf = curve(roll, edge, unit((1 - b) * (off + 0.35 * normal) + b * (0.45 * out - up)), unit(path[-1] - path[-3]), rows + 1)
    inner = at + 0.45 * stand * unit(up - how.get("leans", 0.18) * out) + (1 - b) * (0.0012 * normal - 0.0016 * off) - b * 0.0012 * out
    grid = np.full((rows + 3, len(line)), -1)
    grid[-1] = line
    grid = cloth.piece("lapel", grid)
    cloth.at[grid[:-1]] = np.concatenate([leaf[::-1], inner[None]])
    some = grid[1:rows]
    for _ in range(2):
        triangle, shares, place = near(cloth.at[some.ravel()], outside)
        normal_ = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        over = dot(cloth.at[some.ravel()] - place, normal_)
        cloth.at[some.ravel()] += np.clip(np.broadcast_to(high, some.shape).ravel() - over, 0, 0.012)[:, None] * normal_
    # Folded in no deeper than it is wide: at the lower end that came out beyond the edge of the jacket.
    turned_in(cloth, "lapel edge", grid[0], grid[1], how["thick"], np.minimum(0.010, 0.5 * wide)[:, None])
    # The whole of it goes as the cloth it is sewn to and lies on: between the two, as far as each place is from them.
    share = np.broadcast_to((np.arange(1, rows + 2) / (rows + 1))[:, None], (rows + 1, len(line)))
    cloth.like.append((grid[1:-1].ravel(), np.stack([np.broadcast_to(grid[0], share.shape), np.broadcast_to(line, share.shape)], axis=-1).reshape(-1, 2),
                       np.stack([1 - share, share], axis=-1).reshape(-1, 2)))
    folded = cloth.pieces["lapel edge"].grid[:3]
    cloth.like.append((folded.ravel(), np.broadcast_to(grid[0], folded.shape).reshape(-1, 1), np.ones((folded.size, 1))))
    m.rims = getattr(m, "rims", []) + [(grid[0], grid[1])]
    # The edge of a lapel is pressed flat: only a soft shade lies beside it, not a line.
    m.over, m.shade_over = [cloth.at[grid[0]]], (0.16, 0.015)
    rolled(cloth, "lapel")
    m.lapel = grid


def first_met(surface, at, way, start=0.06):
    """How far out along its `way` each place lies under the outermost layer of a surface (metres, less than 0 where it is over it), NaN where there is none."""
    a, b, c = (surface.points[surface.triangles[:, corner]] for corner in range(3))
    far = np.full(len(at), np.nan)
    for k, (place, out) in enumerate(zip(at, way)):
        side = np.cross(-out, c - a)
        size = dot(b - a, side)
        size = np.where(np.abs(size) < 1e-14, np.inf, size)
        off = place + start * out - a
        one, cross = dot(off, side) / size, np.cross(off, b - a)
        two, gone = cross @ -out / size, dot(c - a, cross) / size
        met = gone[(one >= -1e-9) & (two >= -1e-9) & (one + two <= 1 + 1e-9) & (gone >= 0) & (size != np.inf)]
        if len(met):
            far[k] = start - met.min()
    return far


def over_the_lapels(cloth, m, how, grid):
    """Lays the leaf of the shirt's collar out over the lapels, as in the pictures of the owner of the cast: in front it lies on them with its points, at the sides it goes in behind the
    collar of the jacket. It is lifted as one, by what the place needs that needs the most, or its edge followed every step of what lies under it. Where it goes in it is no longer than
    down to there: a leaf that sinks through the jacket little by little shows a torn edge."""
    count = how["leaf_rows"]
    rows = grid[:count]
    _, begin, end = how["leaf_side"]
    fold = cloth.at[grid[count]]
    up = m.collar.axes[2]
    out = fold - m.collar.origin
    way = unit(unit(out - dot(out, up)[:, None] * up) + 0.8 * up)
    jacket_ = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back", "lapel"))
    under = first_met(jacket_, cloth.at[rows].reshape(-1, 3), np.broadcast_to(way, rows.shape + (3,)).reshape(-1, 3))
    under = np.nan_to_num(under, nan=-1.0).reshape(rows.shape) + how["thick"] + 0.0018
    share = ((len(rows) - np.arange(len(rows))) / len(rows)) ** 0.7
    lift = np.clip((under / share[:, None]).max(axis=0), 0, 0.030)
    # Alike on both sides, though one lapel lies over the other, and no more where it goes in.
    angle = np.degrees(np.abs(m.collar.angle(fold)))
    lift = np.maximum(lift, lift[::-1]) * (angle < 0.5 * (begin + end))
    lift = no_less(np.concatenate([lift, np.full(8, lift[-1])]), 2.0)[:len(lift)] * (1 - eased((angle - begin) / (end - begin)))
    # Where the leaf is short it cannot go far: its edge would turn up.
    tall = np.linalg.norm(cloth.at[rows[0]] - fold, axis=1)
    lift = np.minimum((lift + lift[::-1]) / 2, 0.45 * tall)
    # How much of its length lies in sight before it goes in, and a little more; in front all of it does.
    inside = under > how["thick"] + 0.0018
    first = np.where(inside.any(axis=0), (inside[::-1].argmax(axis=0) + 1) / count, 1.0)
    short = np.clip(first + 0.007 / np.maximum(tall, 1e-6), 0, 1)
    short = np.minimum(short, short[::-1])
    for _ in range(3):
        short[1:-1] = (short[:-2] + 2 * short[1:-1] + short[2:]) / 4
    m.leaf_short = short + (1 - short) * (1 - eased((angle - begin) / (end - begin)))
    at_row = count - np.arange(count, 0, -1)[:, None] * m.leaf_short
    low, column = np.minimum(at_row.astype(int), count - 1), np.arange(rows.shape[1])
    placed = cloth.at[grid[low, column]] + (at_row - low)[..., None] * (cloth.at[grid[low + 1, column]] - cloth.at[grid[low, column]])
    moved = placed - cloth.at[rows] + share[:, None, None] * lift[None, :, None] * way
    if m.whole:
        # Its edge is one clean line from the point round behind, whatever it lies on: the outermost of what the places beside each other need.
        for _ in range(6):
            evened = (moved[:, :-2] + 2 * moved[:, 1:-1] + moved[:, 2:]) / 4
            moved[:, 1:-1] = evened + np.maximum(dot(moved[:, 1:-1] - evened, np.broadcast_to(way[1:-1], evened.shape)), 0)[..., None] * way[1:-1]
    # It goes as the jacket it lies on, the more the nearer to its edge, and towards the fold as that: with the arms down the two went through each other at the sides.
    triangle, shares, _ = near((cloth.at[rows] + moved).reshape(-1, 3), jacket_)
    own = np.broadcast_to(share[:, None], rows.shape).reshape(-1, 1)
    cloth.like.append((rows.ravel(), np.concatenate([jacket_.triangles[triangle], np.broadcast_to(grid[how["leaf_rows"]], rows.shape).reshape(-1, 1)], axis=1), np.concatenate([own * shares, 1 - own], axis=1)))
    return moved


def shirt_collar(cloth, m, how, base):
    """The collar of the shirt, cut when the lapels are there that it lies on."""
    rims = m.rims
    collar_on(cloth, m, {**how, "open_from": how["collar_from"]}, base, over_the_lapels)
    m.rims = m.rims + rims
    rolled(cloth, "collar")
    cloth.plain["collar edge"] = "under collar"


def collar_of(shirt):
    """The colour of the collar of what is worn under a jacket."""
    of_cloth = [colour for name, colour in shirt["colours"].items() if name != "button" and np.shape(colour) == (3,)]
    return shirt["colours"].get("collar") or max(of_cloth, key=sum)


def blouse_end(look, how):
    """How high a blouse ends that is worn in the trousers: well under where they do, or on who has long legs a strip of skin would show between the two."""
    return min(stands_at(look, how["blouse"]), toon_legs.waist_of(look) - 0.015)


def blouse_in(cloth, below, room=0.0045):
    """What is worn under an open jacket goes in behind the front of the trousers or the skirt: where both lay on the skin, now one and now the other was in sight, and the blouse ended in teeth."""
    names = [name for name in ("front", "left", "right", "band", "waistband") if name in below.pieces]
    front = SimpleNamespace(points=below.at, triangles=below.triangles(*names))
    grid = cloth.pieces["bib"].grid
    some = np.unique(np.concatenate([grid[grid >= 0].ravel(), cloth.pieces["under hem"].grid.ravel()]))
    middle = np.abs(below.at[:, 0]) < 0.05
    edge = below.at[np.unique(front.triangles)]
    edge = edge[np.abs(edge[:, 0]) < 0.05][:, 2].max() if middle.any() else -np.inf
    some = some[cloth.at[some, 2] < edge + 0.060]
    if len(some):
        places = cloth.at[some]
        met = met_from_the_front(front, places[:, 0], np.minimum(places[:, 2], edge - 0.006))
        cloth.at[some, 1] = np.maximum(places[:, 1], met[:, 1] + room - 0.45 * np.maximum(places[:, 2] - edge - 0.004, 0))


def worn_under(cloth, m, look, how, base, outside):
    """What one sees of a shirt or of a blouse in the opening: a front that goes on under both edges, up to a band round the neck; the shirt closed, with its collar."""
    left = cloth.at[m.left_edge]
    if how["blouse"] is None:
        # Down to under the button, that closes the jacket.
        # (Wider below: there the lapels of somebody broad stand off and one saw the skin beside a narrow front; and narrower than its lower edge, the front was folded over beside its buttons.)
        sides = left[m.first:].copy()
        sides[:, 0] += 0.026 + 0.022 * np.cos(np.linspace(0, np.pi / 2, len(sides)))
        sides[:, 0] = np.maximum(sides[:, 0], 0.040)
        low = np.stack([np.linspace(-0.030, 0.030, 5), np.zeros(5), np.full(5, left[m.first, 2] - 0.030)], axis=1)
    else:
        height = blouse_end(look, how)
        sides = left[left[:, 2] > height + 0.015] + (0.034, 0, 0)
        half_ = np.interp(height, left[:, 2], left[:, 0]) + 0.036
        low = np.stack([np.linspace(-half_, half_, 9), np.zeros(9), np.full(9, height)], axis=1)
    sides = even_steps(sides, 9)
    # The upper ends lie on the shoulders, beside the neck.
    place = met_near(base, sides)
    line = np.concatenate([place[::-1] * FLIP, met_from_the_front(base, low[:, 0], low[:, 2]), place])
    under_shirt(cloth, m, look, how, outside, None, rows=9, low=line, base=base, tucked=None if how["blouse"] is None else TUCKED)
    grid = cloth.pieces["bib"].grid
    if how["blouse"] is not None:
        # In the trousers it lies on the skin, up to a little over their edge.
        some = grid[:2, len(place):len(place) + len(low)]
        cloth.at[some] = laid_on(look.skin, cloth.at[some].reshape(-1, 3), 0.0018).reshape(some.shape + (3,))
    flattened(cloth, ("bib",), {"bib": (0, 0.25, 1)}, grid[0, grid.shape[1] // 2], {"bib": grid.shape[1] // 2})
    if how["blouse"] is None:
        some = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("bib", "band"))
        some.normals = normals_of(some.points, some.triangles)
        top, end = cloth.at[m.throat[:-1]][:, 2].min(), left[m.first, 2]
        # The first holds the collar, the others follow as far apart as any two of them: one close under it looked like a button sewn on twice.
        for number, height in enumerate(np.arange(top + (-0.009 if how.get("vee") else 0.009), end + 0.012, -0.042)):
            button_at(cloth, f"button shirt {number}", (0.0, m.body.at(height, 0.0)[1], height), some, how["shirt_button"], 0.0006, plain="under button")
    else:
        part = slice(len(place), len(place) + len(low))
        turned_in(cloth, "under hem", grid[0, part], grid[1, part], how["thick"], 0.012)
        cloth.plain["under hem"] = "under"
    rolled(cloth, "band")


def tie_on(cloth, m, look, how):
    """A tie on the front of the shirt: the knot between the two points of the collar, and the blade, that widens on its way down till it goes in under the button."""
    front = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("bib", "band"))
    front.normals = normals_of(front.points, front.triangles)
    top = cloth.at[m.throat[:-1]]
    top = top[top[:, 1].argmin(), 2] + 0.35 * how["band"]
    end = cloth.at[m.left_edge][m.first, 2] - 0.026
    # Rows from below up: (height, half as wide, how far off the shirt).
    knot = 0.034
    rows = [(end, 0.0310, 0.0022), *((end + share * (top - knot - end), 0.0310 - 0.0175 * share, 0.0030 + 0.0012 * share) for share in np.linspace(0.12, 0.94, 8)),
            (top - knot + 0.0010, 0.0120, 0.0036), (top - knot - 0.0010, 0.0142, 0.0080), (top - 0.60 * knot, 0.0170, 0.0104), (top - 0.10 * knot, 0.0196, 0.0092), (top + 0.0020, 0.0186, 0.0040)]
    across = np.array([-1.0, -0.93, -0.45, 0.0, 0.45, 0.93, 1.0])
    proud = np.array([-0.0008, 0.55, 0.92, 1.0, 0.92, 0.55, -0.0008])
    grid = cloth.piece("tie", np.full((len(rows), 7), -1))
    for row, (height, half_, lift) in enumerate(rows):
        x = across * half_
        at = met_from_the_front(front, x, np.full(7, height))
        # Straight over what is hollow between its two sides.
        at[:, 1] = np.minimum(at[:, 1], np.interp(x, x[[0, 3, 6]], at[[0, 3, 6], 1]))
        cloth.at[grid[row]] = at + np.stack([0 * x, -lift * proud, 0 * x], axis=1)
    cloth.pair(grid, grid[:, ::-1])
    rolled(cloth, "tie")
    # It goes as the shirt under it.
    triangle, shares, _ = near(cloth.at[grid.ravel()], front)
    cloth.like.append((grid.ravel(), front.triangles[triangle], shares))
    for name in [name for name in cloth.pieces if name.startswith("button shirt")]:
        # (The buttons are under it.)
        cloth.at[cloth.pieces[name].grid] += np.array([0.0, 0.006, 0.0])


def cuffs_on(cloth, m, look, how):
    """The cuffs of the shirt, that come a little out of the sleeves."""
    m.cuffs = []
    for name in ("left", "right"):
        sleeve = cloth.pieces[name].grid
        ring = cloth.at[sleeve[0]]
        middle = ring[:-1].mean(axis=0)
        way = unit(middle - cloth.at[sleeve[3, :-1]].mean(axis=0))
        far = ring - middle
        far -= dot(far, way)[:, None] * way
        less = 1 - 0.0062 / np.linalg.norm(far, axis=1, keepdims=True)
        grid = np.full((4, sleeve.shape[1]), -1)
        grid[:, :-1] = cloth.piece(f"{name} cuff", grid[:, :-1])
        grid[:, -1] = grid[:, 0]
        cloth.piece(f"{name} cuff", grid)
        for row, gone in enumerate((how["sleeve_ends"], 0.4 * how["sleeve_ends"], -0.004, -0.022)):
            places = off_skin(look.skin, middle + gone * way + less * far, 0.0030)
            cloth.at[grid[row]] = places
        turned_in(cloth, f"{name} cuff hem", grid[0], grid[1], 0.0030, 0.010)
        cloth.hidden.add(f"{name} cuff")
        cloth.plain[f"{name} cuff"] = cloth.plain[f"{name} cuff hem"] = "under"
        m.cuffs.append(grid[0])


def edges_in(cloth, m, how):
    """The edge of the whole jacket folded in, as one: down the left side from its lapel, along the hem and up the right side; and those of the sleeves."""
    left, right = m.front[:, m.front.shape[1] // 2:], m.front[:, m.front.shape[1] // 2 - 1::-1]
    down = slice(m.first, 0, -1)
    ring = np.concatenate([left[down, 0], left[0], m.back[0, 1:-1], right[0, ::-1], right[1:m.first + 1, 0]])
    above = np.concatenate([left[down, 1], [left[1, 1]], left[1, 1:], m.back[1, 1:-1], right[1, :0:-1], [right[1, 1]], right[1:m.first + 1, 1]])
    turned_in(cloth, "hem", ring, above, how["thick"], how["folded"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], how["folded"])


def on_the_map(cloth, m, x, z):
    """Where on the map of the front the places are that one sees from in front at (x, z)."""
    front = cloth.pieces["front"]
    surface = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front"))
    flat = np.zeros((len(cloth.at), 2))
    flat[front.grid[front.grid >= 0]] = front.uv[front.grid >= 0]
    triangle, shares, _ = near(met_from_the_front(surface, x, z), surface)
    return (shares[:, :, None] * flat[surface.triangles[triangle]]).sum(axis=1)


def flaps_on(cloth, m, how, normals):
    """The flaps of the two pockets: they are sewn on along their upper edge and lie on the front, lower at the sides than at the middle."""
    aside, share, half_, deep = how["flaps"]
    height = m.low + share * (m.hole[0][2] - m.low)
    front = cloth.at[m.front[m.front >= 0]]
    aside = aside * np.abs(front[np.abs(front[:, 2] - height) < 0.03][:, 0]).max()
    across, down = np.array([-1.0, -0.93, -0.35, 0.35, 0.93, 1.0]) * half_, np.array([-deep, -0.93 * deep, -0.5 * deep, 0.0, 0.0012])
    for name, side in (("flap left", 1.0), ("flap right", -1.0)):
        at = on_the_map(cloth, m, np.array([side * aside]), np.array([height]))[0]
        flat = np.stack(np.broadcast_arrays(across[None], down[:, None]), axis=-1).copy()
        # Its two lower corners are round.
        flat[0, 1:-1, 1], flat[0, (0, -1), 1] = -deep, -0.90 * deep
        flat[..., 1] -= 0.07 * side * flat[..., 0]
        high = np.zeros(flat.shape[:2])
        high[1:4, 1:-1] = 0.0034
        sewn_on(cloth, name, "front", flat + at, high, normals)


# ---- the garment

def padded(cloth, look, pads, reach=0.075):
    """The shoulders of a suit: over the end of each shoulder the cloth stands up and out by `pads` (metres), softly round it, so that its line goes on level and turns down in a corner."""
    up, out = pads
    for side, name in ((1, "LeftArm"), (-1, "RightArm")):
        top = look.joints[name] + np.array([side * 0.012, 0.0, 0.050])
        much = np.exp(-((np.linalg.norm((cloth.at - top) * (1.0, 0.75, 0.9), axis=1) / reach) ** 2))
        cloth.at += much[:, None] * np.array([side * out, 0.0, up])


def jacket(look, how):
    """A jacket, closed or open, and what one sees of what is worn under it."""
    cloth, m = cut_top(look, how)
    long_sleeves(cloth, m, look, how)
    settled(cloth, m, look, how)
    taken_in(cloth, m)
    names = ("front", "back", "left", "right")
    base = closed_to_the_neck(cloth, m, look, how)
    m.low = m.hem
    set_off(cloth, m, look, how)
    # Moved out along its normals the cloth of the armpit ran into itself.
    into_the_armholes(cloth, m)
    if how.get("pads"):
        padded(cloth, look, how["pads"])
    lay_top(cloth, m)
    # `elbows`: how much deeper and broader than on everybody the folds of the sleeves are.
    much = how.get("elbows", 1.0)
    folds_ = JACKET_FOLDS + [(name, line, high * much, wide * much ** 0.5, *words) for name, line, high, wide, *words in ELBOW_FOLDS]
    pressed(cloth, folds_, np.concatenate([m.neck, m.left, m.right]))
    sunk(cloth, m)
    m.lines = fold_lines(cloth, folds_)
    m.inside = measured(cloth, m)
    opened(cloth, m, how)
    outside = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles(*names))
    outside.normals = normals_of(outside.points, outside.triangles)
    edges_in(cloth, m, how)
    if how["flaps"]:
        flaps_on(cloth, m, how, outside.normals)
    worn_under(cloth, m, look, how, base, outside)
    lapels_on(cloth, m, how, outside)
    if "tie" in how["colours"] and how["blouse"] is None:
        tie_on(cloth, m, look, how)
    if how["blouse"] is None:
        shirt_collar(cloth, m, how, base)
    way = m.hole[0][2] - m.low
    for number, (share, aside) in enumerate(how["buttons"]):
        # A man's are on his left side, a woman's on her right.
        aside = aside if how["blouse"] is None else -aside
        height = m.low + share * way
        button_at(cloth, f"button {number}", met_from_the_front(outside, np.array([aside]), np.array([height]))[0], outside, how["button"], 0.0004)
    if how["sleeve_ends"]:
        cuffs_on(cloth, m, look, how)
    # What is worn on the legs goes up to where one sees it no more.
    m.hem = m.low + 0.30 * way if how["blouse"] is None else blouse_end(look, how)
    m.lit = {name: IN_THE_OPENING for name in ("bib", "band", "collar") if name in cloth.pieces}
    m.open = [cloth.pieces["band"].grid[-2], *(m.cuffs if how["sleeve_ends"] else [cloth.pieces[name].grid[0] for name in ("left", "right")])]
    return cloth, m


# ---- paint

def paint_jacket(sheet, cloth, m, how, colours):
    """Plain smooth cloth with the seams of a jacket; under it the shirt or the ribbed blouse in the cloth of its own."""
    ground, = said(colours, "cloth")
    inner = how["inner"]
    own = (inner["pattern"], inner["colours"], inner.get("cut", {}))
    light, = said(inner["colours"], "cloth")
    lines = m.lines
    sheet.relief += larger(folds(sheet.places, sheet.there, lines))
    sheet.bump += larger(folds(sheet.places, sheet.there, [(line, high * 0.30, wide * 0.6, *words) for line, high, wide, *words in lines]))
    for name in ("front", "back", "left", "right", "lapel"):
        part = sheet.part(name)
        sheet.colour[part.box] = weave_on(sheet, cloth, m, part, (how["pattern"], colours, how)) if name != "lapel" else ground
    for name in ("front", "back"):
        part, edges = sheet.part(name), edges_of(cloth, name, how["low"], how["under"])
        for word, line in edges.items():
            if word != "top":
                seam_on(sheet, part, line, 0.0010, 0.0022, colour_deep=0.16)
    part, uv = sheet.part("back"), cloth.pieces["back"].uv
    seam_on(sheet, part, uv[:, uv.shape[1] // 2], 0.0010, 0.0022, colour_deep=0.16)
    for name in ("left", "right"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        for line in (uv[-1], uv[:, 0], uv[:, -1]):
            seam_on(sheet, part, line, 0.0010, 0.0028, colour_deep=0.08)
    part, uv = sheet.part("front"), {name: cloth.pieces[name].uv for name in ("flap left", "flap right") if name in cloth.pieces}
    for flat in uv.values():
        seam_on(sheet, part, np.concatenate([flat[-1, :1], flat[1:-1, 0], flat[0], flat[1:-1, -1], flat[-1, -1:]]), 0.0010, 0.0026, colour_deep=0.14)
        seam_on(sheet, part, flat[-1], 0.0012, 0.0026, colour_deep=0.10)
    # Where the lapel is sewn to the collar: from the notch to the fold.
    part, count = sheet.part("lapel"), m.lapel.shape[1] - 1
    long = len(m.left_edge) - m.first
    for column, more in ((long - 5, 1), (count - (long - 5), -1)):
        flat = cloth.pieces["lapel"].uv
        seam_on(sheet, part, np.array([flat[0, column], flat[2, column + more], flat[4, column + 2 * more], flat[-3, column + 2 * more]]), 0.0014, 0.0028, colour_deep=0.16)
    for name in ("bib", "band", "collar"):
        if name in cloth.pieces:
            part = sheet.part(name)
            sheet.colour[part.box] = weave_on(sheet, cloth, m, part, own)
    if "collar" in cloth.pieces and (own[0] != "plain" or "collar" in own[1]):
        # On a shirt with a pattern the collar is plain, of the colour it is told or of the lightest of the cloth, and what one sees inside of it, from the fold on, of the cloth's first.
        part, uv = sheet.part("collar"), cloth.pieces["collar"].uv[how["leaf_rows"] + 1]
        sheet.colour[part.box] = np.array(collar_of(inner), np.float32) / 255
        order = np.argsort(uv[:, 0])
        cut_apart(sheet, part, 0.0, np.interp(part.u, uv[order, 0], uv[order, 1]) - part.v, lambda flat, dark: np.broadcast_to(light, flat.u.shape + (3,)).astype(np.float32))
    part = sheet.part("bib")
    if how["blouse"] is None:
        thread = 0.86 * np.array(collar_of(inner), np.float32) / 255
        for aside in (-0.016, 0.016):
            seam_on(sheet, part, np.array([(aside, part.v.min()), (aside, part.v.max())]), 0.0010, 0.0022, colour_deep=0.14)
        leaf, rows = cloth.pieces["collar"].uv, how["leaf_rows"]
        seam_on(sheet, sheet.part("collar"), np.concatenate([leaf[rows:0:-1, 0], leaf[0], leaf[1:rows + 1, -1]]), 0.0, 0.0022, thread, 0.0055, 0.0)
        m.over.append(cloth.at[m.collar_grid[0]])
    else:
        # Fine knitting: from a few steps away it is smooth. The band of the neck is folded over once, its edge lies a little above where it begins.
        for name, wide in (("bib", 0.0050), ("band", 0.0042)):
            part = sheet.part(name)
            wave = np.cos(2 * np.pi * part.u / wide)
            sheet.bump[part.box] += (0.00010 * wave).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.018 * np.maximum(-wave, 0))[..., None].astype(np.float32)
        seam_on(sheet, part, np.array([(part.u.min(), 0.007), (part.u.max(), 0.007)]), 0.0012, 0.0026, colour_deep=0.16)
    if "tie" in cloth.pieces:
        ink, second = said(colours, "tie", "tie_stripe")
        part = sheet.part("tie")
        sheet.colour[part.box] = ink
        if second is not None:
            slant = (part.v - 0.8 * part.u) % 0.030
            sheet.colour[part.box] = mixed(sheet.colour[part.box], second, cover(np.abs(slant - 0.015) - 0.0030, part.px))
        uv = cloth.pieces["tie"].uv
        for row in (9, 10):
            seam_on(sheet, part, uv[row], 0.0010, 0.0030, colour_deep=0.35)
    if "pocket" in how:
        points = toon_prints.picture(how["pocket"])
        aside, more = how["sign_at"]
        at = on_the_map(cloth, m, np.array([aside]), np.array([m.low + 0.93 * (m.hole[0][2] - m.low) + more]))[0]
        toon_prints.lay_small(sheet, cloth, m.stood, "front", points, at)
    for edge in (m.left_edge, m.right_edge):
        m.over.append(cloth.at[edge[m.first:]])


KINDS = {word: SimpleNamespace(how=JACKETS[word], cut=jacket, laid=True, sewn=True, colours=("cloth",), patterns={
    name: SimpleNamespace(paint=paint_jacket, colours=names, may=("button", "tie", "tie_stripe"), rough=rough, hollow=0.16, back=0.4) for name, names in ALL_OVER.items()})
    for word, rough in (("suit", 0.80), ("blazer", 0.82), ("coat", 0.92))}
