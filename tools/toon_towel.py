"""
    License information: data/licenses/makehuman_license.txt

    The bather's towel, for the pilot (`toon_pilot`): thick terry cloth, folded once along its length and thrown over a shoulder, made anew by
    this code on the body as it stands in the scene. The one he came with showed the crest of a real club; it goes, with its material and image.

    How it is made:
      - Every thread along the towel lies in one upright sheet through the shoulder, front to back. There it is drawn over what stands out, the
        shoulder, the chest and the shoulder blade, and from the farthest place in front and behind it hangs straight down (`over_the_shoulder`).
        The threads together are evened out and lifted off the skin (`laid`): one grid of places, the under side of the towel.
      - Over that grid lies the cloth, two layers with round edges and a groove between them all round (`thick`): one closed mesh.
      - It goes with the bones that hold the skin under it, evened out over the cloth (`held`), and both sides of it alike: it keeps its
        thickness, and moves as the chest and the shoulder do.
      - The map is painted by the same measures (`terry`): the pile, two broad stripes near each end, the hem, the shade in the groove and the folds.

    Lengths are shares of the way across from the joint of the neck to that of the arm, so that a towel fits a broad man and a slight one. Metres, z up, the
    face to -y, the character's left at +x. Only numpy above `apply`: the shapes can be tested without Blender.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_hair_base import smooth_step, unit  # noqa: E402
from toon_jewels import Surface  # noqa: E402

# Where the `middle` of it lies between the neck (0) and the arm (1), how `wide` it is at its ends and how much narrower on the shoulder (`gathered`), how far it
# hangs in `front` and `behind`, along the cloth from the top of the shoulder, how `thick` it is, both layers. `leans`: how far the ends hang aside, to the arm; less
# than nothing is to the neck, where the arm that swings and the skin that folds before the armpit stay clear of them.
# `stripes`: from where to where, from the end on, in metres, for a stripe is as broad on any towel.
TOWEL = {"side": 1, "middle": 0.54, "wide": 0.64, "gathered": 0.84, "front": 1.75, "behind": 1.95, "thick": 0.080, "leans": (-0.10, -0.12),
         "cloth": (0.93, 0.89, 0.80), "stripe": (0.12, 0.50, 0.52), "stripes": ((0.030, 0.068), (0.086, 0.124)), "hem": 0.012, "roughness": 0.95}
TOWELS = {"banhista": TOWEL}
# What it is called, as the game knows it, and what the cast came with that it takes the place of.
NAME = OLD = "Prop_Toalha"
TRIANGLES_MOST = 1500

# The grid: rows from the end in front to the top of the shoulder and from there to the end behind, and threads across.
ROWS, ACROSS = (13, 14), 7
# How far off the skin the under side lies (metres).
OFF_M = 0.0025


# ---- how it lies

def cut_by(points, faces, level):
    """Where a mesh meets the sheet x = `level`: the ends of the cuts through its triangles, as (y, z)."""
    corners = points[faces]
    corners = corners[(corners[:, :, 0].min(axis=1) < level) & (corners[:, :, 0].max(axis=1) > level)]
    out = []
    for one, two in ((0, 1), (1, 2), (2, 0)):
        a, b = corners[:, one], corners[:, two]
        meets = (a[:, 0] - level) * (b[:, 0] - level) < 0
        share = ((level - a[:, 0]) / np.where(meets, b[:, 0] - a[:, 0], 1))[:, None]
        out.append((a + share * (b - a))[meets][:, 1:])
    return np.concatenate(out)


def drawn_over(places):
    """A thread drawn over places (k x 2: to the back, up): the corners of the line that goes over all of them, from the one farthest in front to the one farthest
    behind, and from those straight down."""
    order = np.lexsort((places[:, 1], places[:, 0]))
    line = []
    for place in places[order]:
        while line and (line[-1][0] == place[0] or len(line) > 1 and (line[-1][0] - line[-2][0]) * (place[1] - line[-2][1]) - (line[-1][1] - line[-2][1]) * (place[0] - line[-2][0]) >= 0):
            line.pop()
        line.append(place)
    line = np.array(line)
    return np.concatenate([line[:1] - (0, 2.0), line, line[-1:] - (0, 2.0)])


def over_the_shoulder(points, faces, level, front, behind, ridge=None):
    """A thread of a towel in the sheet x = `level`: gives `at`, the function that tells its places (y, z) by how far along the cloth from the top of the shoulder they
    are (less than 0 in front), and where that top is. The body counts as far down as the thread reaches. `ridge`: where to the back the top is, if that is known."""
    met = cut_by(points, faces, level)
    top = met[met[:, 1].argmax()]
    met = met[met[:, 1] > top[1] - np.where(met[:, 0] < top[0], front, behind)]
    line = drawn_over(met)
    gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    zero = np.interp(top[0] if ridge is None else ridge, line[1:-1, 0], gone[1:-1])
    return (lambda far: np.stack([np.interp(zero + np.asarray(far), gone, line[:, k]) for k in (0, 1)], axis=-1)), top


def evened(grid, rounds, ends=False):
    """A grid of values (rows x columns x k) evened out along both ways; its first and last rows and columns only along themselves, the rows not at all without `ends`."""
    for _ in range(rounds):
        along, across = grid.copy(), grid.copy()
        along[1:-1] = (grid[:-2] + 2 * grid[1:-1] + grid[2:]) / 4
        across[:, 1:-1] = (grid[:, :-2] + 2 * grid[:, 1:-1] + grid[:, 2:]) / 4
        new = (along + across) / 2
        if not ends:
            new[[0, -1]] = grid[[0, -1]]
        grid = new
    return grid


def outwards(grid, side):
    """The way off a grid of places on its upper side; its columns go from the neck to the arm."""
    way = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))
    return unit(way) * side


def laid(points, faces, neck, arm, style):
    """The under side of a towel on a body (`points`, `faces`: the trunk, the neck and the shoulders, not the head): a grid of places (rows x ACROSS x 3) from the end
    in front over the shoulder to the end behind; and `far`, how far along the cloth from the top each row is, `reach`, the measure all of it is counted in."""
    side, reach = style["side"], abs(arm[0] - neck[0])
    middle, half = neck[0] + side * style["middle"] * reach, style["wide"] * reach / 2
    front, behind = style["front"] * reach, style["behind"] * reach
    # Narrower on the shoulder, and its ends a little aside: the body is drawn the other way there, and the threads lie in sheets that are flat and upright.
    height = lambda z: smooth_step(top - z, 0.0, 0.55 * front)
    open_ = lambda z: style["gathered"] + (1 - style["gathered"]) * height(z)
    leans = lambda y, z: side * reach * height(z) * np.where(y < ridge, *style["leans"])
    near = np.abs(points[:, 0] - middle) < 1.6 * half
    top, ridge = points[near][:, 2].max(), neck[1]
    drawn = points.copy()
    for _ in range(2):
        drawn[:, 0] = middle + (points[:, 0] - middle - leans(points[:, 1], points[:, 2])) / open_(points[:, 2])
        levels = middle + side * half * np.linspace(-1, 1, ACROSS)
        tops = np.array([over_the_shoulder(drawn, faces, level, front, behind)[1] for level in levels])
        top, ridge = tops[:, 1].mean(), tops[:, 0].mean()
    # The rows are closer on the shoulder, where the cloth bends.
    far = np.concatenate([-front * np.linspace(1, 0, ROWS[0])[:-1] ** 1.2, behind * np.linspace(0, 1, ROWS[1]) ** 1.2])
    grid = np.zeros((len(far), ACROSS, 3))
    for column, level in enumerate(levels):
        at, _ = over_the_shoulder(drawn, faces, level, front, behind, ridge)
        # The shoulder slopes to the arm, and the ends would slope with it: most of that is taken out of them.
        more = 0.75 * (tops[column, 1] - top)
        grid[:, column, 1:] = at(far * (1 + np.where(far < 0, more / front, more / behind)))
        grid[:, column, 0] = middle + (level - middle) * open_(grid[:, column, 2]) + leans(grid[:, column, 1], grid[:, column, 2])
    surface = Surface(points, faces)
    for rounds in (3, 2, 1):
        grid = evened(grid, rounds)
        _, out, off, _, _ = surface.nearest(grid.reshape(-1, 3))
        grid = grid + (np.maximum(OFF_M - off, 0)[:, None] * out).reshape(grid.shape)
    # Two soft folds along it, that open towards the ends.
    fold = folds(np.linspace(-1, 1, ACROSS)[None], far[:, None] / np.where(far < 0, front, behind)[:, None])
    grid = grid + (0.050 * reach * fold)[..., None] * outwards(grid, side)
    return SimpleNamespace(grid=grid, far=far, front=front, behind=behind, reach=reach)


def folds(across, along):
    """How high the cloth stands (0..1) in its folds, by the place across it (-1..1) and along it (-1 the end in front, 0 on the shoulder, 1 the end behind)."""
    turn = np.pi * (1.55 * across + np.where(along < 0, 0.35, -0.25) + 0.35 * along)
    return (0.5 + 0.5 * np.cos(turn)) * (0.35 + 0.65 * smooth_step(np.abs(along), 0.1, 0.9))


# ---- the cloth

# One round of the towel: how far across each corner lies (-1..1 of half its width) and how high (0 the under side, 1 the upper one). Seven over it, three round
# its edge with the groove between the two layers, seven under it, three round the other edge.
FLAT = np.array([-0.93, -0.64, -0.32, 0.0, 0.32, 0.64, 0.93])
EDGE = ((1.0, 0.74), (0.955, 0.49), (1.015, 0.24))
ROUND = np.array([*((u, 1.0) for u in FLAT), *EDGE, *((u, 0.0) for u in FLAT[::-1]), *((-u, h) for u, h in EDGE[::-1])])
# Past its last row the cloth is round as well: how far (shares of the thickness) and how high the three rows of an end are.
END = ((0.34, 0.74), (-0.10, 0.49), (0.55, 0.24))
# Where the parts lie on the map (left, bottom, right, top): what is over the cloth and what is under it lie on one another, for a stripe is woven through.
CELLS = {"face": ((0.0, 0.0, 1.0, 0.40), (0.0, 0.41, 1.0, 0.81)), "side": ((0.0, 0.82, 1.0, 0.875), (0.0, 0.88, 1.0, 0.935)), "end": (0.0, 0.94, 0.5, 1.0)}


def in_cell(cell, u, v):
    left, bottom, right, top = cell
    return left + (right - left) * (0.004 + 0.992 * u), bottom + (top - bottom) * (0.03 + 0.94 * v)


def thick(sheet, style):
    """The towel as a closed mesh over the grid of its under side (`laid`): `points`, `faces`, `uv` (a row for each corner of the faces), and for each point `row` and
    `across`, the place of the grid it stands over (`across` -1..1)."""
    grid, side, high = sheet.grid, style["side"], style["thick"] * sheet.reach
    way, wide = outwards(grid, side), np.linspace(-1, 1, ACROSS)

    def over(row, u, h, more=0.0):
        """Places over a row of the grid at the shares `u` across and `h` of the height, `more` metres past it along the cloth."""
        column = np.clip((np.asarray(u) + 1) / 2 * (ACROSS - 1), 0, ACROSS - 1.000001)
        low = column.astype(int)
        t = (column - low)[:, None]
        take = lambda values: (1 - t) * values[row, low] + t * values[row, low + 1]
        ahead = unit(take(grid * 0 + np.gradient(grid, axis=0))) if more else 0.0
        aside = unit(grid[row, -1] - grid[row, 0]) * ((np.abs(u) > 1) * (np.asarray(u) - np.sign(u)) * np.linalg.norm(grid[row, -1] - grid[row, 0]) / 2)[:, None]
        return take(grid) + aside + (high * np.asarray(h))[:, None] * unit(take(way)) + more * ahead

    count, rows = len(ROUND), len(grid)
    points = [over(row, ROUND[:, 0], ROUND[:, 1]) for row in range(rows)]
    rows_of, across = [np.repeat(np.arange(rows), count)], [np.tile(ROUND[:, 0], rows)]
    faces, uv = [], []
    share = np.where(sheet.far <= 0, 1 + sheet.far / sheet.front, 1 - sheet.far / sheet.behind)
    # The strips of a round: which part of the map each lies on, and from where to where up it.
    flat, edge = len(FLAT), len(EDGE)
    lie = [("face", (ROUND[k, 0] + 1) / 2, (ROUND[k + 1, 0] + 1) / 2) for k in range(flat - 1)] + [("side", k / 4, (k + 1) / 4) for k in range(4)]
    lie += [("face", (ROUND[k, 0] + 1) / 2, (ROUND[k + 1, 0] + 1) / 2) for k in range(flat + edge, 2 * flat + edge - 1)] + [("side", 1 - k / 4, 1 - (k + 1) / 4) for k in range(4)]
    for row in range(rows - 1):
        half = int(sheet.far[row] >= 0)
        a, b = share[row], share[row + 1]
        for k, (part, one, two) in enumerate(lie):
            m, cell = (k + 1) % count, CELLS[part][half]
            faces.append((row * count + k, (row + 1) * count + k, (row + 1) * count + m, row * count + m))
            uv.append([in_cell(cell, a, one), in_cell(cell, b, one), in_cell(cell, b, two), in_cell(cell, a, two)])
    total = rows * count
    for row, past in ((0, -1), (rows - 1, 1)):
        ring, corner = row * count + np.arange(count), []
        for much, h in END:
            points.append(over(row, FLAT, np.full(flat, h), past * much * high))
            rows_of.append(np.full(flat, row))
            across.append(FLAT)
            corner.append(total + np.arange(flat))
            total += flat
        # From the upper side round the two layers to the under side: each line with the corners of the edges at its two ends.
        upper, under = ring[:flat], ring[flat + edge:2 * flat + edge][::-1]
        lines = [np.concatenate([upper[:1], upper, upper[-1:]])] + [np.concatenate([[ring[-1 - k]], corner[k], [ring[flat + k]]]) for k in range(edge)] + [np.concatenate([under[:1], under, under[-1:]])]
        for number in range(4):
            low, high_ = lines[number], lines[number + 1]
            for k in range(flat + 1):
                face = [low[k], low[k + 1], high_[k + 1], high_[k]]
                corners = [in_cell(CELLS["end"], c / (flat + 1), r / 4) for c, r in ((k, number), (k + 1, number), (k + 1, number + 1), (k, number + 1))]
                keep = [n for n in range(4) if face[n] != face[n - 1]]
                face, corners = [face[n] for n in keep], [corners[n] for n in keep]
                faces.append(tuple(face if past < 0 else face[::-1]))
                uv.append(corners if past < 0 else corners[::-1])
    if side > 0:
        faces, uv = [face[::-1] for face in faces], [corners[::-1] for corners in uv]
    return SimpleNamespace(points=np.concatenate(points), faces=[tuple(map(int, face)) for face in faces], uv=np.array([place for corners in uv for place in corners]),
                           row=np.concatenate(rows_of), across=np.concatenate(across), triangles=sum(len(face) - 2 for face in faces))


def held(sheet, made, surface, shares, rounds=10, most=4):
    """How much each bone holds of each point of the towel (points x bones): what it holds of the skin (`shares`) under the place of the grid the point stands over,
    evened out over the cloth, for that is stiffer than skin. Of the bones only the `most` that hold a point most, as the file has room for."""
    _, _, _, face, corners = surface.nearest(sheet.grid.reshape(-1, 3))
    table = evened((shares[surface.faces[face]] * corners[..., None]).sum(axis=1).reshape(*sheet.grid.shape[:2], -1), rounds, ends=True)
    column = np.clip((np.clip(made.across, -1, 1) + 1) / 2 * (ACROSS - 1), 0, ACROSS - 1.000001)
    low = column.astype(int)
    t = (column - low)[:, None]
    table = (1 - t) * table[made.row, low] + t * table[made.row, low + 1]
    table = np.where(table < np.sort(table, axis=1)[:, -most:].min(axis=1, keepdims=True), 0, table)
    return table / table.sum(axis=1, keepdims=True)


# ---- the map

def pile(shape, grain, seed):
    """The loops of terry cloth (0..1): soft little lumps, `grain` points of the map big, no two alike."""
    chance = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]] / grain
    row = np.floor(y).astype(int)
    x = x + 0.5 * (row % 2)
    column = np.floor(x).astype(int)
    tall = chance.uniform(0.55, 1.0, (row.max() + 1, column.max() + 1))[row, column]
    return tall * np.clip(1 - 2.1 * ((y - row - 0.5) ** 2 + (x - column - 0.5) ** 2), 0, 1)


def terry(sheet, style, size=512):
    """The map of a towel (size x size x 3), rows from the bottom."""
    colour = np.ones((size, size, 3), np.float32) * np.asarray(style["cloth"], np.float32)
    box = lambda cell: tuple(slice(int(round(low * size)), int(round(high * size))) for low, high in ((cell[1], cell[3]), (cell[0], cell[2])))
    stripe = np.asarray(style["stripe"], np.float32)
    for half, long in enumerate((sheet.front, sheet.behind)):
        for part in ("face", "side"):
            rows, columns = box(CELLS[part][half])
            v, u = np.meshgrid((np.arange(rows.stop - rows.start) + 0.5) / (rows.stop - rows.start), (np.arange(size) + 0.5) / size, indexing="ij")
            u, v = (u - 0.004) / 0.992, (v - 0.03) / 0.94
            far, px = u * long, long / size
            into = sum(np.clip(0.5 + (np.minimum(far - low, high - far)) / px, 0, 1) for low, high in style["stripes"])[..., None]
            paint = colour[rows, columns] * (1 - into) + stripe * into
            loops = pile(v.shape, 0.0034 / px, 3 + half) * smooth_step(far, style["hem"], style["hem"] + 0.002)
            paint = paint * (0.93 + 0.11 * loops)[..., None]
            # The hem is turned in twice and stitched, and has no loops.
            stitch = np.exp(-((far - style["hem"]) / 0.0011) ** 2)
            paint = paint * (1 - 0.22 * stitch)[..., None]
            if part == "face":
                fold = folds(2 * v - 1, (u - 1) if half == 0 else (1 - u))
                paint = paint * (0.90 + 0.12 * fold)[..., None]
            else:
                paint = paint * (1 - 0.45 * np.exp(-((v - 0.5) / 0.13) ** 2))[..., None]
            colour[rows, columns] = paint
    rows, columns = box(CELLS["end"])
    v = np.linspace(0, 1, rows.stop - rows.start)[:, None]
    colour[rows, columns] *= (0.96 - 0.45 * np.exp(-((v - 0.5) / 0.13) ** 2))[..., None]
    return np.clip(colour, 0, 1)


# ---- in the scene

def apply(scene):
    """The towel a person came with goes, with its material and image, and ours comes by the same name."""
    from toon_hair_locks import take_off
    from toon_jewels import held_by

    style = TOWELS.get(scene.name)
    if style is None:
        return
    start, joints, bones = time.time(), scene.joints(), [bone.name for bone in scene.rig.data.bones]
    # What it lies on: the trunk, the neck and the shoulders. The points the file splits at the seams of the map are one again, or the skin would have edges there.
    _, one = np.unique(scene.places(scene.body), return_index=True)
    faces = scene.places(scene.body)[scene.triangles(scene.body)[0]]
    points, shares = scene.points(scene.body)[one], held_by(scene, [scene.body], bones)[one]
    away = np.maximum(scene.share(scene.body, "Head"), scene.share(scene.body, "LeftForeArm", "RightForeArm"))[one] > 0.5
    faces = faces[~away[faces].any(axis=1) & (points[faces][:, :, 2].min(axis=1) > joints["Hips"][2])]
    sheet = laid(points, faces, joints["Neck"], joints["LeftArm" if style["side"] > 0 else "RightArm"], style)
    made = thick(sheet, style)
    follow = held(sheet, made, Surface(points, faces), shares)
    take_off(scene, [obj for obj in scene.worn if obj.name.startswith(OLD)])
    obj = scene.add_mesh(NAME, made.points, made.faces, made.uv, scene.material(f"Toon_{NAME.removeprefix('Prop_')}", roughness=style["roughness"], two_sided=False),
                         {bone: follow[:, number] for number, bone in enumerate(bones) if follow[:, number].any()})
    scene.write_map(obj, terry(sheet, style), name="towel-colour")
    scene.say(f"{NAME}: {made.triangles} triangles, {100 * np.ptp(sheet.grid[0], axis=0)[0]:.0f} cm wide, {100 * sheet.front:.0f} cm down in front and {100 * sheet.behind:.0f} behind ({time.time() - start:.1f} s)")
