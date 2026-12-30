"""
    License information: data/licenses/makehuman_license.txt

    Swimwear for the clothes step (`toon_clothes`), plain and sporty: a short top with broad straps over a broad band, and high shorts to the upper thigh. On
    the library `toon_tailor`, numpy alone.

    Other garments are cut by the old one the file came with. These are not: nothing of the old swimwear is asked, neither its shape nor its weights. Both are
    cut from the skin, made into a form as a tailor's dummy is one (`form_of`): each round of the trunk goes straight over the hollows, so the cloth lies smooth
    over the chest. On the form run the lines the cloth ends at (`line_on`), each where a field of distances is nothing. Every place is told by what is measured
    on the body, the joints, the armpit, the chest, the waist, the fork of the legs, and never by a height that fits one person.

    Both are of the kind `swim`, of one colour or of any of the cloths of `toon_patterns`. They ask for `cloth` and the colours of the pattern; who names it has
    the bindings and the bands in the colour `edge`, and the string of the shorts in `cord`.
"""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toon_tailor import (  # noqa: E402
    ANGLES, EDGE_PX, FLIP, UP, Rounds, axes_of, bent, coons, dot, eased, even_steps, filled, flattened, laid_on, lifted, near, normals_of,
    off_skin, over_skin, places_of, rolled, rounds, softened, spanned, stitched, unit)
from toon_legs import halves, tube  # noqa: E402
from toon_patterns import woven  # noqa: E402
import toon_patterns  # noqa: E402
from toon_tops import cloth_mirror, lay_top, panels, round_hole  # noqa: E402


# ---- the body

def share_of(look, *words):
    """How much of each point of the skin the bones hold that have one of these words in their names."""
    return look.skin.weights[:, [any(word in bone for word in words) for bone in look.bones]].sum(axis=1)


def welded(look, keep):
    """The skin whose points `keep` holds (a bool each), as one sheet: the file splits it at every seam of the map."""
    place = places_of(look.skin.points)
    _, one = np.unique(place, return_index=True)
    faces = place[look.skin.triangles[keep[look.skin.triangles].all(axis=1)]]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    used, own = np.unique(faces, return_inverse=True)
    points, triangles = look.skin.points[one][used], own.reshape(-1, 3)
    return SimpleNamespace(points=points, triangles=triangles, weights=look.skin.weights[one][used], normals=normals_of(points, triangles))


def unspiked(radius, rows=2, columns=2):
    """Rounds without single rays that went astray, through a hole in the skin or onto the torn edge of one: each is the middle one of those round it, if it is
    far from that."""
    beside = [np.roll(np.take(radius, np.clip(np.arange(len(radius)) + row, 0, len(radius) - 1), axis=0), column, axis=1)
              for row in range(-rows, rows + 1) for column in range(-columns, columns + 1)]
    middle = np.median(beside, axis=0)
    return np.where(np.abs(radius - middle) > 0.06 * middle, middle, radius)


def outside_of(line, radius, times=4):
    """Rounds let out, softly, until they lie nowhere inside of others."""
    for _ in range(times):
        lack = np.maximum(radius - line, 0)
        wide = np.max([np.roll(lack, column, axis=1) for column in range(-3, 4)], axis=0)
        wide = np.max([np.take(wide, np.clip(np.arange(len(wide)) + row, 0, len(wide) - 1), axis=0) for row in (-2, -1, 0, 1, 2)], axis=0)
        line = line + np.maximum(softened(wide, 14.0, 1.0), 0)
    return line


def crossings(surface, field):
    """The places on the edges of a surface where a field (a number for each point) goes through nothing."""
    faces = surface.triangles
    sides = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    a, b = field[sides].T
    cut = (a < 0) != (b < 0)
    one, two = surface.points[sides[cut]].transpose(1, 0, 2)
    return one + (a[cut] / (a[cut] - b[cut]))[:, None] * (two - one)


def body_of(look, step=0.006):
    """The measures of a body the lines are placed by: `reach`, from the middle to the joint of the arm; `long`, from the hips to the neck; heights of the
    armpit (`pit`), the furthest of the chest (`chest`), under it (`under`), the narrowest (`waist`) and the fork of the legs (`fork`); and the trunk in
    rounds."""
    joints = look.joints
    hip, neck, arm = joints["LeftUpLeg"], joints["Neck"], joints["LeftArm"]
    reach, long = abs(arm[0] - neck[0]), neck[2] - hip[2]
    trunk = welded(look, (share_of(look, "Arm", "Hand") < 0.5) & (share_of(look, "Head", "Eye", "Jaw") < 0.5))
    middle = np.array([0.0, float(np.mean([joints[name][1] for name in ("Hips", "Neck")])), 0.0])
    heights = np.arange(hip[2] - 0.12 * long, neck[2] - 0.04 * long, step)
    radius = unspiked(filled(rounds(trunk, middle, axes_of(UP), heights)))
    # The armpit: the first skin straight under the joint of the arm.
    whole = welded(look, share_of(look, "Head", "Eye", "Jaw") < 0.5)
    down = rounds(whole, arm, axes_of(np.array([0.0, 1.0, 0.0]), -UP), np.zeros(1), np.zeros(1), outer=False)[0, 0]
    pit = arm[2] - (down if np.isfinite(down) else 0.4 * reach)
    # The chest: how far the front comes out at each height, between the armpit and the middle of the trunk.
    ahead = softened((radius * np.cos(ANGLES)).max(axis=1)[:, None], 99.0, 1.5, even=False)[:, 0]
    some = np.flatnonzero((heights < pit + 0.05 * long) & (heights > hip[2] + 0.45 * long))
    chest = some[ahead[some].argmax()]
    # Under it the line of the front bends the most: the furthest place inside of a straight line from the chest to the belly.
    low = np.arange(np.searchsorted(heights, heights[chest] - 0.30 * long), chest)
    straight = np.interp(heights[low], heights[[low[0], chest]], ahead[[low[0], chest]])
    under = low[(straight - ahead[low]).argmax()]
    half = softened((radius * np.abs(np.sin(ANGLES))).max(axis=1)[:, None], 99.0, 1.5, even=False)[:, 0]
    some = np.flatnonzero((heights > hip[2] + 0.15 * long) & (heights < heights[under]))
    waist = some[half[some].argmin()]
    arms = [any(word in bone for word in ("Arm", "Hand")) for bone in look.bones]
    torso = whole.triangles[(whole.weights[:, arms].sum(axis=1) < 0.5)[whole.triangles].all(axis=1)]
    # Where the skin goes over from one side to the other, between the legs: its lowest place.
    legs = crossings(whole, whole.points[:, 0])
    fork = legs[(legs[:, 2] > joints["LeftLeg"][2]) & (np.abs(legs[:, 1] - hip[1]) < 0.05)][:, 2].min()
    return SimpleNamespace(reach=reach, long=long, pit=pit, chest=heights[chest], under=heights[under], waist=heights[waist], fork=fork,
                           hip=hip, neck=neck, arm=arm, knee=joints["LeftLeg"],
                           trunk=Rounds(middle, axes_of(UP), heights, radius), whole=whole, torso=torso)


# ---- lines on a surface

def line_on(surface, field, axes, count=96, waves=6.0, even=False):
    """The closed line where a field (a number for each point) is nothing on a surface: `count` places at even angles about its middle and `axes`, without the
    small forms, set down on the surface again."""
    met = crossings(surface, field)
    angles = np.linspace(-np.pi, np.pi, count, endpoint=False)
    for _ in range(3):
        middle = (met.min(axis=0) + met.max(axis=0)) / 2
        local = (met - middle) @ axes.T
        turn = np.arctan2(local[:, 0], local[:, 1])
        order = np.argsort(turn)
        far, along = softened(np.stack([np.interp(angles, turn[order], value[order], period=2 * np.pi)
                                        for value in (np.hypot(local[:, 0], local[:, 1]), local[:, 2])]), waves, even=even)
        met = near(middle + np.stack([far * np.sin(angles), far * np.cos(angles), along], axis=1) @ axes, surface)[2]
    return met


# ---- the form of the trunk

# How far the cloth lies off the skin (metres).
AIR = 0.0030


def rounded_off(line, heights, hem, long, firm):
    """Rounds of a trunk in a firm cloth: in front, from the `hem` up, it holds the chest in one round form and comes to no point over it. `firm`: over how much
    up and down, of `long`."""
    held = eased(2 * np.maximum(np.cos(ANGLES), 0))[None] * eased((heights - hem) / (0.06 * long))[:, None]
    return line + held * (softened(line, 9.0, firm * long / (heights[1] - heights[0])) - line)


def form_of(look, body, hem, firm):
    """The skin of the trunk as a dummy: up to the armpit each round goes straight over the hollows (`spanned`), and from the chest down to the `hem` it falls
    straight too, not in under the chest; over the armpit it goes over into the skin as it is. A closed surface with the weights of the skin: under the old
    clothes that has holes."""
    trunk, whole = body.trunk, body.whole
    line = softened(spanned(trunk.radius), 7.0, 1.0)
    low, high = np.searchsorted(trunk.heights, (hem, body.chest))
    share = np.clip((trunk.heights[low:high + 1] - trunk.heights[low]) / (trunk.heights[high] - trunk.heights[low]), 0, 1)[:, None]
    before = np.maximum(np.cos(ANGLES), 0)[None]
    line[low:high + 1] += before * np.maximum((1 - share) * line[low] + share * line[high] - line[low:high + 1], 0)
    # Evened out it would lie a little in the skin where that stands out most.
    line = outside_of(softened(line, 9.0, 1.5), trunk.radius)
    # Rounded off it does so over the chest, by up to nine millimetres: there the skin gives way (`gives`, in `top`).
    smooth = Rounds(trunk.origin, trunk.axes, trunk.heights, rounded_off(line, trunk.heights, hem, body.long, firm))
    points = whole.points
    at = smooth.at(smooth.height(points), smooth.angle(points))
    begins = body.pit - 0.02 * body.long
    into = eased((points[:, 2] - begins) / (0.14 * body.long))[:, None]
    above = whole.triangles[points[whole.triangles][:, :, 2].max(axis=1) > begins]
    # Below that the rounds themselves, as a grid; a row more than they need, so that the two lie over one another.
    sheet, faces = netted(smooth, np.arange(trunk.heights[0], begins + 0.02 * body.long, 0.03 * body.long))
    triangle, shares, _ = near(sheet, SimpleNamespace(points=whole.points, triangles=body.torso))
    weights = np.concatenate([whole.weights, (shares[:, :, None] * whole.weights[body.torso[triangle]]).sum(axis=1)])
    points = np.concatenate([(1 - into) * at + into * points, sheet])
    return SimpleNamespace(points=points, triangles=np.concatenate([above, faces + len(whole.points)]), weights=weights,
                           part=np.zeros(len(points), np.int64), rounds=smooth)


def netted(around, heights, columns=48):
    """Rounds as a surface: places and triangles, seen from outside."""
    turn = np.linspace(-np.pi, np.pi, columns, endpoint=False)
    points = around.at(heights[:, None], turn[None]).reshape(-1, 3)
    row, column = (part.ravel() for part in np.meshgrid(np.arange(len(heights) - 1), np.arange(columns), indexing="ij"))
    a, b, c, d = row * columns + column, row * columns + (column + 1) % columns, (row + 1) * columns + (column + 1) % columns, (row + 1) * columns + column
    return points, np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])


def neck_field(points, body, how):
    """How far (metres, about) places are outside of a round neckline: a bow in front, a flatter one behind, that meet on the shoulder."""
    ridge = body.arm[1]
    behind = eased((points[:, 1] - ridge) / (0.60 * body.reach) + 0.5)
    front, back = (body.neck[2] - share * body.long for share in how["neck_deep"])
    lowest, half = (1 - behind) * front + behind * back, how["neck_wide"] * body.reach
    shoulder = body.neck[2] + 0.02 * body.long
    aside = np.abs(points[:, 0]) / half
    # Square to the bow: beside it that is aside, at its lowest down.
    bends = (1 - behind) * how["neck_round"][0] + behind * how["neck_round"][1]
    bow = lowest + (shoulder - lowest) * np.minimum(aside, 1.6) ** bends
    slope = (shoulder - lowest) * bends * np.minimum(aside, 1.6) ** (bends - 1) / half
    return (bow - points[:, 2]) / np.hypot(1, slope)


def arm_field(points, body, how, side):
    """How far (metres, about) places are outside of an armhole: a plane by the joint of the arm, that leans, and an oval that closes it under the arm."""
    joint, lean = body.arm * (side, 1, 1), np.radians(how["arm_lean"])
    gap = points - joint
    out = gap @ np.array([side * np.cos(lean), 0.0, -np.sin(lean)]) + how["arm_in"] * body.reach
    deep, wide = joint[2] - body.pit + how["arm_deep"] * body.long, how["arm_wide"] * body.reach
    down = np.maximum(-gap[:, 2], 0) / deep
    oval = (np.hypot(gap[:, 1] / wide, down) - 1) * min(deep, wide)
    # The one that is farther out counts; soft where they meet, or the edge would have a corner.
    soft = 0.05 * body.reach
    return soft * np.logaddexp(-out / soft, oval / soft)


def under_the_top(points, body, how):
    """How far (metres, about) places are inside of the neckline and of both armholes."""
    return np.min([neck_field(points, body, how), *(arm_field(points, body, how, side) for side in (1, -1))], axis=0)


# ---- the top

class Rim:
    """An edge of the cloth on the skin: `free`, where it ends, and `seam`, where the binding begins, `wide` metres back on the cloth, both asked by the angle
    about `axes`."""

    AIR = AIR

    def __init__(self, form, field, axes, wide, even=False):
        self.free, self.seam = (line_on(form, field - far, axes, len(ANGLES), even=even) for far in (0.0, wide))
        self.axes, self.origin = axes, (self.seam.min(axis=0) + self.seam.max(axis=0)) / 2

    def angle(self, points):
        local = (points - self.origin) @ self.axes.T
        return np.arctan2(local[..., 0], local[..., 1])

    def height(self, points):
        return (points - self.origin) @ self.axes[2]

    def at(self, angles, free=False):
        line = self.free if free else self.seam
        turn = self.angle(line)
        order = np.argsort(turn)
        return np.stack([np.interp(angles, turn[order], line[order, axis], period=2 * np.pi) for axis in range(3)], axis=-1)


# A binding from its seam to its free edge: how much of its width is done, how far off the skin (metres). It is thick, a little round, and ends in the skin.
BINDING = ((0.06, 0.0046), (0.90, 0.0048), (1.0, 0.0012), (0.96, -0.0065))
# The narrow ones round the neck and the arms are thinner too.
FINE = ((0.06, 0.0041), (0.90, 0.0042), (1.0, 0.0012), (0.96, -0.0065))
# A broad one lies on more of the round of the body.
BROAD = BINDING[:1] + ((0.50, 0.0052),) + BINDING[1:]


def edged(cloth, name, ring, rim, form, profile=BINDING):
    """A binding from the closed `ring` of places of the cloth to `rim`, a place for each of them but the last. The ring goes to the right as one looks at the
    cloth with the free edge up: round a hem, where that is down, the other way about, or the binding would look inwards."""
    line = cloth.at[ring[:-1]]
    inner, outer = (unit(laid_on(form, some, 0.01) - laid_on(form, some, 0.0)) for some in (line, rim))
    grid = np.full((len(profile) + 1, len(ring)), -1)
    grid[0] = ring
    grid[:, :-1] = cloth.piece(name, grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    cloth.piece(name, grid)
    line = line - AIR * inner
    for row, (share, lift) in enumerate(profile, start=1):
        places = line + share * (rim - line)
        # Between its two edges the skin is round, and a straight way from one to the other goes through it.
        cloth.at[grid[row, :-1]] = laid_on(form, places, lift) if share < 1 and lift > 0 else places + lift * unit(inner + share * (outer - inner))
    rolled(cloth, name)
    return grid


def lip_apart(cloth, name, lip):
    """The last row of a binding, that goes down into the skin, as a piece of its own that has no pattern and covers nothing."""
    grid = cloth.pieces[name].grid
    cloth.piece(lip, grid[-2:])
    cloth.hidden.add(lip)
    cloth.piece(name, grid[:-1])
    rolled(cloth, name)


def finished(cloth, m, how, bands):
    """What the clothes step has to know of a cut: where the skin comes out of it (`open`), and over how many threads its weights are evened out (`rounds`): the
    threads of this light cloth are centimetres long, and evened out as often as those of a dense one it would bend over the whole hip while the thigh under it
    bends at its joint. The lips of the `bands`, that go down into the skin, cover nothing (`lip_apart`). So `edges` stays empty: with an edge named there
    `toon_tailor.tucked` leaves every point where it is that shares a face with one in sight, and in the hollows this cloth goes straight over it takes the skin
    for such. It came out through the cloth as soon as the legs hung closer together than at rest."""
    for name in bands:
        lip_apart(cloth, name, name.replace("band", "hem"))
    m.open, m.edges = [cloth.pieces[name].grid[-1] for name in bands], {}
    cloth.rounds = how["rounds"]


def drawn_tight(cloth, form, free, under, rounds_=40):
    """The cloth between its edges: every thread in the middle of its neighbours, and all of it on the form. `under` are the places of the skin it lies on."""
    edges, some = cloth.edges(), np.flatnonzero(free)
    if not hasattr(form, "normals"):
        form.normals = normals_of(form.points, form.triangles)
    for _ in range(rounds_):
        cloth.at[some] += 0.5 * (cloth.mean(cloth.at, edges) - cloth.at)[some]
        cloth.at[some] = laid_on(form, cloth.at[some], AIR)
        cloth.mirrored()
    # Its faces are flat and the body is round.
    for _ in range(4):
        cloth.evened(0.5 * free, 1, edges, volume=False)
        over_skin(cloth, under, free.astype(float), 0.4 * AIR, "front", "back")
        cloth.mirrored()


def pressed(points, normals, cloth, m, how):
    """The skin a firm top goes over (a bool per point): from its lower edge up to neckline and armholes what looks the way the cloth does and stands no farther
    out than it presses. An arm that hangs beside it looks at the cloth, or is farther away."""
    outside, form = cloth.triangles("front", "back"), m.form.rounds
    triangle, _, _ = near(points, SimpleNamespace(points=cloth.at, triangles=outside))
    looks = dot(normals, normals_of(cloth.at, outside)[outside[triangle]].mean(axis=1)) > 0
    over = np.linalg.norm((points - form.origin)[:, :2], axis=1) - form.far(form.height(points), form.angle(points))
    return (points[:, 2] > m.low) & (under_the_top(points, m.measures, how) > 0) & looks & (over < 0.012)


def top(look, how):
    """A short top with broad straps, its edges bound, over a broad band."""
    body = body_of(look)
    across, under, seam, low, high = (how[word] for word in ("across", "under", "seam", "low", "high"))
    hem = body.under - how["hem"] * body.long
    # From here on this is what the person wore: all that others ask of an old top, the weights too, they ask of the skin.
    look.top = form = form_of(look, body, hem, how["firm"])
    cloth, front, back, left, right, neck = panels(across, under, seam, low, high)
    at, rows, lean = cloth.at, low + high, np.radians(how["arm_lean"])
    edges = {name: Rim(form, arm_field(form.points, body, how, side), axes_of(np.array([side * np.cos(lean), 0.0, -np.sin(lean)])), how["bound"])
             for name, side in (("left", 1), ("right", -1))}
    edges["neck"] = Rim(form, neck_field(form.points, body, how),
                        axes_of(np.array([0.0, -np.sin(np.radians(20)), np.cos(np.radians(20))])), how["bound"], even=True)
    holes = [round_hole(edges[name], side, under + high) for name, side in (("left", 1), ("right", -1))]
    hole = (holes[0] + holes[1] * FLIP) / 2
    at[left], at[right] = hole, hole[::-1] * FLIP
    # The seam on the shoulder goes from the top of the armhole straight over to the neckline.
    turn = np.linspace(np.radians(50), np.radians(140), 90)
    side = turn[np.linalg.norm(edges["neck"].at(turn) - hole[under + high], axis=1).argmin()]
    count = across - 2 * under - 2 * seam
    part = lambda first, last: even_steps(edges["neck"].at(np.linspace(first, last, 200)), count + 1)
    at[neck] = np.concatenate([part(-side, side), part(side, 2 * np.pi - side)[1:]])
    inner = np.arange(under, across - under + 1)
    for grid, first in ((front, -np.pi / 2), (back, np.pi / 2)):
        turns = first + np.linspace(0, np.pi, 300)
        at[grid[0]] = even_steps(form.rounds.at(hem, turns, AIR), across + 1)
        ends = form.rounds.angle(at[grid[low, [under, across - under]]])
        ends[1] += 2 * np.pi * (ends[1] < ends[0])
        at[grid[low, inner]] = even_steps(form.rounds.at(at[grid[low, under], 2], np.linspace(*ends, 200), AIR), len(inner))
        for row in range(1, low):
            at[grid[row]] = at[grid[0]] + row / low * (at[grid[low]] - at[grid[0]])
        roof = np.concatenate([np.linspace(at[grid[rows, under]], at[grid[rows, under + seam]], seam + 1),
                               at[grid[rows, under + seam + 1:across - under - seam]],
                               np.linspace(at[grid[rows, across - under - seam]], at[grid[rows, across - under]], seam + 1)])
        for some in (slice(1, seam), slice(-seam, -1)):
            roof[some] = laid_on(form, roof[some], AIR)
        at[grid[low:, inner]] = coons(at[grid[low, inner]], roof, at[grid[low:, under]], at[grid[low:, across - under]])
    free = np.ones(len(at), bool)
    free[np.concatenate([front[0], back[0], left, right, neck])] = False
    covered = under_the_top(form.points, body, how) > 1.5 * how["bound"]
    covered &= np.isin(np.arange(len(covered)), form.triangles) & (form.points[:, 2] > hem + 0.02 * body.long) & (np.abs(form.points[:, 0]) < 1.25 * body.reach)
    drawn_tight(cloth, form, free, form.points[covered])
    m = SimpleNamespace(front=front, back=back, left=left, right=right, neck=neck, body=form.rounds,
                        inside=form.rounds, collar=edges["neck"], skin=look.skin, hem=hem, hole=hole, waist=None, edges=edges,
                        folds=[], measures=body, form=form)
    lay_top(cloth, m)
    for word, name, ring in (("neck", "band", neck), ("left", "band left", left[::-1]), ("right", "band right", right[::-1])):
        edged(cloth, name, ring, edges[word].at(edges[word].angle(cloth.at[ring[:-1]]), free=True), form, FINE)
    one, two = (cloth.pieces[f"band {name}"].grid[1:] for name in ("left", "right"))
    cloth.pair(one, two[:, ::-1])
    cloth.pair(cloth.pieces["band"].grid[1:], cloth.pieces["band"].grid[1:, cloth_mirror(cloth, neck)])
    ring = np.concatenate([front[0], back[0, 1:]])[::-1]
    m.low = hem - how["band"] * body.long
    grid = edged(cloth, "band low", ring, form.rounds.at(m.low, form.rounds.angle(cloth.at[ring[:-1]])), form, BROAD)
    cloth.pair(grid[1:], grid[1:, cloth_mirror(cloth, ring)])
    finished(cloth, m, how, ("band", "band left", "band right", "band low"))
    # What goes in under it however far it stands out (`toon_clothes.giving`).
    m.gives = pressed(look.skin.points, look.skin.normals, cloth, m, how)
    return cloth, m


# How the top is cut. Counts are of threads of the grid, as in `toon_tops.TOPS`. In shares of the way from the hips to the neck (`long`): `hem`, where the band
# begins under the line under the chest, `band`, how broad it is, `firm`, over how much up and down the form of the chest is evened out, `neck_deep`, how far
# under the joint of the neck the neckline is in front and behind, `arm_deep`, how far the armhole goes down under the armpit. In shares of the way from the
# middle to the arm (`reach`): `neck_wide`, `arm_in`, how far inside of the joint the strap ends, `arm_wide`, how wide the armhole is to the front and behind.
# In metres `bound`, how wide a binding is, and `repeat`, how wide a square of the pattern (`toon_patterns`). `rounds`: see `finished`.
SWIM_TOP = dict(repeat=0.030, across=22, under=2, seam=3, low=4, high=7, hem=0.01, band=0.075, firm=0.043,
                neck_deep=(0.17, 0.10), neck_wide=0.62, neck_round=(2.4, 5.0), arm_lean=10.0, arm_in=0.06, arm_deep=0.045, arm_wide=0.48,
                bound=0.0083, rounds=0)


# ---- the shorts

def bridged(radius, heights, over):
    """Rounds as cloth lies on them from top to bottom: straight over every hollow that is no longer than `over` metres."""
    out, count = radius.copy(), int(round(over / (heights[1] - heights[0])))
    for wide in range(2, count + 1):
        for step in range(1, wide):
            share = step / wide
            out[step:len(radius) - wide + step] = np.maximum(out[step:len(radius) - wide + step],
                                                             (1 - share) * radius[:len(radius) - wide] + share * radius[wide:])
    return out


def hips_of(look, body, low, high, over, held, step=0.006):
    """Hips and thighs together as one form, from the height `low` to `high`: straight across from one thigh to the other and over every hollow, up and down too
    (`over`: how long ones in front and behind, metres). Between the two heights `held` a band goes over into the skin: a rubber band lies in the small of the
    back, and seen from above one that goes straight over it stands off and shows what is under it."""
    skin, trunk = body.whole, body.trunk
    mine = SimpleNamespace(points=skin.points, triangles=skin.triangles[leg_skin(look, skin)[skin.triangles].all(axis=1)])
    heights = np.arange(low, high, step)
    radius = spanned(unspiked(filled(rounds(mine, trunk.origin, trunk.axes, heights))))
    ahead, behind = (bridged(radius, heights, some) for some in over)
    share = eased((1 + np.cos(ANGLES)) / 2)
    line = outside_of(softened(behind + share * (ahead - behind), 9.0, 2.5), radius)
    lies = eased((heights - held[0]) / (held[1] - held[0]))[:, None]
    return Rounds(trunk.origin, trunk.axes, heights, line + lies * (outside_of(softened(radius, 9.0, 1.5), radius) - line))


def hollowed(hips, crotch, bend, square, wide):
    """That form as shorts are over the fork: from `bend` metres over it on (in front, behind) down to it each round goes in between the thighs, a quarter of an
    oval in the middle (as `square` as asked, 2 an even one) and less towards the sides, till at the fork there are two rounds, one a leg. With whole rounds
    down to there the front hung before the thighs like an apron, and the legs began behind it in the dark."""
    radius, turn = hips.radius.copy(), np.cos(ANGLES)
    middle = np.maximum(1 - (radius * np.sin(ANGLES) / wide) ** 2, 0) ** 2
    for way, high, power in zip((1, -1), bend, square):
        in_ = (1 - (1 - np.clip(1 - (hips.heights - crotch[2]) / high, 0, 1) ** power) ** (1 / power))[:, None] * middle * (way * turn > 0)
        radius += in_ * (np.maximum(way * (hips.origin[1] - crotch[1]), 0.004) - radius)
    return Rounds(hips.origin, hips.axes, hips.heights, radius)


def legs_of(look, body, hem, step=0.005):
    """The left leg in rounds about the line from the hip to the knee, from `hem` (metres down that line) up to the fork: (`Rounds`, up it, with height 0 at the
    hem), and how far up the fork is."""
    way = unit(body.knee - body.hip)
    foot, axes = body.hip + hem * way, axes_of(way)
    fork = hem - float((np.array([body.hip[0], body.hip[1], body.fork]) - body.hip) @ way)
    skin = body.whole
    # What is on this side, under the hips, and skin of the leg.
    at, others = skin.points[skin.triangles], np.setdiff1d(np.arange(len(skin.points)), np.flatnonzero(leg_skin(look, skin)))
    keep = (at[:, :, 0] > 0).all(axis=1) & (at[:, :, 2] < body.hip[2] + 0.1 * body.long).all(axis=1) & ~np.isin(skin.triangles, others).any(axis=1)
    mine = SimpleNamespace(points=skin.points, triangles=skin.triangles[keep])
    heights = np.arange(-0.03, fork + 0.0251, step)
    radius = unspiked(filled(rounds(mine, foot, axes, -heights)))
    return Rounds(foot, axes, -heights[::-1], outside_of(softened(radius, 8.0, 1.5, even=False), radius)[::-1]), fork


def leg_skin(look, skin):
    """Which points of a sheet of skin the hips and the legs hold: at this height the hands hang beside them."""
    return skin.weights[:, [any(word in bone for word in ("Hips", "UpLeg", "Leg", "Spine")) for bone in look.bones]].sum(axis=1) > 0.5


def bottom(look, how, top=None, shoe=None):
    """High shorts, close to the body, with a band at the waist and a bound hem on the thigh. They need neither what is worn over them nor a shoe."""
    body = body_of(look)
    around, low, high = how["around"], how["low"], how["high"]
    waist = body.hip[2] + how["waist"] * (body.waist - body.hip[2])
    seam = waist - how["band"] * body.long
    # Metres down the line from the hip to the knee.
    hem = float((np.array([0, 0, body.fork]) - body.hip * (0, 0, 1)) @ unit(body.knee - body.hip)) + how["leg"] * (body.fork - body.knee[2])
    leg, fork = legs_of(look, body, hem)
    # The fork of the cloth, with room under that of the body. Down to there the cloth is one form, as sports cloth lies.
    crotch = np.array([0.0, body.hip[1] + how["crotch"] * body.reach, body.fork - how["room"] * body.long])
    hips = hips_of(look, body, crotch[2] - 0.12 * body.long, waist + 0.06 * body.long,
                   np.multiply(how["over"], body.long), (seam - how["held"] * how["band"] * body.long, waist))
    cloth, left, right = halves(around, low, high)
    at = cloth.at
    # The line in the middle, front and back: straight down the form, then round to the fork, a quarter of an oval.
    whole, bend, part = hips, np.multiply(how["bend"], body.long), np.radians((0, 30, 60))
    hips, rises = hollowed(whole, crotch, bend, how["square"], abs(body.hip[0])), []
    for turn, tall, power in zip((0.0, np.pi), bend, how["square"]):
        line = whole.at(np.linspace(crotch[2] + tall, seam, high - 2), turn, AIR)
        rises.append(np.concatenate([crotch + np.stack([0 * part, np.sin(part) ** (2 / power) * (line[0, 1] - crotch[1]),
                                                        (1 - np.cos(part) ** (2 / power)) * tall], axis=1), line]) * (0, 1, 1))
    # Rows round the leg, closer together towards the fork: there the cloth turns from the leg to the piece between the legs, and there it bends when they move.
    up = 1 - (1 - np.arange(low + 1) / low) ** how["close"]
    for row in range(low + 1):
        height = -(fork - (body.fork - crotch[2]) - AIR) * up[row]
        meets = leg.angle(crotch[None])[0]
        inside = np.pi / 2 + (meets - np.pi / 2) * eased(up[row])
        ring = even_steps(leg.at(height, inside - np.linspace(0, 2 * np.pi, 240), AIR), around + 1)
        # The legs of a person nearly touch: the cloth of one stays on its own side.
        ring[:, 0] = np.maximum(ring[:, 0], 0.0015)
        at[left[row]] = ring
    at[left[low:, 0]], at[left[low:, around]] = rises
    roof = even_steps(hips.at(seam, np.linspace(0, np.pi, 200), AIR), around + 1)
    roof[0], roof[-1] = rises[0][-1], rises[1][-1]
    at[left[low:]] = coons(at[left[low]], roof, at[left[low:, 0]], at[left[low:, around]])
    # What it lies on: the hips over the fork, and the two legs under it.
    nets = [netted(hips, np.arange(crotch[2], waist + 0.05 * body.long, 0.03 * body.long)), netted(leg, np.linspace(0.6 * leg.heights[0], leg.heights[-1], 12))]
    # The other leg is this one in a mirror, where faces turn the other way.
    points, faces = [nets[0][0], nets[1][0], nets[1][0] * FLIP], [nets[0][1], nets[1][1], nets[1][1][:, ::-1]]
    start = np.cumsum([0] + [len(some) for some in points])
    form = SimpleNamespace(points=np.concatenate(points), triangles=np.concatenate([some + first for some, first in zip(faces, start)]),
                           part=np.zeros(start[-1], np.int64), rounds=hips)
    form.normals = normals_of(form.points, form.triangles)
    bare = SimpleNamespace(points=body.whole.points, triangles=body.whole.triangles[leg_skin(look, body.whole)[body.whole.triangles].all(axis=1)])
    triangle, shares, _ = near(form.points, bare)
    form.weights = (shares[:, :, None] * body.whole.weights[bare.triangles[triangle]]).sum(axis=1)
    look.bottom = form
    edges, free = cloth.edges("left"), np.zeros(len(at), bool)
    free[left[np.searchsorted(up, 0.49):-1]] = True
    free[left[low, [0, around]]] = False
    some, middle = np.flatnonzero(free), np.unique(left[low + 1:-1, [0, around]])
    # Over the fork the form of the hips holds the cloth, under it that of the leg. What lies deep inside of the hips is the floor between the legs: only its
    # edges hold it.
    row, gone = np.zeros(len(at)), np.ones(len(at))
    row[left] = np.arange(len(left))[:, None]
    gone[left[:low + 1]] = up[:, None]
    # On the inside of the leg the rows stay as close together as they were laid; elsewhere that would draw a hard fold across the thigh.
    stay = np.zeros(len(at))
    stay[left[:low]] = how["inner"] * eased((np.abs(np.linspace(-1, 1, around + 1)) - 0.60) / 0.30)
    row, gone, stay = row[some], gone[some], stay[some]
    way = lambda places: np.linalg.norm((places - hips.origin)[:, :2], axis=1)
    wide = whole.far(whole.height(at[some]), whole.angle(at[some]))
    floor = eased((1 - way(at[some]) / wide - 0.22) / 0.20)
    flesh = SimpleNamespace(points=body.whole.points, triangles=bare.triangles, normals=body.whole.normals)
    thigh = SimpleNamespace(points=nets[1][0], triangles=nets[1][1])
    level = at[some, 2].copy()
    for number in range(60):
        at[some] += 0.5 * (cloth.mean(at, edges) - at)[some]
        at[some, 2] += np.where(row > low, 1 - floor, stay) * (level - at[some, 2])
        on_hips = hips.at(hips.height(at[some]), hips.angle(at[some]), AIR)
        # The two forms go over into one another below the fork.
        share = np.clip(1 - (1 - gone) / 0.75, 0, 1)[:, None] * (1 - floor)[:, None]
        on_leg = laid_on(thigh, at[some], AIR)
        pull = 0.7 * np.where(row < low, 1.0, 1 - floor)[:, None]
        at[some] += pull * (share * on_hips + (1 - share) * on_leg - at[some])
        if number % 5 == 4:
            at[some] = off_skin(flesh, at[some], AIR)
        # Nowhere does it stand out before the form of the hips: in front it is one flat piece from thigh to thigh, down to where it goes in between them.
        far, most = way(at[some]), np.where(row > low, *(one.far(one.height(at[some]), one.angle(at[some])) for one in (hips, whole))) + AIR
        at[some, :2] = hips.origin[:2] + (at[some, :2] - hips.origin[:2]) * np.minimum(1, most / far)[:, None]
        at[some, 0] = np.maximum(at[some, 0], 0.0015)
        # The seam in the middle goes with the cloth on both sides of it, and stays in the middle.
        at[middle, 0] = 0
    at[right] = at[left[:, ::-1]] * FLIP
    m = SimpleNamespace(left=left, right=right, low=low, crotch=crotch, waist=waist, short=True, measures=body, form=form, folds=[])
    way = unit(body.hip - body.knee)
    rise = np.concatenate([np.repeat(way[None], low, axis=0), np.repeat(UP[None], high + 1, axis=0)])
    for name, side in (("left", 1), ("right", -1)):
        flattened(cloth, (name,), {name: np.repeat((rise * (side, 1, 1))[:, None], around + 1, axis=1)}, cloth.pieces[name].grid[0], {name: around // 2})
    ring = np.concatenate([left[-1], right[-1][1:]])
    edged(cloth, "band", ring, hips.at(waist, hips.angle(at[ring[:-1]])), form, BROAD)
    for name, side in (("left", 1), ("right", -1)):
        ring = cloth.pieces[name].grid[0][::-1]
        end = leg.at(how["bound"], leg.angle(cloth.at[ring[:-1]] * (side, 1, 1))) * (side, 1, 1)
        edged(cloth, f"band {name}", ring, end, form)
    finished(cloth, m, how, ("band", "band left", "band right"))
    # What `toon_legs.skin_inside` asks: from where up the skin of the legs is in here, on its side of the leg, for a hem square to a leg that leans is not
    # level; and how far under the upper edge that of the hips.
    skin = look.skin.points * np.where(look.skin.points[:, :1] < 0, FLIP, 1)
    m.trunk, m.hem_low, m.under_edge = hips, leg.at(how["bound"], leg.angle(skin))[:, 2], lambda points: waist - points[:, 2]
    bow(cloth, m, how)
    return cloth, m


def bow(cloth, m, how, thick=0.0020):
    """The drawstring, tied in front on the band: a knot, two loops and two short ends. As big as a bow is, on whom it may be."""
    band = cloth.pieces["band"].grid
    front = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("left", "right", "band"))
    front.normals = normals_of(front.points, front.triangles)
    line = cloth.at[np.concatenate([m.left[m.low + 2:, 0], band[1:-1, 0]])]
    middle = 0.5 * (cloth.at[band[0, 0], 2] + m.waist)
    turn, share = 2 * np.pi * np.linspace(0.04, 0.96, 10), np.linspace(0, 1, 6)
    loop = lambda side, long, wide, down: (side * (0.003 + 0.5 * long * (1 - np.cos(turn)) * np.cos(down) + wide * np.sin(turn) * np.sin(down)),
                                           -0.5 * long * (1 - np.cos(turn)) * np.sin(down) + wide * np.sin(turn) * np.cos(down))
    ends = lambda side, long, out: (side * (0.002 + out * share ** 0.7), -0.002 - long * share)
    knot = (np.linspace(-0.0032, 0.0032, 4), np.zeros(4))
    for name, (x, z), size, lift in (
            ("cord end one", ends(-1, 0.046, 0.012), 1.0, 0.0), ("cord end two", ends(1, 0.040, 0.014), 1.0, 0.0),
            ("cord loop one", loop(-1, 0.027, 0.0070, 0.50), 1.0, 0.0), ("cord loop two", loop(1, 0.028, 0.0070, 0.42), 1.0, 0.0),
            ("cord knot", knot, np.array([1.3, 2.0, 2.0, 1.3]), 0.0018)):
        flat = np.stack([x, np.interp(middle + z, line[:, 2], line[:, 1]) - 0.004, middle + z], axis=1)
        on, up = (laid_on(front, flat, off) for off in (0.0, 1.0))
        away = unit(up - on)
        tube(cloth, name, on + (thick + lift + 0.0002) * away, away, thick * size, sides=4)
        # Of the colour of the bindings, if nobody says.
        cloth.plain[name] = "cord" if "cord" in how.get("colours", ()) else None


# How the shorts are cut: `around` a leg, `low` rows on it and `high` ones over the fork; `close`, how much closer together the rows on the leg lie towards the
# fork (1 evenly), and `inner`, how firmly they stay so on the inside of the leg (0..1). `waist`, how far up from the hips to the narrowest of the waist they go
# (0..1), just under the navel; `band`, how broad the band is (of `long`), and `held`, from how far under it on the cloth goes over into the small of the back
# (of `band`); `leg`, how far down from the fork to the knee; `crotch`, how far behind the hip the fork is (of `reach`); `room`, how far under the fork of the
# body that of the cloth is, and `bend`, from how high over the fork on the front goes in between the legs and the back does (of `long`), and how `square` it
# goes round there; `over`, how long the hollows are in front and behind the cloth goes straight over from top to bottom (of `long`). `rounds`: see `finished`.
# `waist_in` is what `toon_clothes` asks of all shorts, how far up under the top they go: these do not.
SWIM_SHORTS = dict(repeat=0.030, around=18, low=6, high=8, close=1.7, inner=1.0, held=0.3, waist=0.60, band=0.070, leg=0.25,
                   bound=0.013, crotch=0.10, room=0.03, bend=(0.13, 0.17), square=(2.0, 2.6), over=(0.35, 0.12), rounds=3, waist_in=-9.0)


# ---- paint

def edge_of(colours, pattern):
    """The colour of the bindings: the one that is told, or the darkest of a pattern, or a darker tone of a plain cloth."""
    if "edge" in colours:
        return np.array(colours["edge"], np.float32) / 255
    if pattern == "plain":
        return 0.72 * np.array(colours["cloth"], np.float32) / 255
    return np.array(min((colours[word] for word in ("cloth", *toon_patterns.PATTERNS[pattern].colours)),
                        key=lambda one: np.dot(one, (0.30, 0.59, 0.11))), np.float32) / 255


def paint_swim(sheet, cloth, m, how, colours, pattern="plain"):
    """Matt cloth, its bindings and bands of another colour, with one row of stitches beside their seam and the broad ones finely ribbed. No seam is drawn on
    the cloth itself. A pattern lies level on who stands, and runs on over the seam of the shorts in the middle in front."""
    ground, edge = np.array(colours["cloth"], np.float32) / 255, edge_of(colours, pattern)
    weave = None if pattern == "plain" else woven(pattern, colours, how, sheet.scale)
    # In front the edges of the two legs lean on the map, as the cloth lies on the belly: across, the pattern starts at them; up, it goes half way between them.
    seams = {name: cloth.pieces[name].uv[m.low + 2:, side] for name, side in (("left", 0), ("right", -1)) if name in cloth.pieces}
    level = sum(seam[:, 1] for seam in seams.values()) / 2
    for name in ("front", "back", "left", "right"):
        if name not in cloth.pieces:
            continue
        part = sheet.part(name)
        sheet.colour[part.box] = ground
        if weave:
            u, v = part.u, part.v + lifted(sheet, part)
            if name in seams:
                across, up = seams[name].T
                u, v = u - np.interp(part.v, up, across), v + np.interp(part.v, up, level - up)
            sheet.colour[part.box] = weave(u, v)
    # What has no place of its own on the map, the lips of the bindings and the string, shares a square.
    x, y = sheet.plain[None]
    sheet.colour[y - EDGE_PX:y + 20, x - EDGE_PX:x + 20] = edge
    for name in cloth.pieces:
        if name.split(" ")[0] != "band":
            continue
        part = sheet.part(name)
        sheet.colour[part.box] = edge
        stitched(sheet, part, part.v - cloth.pieces[name].uv[0, 0, 1], part.u, 0.0035, 0.80 * edge)
        if np.ptp(cloth.pieces[name].uv[:, 0, 1]) > 0.03:
            ribs = eased(np.minimum(part.v - 0.008, part.v.max() - 0.006 - part.v) / 0.003)
            sheet.bump[part.box] += (0.00020 * np.cos(2 * np.pi * part.v / 0.0036) * ribs).astype(np.float32)


# ---- the words

def cloths(*may):
    """What such a garment may be made of; `may` are the colours one may name besides."""
    made = {"plain": SimpleNamespace(paint=paint_swim, colours=(), may=may, rough=0.90, hollow=0.13)}
    for word, about in toon_patterns.PATTERNS.items():
        more = may + ("other",) if word == "stripes" else may
        made[word] = SimpleNamespace(paint=functools.partial(paint_swim, pattern=word), colours=about.colours, may=more, rough=0.90, hollow=0.16)
    return made


# Every garment by its word, as in `toon_tops` and `toon_legs`.
TOPS = {"swim": SimpleNamespace(how={"female": SWIM_TOP}, cut=top, colours=("cloth",), patterns=cloths("edge"))}
BOTTOMS = {"swim": SimpleNamespace(how={"female": SWIM_SHORTS}, cut=bottom, colours=("cloth",), patterns=cloths("edge", "cord"))}
