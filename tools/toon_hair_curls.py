"""
    License information: data/licenses/makehuman_license.txt

    Hair of big sculpted curls that stands round the head by itself, for the pilot (`toon_pilot`, by `toon_hair`): an afro, close curls.
    It is grown on the head as it stands in the scene and takes nothing from the hair the character came with, some of which is not ours to
    build on: that goes with its materials and images.

    How it is built:
      - The skull, the edge of the hair and what is worn over it are those of the short hair (`toon_hair_short`: `Head`, `Hat`).
      - `round_mass` is the outside of the hair: as high everywhere as the cut says, and down to the skin in a round edge.
      - `toon_hair_short.cap` closes the scalp, dark, and `fill` lays broad bent locks close over that, so that what one sees between two
        curls is hair and never skin.
      - Each curl (`coil`) is one broad lock wound round the way out of the head: a turn or so, wide enough to be read from afar. They
        lie where there is room for one, each of its own size and hand and leaning its own way, or they would look like a pattern. A band
        pressed into the hair hides the ones under it.
      - Triangles that lie under other curls are left out (`toon_hair_short.seen`). What still shows has to be fewer than a head may have:
        over that the limit takes some of what a player sees, and the outline goes to splinters (`short_of`).

    The numbers of a cut are in PEOPLE, one entry a person; lengths there count in the distance between the eyes, so that a head made
    bigger gets hair made bigger. Only numpy above `apply`: the shape can be tested without Blender.
"""
import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_hair_base as base  # noqa: E402
import toon_hair_short as short  # noqa: E402

# How wide a curl is along its length: it comes out of the mass broad and ends in a round tip.
COIL = ((0, 0.55), (0.10, 0.82), (0.30, 1.0), (0.62, 0.95), (0.80, 0.80), (0.91, 0.58), (0.97, 0.34), (1.0, 0.04))
PEOPLE = {
    # A round afro, with a band tied round it.
    "dona-marta": {
        "seed": 3,
        # A band is pressed into the hair as far back as this (from the front of the ear, 0 none): behind that the curls cover its ends.
        "band_to": 0.35,
        # The edge of the hair, as in the short cuts: how far above the brows, and how much further back at the temples; and how long it is
        # before the ears, as a share of a man's sideburn. All of the edge lies under the band: no skin shows over it, and where the band
        # stands off the head one looks under it at hair.
        "forehead": 0.36, "temples": 0.12, "sideburn": 0.35,
        # How high the hair stands over the skull on top, at the back, at the sides and at the nape, and how far from its edge it is that high.
        "top": 0.60, "back": 0.62, "side": 0.54, "nape": 0.34, "edge": 0.42,
        # A curl: from its middle to the middle of its band, half as wide as the band is, how far apart two of them are, and of what sizes.
        "coil": (0.225, 0.157, 0.425), "sizes": (0.80, 1.20),
        # How many turns it makes (least, most), how much of its breadth is gone at the inner end, how far that stands up (shares of the
        # breadth of its band), and how far it leans off the way out of the head.
        "turns": (0.95, 1.35), "shrink": (0.55, 0.85), "rise": (0.0, 0.8), "lean": 0.55,
        # The locks under the curls: half as wide, how long, how far apart, and how far they turn (degrees, least and most).
        "fill": (0.170, 0.95, 0.40), "bend": (120, 230),
        "palette": short.DARK, "tones": (0.80, 0.86, 0.92, 0.97, 1.02, 1.07), "roughness": 0.72, "bump": 0.45, "contrast": 0.8,
    },
    # Short all over, close to the head.
    "claudia": {
        "seed": 14, "forehead": 0.62, "temples": 0.06, "sideburn": 0.35, "top": 0.25, "back": 0.24, "side": 0.18, "nape": 0.12, "edge": 0.32,
        "coil": (0.200, 0.145, 0.360), "sizes": (0.80, 1.20), "turns": (0.95, 1.35), "shrink": (0.60, 0.88), "rise": (0.0, 0.5), "lean": 0.40, "fill": (0.170, 0.95, 0.40), "bend": (120, 230),
        "palette": short.BLACK, "tones": (0.86, 0.92, 0.98, 1.04, 1.10, 1.14), "roughness": 0.72, "bump": 0.45, "contrast": 0.8,
    },
}


def head_of(points, faces, eyes, brow, style):
    """The head as the short hair measures it, the edge of the hair where this style has it."""
    head = short.Head(np.asarray(points, float), np.asarray(faces), eyes, brow, {**short.CUT, **{name: style[name] for name in ("seed", "forehead", "temples")}})
    return trimmed(head, style["sideburn"]) if "sideburn" in style else head


def trimmed(head, share):
    """The same head with the hair before the ears cut to a `share` of its length: the sideburns of the short cuts are those of a man."""
    u, (_, y, z) = head.unit, head.edge.T
    ahead, ear = head.ear_front - 0.33 * u, head.ear_front + 0.02 * u
    level = np.interp(y, (ahead, ear), (head.brow + 0.05 * u, head.ear_top - 0.06 * u))
    for index in np.flatnonzero((y > ahead) & (y < ear) & (z < level)):
        head.edge[index] = head.beside(y[index], level[index] - share * (level[index] - z[index]), np.sign(head.line[index, 0]))
    return redrawn(head, head.skull.disc(head.edge))


def redrawn(head, line):
    """The same head with another edge of the hair (places on the disc of its skull)."""
    head.line = short.even(line, head.skull, len(line))
    head.edge = head.skull.at(head.line)
    head.far = head.up = head._far(head.skull.places(), head.edge)
    return head


def behind(head, hat, over):
    """The head with the edge of its hair behind what is worn over it, `over` metres above the lower rim of that or as far as its middle,
    wherever that passes above the edge: there is no room for a curl between a band and an ear, and the dark hair under the curls, seen by
    itself, looks like a piece cut out of black paper."""
    # Up the skin from a little below the edge, where the rim is if the edge is behind the band already.
    steps, count = np.linspace(-0.12, 0.50, 249), np.arange(249)
    here = int(np.argmin(np.abs(steps)))
    tries = head.line[:, None] * (1 - steps)[:, None]
    high, hidden = head.skull.at(tries)[..., 2], np.isfinite(hat.inside(tries))
    # Near its ends a band leaves single places of the grid free.
    for gap in (1, 2, 4):
        hidden |= np.roll(hidden, gap, axis=1) & np.roll(hidden, -gap, axis=1)
    rim = np.where(hidden.any(axis=1), hidden.argmax(axis=1), here)[:, None]
    behind_it = hidden & (count >= rim) & (np.cumsum(~hidden & (count > rim), axis=1) == 0)
    low = np.take_along_axis(high, rim, axis=1)
    wide = np.where(behind_it, high - low, 0).max(axis=1, keepdims=True)
    fits = behind_it & (high <= low + np.minimum(over, wide / 2))
    last = np.maximum(np.where(fits.any(axis=1), len(steps) - 1 - fits[:, ::-1].argmax(axis=1), here), here)
    line = np.take_along_axis(tries, last[:, None, None], axis=1)[:, 0]
    # Round where it leaves the band again: a corner would hang out under it.
    mean = lambda values: np.convolve(np.concatenate([values[-4:], values, values[:4]]), np.full(9, 1 / 9), "valid")
    share = mean((last > here).astype(float))[:, None]
    return redrawn(copy.copy(head), line + share * (np.stack([mean(line[:, 0]), mean(line[:, 1])], axis=1) - line))


def round_mass(head, style):
    """The outside of the hair, as a skull: so high over the skin as the cut has it on top, behind, at the sides and at the nape, one
    going over into the other, and at the edge of the hair down to the skin as the side of a ball goes."""
    places = head.skull.places()
    fall, turn = np.linalg.norm(places, axis=-1), np.arctan2(np.abs(places[..., 0]), -places[..., 1])
    behind, low = short.ramp(-np.cos(turn), -0.2, 0.9), short.ramp(fall, 0.45, 1.5)
    around = style["side"] + (style["back"] - style["side"]) * behind
    around = around + (style["nape"] - around) * behind * short.ramp(fall, 1.55, 2.15)
    high = style["top"] + (around - style["top"]) * low
    edge = 1 - np.clip(head.far / (style["edge"] * head.unit), 0, 1)
    return head.skull.raised(head.unit * high * np.sqrt(np.clip(1 - edge ** 2, 0, 1)))


def fill(head, ground, style, free):
    """The locks that lie under the curls, bent now to one side and now to the other: each as `toon_hair_short.broad` takes it, with its
    guide. `free`: at which places on the disc one may begin."""
    u = head.unit
    wide, long, apart = (value * u for value in style["fill"])
    spots = short.scatter(head, ground, apart, free)
    dice = short.Dice(style, 5, len(spots))
    hand, size = np.sign(dice.draw(-1, 1)), dice.draw(0.85, 1.2)
    turns = hand[:, None] * np.radians(dice.draw(*style["bend"]))[:, None] * short.STEPS[None] ** 1.3
    guides, _ = short.ways(head, ground, spots, dice.draw(0, 2 * np.pi), long * size, turns, np.full(len(spots), 0.10 * u), np.full(len(spots), 0.3))
    for number, random in enumerate(dice.own):
        yield SimpleNamespace(kind="fill", lift=u * (-0.16 + 0.10 * short.ramp(short.STEPS, 0, 0.3) + 0.08 * short.STEPS), wide=wide * size[number], thick=0.62 * wide * size[number], points=1, parts=(0.35, 0.75), own=0.95, deep=(0.0, 0.25),
                              roll=hand[number] * 10, twist=hand[number] * random.uniform(4, 14), at=short.rings_at(turns[number], 10), across=4, widths=short.CURL, tone=int(random.integers(0, 3)), flip=bool(random.integers(2))), guides[:, number]


def coil(place, out, heading, one):
    """The way of a curl (n x 3) round `out` from the point `place`, beginning at `heading` (both ways in space), and the way its band
    faces at each point: out of the head and out of the ring at once, as the back of a snail does. `one`: `ring` the radius, `turns`,
    `hand` (1 or -1), `shrink` how much of the radius is gone at the inner end, `rise` metres that end stands up, `sink` metres the outer
    end starts lower."""
    x = np.linspace(0, 1, 40)
    first = base.unit(heading - out * (heading * out).sum())
    second = np.cross(out, first)
    turn = 2 * np.pi * one.turns * x * one.hand
    ring = one.ring * (1 - one.shrink * x ** 1.35)
    away = np.cos(turn)[:, None] * first + np.sin(turn)[:, None] * second
    high = one.rise * base.smooth_step(x, 0.30, 1.0) - one.sink * (1 - base.smooth_step(x, 0.0, 0.34))
    path = place + away * ring[:, None] + out * high[:, None]
    return path, base.unit(0.80 * out + (0.60 - 0.35 * x)[:, None] * away)


def coils(head, ground, style, free):
    """The curls: where there is room for one on the outside of the hair, of the places that are `free`."""
    u = head.unit
    ring, wide, apart = (value * u for value in style["coil"])

    def room(spots):
        """Not before the ear, where there is room for no more than a sideburn."""
        _, back, high = head.skull.at(spots).T
        return ~((back < head.ear_back) & (high < head.ear_top + 0.10 * u)) & free(spots)

    spots = short.scatter(head, ground, apart, room)
    near = head.within(spots)
    for number, (place, out) in enumerate(zip(ground.at(spots), ground.normal(spots))):
        random = np.random.default_rng((style["seed"], 7, number))
        # Smaller toward the edge of the hair, where there is no room to stand up.
        size = random.uniform(*style["sizes"]) * (0.62 + 0.38 * short.ramp(near[number], 0.05 * u, 0.45 * u))
        lean = base.unit(out + style["lean"] * random.normal(size=3) * 0.6)
        one = SimpleNamespace(kind="curl", turns=random.uniform(*style["turns"]), hand=random.choice((-1, 1)), shrink=random.uniform(*style["shrink"]), tone=int(random.integers(1, len(style["tones"]))), flip=bool(random.integers(2)), phase=random.random())
        rise, heading = random.uniform(*style["rise"]), random.normal(size=3)
        for _ in range(5):
            one.ring, one.wide, one.rise, one.sink = ring * size, wide * size, rise * 2 * wide * size, 1.1 * wide * size
            path, facing = coil(place - 0.35 * one.wide * out, lean, heading, one)
            aside = one.wide * base.unit(np.cross(np.gradient(path, axis=0), facing))
            # Beside an ear a curl is smaller, and there is none where it would still hang over it.
            if not head.on_ear(np.concatenate([path - aside, path + aside])).any():
                yield one, (path, facing)
                break
            size *= 0.85


def pressed_by(head, hat, back_to=None):
    """What is worn over the hair (points, triangles), as `toon_hair_short.Hat` (None if nothing is there), and a function that keeps points
    under it but over the skin. Of a band only what lies before `back_to` (a depth, y) presses: its ends go under the hair."""
    if hat:
        points, faces = np.asarray(hat[0], float), np.asarray(hat[1])
        faces = faces if back_to is None else faces[points[faces][:, :, 1].max(axis=1) < back_to]
        hat = short.Hat(head.skull, points, faces) if len(faces) else None
    return hat, lambda some: head.skull.clear(hat.under(some, 0.05 * head.unit), 0.03 * head.unit) if hat else some


def held(points, faces):
    """How much a closed piece holds: less than nothing where its faces look inwards."""
    corners = points[[(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)]] - points.mean(axis=0)
    return np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6


def grow(points, faces, eyes, brow, style, hat=None):
    """The hair of a head, as `toon_hair_short.grow` gives it and from the same: the skin (points in metres, triangles), the point
    between the eyes and how far apart they are, the height of the brows, and the points and triangles of what is worn over the hair."""
    head = head_of(points, faces, eyes, brow, style)
    hat, pressed = pressed_by(head, hat, head.ear_front + style["band_to"] * head.unit if "band_to" in style else None)
    # The hair stands as high as without a band and its curls lie where they did: only what lies under them ends behind the band.
    edge = behind(head, hat, 0.18 * head.unit) if hat and "band_to" in style else head
    ground, mass = round_mass(head, style), base.Mass(np.ones(len(style["tones"])))

    def under_the_band(some):
        """Which points of the hair under the curls one would see come out below the band: beyond the edge, and not well behind the band."""
        spots = head.skull.disc(some)
        lower = spots * (1 + 0.10 / np.linalg.norm(spots, axis=1))[:, None]
        return (edge.within(spots) < 0) & ~np.isfinite(hat.inside(lower))

    begins = lambda some: ~np.isfinite(hat.inside(some)) & (edge.within(some) > 0) if hat else np.ones(len(some), bool)
    # Where the edge was moved the cover rises from it steeply: from the front one would look in between the head and the curls at a gentle rim.
    low = np.minimum(ground.away, round_mass(edge, {**style, "edge": 0.4 * style["edge"]}).away)
    cover = short.cap(edge, head.skull.raised(0.80 * (low - head.skull.away)))
    mass.add((pressed(cover[0]), *cover[1:]), dark=True)
    locks, free = [], lambda some: head.skull.clear(some, 0.012 * head.unit)
    for one, guide in fill(head, ground, style, begins):
        locks.append(one)
        for loose, *rest in short.broad(ground, guide, one, np.random.default_rng((style["seed"], 8, len(locks)))):
            spots = free(pressed(loose))
            # A lock that lies half under a band is pressed into folds there, and its rags stand out over the edge of the band, or it comes
            # out under it: the cover is enough.
            if held(spots, rest[0]) > 0.25 * held(loose, rest[0]) and not head.on_ear(spots[:-4]).any() and not (edge is not head and under_the_band(spots).any()):
                mass.add((spots, *rest), one.tone, flip=one.flip, tag=len(locks))
    for one, (path, facing) in coils(head, ground, style, begins):
        locks.append(one)
        spots, *rest = base.lock(path, facing, one.wide, 0.80 * one.wide, stations=15, across=5, under=1, grooves=2, deep=(0.10, 0.34), phase=one.phase, widths=COIL)
        mass.add((free(spots), *rest), one.tone, flip=one.flip, tag=len(locks))
    whole = mass.made()
    return SimpleNamespace(made=short.seen(whole, len(cover[1]), 0.042 * head.unit, head.solid), whole=whole, locks=locks, head=head, edge=edge, ground=ground)


def short_of(made):
    """Whether the limit of a head may have taken triangles that show: only a hair that has room left surely lost none. (`short.seen` counts
    up to the limit first and leaves out what hardly shows after that, so a hair that was cut ends a little below it.)"""
    return made.triangles > 0.98 * short.TRIANGLES_MOST


def maps(style, size=1024):
    """The colour and the normal map of a style, as `base.strand_maps` gives them."""
    return base.strand_maps(style["palette"], style["tones"], size=size, seed=style["seed"], contrast=style["contrast"], bump=style["bump"])


# ---- in the scene

def carried(scene, head, points):
    """The bones that carry each point of the hair, {bone: shares}: those of the skin it stands over, seen from the middle of the skull. The
    nearest skin would not do: what hangs beside the neck is of the head and not of the shoulder it comes near to."""
    from mathutils.bvhtree import BVHTree

    skin, sides = scene.points(scene.body), scene.triangles(scene.body)[0]
    tree = BVHTree.FromPolygons(skin.tolist(), sides.tolist())
    below = [tree.find_nearest(point) for point in head.skull.at(head.skull.disc(points)).tolist()]
    corners = sides[[number for _, _, number, _ in below]]
    return short.carried(scene.body, corners, short.between(np.array([place for place, _, _, _ in below]), skin[corners]))


def put_on(scene, kind, style, hair, weights, pictures):
    """Takes the old hair off the character with all it is made of and gives it the new one: `kind` is the name of the style, `hair` as
    `grow` gives it, `pictures` the colour and the normal map."""
    from toon_hair_locks import take_off

    take_off(scene, scene.hair)
    made = hair.made
    if short_of(made):
        scene.say(f"{kind}: more triangles show than a head may have, and some of them are missing now: fewer or plainer locks")
    obj = scene.add_mesh(f"Acc_Hair_{kind.capitalize()}", made.points, made.faces, made.uv, scene.material(f"Hair_{kind.capitalize()}", roughness=style["roughness"], two_sided=False), weights)
    scene.write_map(obj, pictures[0], name=f"hair-{kind}-colour")
    scene.write_map(obj, pictures[1], "Normal", name=f"hair-{kind}-normal")
    return obj


def asked(scene):
    """What `grow` is given of a character: the points and triangles of the skin, the eyes and the brows; and what is worn on the hair, a
    hat or a band round it, as one mesh (points, triangles). Glasses pushed up press nothing down. None if nothing is worn there."""
    at, brow = scene.marks(), scene.points(scene.brows)[:, 2].max()
    worn = [(scene.points(obj), scene.triangles(obj)[0]) for obj in scene.worn if "glass" not in obj.name.lower()]
    worn = [(points, faces) for points, faces in worn if points[:, 2].max() > brow + 0.5 * at.unit]
    starts = np.cumsum([0] + [len(points) for points, _ in worn])
    hat = (np.concatenate([points for points, _ in worn]), np.concatenate([faces + start for (_, faces), start in zip(worn, starts)])) if worn else None
    return (scene.points(scene.body), scene.triangles(scene.body)[0], (at.middle, at.unit), brow), hat


def apply(scene):
    start, style = time.time(), PEOPLE[scene.name]
    body, hat = asked(scene)
    hair = grow(*body, style, hat)
    weights = carried(scene, hair.head, hair.made.points)
    put_on(scene, "curls", style, hair, weights, maps(style))
    scene.say("curls:", len(hair.locks), "locks,", hair.made.triangles, "triangles; moves with", ", ".join(weights), f"({time.time() - start:.1f} s)")
