"""
    License information: data/licenses/makehuman_license.txt

    Hair drawn back from the face into a small bun, for the pilot (`toon_pilot`, by `toon_hair`). It is grown on the head as it stands in
    the scene and takes nothing from the hair the character came with, some of which is not ours to build on: that goes with its materials
    and images.

    How it is built:
      - The skull, the edge of the hair and the dark cover that closes the scalp are those of the short hair (`toon_hair_short`), the round
        outside of the hair is that of the curls (`toon_hair_curls.round_mass`).
      - `rows` are broad smooth locks side by side from the edge of the hair to the bun, each as wide as the room between its neighbours
        leaves it, one edge of each under the next, and a second layer that fills what is open between the round ends of the first.
      - The bun is a ball of a few broad locks wound round it from the head outwards (`wound`), one end under the next.
      - Triangles nobody can see are left out (`toon_hair_short.seen`).

    The numbers of a person are in PEOPLE; lengths there count in the distance between the eyes, so that a head made bigger gets hair made
    bigger. Only numpy above `apply`: the shape can be tested without Blender.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_hair_base as base  # noqa: E402
import toon_hair_curls as curls  # noqa: E402
import toon_hair_short as short  # noqa: E402
from toon_hair_base import unit  # noqa: E402
from toon_hair_short import STEPS, ramp  # noqa: E402

# How wide a lock of the bun is along its length: it comes from under one and goes under another.
WOUND = ((0, 0.45), (0.15, 0.80), (0.40, 1.0), (0.70, 0.92), (0.90, 0.60), (1.0, 0.30))
PEOPLE = {
    "seu-ze": {
        "seed": 4,
        # The edge of the hair, as in the short cuts: how far above the brows, and how much further back at the temples.
        "forehead": 0.74, "temples": 0.17,
        # How high the hair stands over the skull on top, at the back, at the sides and at the nape, and how far from its edge it is that high.
        "top": 0.27, "back": 0.22, "side": 0.13, "nape": 0.08, "edge": 0.40,
        # The bun: how far behind the top of the head (radians), its radius, how far its middle is over the hair, how flat it is; how many
        # locks are wound round it and how far (degrees).
        "bun": (1.80, 0.37, 0.20, 0.85), "wound": (6, 200),
        # The locks from the edge to the bun: how many, how much wider than the room they have, how thick. And how far to one side the hair
        # of the forehead goes on its way back.
        "rows": (20, 1.20, 0.36), "sweep": 0.0,
        "palette": short.shades((0.215, 0.160, 0.128), (0.455, 0.345, 0.275)), "tones": (0.84, 0.92, 1.0, 1.08), "roughness": 0.68, "bump": 0.5, "contrast": 0.85,
    },
    "surfista": {
        "seed": 3,
        "forehead": 0.68, "temples": 0.12,
        "top": 0.33, "back": 0.26, "side": 0.17, "nape": 0.10, "edge": 0.40,
        "bun": (1.34, 0.43, 0.24, 0.88), "wound": (6, 230),
        "rows": (18, 1.20, 0.40), "sweep": 0.35,
        "palette": short.shades((0.470, 0.340, 0.205), (0.850, 0.680, 0.450)), "tones": (0.74, 0.86, 0.98, 1.08, 1.18), "roughness": 0.66, "bump": 0.5, "contrast": 0.9,
    },
    # A woman's bun, bigger and lower.
    "helena": {
        "seed": 11, "forehead": 0.76, "temples": 0.10, "sideburn": 0.35, "top": 0.30, "back": 0.26, "side": 0.17, "nape": 0.10, "edge": 0.40,
        "bun": (1.72, 0.66, 0.30, 0.78), "wound": (7, 220), "rows": (20, 1.20, 0.38), "sweep": 0.0,
        "palette": short.shades((0.450, 0.355, 0.262), (0.825, 0.682, 0.522)), "tones": (0.80, 0.90, 1.0, 1.10), "roughness": 0.68, "bump": 0.5, "contrast": 0.85,
    },
}


def paths(head, style, start):
    """The ways from places at the edge of the hair to the bun, on the disc (n x steps x 2): they leave the edge square to it, those of the
    forehead `sweep` to one side, go over the ears and not across them, and come together under the bun."""
    knot = np.array([0.0, style["bun"][0]])
    goal = knot + unit(start - knot) * 0.10
    long = np.linalg.norm(goal - start, axis=1, keepdims=True)
    ahead = start + (0.70 * unit(-start) + 0.30 * unit(goal - start)) * 0.36 * long
    ahead[:, 0] += style["sweep"] * ramp(-start[:, 1], 0.2, 1.0)
    x = STEPS[None, :, None]
    for _ in range(14):
        flat = (1 - x) ** 2 * start[:, None] + 2 * x * (1 - x) * ahead[:, None] + x * x * goal[:, None]
        # Nearer to the top of the head, the middle of the disc, until the way is clear. Its root may lie close over the ear.
        crossing = head.on_ear(head.skull.at(flat[:, 5:])).any(axis=1)
        if not crossing.any():
            break
        ahead[crossing] *= 0.88
    return flat


def rows(head, ground, style):
    """The locks from the edge of the hair all round to the bun, as `toon_hair_short.broad` takes them, each with its guide."""
    u, (count, wider, thick) = head.unit, style["rows"]
    closed = np.concatenate([head.line, head.line[:1]])
    for layer in (0, 1):
        # Two layers: between two locks of the upper one, whose ends are round, one of the lower comes out.
        dice = short.Dice(style, 1 + 10 * layer, count)
        pick = (np.arange(count) + 0.5 * layer + dice.draw(-0.14, 0.14)) % count * len(head.line) / count
        start = np.stack([np.interp(pick, np.arange(len(closed)), closed[:, k]) for k in (0, 1)], axis=1)
        # A little beyond the edge, but not out of an ear: beside one the edge runs close over it.
        start = start + unit(start) * 0.012
        for _ in range(12):
            touching = head.on_ear(head.skull.at(start))
            start[touching] -= unit(start[touching]) * 0.02
        flat = paths(head, style, start)
        points, out = ground.at(flat), ground.normal(flat)
        room = np.linalg.norm(np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0), axis=2) / 4
        for number, random in enumerate(dice.own):
            half = wider * np.maximum(room[number], 0.05 * u) * np.interp(STEPS, (0, 0.02, 0.06, 0.14), (0.36, 0.66, 0.90, 1.0))
            half = np.minimum(half, short.room_by_the_ears(head, points[number]))
            wide = half.max()
            lift = u * (random.uniform(-0.03, 0.0) - 0.11 * (1 - layer) - 0.07 * (1 - ramp(STEPS, 0, 0.07)))
            one = SimpleNamespace(kind="row", wide=wide, widths=tuple(zip(STEPS[::2], half[::2] / wide)), thick=thick * wide, lift=lift, points=1, parts=(2.0, 3.0), own=1.0, deep=(0.05, 0.22), roll=random.uniform(4, 8), twist=0.0,
                                  at=np.concatenate([[0, 0.02, 0.06], np.linspace(0.14, 1, 11)]), across=5, tone=int(random.integers(len(style["tones"]))))
            yield one, np.stack([points[number], np.gradient(points[number], axis=0), out[number]])


def knot(head, ground, style):
    """The ball of the bun: its middle, the way it stands out of the head, two ways across that, its radius and how flat it is."""
    behind, radius, over, flat = style["bun"]
    spot = np.array([[0.0, behind]])
    way = unit(ground.normal(spot)[0] * (0, 1, 1))
    side = np.array([1.0, 0, 0])
    return SimpleNamespace(middle=ground.at(spot)[0] + way * over * head.unit, way=way, side=side, other=np.cross(way, side), radius=radius * head.unit, flat=flat)


def ball(it, share=0.86, columns=14, rings=7):
    """The dark inside of the bun."""
    turn, fall = np.meshgrid(np.arange(columns) * 2 * np.pi / columns, np.linspace(0, np.pi, rings + 2)[1:-1])
    points = np.stack([np.sin(fall) * np.cos(turn), np.sin(fall) * np.sin(turn), np.cos(fall)], axis=-1).reshape(-1, 3)
    points = np.concatenate([points, [(0, 0, 1.0), (0, 0, -1.0)]])
    points = it.middle + share * it.radius * (points[:, :1] * it.side + points[:, 1:2] * it.other + it.flat * points[:, 2:] * it.way)
    faces = [(row * columns + k, (row + 1) * columns + k, (row + 1) * columns + (k + 1) % columns, row * columns + (k + 1) % columns) for row in range(rings - 1) for k in range(columns)]
    faces += [(len(points) - 2, k, (k + 1) % columns) for k in range(columns)]
    faces += [(len(points) - 1, (rings - 1) * columns + (k + 1) % columns, (rings - 1) * columns + k) for k in range(columns)]
    return points, faces, [((0.4, 0.5), (0.6, 0.5), (0.6, 0.4), (0.4, 0.4))[:len(face)] for face in faces], [True] * len(faces)


def wound(it, style):
    """The locks of the bun, as `base.lock` gives them: from beside the head round the ball to the middle of its outside."""
    count, turn = style["wound"]
    x = np.linspace(0, 1, 40)
    for number, random in enumerate(short.Dice(style, 3, count).own):
        round_it = 2 * np.pi * (number + random.uniform(-0.12, 0.12)) / count + np.radians(turn * random.uniform(0.9, 1.1)) * x ** 1.15
        up = np.radians(-58 + 138 * x ** 0.95)
        away = (np.cos(round_it)[:, None] * it.side + np.sin(round_it)[:, None] * it.other) * np.cos(up)[:, None] + it.way * np.sin(up)[:, None]
        size = random.uniform(0.94, 1.05)
        path = it.middle + it.radius * size * (away + (it.flat - 1) * it.way * np.sin(up)[:, None])
        yield base.lock(path, away, 0.58 * it.radius, 0.30 * it.radius, stations=13, across=6, under=1, roll=-9, grooves=2, deep=(0.10, 0.26), phase=random.random(), widths=WOUND)


def grow(points, faces, eyes, brow, style, hat=None):
    """The hair of a head, as `toon_hair_short.grow` gives it and from the same: the skin (points in metres, triangles), the point
    between the eyes and how far apart they are, the height of the brows. Nothing worn over it is known to it."""
    head = curls.head_of(points, faces, eyes, brow, style)
    ground, mass, locks = curls.round_mass(head, style), base.Mass(np.ones(len(style["tones"]))), []
    cover = short.cap(head, head.skull.raised(0.92 * (ground.away - head.skull.away)))
    it = knot(head, ground, style)
    inner = ball(it)
    mass.add(cover, dark=True)
    mass.add(inner, dark=True)
    free = lambda some: head.skull.clear(some, 0.012 * head.unit)
    for one, guide in rows(head, ground, style):
        locks.append(one)
        for spots, *rest in short.broad(ground, guide, one, np.random.default_rng((style["seed"], 8, len(locks)))):
            mass.add((free(spots), *rest), one.tone, tag=len(locks))
    pick = np.random.default_rng((style["seed"], 9))
    for spots, *rest in wound(it, style):
        locks.append(SimpleNamespace(kind="bun"))
        mass.add((free(spots), *rest), int(pick.integers(len(style["tones"]))), tag=len(locks))
    whole = mass.made()
    return SimpleNamespace(made=short.seen(whole, len(cover[1]) + len(inner[1]), 0.042 * head.unit, head.solid), whole=whole, locks=locks, head=head, ground=ground, knot=it)


def maps(style, size=1024):
    """The colour and the normal map of a style, as `base.strand_maps` gives them."""
    return base.strand_maps(style["palette"], style["tones"], size=size, seed=style["seed"], contrast=style["contrast"], bump=style["bump"])


# ---- in the scene

def shares(hair, skin_weights):
    """The bones that carry each point, {bone: shares}: `skin_weights` for what lies on the head, all of the head for the bun."""
    alone = np.array([False] + [one.kind == "bun" for one in hair.locks])[hair.made.tag] | (hair.made.piece == 1)
    found = {bone: np.where(alone, 0.0, share) for bone, share in skin_weights.items()}
    found["Head"] = found.get("Head", np.zeros(len(alone))) + alone
    return found


def apply(scene):
    start, style = time.time(), PEOPLE[scene.name]
    body, _ = curls.asked(scene)
    hair = grow(*body, style)
    weights = shares(hair, curls.carried(scene, hair.head, hair.made.points))
    curls.put_on(scene, "bun", style, hair, weights, maps(style))
    scene.say("hair in a bun:", len(hair.locks), "locks,", hair.made.triangles, "triangles; moves with", ", ".join(weights), f"({time.time() - start:.1f} s)")
