"""
    License information: data/licenses/makehuman_license.txt

    Hair drawn back smooth to a tie and curly from there on, for the pilot (`toon_pilot`, by `toon_hair`): a tail at the nape or a puff high
    on the head. It is grown on the head as it stands in the scene and takes nothing from the hair the character came with, some of which is
    not ours to build on: that goes with its materials and images.

    How it is built:
      - The skull, the edge of the hair and the dark cover that closes the scalp are those of the short hair (`toon_hair_short`), the locks
        from the edge to the tie those of the bun (`toon_hair_bun.rows`).
      - What comes out of the tie hangs by its weight (`toon_hair_tied.hang`) and is round (`Tail`): dark inside, and on its outside curls
        close beside each other (`coils`), each of them one of `toon_hair_curls`.
      - The tie is a ring of cloth (`toon_hair_tied.band`); that of a scarf has a knot with two ends that hang out of it (`ends`).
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
import toon_hair_bun as bun  # noqa: E402
import toon_hair_curls as curls  # noqa: E402
import toon_hair_short as short  # noqa: E402
import toon_hair_tied as tied  # noqa: E402
from toon_hair_base import unit  # noqa: E402

# A smooth head and a small curly tail at the nape in a scarf.
NAPE = {
    # The edge of the hair, as in the short cuts: how far above the brows, how much further back at the temples, and how long it is before
    # the ears, as a share of a man's sideburn.
    "forehead": 0.72, "temples": 0.10, "sideburn": 0.35,
    # How high the hair stands over the skull on top, at the back, at the sides and at the nape, and how far from its edge it is that high.
    "top": 0.22, "back": 0.20, "side": 0.12, "nape": 0.08, "edge": 0.40,
    # The locks from the edge to the tie: how many, how much wider than the room they have, how thick; and how far to one side the hair of
    # the forehead goes on its way back.
    "rows": (20, 1.20, 0.34), "sweep": 0.0,
    # The tie: how far behind the top of the head it sits (radians), how high over the hair, how wide the hair is in it, which way that
    # leaves it (radians from straight up to the back). Its colour, and how long the ends of the knot are (none: a plain ring).
    "tie": (1.60, 0.16, 0.30, 1.95), "band": (0.82, 0.24, 0.10), "ends": 0.85,
    # The tail: how long, how fast it bends down (the smaller the faster), and how far its outside is from its middle on the way, from
    # after the tie, where it is as thick as the hair in that.
    "tail": (2.4, 0.30), "round": ((0.18, 0.46), (0.45, 0.58), (0.72, 0.53), (0.90, 0.36), (1, 0.14)),
    # A curl, as in `toon_hair_curls`: its radius, half as wide as its band is, how far apart two of them are; its sizes; how many times
    # it goes round, how much tighter it is inside, how far that stands up, and how far it leans.
    "coil": (0.225, 0.165, 0.40), "sizes": (0.85, 1.25), "turns": (0.95, 1.35), "shrink": (0.62, 0.88), "rise": (0.10, 0.60), "lean": 0.35,
}
PEOPLE = {
    "juliana": {**NAPE, "seed": 4, "palette": short.shades((0.112, 0.086, 0.072), (0.420, 0.322, 0.262)), "tones": (0.84, 0.92, 1.0, 1.08), "roughness": 0.68, "bump": 0.5, "contrast": 0.85},
    "bia": {**NAPE, "seed": 9, "palette": short.shades((0.125, 0.094, 0.076), (0.450, 0.342, 0.274)), "tones": (0.84, 0.92, 1.0, 1.08), "roughness": 0.68, "bump": 0.5, "contrast": 0.85},
    # A big puff of curls high on the head that falls to the nape.
    "renata": {
        **NAPE, "seed": 6, "tie": (0.76, 0.12, 0.30, 1.10), "band": (0.10, 0.10, 0.11), "ends": None,
        "tail": (3.1, 0.30), "round": ((0.14, 0.52), (0.40, 0.72), (0.68, 0.66), (0.88, 0.44), (1, 0.16)),
        "palette": short.shades((0.150, 0.112, 0.090), (0.500, 0.378, 0.300)), "tones": (0.84, 0.92, 1.0, 1.08), "roughness": 0.68, "bump": 0.5, "contrast": 0.85,
    },
}


class Tail:
    """The round body of what comes out of the tie: its middle line, the ways across that, how far its outside is from it, and which share
    of the line lies before the `tie`, in the hair."""

    def __init__(self, head, ground, tie, back, style):
        u, (long, stiff) = head.unit, style["tail"]
        most = max(far for _, far in style["round"]) * u

        def clear(point):
            """Off the hair of the head, behind the neck and the back: half of the tail may lie in the hair, none of it in the back. It comes out
            of the hair and through the tie the way that looks, and is kept off the head only from there on, or it would stand crooked in the
            ring."""
            away, off = point - head.skull.middle, base.smooth_step(np.linalg.norm(point - tie.middle), 0.5 * tie.ring, 0.5 * tie.ring + 1.2 * most)
            far, least = np.linalg.norm(away), ground.radius(head.skull.disc(point[None]))[0] + 0.55 * most * off - tie.ring * (1 - off)
            if far < least:
                point = head.skull.middle + away * least / far
            if point[2] < head.skull.middle[2]:
                point = np.array([point[0], max(point[1], back.at(point[None])[0] + 0.85 * most), point[2]])
            return point

        # The root stays in the ring of the tie; only what comes after it is kept off the head.
        hanging = tied.hang(tie.middle, tie.way, long * u, stiff * u, clear)
        # Straight through the tie, from so deep in the hair that no gap is left on the side where the head falls away under the ring.
        step = long * u / (len(hanging) - 1)
        deep = max((tie.middle - ground.at(tie.spot[None])[0]) @ tie.way, 0.10 * u) + 0.6 * tie.ring
        root = tie.middle - tie.way * step * np.arange(int(np.ceil(deep / step)), 0, -1)[:, None]
        self.path = tied.eased(np.concatenate([root, hanging]))
        self.x = np.linspace(0, 1, len(self.path))
        self.tie = len(root) / (len(self.path) - 1)
        self.ahead = unit(np.gradient(self.path, axis=0))
        self.side = np.tile((1.0, 0.0, 0.0), (len(self.path), 1))
        self.out = np.cross(self.side, self.ahead)
        self.far = base.through(*(np.array(row, float) for row in zip((0, tie.ring / u), *style["round"])), self.after(self.x)) * u

    def after(self, x):
        """How far on its way from the tie to its end the tail is at `x`; 0 before the tie."""
        return np.maximum(np.asarray(x, float) - self.tie, 0) / (1 - self.tie)

    def at(self, x, turn, share=1.0):
        """The places `x` of the way along and `turn` radians round, `share` of the way from the middle to the outside, and the ways out."""
        pick = lambda rows: np.stack([np.interp(x, self.x, column) for column in np.asarray(rows).reshape(len(self.x), -1).T], axis=-1)
        far, slope = pick(self.far)[..., 0], pick(np.gradient(self.far, self.x) / np.linalg.norm(np.gradient(self.path, self.x, axis=0), axis=1))[..., 0]
        across = np.cos(turn)[..., None] * pick(self.side) + np.sin(turn)[..., None] * pick(self.out)
        return pick(self.path) + across * (share * far)[..., None], unit(across - pick(self.ahead) * np.clip(slope, -2.5, 2.5)[..., None])

    def inside(self, share=0.90, columns=14, rows=13):
        """The dark inside of the tail, closed, as `toon_hair_short.cap` gives the cover. It fills the tie: beside a thinner one the sky showed
        between that and the head."""
        x, turn = np.meshgrid(np.append(0, np.linspace(self.tie, 0.97, rows - 1)), np.arange(columns) * 2 * np.pi / columns, indexing="ij")
        points = self.at(x, turn, 1 - (1 - share) * base.smooth_step(self.after(x), 0.0, 0.15))[0].reshape(-1, 3)
        points = np.concatenate([points, self.at(np.array([0.0, 1.0]), np.zeros(2), 0.0)[0]])
        faces = [(row * columns + k, (row + 1) * columns + k, (row + 1) * columns + (k + 1) % columns, row * columns + (k + 1) % columns) for row in range(rows - 1) for k in range(columns)]
        faces += [(len(points) - 2, k, (k + 1) % columns) for k in range(columns)] + [(len(points) - 1, (rows - 1) * columns + (k + 1) % columns, (rows - 1) * columns + k) for k in range(columns)]
        return points, faces, [((0.4, 0.5), (0.6, 0.5), (0.6, 0.4), (0.4, 0.4))[:len(face)] for face in faces], [True] * len(faces)


def tie_in(opening, head, style):
    """The place of the tie as `toon_hair_tied.tie_of` gives it, for a tail that comes out of the `opening` of a cap (`toon_worn.opening_of`):
    right behind the cloth, and no wider than the hair goes through there."""
    ring = min(style["tie"][2] * head.unit, 0.85 * opening.tall, 0.70 * opening.wide)
    middle = opening.middle + opening.out * 0.55 * ring
    return SimpleNamespace(spot=head.skull.disc(middle[None])[0], middle=middle, way=unit(opening.out + np.array([0, 0, -0.30])), ring=ring)


def coils(head, ground, tail, style):
    """The curls on the outside of the tail, as `toon_hair_curls.coils` gives those of the head."""
    u = head.unit
    ring, wide, apart = (value * u for value in style["coil"])
    # Even steps over the outside, not along the middle: where the tail gets thicker or thinner that is longer.
    step = np.hypot(np.linalg.norm(np.diff(tail.path, axis=0), axis=1), np.diff(tail.far))
    over = np.concatenate([[0], np.cumsum(step)])
    first = np.interp(tail.tie, tail.x, over)
    levels = max(int(round((over[-1] - first) / (0.87 * apart))), 3)
    random, places = np.random.default_rng((style["seed"], 7)), []
    for level in range(levels):
        x = np.interp(first + (level + 0.6) * (over[-1] - first) / levels, over, tail.x)
        count = max(int(round(2 * np.pi * np.interp(x, tail.x, tail.far) / apart)), 1)
        for k in range(count):
            places.append((np.clip(x + random.uniform(-0.12, 0.12) / levels, 0, 1), 2 * np.pi * (k + 0.5 * (level % 2) + random.uniform(-0.12, 0.12)) / count))
    spots, outs = tail.at(*np.array(places).T)
    for number, ((x, _), place, out) in enumerate(zip(places, spots, outs)):
        # Those that would lie in the hair of the head, against which the tail rests, are not made.
        if np.linalg.norm(place - head.skull.middle) < ground.radius(head.skull.disc(place[None]))[0] + 0.02 * u:
            continue
        random = np.random.default_rng((style["seed"], 11, number))
        size = random.uniform(*style["sizes"]) * (0.70 + 0.30 * base.smooth_step(tail.after(x), 0.0, 0.20))
        one = SimpleNamespace(kind="curl", turns=random.uniform(*style["turns"]), hand=random.choice((-1, 1)), shrink=random.uniform(*style["shrink"]), tone=int(random.integers(1, len(style["tones"]))), flip=bool(random.integers(2)), phase=random.random())
        one.ring, one.wide = ring * size, wide * size
        one.rise, one.sink = random.uniform(*style["rise"]) * 2 * one.wide, 1.1 * one.wide
        lean = unit(out + style["lean"] * random.normal(size=3) * 0.6)
        yield one, curls.coil(place - 0.35 * one.wide * out, lean, random.normal(size=3), one)


def ends(tie, style, u, random):
    """The knot of a scarf and its two ends, as `base.lock` gives a lock: out of the ring behind, one to each side and down."""
    out = np.cross((1.0, 0, 0), tie.way)
    out = out if out[1] > 0 else -out
    knot = tie.middle + out * 1.30 * tie.ring
    x = np.linspace(0, 1, 24)[:, None]
    for hand in (-1, 1):
        long, away = style["ends"] * u * random.uniform(0.85, 1.15), unit(np.array([hand * random.uniform(0.75, 1.0), 0.55, -0.25]))
        path = knot + (away * x + np.array([0, 0.10, -0.75]) * x ** 2) * long
        yield base.lock(path, np.tile(unit(out + 0.35 * np.array([0, 0, 1.0])), (24, 1)), 0.21 * u, 0.07 * u, stations=9, across=4, under=2, roll=12 * hand, twist=20 * hand, grooves=1, deep=0.35, phase=random.random(), widths=((0, 0.30), (0.25, 0.62), (0.75, 1.0), (0.93, 0.92), (1.0, 0.55)))
    around = np.linspace(-0.5, 0.5, 12)[:, None]
    yield base.lock(knot + tie.way * around * 0.62 * tie.ring + out * (0.10 - 0.25 * around ** 2) * tie.ring, np.tile(out, (12, 1)), 0.34 * tie.ring, 0.34 * tie.ring, stations=7, across=5, under=2, grooves=1, deep=0.15, widths=((0, 0.45), (0.25, 0.95), (0.5, 1.0), (0.75, 0.95), (1.0, 0.45)))


def strips(style):
    """How light each strip of the map is and how wide next to the others: the tones of the locks, then the cloth of the tie."""
    return (*style["tones"], 1.0), np.array([1.0] * len(style["tones"]) + [0.9])


def grow(points, faces, eyes, brow, style, hat=None, opening=None, trunk=None):
    """The hair of a head, as `toon_hair_short.grow` gives it and from the same: the skin (points in metres, triangles), the point
    between the eyes and how far apart they are, the height of the brows, and the points and triangles of what is worn over the hair. The
    `opening` of a cap (`toon_worn.opening_of`) is where the tail comes out, and the `trunk` (`toon_hair_tied.trunk_of`) what it hangs behind;
    none: the skin."""
    points, faces = np.asarray(points, float), np.asarray(faces)
    head = curls.head_of(points, faces, eyes, brow, style)
    u, random = head.unit, np.random.default_rng((style["seed"], 1))
    ground, mass, locks = curls.round_mass(head, style), base.Mass(strips(style)[1]), []
    hat, pressed = curls.pressed_by(head, hat)
    tie = tie_in(opening, head, style) if opening else tied.tie_of(head, ground, style)
    back = tied.Back(*(trunk or (points, faces)), tie.middle[2] - style["tail"][0] * u - 0.05, head.skull.middle[2])
    # What the tail rests on: the hair, or the cloth of what is worn over it.
    outside = head.skull.raised(np.where(np.isfinite(hat.low), hat.low + 0.06 * u, ground.away) - head.skull.away) if hat else ground
    tail = Tail(head, outside, tie, back, style)
    cover = short.cap(head, head.skull.raised(0.92 * (ground.away - head.skull.away)))
    inner = tail.inside()
    mass.add((pressed(cover[0]), *cover[1:]), dark=True)
    # The second piece: `inner` below.
    mass.add(inner, dark=True)
    free = lambda some: head.skull.clear(some, 0.012 * u)
    for one, guide in bun.rows(head, ground, {**style, "bun": (tie.spot[1],)}):
        locks.append(one)
        for spots, *rest in short.broad(ground, guide, one, np.random.default_rng((style["seed"], 8, len(locks)))):
            mass.add((free(pressed(spots)), *rest), one.tone, tag=len(locks))
    cloth = len(style["tones"])
    locks.append(SimpleNamespace(kind="tie"))
    mass.add(tied.band(tie, random), cloth, tag=len(locks))
    if style["ends"]:
        # Cloth has its colour on both sides, where a lock is dark underneath.
        for *piece, beneath in ends(tie, style, u, random):
            mass.add((*piece, [False] * len(beneath)), cloth, tag=len(locks))
    for one, (path, facing) in coils(head, outside, tail, style):
        locks.append(one)
        spots, *rest = base.lock(path, facing, one.wide, 0.80 * one.wide, stations=15, across=5, under=1, grooves=2, deep=(0.10, 0.34), phase=one.phase, widths=curls.COIL)
        low = spots[:, 2] < head.skull.middle[2]
        spots[low, 1] = np.maximum(spots[low, 1], back.at(spots[low]) + 0.03 * u)
        mass.add((outside.clear(spots, 0.012 * u), *rest), one.tone, flip=one.flip, tag=len(locks))
    whole = mass.made()
    return SimpleNamespace(made=short.seen(whole, len(cover[1]) + len(inner[1]), 0.042 * u, head.solid), whole=whole, locks=locks, head=head, ground=ground, tie=tie, back=back, tail=tail, inner=(1,), style=style)


def maps(style, size=1024):
    """The colour and the normal map of a style, as `base.strand_maps` gives them, the strip of the cloth in the colour of the tie."""
    (tones, wide), random = strips(style), np.random.default_rng((style["seed"], 2))
    colour, normal = base.strand_maps(style["palette"], tones, size=size, seed=style["seed"], contrast=style["contrast"], bump=style["bump"], strips=wide)
    first, last = np.round(base.Mass.sides(wide)[-2:] * size).astype(int)
    folds = 1 + 0.10 * base.streaks(size, last - first, size / 26, (last - first) / 1.5, random)
    colour[:, first:last] = np.clip(np.asarray(style["band"]) * folds[:, :, None], 0, 1)
    normal[:, first:last] = (0.5, 0.5, 1.0)
    return colour, normal


# ---- in the scene

def apply(scene):
    import toon_worn

    start, style = time.time(), PEOPLE[scene.name]
    body, hat = curls.asked(scene)
    hair = grow(*body, style, hat, toon_worn.opening_of(scene), tied.trunk_of(scene))
    weights = tied.shares(hair, curls.carried(scene, hair.head, hair.made.points), scene.joints())
    curls.put_on(scene, "puff", style, hair, weights, maps(style))
    scene.say("hair in a puff:", len(hair.locks), "pieces,", hair.made.triangles, "triangles; moves with", ", ".join(weights), f"({time.time() - start:.1f} s)")
