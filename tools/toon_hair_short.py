"""
    License information: data/licenses/makehuman_license.txt

    Portions adapted from Humanoit (https://github.com/azakhary/humanoit, ab8ca9c), Copyright (c) 2026 Avetis Zakharyan and
    Humanoit contributors, MIT License: `pointed` and `swept`.

    Short hair in broad sculpted locks for the pilot (`toon_pilot`, by `toon_hair`): big curls on top, a quiff, a parting or a crop, as the
    cut has them, and over the ears and down to the nape leaves of short hair, row over row. It is grown on the head as it
    stands in the scene and takes nothing from the hair the character came with, some of which is not ours to build on (Carlos's old top
    carried the head map of a Character Creator body): that goes with its materials and images.

    How it is built:
      - `Skull` is the head without its ears, as the distance from its middle to the skin in every direction. Hair is laid on that and
        not on the mesh: a rule of directions has no hole, no ear and no facet to fall into.
      - `Head.hairline` is the edge of the hair, hung from landmarks of this head: the brows, the eyes and the ears. `Head.mass` is the
        round the hair as a whole has over the skull; every lock is led over that surface (`walk`), so all of them together keep it.
      - `cap` is a closed cover under the locks, down to the skin on the edge of the hair, and `under` broad plain locks on it: no gap
        between two curls shows the scalp, nor a hole.
      - `curls` are the big locks of the top: those of the front where the style puts them, the others where there is room. `leaves` are
        the short hair, in rows from the edge up, each row over the one below, as tiles lie on a roof.
      - A lock is one smooth surface that parts into two or three points near its end (`broad`), as in the long hair of `toon_hair_locks`:
        a few big shapes read as hair from afar, and many small ones as crumbs.
      - `Hat` is the inside of what is worn over the hair: under a cap it lies flat, and what the cap hides is not made.
      - `seen` leaves out the triangles that lie under other locks: more than a third of them.

    The numbers of a cut are in CUT, and in PEOPLE, one entry a person, what each changes of it; lengths there count in the distance between
    the eyes (`unit`), so that a head made bigger gets hair made bigger. Another seed is another head of hair of the same cut. Only numpy
    above `apply`: the shape can be tested without Blender.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_hair_base as base  # noqa: E402
from toon_hair_base import unit  # noqa: E402


def shades(root, tip):
    """The palette of a lock from its darkest, at the root, to its lightest, at the tip (sRGB)."""
    return tuple((at, tuple(dark + (light - dark) * share for dark, light in zip(root, tip))) for at, share in ((0.0, 0.0), (0.18, 0.21), (0.45, 0.53), (0.75, 0.84), (1.0, 1.0)))


# Chosen in the light of the game (its Godot, 2026-12-22), which darkens and reddens: a map of a mean L* of 15 is a black cap there, one of
# 28 a redhead. These are of 18, 21, 24 and 46.
BLACK, DARK = shades((0.085, 0.077, 0.075), (0.335, 0.300, 0.285)), shades((0.112, 0.090, 0.078), (0.448, 0.352, 0.291))
BROWN, GREY = shades((0.130, 0.095, 0.075), (0.500, 0.370, 0.280)), shades((0.260, 0.260, 0.265), (0.690, 0.690, 0.690))
# A cut, and the others by what they change of it.
CUT = {
    "seed": 6,
    # The edge of the hair: how far above the brows, and how much further back at the temples, in distances between the eyes.
    "forehead": 0.80, "temples": 0.0,
    # On a bald head hair grows only in a horseshoe from temple to temple: how high it reaches over the ears. None: there is hair on top.
    "bald": None,
    # How many rings a curl has: fewer where there are many curls, or of what one sees some has to go (TRIANGLES_MOST).
    "rings": 15, "across": 5,
    # How far the points of the short hair stand off, as a share of what looks right on a full head of hair.
    "loose": 1.0,
    # The points of the curls. None: all alike, by TAPER, blunt. Or each by a law of its own (`pointed`), and how far its end is swept to
    # the side (in half widths of it) and turned up, by the forehead and at the crown (in distances between the eyes), and how much of
    # the way it goes straight on where the head falls away under it (0..1).
    "tips": None,
    # Into how many points a curl parts (least, most), from where to where along it, how thick it is for its breadth, and how far it may
    # turn out of the way the hair is combed (radians).
    "points": (2, 3), "part": (0.30, 0.70), "thick": 0.80, "stray": 0.3,
    # How near the way of a curl of `front` another one may be rooted, in half widths of that one: where a few big ones are the cut, the
    # others only fill what these leave. None: as near as to any other.
    "beside": None,
    # How light a lock is along its lower edge and along its upper one (None: dark along both), of what place of the palette its under
    # side is and how light, and how much lighter than its middle the cover is where it ends.
    "rim": None, "under": (0.30, 0.72), "hem": 0.55,
    # How high the mass of the hair stands over the skull, without the locks that lie on it: at its highest, just behind the edge of the
    # forehead, at the back of the top, at the sides, at the nape.
    "top": 0.44, "back": 0.30, "side": 0.07, "nape": 0.04,
    # Where the long hair begins to go down into the short and where it is short, in radians from the top of the head, at the sides and at
    # the back.
    "sides": (0.25, 1.12), "behind": (0.40, 1.80),
    # A curl of the top: half as wide as it is, how long, how far apart two of them are rooted, of what sizes (least, most), how far its
    # point stands up, and how far from the edge of the hair it is rooted at the least.
    "curl": (0.235, 1.50, 0.47), "sizes": (0.88, 1.15), "rise": 0.18, "room": 0.5,
    # The curls of the front, the most looked at, one by one from the right to the left of the face: how far from the middle it is rooted,
    # how far behind the edge of the hair, how far it is turned to the left (degrees), how far it winds (degrees, to the left if more than
    # none), its size, and how far it may fall over the forehead.
    "front": ((-1.02, 0.66, -30, 70, 0.95, 0.20), (-0.64, 0.68, -18, 115, 1.15, 0.36), (-0.16, 0.72, -6, 145, 1.25, 0.42), (0.34, 0.64, 4, 110, 1.15, 0.30), (0.76, 0.70, 12, 80, 1.10, 0.26), (1.10, 0.60, 24, 65, 0.95, 0.16)),
    # How far a curl bends one way before it winds the other, and how far it winds, in degrees (least, most).
    "bend": (14, 30), "wind": (95, 150),
    # Where the hair of the top is combed away from, seen from above (right, back; radians from the top of the head): from the back of the
    # crown it falls forward, from the forehead it is combed back, from one side it has a parting there. And how far the front is swept to
    # the left.
    "whorl": (0.15, 0.80), "sweep": 0.60,
    # The rows of the short hair from the edge up: how far within the edge a leaf is rooted, half as wide as it is, how long, how far from
    # the next. Broad and long: of small ones the sides looked like the scales of a fish.
    "rows": ((0.12, 0.17, 1.00, 0.25), (0.50, 0.25, 1.45, 0.40), (0.95, 0.31, 1.80, 0.52), (1.45, 0.34, 1.90, 0.60)),
    # The row of hair combed back that begins on the edge over the forehead: how many locks from temple to temple in each of its two layers
    # (none: 0), how much broader than the room they have, how long and how thick for their breadth.
    "combed": (0, 1.25, 1.50, 0.40),
    # The colours from the root to the tip, how light each strip of the map is, and the rest of the maps.
    "palette": DARK, "tones": (0.82, 0.88, 0.94, 1.0, 1.05, 1.10), "roughness": 0.70, "bump": 0.45, "contrast": 0.8,
}
# Clumps drawn to a point, a few of them large, light along the upper edge and at the end, so that each stands out from the next from
# afar: what is added to a cut for it.
POINTED = {"tips": (0.6, 0.22, 0.34, 0.5), "points": (1, 2), "part": (0.48, 0.8), "thick": 0.55, "stray": 0.12,
           "rim": (0.55, 1.28), "under": (0.52, 0.84), "hem": 0.85}
# Close all over: for one who wears a cap. What the cap hides is not made.
CLOSE = {**CUT, "top": 0.06, "back": 0.06, "side": 0.05, "front": ()}
PEOPLE = {
    # A quiff of a dozen large clumps in three rows, swept forward and to his right, and under them a row of small ones on the edge.
    "carlos": {**CUT, **POINTED, "curl": (0.27, 1.95, 0.3), "sizes": (0.55, 0.8), "rise": 0.31, "beside": 0.8,
               "front": ((0.98, 0.55, -34, -14, 0.95, 0.12), (0.62, 0.66, -44, -18, 1.2, 0.2), (0.16, 0.72, -50, -20, 1.4, 0.28), (-0.34, 0.7, -54, -16, 1.2, 0.24), (0.74, 1.45, -24, -16, 1.05, 0.1),
                         (0.22, 1.55, -34, -20, 1.25, 0.1), (-0.32, 1.5, -44, -16, 1.15, 0.1), (-0.84, 1.4, -56, -10, 0.95, 0.1), (0.42, 2.25, -22, -18, 1.1, 0.1),
                         (-0.15, 2.3, -34, -18, 1.15, 0.1), (-0.65, 2.15, -48, -12, 1.0, 0.1), (0.8, 0.24, -62, -8, 0.72, 0.06),
                         (0.42, 0.24, -66, -8, 0.74, 0.06), (0.02, 0.24, -70, -8, 0.74, 0.06), (-0.4, 0.26, -72, -6, 0.72, 0.04)),
               "rings": 12, "bend": (4, 12), "wind": (8, 24), "whorl": (-0.15, 0.8), "sweep": -0.75,
               # A little lighter than DARK from the roots up: the under sides of large clumps show.
               "palette": ((0.0, (0.15, 0.118, 0.1)), (0.18, (0.186, 0.146, 0.122)), (0.45, (0.272, 0.212, 0.174)), (0.75, (0.364, 0.284, 0.232)), (1.0, (0.492, 0.386, 0.314)))},
    # Tight round curls, high on top, the sides close.
    "heitor": {**CUT, "seed": 3, "forehead": 0.86, "top": 0.74, "back": 0.62, "side": 0.05, "nape": 0.03, "sides": (0.50, 1.02), "behind": (0.62, 1.40), "curl": (0.165, 1.00, 0.32), "sizes": (0.85, 1.20), "rise": 0.14,
               "front": ((-0.94, 0.50, -58, -180, 0.85, 0.02), (-0.68, 0.36, -20, 190, 1.05, 0.06), (-0.36, 0.34, -10, -200, 1.10, 0.09), (-0.04, 0.36, 4, 200, 1.05, 0.11), (0.28, 0.34, 8, -190, 1.10, 0.08), (0.60, 0.36, 20, 185, 1.05, 0.06), (0.90, 0.50, 56, -180, 0.85, 0.02)),
               "rings": 10, "across": 4, "bend": (0, 15), "wind": (170, 240), "whorl": (0.10, 0.35), "sweep": 0.0, "palette": BLACK},
    # A parting on his right and the top combed over to the left.
    "paulo": {**CUT, "seed": 2, "forehead": 0.80, "top": 0.36, "back": 0.26, "sides": (0.30, 1.05), "curl": (0.25, 1.75, 0.44), "rise": 0.10,
              "front": ((-0.62, 0.42, 62, 40, 1.10, 0.05), (-0.20, 0.44, 58, 50, 1.15, 0.08), (0.22, 0.44, 56, 55, 1.10, 0.10), (0.64, 0.42, 52, 50, 1.00, 0.10)), "bend": (6, 14), "wind": (20, 55), "whorl": (-0.95, 0.10), "sweep": 0.0},
    # A crop combed forward, with a short uneven fringe.
    "roberto": {**CUT, "seed": 5, "forehead": 0.90, "top": 0.24, "back": 0.18, "side": 0.05, "curl": (0.20, 1.05, 0.36), "rise": 0.13,
                "front": ((-0.94, 0.62, -34, 30, 1.00, 0.10), (-0.56, 0.44, -8, 45, 1.05, 0.14), (-0.20, 0.46, 2, 50, 1.10, 0.20), (0.18, 0.44, 8, 45, 1.05, 0.16), (0.54, 0.42, 14, -40, 1.00, 0.14), (0.92, 0.62, 38, 30, 1.00, 0.10)),
                "bend": (8, 20), "wind": (20, 55), "whorl": (0.10, 0.75), "sweep": 0.25},
    # Combed back from the forehead.
    "vendedor-mate": {**CUT, "seed": 1, "forehead": 0.84, "top": 0.46, "back": 0.24, "curl": (0.24, 1.75, 0.44), "rise": 0.10,
                      "combed": (11, 1.25, 1.75, 0.40), "front": (), "bend": (6, 14), "wind": (15, 45), "whorl": (0.0, -1.25), "sweep": 0.0},
    # Waves to one side, thick at the front.
    "andre": {**CUT, "seed": 7, "forehead": 0.76, "top": 0.34, "back": 0.24, "side": 0.05, "curl": (0.23, 1.35, 0.44), "sizes": (0.90, 1.15), "rise": 0.17,
              "front": ((-0.94, 0.46, 6, 40, 1.00, 0.05), (-0.54, 0.48, 18, 45, 1.10, 0.10), (-0.12, 0.50, 26, 50, 1.15, 0.12), (0.32, 0.48, 34, 45, 1.10, 0.10), (0.76, 0.46, 44, 35, 1.00, 0.05)), "bend": (6, 16), "wind": (20, 60), "whorl": (-0.45, 0.60), "sweep": 0.55, "palette": BLACK},
    # Thinner, and further back at the temples.
    "marcelo": {**CUT, "seed": 4, "forehead": 0.80, "temples": 0.26, "top": 0.18, "back": 0.18, "side": 0.05, "curl": (0.19, 1.00, 0.34), "rise": 0.09, "room": 0.25,
                "front": ((-0.66, 0.30, -52, 25, 1.00, 0.02), (-0.32, 0.30, -20, -25, 1.05, 0.05), (0.06, 0.32, 6, 30, 1.10, 0.07), (0.42, 0.30, 30, 25, 1.00, 0.04)), "bend": (6, 16), "wind": (15, 45), "whorl": (0.10, 0.85), "sweep": 0.30},
    # Grey, combed back from a high forehead.
    "seu-jorge": {**CUT, "seed": 8, "forehead": 1.06, "temples": 0.45, "top": 0.13, "back": 0.20, "side": 0.08, "nape": 0.06, "curl": (0.21, 1.45, 0.38), "rise": 0.05, "combed": (13, 1.25, 1.50, 0.33),
                  "front": (), "bend": (8, 18), "wind": (20, 60), "whorl": (0.0, -1.0), "sweep": 0.0, "palette": GREY},
    "tiao": {**CLOSE, "seed": 3}, "artista": {**CLOSE, "seed": 5, "palette": BLACK}, "guia": {**CLOSE, "palette": BROWN},
    "peladeiro": {**CLOSE, "seed": 2, "palette": BLACK}, "seu-nelson": {**CLOSE, "seed": 1, "palette": BLACK},
    # A short cut under a straw hat.
    "mariana": {**CLOSE, "seed": 9, "forehead": 0.70, "side": 0.08, "back": 0.10, "nape": 0.07, "palette": shades((0.560, 0.430, 0.270), (0.930, 0.800, 0.580))},
    # Bald on top.
    "banhista": {**CLOSE, "seed": 4, "bald": 0.62, "sides": (0.0, 0.1), "behind": (0.0, 0.1), "side": 0.08, "loose": 0.35},
}
TRIANGLES_MOST = 17900
STEPS = np.linspace(0, 1, 49)
# How broad a curl of the top is along its length, a leaf of the short hair, and each of the points a lock parts into.
CURL = ((0, 0.50), (0.12, 0.72), (0.32, 0.97), (0.55, 1.0), (0.80, 0.93), (1.0, 0.80))
LEAF = ((0, 0.55), (0.15, 0.80), (0.38, 1.0), (0.62, 0.97), (0.85, 0.88), (1.0, 0.80))
# The root of a lock that comes out of the edge of the hair (`out_of_the_edge`), where it shows: as broad as the rest of it.
ROOT = ((0, 0.94), (0.12, 0.98))
# A lock combed back from the forehead begins in a point on the skin.
COMBED = ((0, 0.22), (0.035, 0.58), (0.08, 0.86), (0.16, 1.0), (0.55, 1.0), (0.80, 0.94), (1.0, 0.80))
TAPER = ((0, 1.0), (0.40, 1.0), (0.58, 0.95), (0.72, 0.82), (0.84, 0.62), (0.93, 0.39), (0.98, 0.19), (1.0, 0.04))


def crossed(a, b):
    """np.cross, three times as fast on rows of three."""
    x, y, z = (a[..., i] for i in range(3))
    u, v, w = (b[..., i] for i in range(3))
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], axis=-1)


def ramp(x, low, high):
    """0 up to `low`, 1 from `high` on, smooth between them."""
    return base.smooth_step(x, low, high)


def hollows(points, faces, turned):
    """How far the neighbours of each point stand over the skin there, on the average, in shares of how far off they are (n): well over
    nothing in a fold. `turned` (n x 3): the way out of the skin at each."""
    edges = np.concatenate([faces[:, pair] for pair in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2))])
    ways = points[edges[:, 1]] - points[edges[:, 0]]
    over = (ways * turned[edges[:, 0]]).sum(axis=1) / np.maximum(np.linalg.norm(ways, axis=1), 1e-12)
    return np.bincount(edges[:, 0], over, len(points)) / np.maximum(np.bincount(edges[:, 0], minlength=len(points)), 1)


def ears(points, faces, middle, apart, alone=False):
    """Where the ears are, one for both sides: (which points are of an ear or of its foot, front y, back y, bottom z, top z). `alone` for
    a broad neck or jaw right under them, which stands out as well: only what goes down from the tip without a gap.

    An ear is what stands out of the side of the head: the side round it is taken as one smooth swell, fitted to the skin that faces
    outwards before, behind and above the ear, and what passes it by a few millimetres is ear. The lobe may lie closer than that, but
    the skin has a fold round it: the ear goes on down as far as that does."""
    side = np.abs(points[:, 0] - middle[0])
    turned = np.zeros_like(points)
    normal = crossed(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    for corner in range(3):
        np.add.at(turned, faces[:, corner], normal)
    turned = unit(turned)
    outwards = np.abs(turned[:, 0]) > 0.55
    y, z = (points[:, 1] - middle[1]) / apart, (points[:, 2] - middle[2]) / apart
    near = (np.abs(z) < 0.9) & (y > 0.3) & (side < 2 * apart)
    if not near.any():
        raise ValueError("no ear found: not a head of the cast")
    tip = y[near][np.argsort(side[near])[-12:]].mean()
    core = (np.abs(y - tip) < 0.40) & (z < 0.36) & (z > -1.1)
    round_it = outwards & ~core & (np.abs(y - tip) < 1.0) & (z > -0.45) & (z < 1.0) & (side > 0.6 * apart)
    terms = lambda chosen: np.stack([np.ones(chosen.sum()), y[chosen], z[chosen], y[chosen] ** 2, y[chosen] * z[chosen], z[chosen] ** 2], axis=1)
    swell = np.linalg.lstsq(terms(round_it), side[round_it], rcond=None)[0]
    window = (np.abs(y - tip) < 0.55) & (z > -1.05) & (z < 0.6) & (side > 0.5 * apart)
    out = np.full(len(points), -1.0)
    out[window] = side[window] - terms(window) @ swell
    found = out > 0.07 * apart
    if found.any() and z[found].max() > 0.45:
        # No ear goes up so far: on a narrow head the hollow temple is taken for a part of it. Only what lies round its tip counts.
        found &= core & (z < 0.34)
    upper = found & (z > -0.45)
    if upper.any():
        # Over the ear the round side of a broad skull may stand out of that swell too, a little: the ear ends where it stands out by far less than it does where it stands out most (a broad jaw under it may do so more).
        beside, levels = window & (np.abs(y - tip) < 0.30), np.arange(z[upper][out[upper].argmax()], 0.6, 0.03)
        stand = np.array([out[beside & (np.abs(z - level) < 0.04)].max(initial=-1.0) for level in levels])
        found &= z < np.append(levels, 0.6)[np.append(stand < 0.4 * out[upper].max(), True).argmax()]
    if alone:
        beside, at = window & (np.abs(y - tip) < 0.22), z[near][np.argsort(side[near])[-12:]].mean()
        levels = np.arange(at, -1.05, -0.03)
        stand = np.array([out[beside & (np.abs(z - level) < 0.04)].max(initial=-1.0) for level in levels])
        lobe = levels[np.append(stand < 0.12 * apart, True).argmax() - 1]
        found &= (z > lobe - 0.02) & (np.abs(y - tip) < 0.36)
    if not found.any():
        raise ValueError("no ear found: not a head of the cast")
    ear = points[found]
    upper = ear[ear[:, 2] > np.median(ear[:, 2])]
    front, back, low, high = np.percentile(ear[:, 1], 2), np.percentile(upper[:, 1], 98), ear[:, 2].min(), ear[:, 2].max()
    rim = np.flatnonzero(window & ~found)
    rim = rim[np.linalg.norm(points[rim][:, None] - ear[None], axis=2).min(axis=1) < 0.09 * apart]
    foot = found.copy()
    foot[rim] = True
    # Not the folds inside of the mouth, which is behind that skin, nor those of the neck, which begin further down: that of the ear goes on
    # without a gap, in places hardly to be felt, and is a firm one again under the lobe.
    under = window & (out > -0.12 * apart) & (points[:, 1] > front - 0.05 * apart) & (points[:, 1] < back) & (points[:, 2] < low)
    hollow = hollows(points, faces, turned)
    down = np.sort(np.append(points[under & (hollow > 0.08), 2], low))[::-1]
    end = down[np.append(down[:-1] - down[1:] > 0.10 * apart, True).argmax()]
    if alone:
        end = max(end, low - 0.10 * apart)
    fold = under & (hollow > 0.12) & (points[:, 2] >= end)
    if fold.any():
        # The lobe is what lies between: the outline of an ear bulges everywhere.
        turns = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ways = np.stack([np.cos(turns), np.sin(turns)])
        foot |= under & (points[:, 1:] @ ways <= (points[found | fold][:, 1:] @ ways).max(axis=0) + 1e-9).all(axis=1)
        low = points[fold, 2].min()
    return foot, float(front), float(back), float(low), float(high)


class Skull:
    """The distance from the middle of a head to its skin in every direction, ears left out.

    Directions lie on a flat disc: the top of the head is its centre, how far from it a direction is, in radians, its distance, and the
    front is towards -y. No seam and no pole, as a map of longitudes would have."""
    REACH, STEP, READ = 2.8, 0.03, 8

    def __init__(self, points, faces, middle, skip=None):
        self.middle = np.asarray(middle, float)
        self.half = int(np.ceil(self.REACH / self.STEP))
        count = 2 * self.half + 1
        faces = np.asarray(faces)
        if skip is not None:
            faces = faces[~np.asarray(skip)[faces].any(axis=1)]
        # Each direction keeps the outermost skin met there.
        cell, met = self.met(points[faces])
        most = np.zeros(count * count)
        np.maximum.at(most, cell, met)
        outer = met > 0.97 * most[cell]
        number = np.bincount(cell[outer], minlength=count * count)
        total = np.bincount(cell[outer], met[outer], minlength=count * count)
        self.away, self.out = self._filled((total / np.maximum(number, 1)).reshape(count, count)), None

    def met(self, corners):
        """Triangles (n x 3 x 3) read at many places of each: the cell of the grid each place is in and how far out it is."""
        first, second = np.meshgrid(*[(np.arange(self.READ) + 0.33) / self.READ] * 2)
        inner = first + second < 1
        shares = np.stack([1 - first[inner] - second[inner], first[inner], second[inner]], axis=1)
        places = np.einsum("sk,tkx->tsx", shares, corners).reshape(-1, 3)
        flat = self.disc(places)
        near = np.linalg.norm(flat, axis=1) < self.REACH
        cell = np.round(flat[near] / self.STEP).astype(int) + self.half
        return cell[:, 1] * (2 * self.half + 1) + cell[:, 0], np.linalg.norm(places[near] - self.middle, axis=1)

    @staticmethod
    def _filled(found):
        """The directions no face answered for (where the ears were) taken from those round them, and the facets softened."""
        known = found > 0
        value, has = np.where(known, found, 0.0), known.copy()
        blur = lambda grid: sum(np.roll(grid, step, axis) for step in (-1, 1) for axis in (0, 1)) / 4
        # From the rim of a gap inwards, ring by ring, and then even.
        while not has.all():
            share = blur(has.astype(float))
            ring = ~has & (share > 0)
            value[ring], has = (blur(np.where(has, value, 0.0)) / np.maximum(share, 1e-9))[ring], has | ring
        for _ in range(500):
            value = np.where(known, value, blur(value))
        for _ in range(4):
            value = (value + blur(value)) / 2
        return value

    @staticmethod
    def way(spots):
        """Directions (n x 3) of places on the disc (n x 2)."""
        far = np.linalg.norm(spots, axis=-1, keepdims=True)
        return np.concatenate([np.sinc(far / np.pi) * spots, np.cos(far)], axis=-1)

    def disc(self, points):
        """The places on the disc (n x 2) of points in space."""
        away = points - self.middle
        flat = np.linalg.norm(away[..., :2], axis=-1, keepdims=True)
        return np.arctan2(flat, away[..., 2:]) * away[..., :2] / np.maximum(flat, 1e-12)

    def read(self, grid, spots):
        """What is kept for the places of the grid (rows x columns, or more numbers a place), at places on the disc."""
        x, y = (np.minimum(np.maximum(spots[..., k] / self.STEP + self.half, 0), len(grid) - 1.001) for k in (0, 1))
        column, row = x.astype(int), y.astype(int)
        x, y = (x - column).reshape(x.shape + (1,) * (grid.ndim - 2)), (y - row).reshape(y.shape + (1,) * (grid.ndim - 2))
        return (grid[row, column] * (1 - x) + grid[row, column + 1] * x) * (1 - y) + (grid[row + 1, column] * (1 - x) + grid[row + 1, column + 1] * x) * y

    def radius(self, spots):
        """How far the skin is at places on the disc."""
        return self.read(self.away, spots)

    def at(self, spots, height=0.0):
        """Points of the surface at places on the disc, or `height` metres further from the middle."""
        spots = np.asarray(spots, float)
        return self.middle + self.way(spots) * (self.radius(spots) + height)[..., None]

    def raised(self, height):
        """The same head with a layer on it: `height` in metres at each place of the grid (`places`)."""
        other = object.__new__(Skull)
        other.middle, other.half, other.away, other.out = self.middle, self.half, self.away + height, None
        return other

    def places(self):
        """The places on the disc of the grid the distances are kept on."""
        line = (np.arange(len(self.away)) - self.half) * self.STEP
        return np.stack(np.meshgrid(line, line), axis=-1)

    def normal(self, spots, reach=0.05):
        """The way out of the surface at places on the disc, over a stretch wide enough not to feel the facets. Worked out once for the
        whole grid: the curls ask for it at every step."""
        if self.out is None:
            places = self.places()
            ends = [self.at(places + np.array(step)) for step in ((reach, 0), (-reach, 0), (0, reach), (0, -reach))]
            out = unit(crossed(ends[0] - ends[1], ends[2] - ends[3]))
            self.out = out * np.sign((out * self.way(places)).sum(axis=-1, keepdims=True))
        return unit(self.read(self.out, np.asarray(spots, float)))

    def tangent(self, spots, heading):
        """The way on the skin (n x 3) that a way on the disc (n x 2) stands for."""
        return unit(self.at(spots + 0.03 * heading) - self.at(spots - 0.03 * heading))

    def clear(self, points, least):
        """Those points, none nearer to the skin than `least`."""
        away = points - self.middle
        far = np.linalg.norm(away, axis=-1)
        wanted = self.radius(self.disc(points)) + least
        return self.middle + away * (np.maximum(far, wanted) / far)[..., None]

    def reach(self, start, way):
        """Where a straight way from a point inside the head comes out of it."""
        steps = np.linspace(0, 2.2 * self.away.max(), 700)[:, None]
        line = np.asarray(start, float) + steps * np.asarray(way, float)
        # The last place inside, and not the first outside: straight under the middle, where a way to the nape may start, no skin is known.
        inside = np.flatnonzero(np.linalg.norm(line - self.middle, axis=1) < self.radius(self.disc(line)))
        return line[min(inside[-1] + 1, len(line) - 1) if len(inside) else 0]


class Head:
    """What the hair asks of a head: its skull, the measure everything counts in, the edge of the hair and how high it stands."""

    def __init__(self, points, faces, eyes, brow, style):
        """`eyes` the point between the globes and how far apart they are, `brow` the height of the top of the eyebrows."""
        middle, self.unit = np.asarray(eyes[0], float), float(eyes[1])
        self.eyes, self.brow, self.style = middle, float(brow), style
        near = np.linalg.norm(points - middle, axis=1) < 3.6 * self.unit
        number = np.cumsum(near) - 1
        points, faces = self.solid = points[near], number[faces[near[faces].all(axis=1)]]
        self.ear, self.ear_front, self.ear_back, self.ear_low, self.ear_top = self.ears(points, faces)
        level = np.abs(points[:, 2] - self.brow) < 0.12 * self.unit
        close = np.abs(points[:, 0] - middle[0]) < 0.4 * self.unit
        depth = points[level & close, 1]
        if np.ptp(depth) < 1.5 * self.unit:
            # The net is wide at the back of the head: on some none of its points lies so near that height, and the middle of the head was taken to be in its face.
            depth = points[(np.abs(points[:, 2] - self.brow) < 0.40 * self.unit) & close, 1]
        self.skull = Skull(points, faces, (middle[0], (depth.min() + depth.max()) / 2, self.brow), self.ear)
        self.crown = float(self.skull.at(np.zeros((1, 2)))[0, 2])
        self.line = self.hairline()
        self.edge = self.skull.at(self.line)
        # The way into the hair from the edge, on the disc. (Not to the top of the head: a high forehead may end near there.)
        along = np.roll(self.line, -3, axis=0) - np.roll(self.line, 3, axis=0)
        self.inward = unit(np.stack([-along[:, 1], along[:, 0]], axis=1))
        # Which of the edge is that of hair combed back from the forehead (0..1): from temple to temple.
        self.combed = ramp(self.edge[:, 2] - self.brow, 0.42 * self.unit, 0.62 * self.unit) * (self.line[:, 1] < 0.45) * bool(style["combed"][0])
        self.far = self.up = self._far(self.skull.places(), self.edge)
        # The left temple of a horseshoe: from there to the other one, by the nape, goes its lower edge.
        self.temple = int(np.argmin(self.line[:len(self.line) // 2, 1])) if style["bald"] else 0
        if style["bald"]:
            self.up = self._far(self.skull.places(), self.edge[self.temple:len(self.edge) - self.temple])

    def ears(self, points, faces):
        return ears(points, faces, self.eyes, self.unit)

    def marks(self):
        """Places of the left side the edge of the hair goes through, from the middle of the forehead to that of the nape. Round a bald head
        it is a horseshoe: from the middle of its upper edge, behind."""
        u, x0, skull = self.unit, self.eyes[0], self.skull
        inside = lambda z: np.array([x0, skull.middle[1], z])
        front = lambda x, z: skull.reach(inside(z) + (x * u, 0, 0), (0, -1, 0))
        side = lambda y, z: skull.reach((x0, y, z), (1, 0, 0))
        back = lambda x, z: skull.reach(inside(z) + (x * u, 0, 0), (0, 1, 0))
        top, eye = self.brow + self.style["forehead"] * u, self.eyes[2]
        back_at = self.style["temples"] * u
        if self.style["bald"]:
            # From the middle of the back round by the side to the temple.
            rim = self.ear_top + self.style["bald"] * u
            upper = [back(0, rim), back(0.45, rim + 0.03 * u), side(self.ear_back + 0.75 * u, rim + 0.10 * u), side(self.ear_back + 0.10 * u, rim + 0.12 * u), side(self.ear_front - 0.18 * u, rim + 0.02 * u)]
        else:
            upper = [front(0, top), front(0.33, top + 0.02 * u + 0.5 * back_at), front(0.62, top - 0.02 * u + back_at), front(0.80, top - 0.16 * u + 0.8 * back_at),
                     side(self.ear_front - 0.52 * u, self.brow + 0.36 * u)]
        marks = [*upper, side(self.ear_front - 0.33 * u, self.brow + 0.05 * u), side(self.ear_front - 0.23 * u, eye + 0.02 * u),
                 side(self.ear_front - 0.15 * u, eye - 0.13 * u), side(self.ear_front - 0.09 * u, eye - 0.17 * u), side(self.ear_front - 0.01 * u, eye - 0.08 * u),
                 side(self.ear_front + 0.02 * u, self.ear_top - 0.06 * u), side(self.ear_front + 0.16 * u, self.ear_top + 0.08 * u),
                 side(self.ear_back - 0.10 * u, self.ear_top + 0.05 * u), side(self.ear_back + 0.09 * u, self.ear_top - 0.22 * u),
                 side(self.ear_back + 0.17 * u, (self.ear_top + self.ear_low) / 2), side(self.ear_back + 0.36 * u, self.ear_low + 0.34 * u),
                 back(0.54, self.ear_low + 0.19 * u), back(0.27, self.ear_low + 0.08 * u), back(0, self.ear_low + 0.05 * u)]
        return np.array(marks)

    def hairline(self, count=480):
        """The edge of the hair through those marks, as places on the disc of the skull in even steps, closed, from the first of them round
        by the left side (+x) to the last."""
        skull = self.skull
        left = skull.disc(self.marks())
        left[0, 0] = left[-1, 0] = 0
        ring = np.concatenate([left, left[-2:0:-1] * (-1, 1)])
        # A smooth curve through the marks (Catmull-Rom), then even steps along it as it lies on the skin.
        before, here, after, later = (np.roll(ring, step, axis=0)[:, None] for step in (1, 0, -1, -2))
        t = np.linspace(0, 1, 24, endpoint=False)[None, :, None]
        curve = 0.5 * (2 * here + (after - before) * t + (2 * before - 5 * here + 4 * after - later) * t ** 2 + (3 * here - before - 3 * after + later) * t ** 3)
        return even(curve.reshape(-1, 2), skull, count)

    def beside(self, y, z, hand):
        """The place on the skin at that depth and height (metres), on the left (1) or the right side (-1) of the head."""
        return self.skull.reach((self.eyes[0], y, z), (hand, 0, 0))

    def behind(self, across, back):
        """The places on the disc so far across the face from its middle and so far behind the edge of the hair over the forehead, both in
        distances between the eyes."""
        if not len(across):
            return np.zeros((0, 2))
        # From temple to temple: what is well over the brows. An edge that begins lower than that: what lies between the temples.
        high = self.edge[:, 2] > self.brow + 0.35 * self.unit
        if not high[0]:
            high = np.abs(self.edge[:, 0] - self.eyes[0]) < 0.8 * self.unit
        ahead = np.flatnonzero((self.line[:, 1] < 0) & high)
        ahead = ahead[np.argsort(self.edge[ahead, 0])]
        edge = np.stack([np.interp(self.eyes[0] + across * self.unit, self.edge[ahead, 0], self.line[ahead, item]) for item in (0, 1)], axis=1)
        far = np.linalg.norm(edge, axis=1)
        step = np.linalg.norm(self.skull.at(edge) - self.skull.at(edge * 0.9), axis=1) / (0.1 * far)
        spots = edge * (1 - back * self.unit / step / far)[:, None]
        # Where the edge lies near the top of the head, the way to the top is not the way into the hair: there straight to the back.
        for _ in range(16):
            out = self.within(spots) < 0.5 * back * self.unit
            spots[out, 1] += (0.5 * back * self.unit / step)[out]
        return spots

    def inside(self, spots):
        """Which places on the disc lie within the edge of the hair."""
        a, b = self.line, np.roll(self.line, -1, axis=0)
        x, y = spots[..., 0, None], spots[..., 1, None]
        cross = (a[:, 1] > y) != (b[:, 1] > y)
        slope = np.where(cross, b[:, 1] - a[:, 1], 1)
        return ((cross & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / slope + a[:, 0])).sum(axis=-1) % 2) == 1

    def _far(self, places, edge):
        """How far the places of the grid are from the edge of the hair, or from a part of it, in metres over the skin; less than none
        outside the hair."""
        far = np.full(places.shape[:2], -1.0)
        some = np.linalg.norm(places, axis=-1) < min(np.linalg.norm(self.line, axis=1).max() + 0.4, self.skull.REACH)
        skin, edge = self.skull.at(places[some]), edge[::2]
        gap = np.sqrt(np.maximum((skin ** 2).sum(axis=1)[:, None] - 2 * skin @ edge.T + (edge ** 2).sum(axis=1), 0).min(axis=1))
        far[some] = np.where(self.inside(places[some]), gap, -gap)
        return far

    def within(self, spots):
        """How far inside the edge of the hair a place is, in metres over the skin; less than none outside."""
        return self.skull.read(self.far, spots)

    def deeper(self, spots):
        """The way farther into the hair at places on the disc (... x 2): not that to the top of the head, near which the hair may end."""
        step = 0.06
        return unit(np.stack([self.within(spots + way) - self.within(spots - way) for way in np.eye(2) * step], axis=-1))

    def on_ear(self, points):
        """Which points (... x 3) lie on an ear, or so near to one that half a leaf of hair would."""
        middle, half = ((np.array([self.ear_back, self.ear_top]) + way * np.array([self.ear_front, self.ear_low])) / 2 for way in (1, -1))
        return (((points[..., 1:] - middle) / (half + 0.07 * self.unit)) ** 2).sum(axis=-1) < 1

    def height(self, spots):
        """How high the mass of the hair stands over the skin at places on the disc, its edge apart: one round shape, highest just
        behind the forehead, that goes down into the short hair of the sides and the nape without a step."""
        style, u = self.style, self.unit
        behind = ramp(-np.cos(np.arctan2(spots[..., 0], -spots[..., 1])), 0.0, 0.9)
        top = style["top"] + (style["back"] - style["top"]) * ramp(spots[..., 1], -0.60, 0.75)
        # Round from side to side as well: a level top on upright sides is a box.
        top = top * (1 - 0.30 * ramp(np.abs(spots[..., 0]), 0.1, 0.85))
        low = style["side"] + (style["nape"] - style["side"]) * behind
        return u * (low + (top - low) * self.long(spots))

    def long(self, spots):
        """How far a place is of the long hair of the top (1) and not of the short hair of the sides and the nape (0)."""
        turn = np.arctan2(np.abs(spots[..., 0]), -spots[..., 1])
        front, behind = ramp(np.cos(turn), 0.0, 0.9), ramp(-np.cos(turn), 0.0, 0.9)
        # At the front the long hair goes on past the edge: it is the edge that ends it.
        first, last = (side + (back - side) * behind + 0.75 * front for side, back in zip(self.style["sides"], self.style["behind"]))
        return 1 - ramp(np.linalg.norm(spots, axis=-1), first, last)

    def mass(self):
        """The surface of the mass of the hair, as a skull: it rises from the skin in a round edge, and is the skin outside the hair."""
        return self.skull.raised(self.height(self.skull.places()) * np.clip(self.far / (0.30 * self.unit), 0, 1) ** 0.6)


class Hat:
    """What is worn over the hair, as the distance from the middle of the head to its inside in every direction it covers."""

    def __init__(self, skull, points, faces):
        self.skull = skull
        cell, met = skull.met(points[faces])
        low = np.full(len(skull.away) ** 2, np.inf)
        np.minimum.at(low, cell, met)
        low = low.reshape(skull.away.shape)
        # The least of each place and those beside it: what is read between two of them is not over it.
        self.low = self.closed(np.minimum.reduce([np.roll(low, (row, column), (0, 1)) for row in (-1, 0, 1) for column in (-1, 0, 1)]))

    @staticmethod
    def closed(low):
        """What a hat covers, with its openings: where it goes all round a place, as behind over the strap of a cap, it holds the hair down as near
        there as beside it, or a lock would stand out through the hole."""
        beside = lambda grid, pick: pick.reduce([grid] + [np.roll(grid, step, axis) for step in (-1, 1) for axis in (0, 1)])
        free, outside = ~np.isfinite(low), np.zeros(low.shape, bool)
        outside[[0, -1]] = outside[:, [0, -1]] = True
        while (grown := beside(outside, np.logical_or) & free | outside).sum() > outside.sum():
            outside = grown
        while (left := free & ~outside & ~np.isfinite(low)).any():
            low = np.where(left, beside(low, np.minimum), low)
        return low

    def inside(self, spots):
        """How far from the middle the hat lies at places on the disc; no end where it covers nothing."""
        cell = np.clip(np.round(np.asarray(spots) / self.skull.STEP).astype(int) + self.skull.half, 0, len(self.low) - 1)
        return self.low[cell[..., 1], cell[..., 0]]

    def under(self, points, least):
        """Those points, none nearer to the hat than `least`, nor under the skin for that."""
        away = points - self.skull.middle
        far, spots = np.linalg.norm(away, axis=-1), self.skull.disc(points)
        most = np.maximum(self.inside(spots) - least, np.minimum(far, self.skull.radius(spots) + 0.3 * least))
        return self.skull.middle + away * (np.minimum(far, most) / far)[..., None]


def even(curve, skull, count):
    """A closed curve on the disc in `count` steps that are even on the skin."""
    closed = np.concatenate([curve, curve[:1]])
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(skull.at(closed), axis=0), axis=1))])
    at = np.linspace(0, far[-1], count, endpoint=False)
    return np.stack([np.interp(at, far, closed[:, k]) for k in (0, 1)], axis=1)


# ---- the ways of the locks

def walk(ground, spots, along, length, turns):
    """Ways over a surface: from places on the disc (n x 2), along ways of the surface (n x 3), each of its length, the heading turned
    as `turns` says (n x steps, radians from the start). (points, headings, ways out), each n x steps x 3."""
    place, out = ground.at(spots), ground.normal(spots)
    along = unit(along - out * (along * out).sum(axis=1, keepdims=True))
    steps = turns.shape[1]
    found = np.empty((3, len(spots), steps, 3))
    for step in range(steps):
        found[:, :, step] = place, along, out
        if step == steps - 1:
            break
        change = (turns[:, step + 1] - turns[:, step])[:, None]
        along = np.cos(change) * along + np.sin(change) * crossed(out, along)
        spot = ground.disc(place + along * (length / (steps - 1))[:, None])
        place, out = ground.at(spot), ground.normal(spot)
        along = unit(along - out * (along * out).sum(axis=1, keepdims=True))
    return found


def windings(bend, wind):
    """The heading along each lock (n x steps, radians): a bend one way and then a winding the other, most of it towards the point."""
    first = np.sin(np.pi * np.clip(STEPS / 0.6, 0, 1)) ** 2
    then = np.clip((STEPS - 0.15) / 0.85, 0, 1) ** 1.8
    return -bend[:, None] * first[None] + wind[:, None] * then[None]


def headings(head, spots):
    """Which way the curls at places on the disc go (radians on the disc): away from the whorl, a little round it close by, and all of the
    top, the more the nearer to the forehead, to one side."""
    away = spots - np.array(head.style["whorl"])
    near = np.exp(-(np.linalg.norm(away, axis=1) / 0.38) ** 2)
    return np.arctan2(away[:, 1], away[:, 0]) + np.radians(50) * near + head.style["sweep"] * ramp(-spots[:, 1], -0.5, 0.6)


def flow(ground, spots, back):
    """The way short hair falls at places on the disc (n x 3): down along the surface, and `back` times as much to the back of the head."""
    out = ground.normal(spots)
    way = np.stack([np.zeros(len(spots)), back, -np.ones(len(spots))], axis=1)
    return unit(way - out * (way * out).sum(axis=1, keepdims=True))


def out_of_the_edge(head, ground, spots, along):
    """Which locks at places on the disc, going those ways (n x 3), come out of the edge of the hair and lead into it, as those combed
    back from the forehead do: nothing lies over the root of such a lock, and it has to show from the edge on. (How much each does,
    0..1, and the place of its root, on the edge.)"""
    places, u = ground.at(spots), head.unit
    inward = (head.within(ground.disc(places + along * 0.15 * u)) - head.within(spots)) / (0.15 * u)
    bare = ramp(inward, 0.15, 0.55) * ramp(-head.within(spots), -0.60 * u, -0.40 * u)
    steps = np.linspace(0, 0.9 * u, 46)
    back = ground.disc(places[:, None] - along[:, None] * steps[:, None])
    last = np.argmax(np.concatenate([head.within(back) < 0.02 * u, np.ones((len(spots), 1), bool)], axis=1), axis=1)
    return bare, back[np.arange(len(spots)), np.maximum(last - 1, 0)]


def ways(head, ground, spots, heading, length, turns, allowed, before, edged=None):
    """The guides of locks over the mass of the hair, each rooted as much of its length `before` its place as that says, and none
    further over the edge of the hair than `allowed`, nor over an ear: those are made shorter. `heading` is an angle on the disc, or a
    way in space (n x 3). With `edged`, a list, what is `out_of_the_edge` grows from there, and how much each lock does is put in it.
    (points, headings, ways out), each locks x steps x 3, and the lengths."""
    along = heading if np.ndim(heading) == 2 else ground.tangent(spots, np.stack([np.cos(heading), np.sin(heading)], axis=1))
    # Hair combed back grows from the edge itself and not from the forehead before it.
    places, before = ground.at(spots), before.copy()
    for _ in range(6):
        roots = ground.disc(places - along * (before * length)[:, None])
        before[head.within(roots) < 0.08 * head.unit] *= 0.6
    length = length.copy()
    if edged is not None:
        bare, first = out_of_the_edge(head, ground, spots, along)
        length += np.where(bare > 0.5, np.linalg.norm(ground.at(first) - ground.at(roots), axis=1), 0)
        roots = np.where(bare[:, None] > 0.5, first, roots)
        edged.extend(np.where(bare > 0.5, bare, 0))
    spots, left = roots, np.arange(len(spots))
    found = np.empty((3, *turns.shape, 3))
    for _ in range(14):
        found[:, left] = walk(ground, spots[left], along[left], length[left], turns[left])
        places = found[0, left][:, ::4]
        left = left[(-head.within(ground.disc(places)).min(axis=1) > allowed[left]) | head.on_ear(places).any(axis=1)]
        if not len(left):
            break
        length[left] *= 0.9
    # Where the mass goes down steeply, at its edge over the forehead, a guide would have a kink: it is drawn a little tighter.
    share, last = np.bartlett(11)[1:-1] / 5, turns.shape[1] - 1
    row = np.concatenate([2 * found[:, :, :1] - found[:, :, 4:0:-1], found, 2 * found[:, :, -1:] - found[:, :, -2:-6:-1]], axis=2)
    return sum(part * row[:, :, step:step + last + 1] for step, part in enumerate(share)), length


def room_by_the_ears(head, points):
    """How wide a lock may be to each side at points of its way (... x 3) without hanging over an ear."""
    middle, half = ((np.array([head.ear_back, head.ear_top]) + way * np.array([head.ear_front, head.ear_low])) / 2 for way in (1, -1))
    turn, seen = np.linspace(0, 2 * np.pi, 60), points[..., 1:]
    rim = middle + half * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    far = np.linalg.norm(seen[..., None, :] - rim, axis=-1).min(axis=-1) - 0.03 * head.unit
    return np.maximum(np.where(np.linalg.norm((seen - middle) / half, axis=-1) < 1, 0.0, far), 0.03 * head.unit)


def beside_the_ears(head, one, guide):
    """The lock no wider on its way than there is room beside an ear."""
    x = STEPS[::4]
    wide, room = np.interp(x, *zip(*one.widths)), room_by_the_ears(head, guide[0][::4]) / one.wide
    if (room < wide).any():
        one.widths = tuple(zip(x, np.minimum(wide, room)))
    return one


def sparse(places, room):
    """Which of those points, in their order, leave each other the room each of them has."""
    kept, free = [], np.ones(len(places), bool)
    # Each time the first that is left, and what is too near it goes: no place stays bare for want of a try.
    while free.any():
        first = int(np.argmax(free))
        kept.append(first)
        free &= np.linalg.norm(places - places[first], axis=1) > (room[first] + room) / 2
        free[first] = False
    return kept


def scatter(head, ground, apart, chosen, taken=()):
    """Places on the disc about `apart` metres from each other, where `chosen` says of places that hair is wanted, and none near to the
    points already `taken`."""
    rng = np.random.default_rng((head.style["seed"], 0))
    spots, luck = rng.uniform(-1, 1, (7000, 2)) * (np.abs(head.line).max(axis=0) + 0.05), rng.uniform(size=7000)
    # The disc stretches what is far from its middle: fewer tries there.
    spots = spots[(luck < np.sinc(np.linalg.norm(spots, axis=1) / np.pi)) & chosen(spots) & (head.within(spots) > 0.05 * head.unit)]
    places = ground.at(spots)
    free = np.ones(len(spots), bool)
    for other in taken:
        free &= np.linalg.norm(places - other, axis=1) > 0.9 * apart
    spots, places = spots[free], places[free]
    return spots[sparse(places, np.full(len(spots), apart))]


def patches(head, spots):
    """To which side the curls at places on the disc wind (1 or -1), the same in patches of some of them: turn about, two and two, they
    would make plaits."""
    rng = np.random.default_rng(head.style["seed"])
    waves, starts = rng.normal(0, 7, (4, 2)), rng.uniform(0, 2 * np.pi, 4)
    return np.where(np.sin(spots @ waves.T + starts).sum(axis=1) > 0, 1.0, -1.0)


def dome(head):
    """The surface the curls of the top are led over: the mass of the hair, but over the forehead it goes on where the hair ends, so that a
    curl hangs out over it and does not fall down its edge. There it comes back to the skin little by little: level all the way it would
    be the peak of a cap. Hair combed back, away from a place before its edge, hangs over nothing: it climbs out of the edge itself."""
    if head.within(np.array([head.style["whorl"]], float))[0] < 0:
        return head.mass()
    places = head.skull.places()
    front = ramp(np.cos(np.arctan2(np.abs(places[..., 0]), -places[..., 1])), 0.62, 0.98)
    edge = np.clip(head.far / (0.30 * head.unit), 0, 1) ** 0.6
    back = 0.75 * ramp(-head.far, -0.25 * head.unit, 0.55 * head.unit)
    return head.skull.raised(head.height(places) * (edge + (1 - edge) * front) * (1 - front * back))


def rings_at(turns, rings):
    """How far along a lock each of its rings lies: where there is length to cover, a turn to follow or a point to draw."""
    turned = np.concatenate([[0], np.cumsum(np.abs(np.diff(turns)))])
    turned = turned / turned[-1] if turned[-1] else STEPS
    return np.interp(np.linspace(0, 1, rings), 0.55 * STEPS + 0.30 * turned + 0.15 * ramp(STEPS, 0.7, 1.0), STEPS)


class Dice:
    """The chances of the locks of one kind, each with its own for good, by its number: one lock more on a head a little changed does not
    lay out all the others anew."""

    def __init__(self, style, kind, count):
        self.own = [np.random.default_rng((style["seed"], kind, number)) for number in range(count)]

    def draw(self, low, high):
        return np.array([one.uniform(low, high) for one in self.own])


def pointed(x, length, u, seed):
    """How broad a point is along a lock of that length: full for a half to two thirds of it, by its seed (0..1), and then ever thinner to
    nothing. By TAPER the end is as broad as a finger, and all of a head end alike: rolls of clay."""
    tail = np.clip((0.22 + 0.10 * seed) * length + 0.41 * u, 0.73 * u, (1.79 + 0.56 * seed) * u)
    share = np.minimum(1, 0.78 * (1 - x) / (0.31 + 0.21 * seed) + 0.22 * length * (1 - x) / tail)
    return np.clip(share * (1.44 - 0.44 * share), 0.015, None)


def swept(x):
    """How much of its way to the side the end of a lock has gone: late, and first a little the other way."""
    t = np.clip((x - 0.48) / 0.52, 0, 1)
    return t * t * (1.85 * t - 0.85)


def straightened(guide, share):
    """A guide (points, headings, ways out: each steps x 3) that from a third of its length on goes straight on, by that `share` of the way
    from where it was: its points and its headings."""
    line, start = guide[0], int(0.3 * len(STEPS))
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    on = line[start] + unit(guide[1][start]) * (far - far[start])[:, None]
    line = np.where((STEPS > STEPS[start])[:, None], line + share * (on - line), line)
    return line, np.gradient(line, axis=0)


def under(head, ground):
    """Broad plain locks on the cover, so that between two curls of the top there is hair and not a hollow. Each lock comes with its
    guide: its points, its headings and the ways out (3 x steps x 3)."""
    style, u = head.style, head.unit
    spots = scatter(head, ground, 0.52 * u, lambda some: head.long(some) > 0.15)
    dice = Dice(style, 1, len(spots))
    turns = windings(np.radians(dice.draw(-10, 10)), np.radians(dice.draw(-30, 40)))
    found, _ = ways(head, ground, spots, headings(head, spots) + dice.draw(-0.15, 0.15), u * dice.draw(1.1, 1.3), turns, np.full(len(spots), 0.04 * u), np.full(len(spots), 0.4))
    for number, random in enumerate(dice.own):
        yield SimpleNamespace(kind="under", lift=u * (-0.10 + 0.07 * STEPS), light=1.7 * max(0.0, style["hem"] - 0.55), wide=0.30 * u, thick=0.12 * u, points=1, parts=(0.45, 0.85), roll=random.uniform(-5, 5), twist=0.0, own=1.0, deep=(0.0, 0.2),
                              at=rings_at(turns[number], 8), across=4, widths=LEAF, tone=int(random.integers(0, 2))), found[:, number]


def curls(head, ground):
    """The big curls of the top: those of the front where the style puts them, the others where there is room, all away from the whorl.
    Each comes out from under the ones behind it and ends over the next: two that lay at one height would cut into each other."""
    style, u = head.style, head.unit
    wide, long, apart = (u * value for value in style["curl"])
    given = np.array(style["front"], float).reshape(-1, 6)
    placed = head.behind(given[:, 0], given[:, 1])
    # (On a small head a place far behind the edge may come out on the other side of it, at the throat.)
    given, placed = (rows[np.linalg.norm(placed, axis=1) < 2.4] for rows in (given, placed))
    free = lambda some: True
    if style["beside"] is not None:
        way, _ = ways(head, ground, placed, np.radians(given[:, 2] - 90), long * given[:, 4], windings(0 * given[:, 3], np.radians(given[:, 3])), u * given[:, 5], np.full(len(given), 0.05), [])
        free = lambda some: (np.linalg.norm(ground.at(some)[:, None, None] - way[0][None, :, ::6], axis=3).min(axis=2) > style["beside"] * wide * given[:, 4]).all(axis=1)
    # None by the edge, but those of the front: with no room to grow it would be a stub.
    spots = np.concatenate([placed, scatter(head, ground, 0.9 * apart, lambda some: (head.long(some) > 0.22) & (head.within(some) > style["room"] * u) & free(some), ground.at(placed))])
    dice = Dice(style, 2, len(spots))
    size, bend, wind = dice.draw(*style["sizes"]), np.radians(dice.draw(*style["bend"])), np.radians(dice.draw(*style["wind"]))
    hand, heading = patches(head, spots), headings(head, spots) + dice.draw(-style["stray"], style["stray"])
    falls, before = 0.02 + 0.08 * ramp(-spots[:, 1], 0.3, 0.8), np.full(len(spots), 0.3)
    front = slice(len(given))
    hand[front], wind[front], heading[front], size[front], falls[front], before[front] = np.sign(given[:, 3]), np.radians(np.abs(given[:, 3])), np.radians(given[:, 2] - 90), given[:, 4], given[:, 5], 0.05
    size = size * (0.62 + 0.38 * head.long(spots))
    turns = windings(hand * bend, hand * wind)
    found, length = ways(head, ground, spots, heading, long * size, turns, u * falls, before, bare := [])
    size = size * (0.4 + 0.6 * length / (long * size))
    # On low hair a curl stands off by less, or it flies.
    low = min(1.0, style["top"] / 0.36)
    for number, random in enumerate(dice.own):
        spot = ground.disc(found[0, number])
        # Lower where the hair is short, and behind: there a point that stands up leaves a gap under it.
        lower, ahead, mine = low * (0.25 + 0.75 * head.long(spot)), 0.35 + 0.65 * ramp(-spot[:, 1], -0.2, 0.6), random.uniform(-1, 1)
        rise = ahead * (0.09 * np.sin(np.pi * np.clip(STEPS / 0.8, 0, 1)) + (style["rise"] + 0.06 * mine) * STEPS)
        # Where the points are drawn only the big ones stand up: small ones that do are thorns. And no two of these alike, or their points
        # lie on each other as one.
        big = ramp(size[number], 0.78, 0.92)
        if style["tips"]:
            rise = (rise + 0.10 * mine * STEPS) * (0.35 + 0.65 * big)
        lift = u * (-0.16 * (1 - bare[number]) * (1 - ramp(STEPS, 0, 0.30)) + lower * (0.06 * (0 < number < len(given)) + 0.04 * mine + rise) * (1 - bare[number] * (1 - ramp(STEPS, 0, 0.45))))
        start = style["part"][0] + random.uniform(-0.08, 0.08)
        # (Its number times the golden section: no two that lie side by side end alike.)
        tips = style["tips"] and SimpleNamespace(seed=(number + 1) * 0.618034 % 1, side=hand[number], swept=style["tips"][0], straight=style["tips"][3] * big * float(ahead[len(STEPS) // 2]), up=u * lower * big * (style["tips"][2] + (style["tips"][1] - style["tips"][2]) * ramp(-spot[:, 1], -0.2, 0.6)))
        yield SimpleNamespace(kind="curl", lift=lift, wide=wide * size[number], thick=style["thick"] * wide * size[number], tips=tips, points=int(random.integers(style["points"][0], style["points"][1] + 1)) if size[number] > 0.75 else min(2, style["points"][1]), parts=(start, style["part"][1]), own=0.95, deep=(0.0, 0.22),
                              roll=hand[number] * (8 + random.uniform(-4, 4)), twist=hand[number] * random.uniform(8, 20), at=rings_at(turns[number], style["rings"]), across=style["across"], widths=ROOT + CURL[2:] if bare[number] else CURL, bare=bare[number], tone=int(random.integers(1, len(style["tones"])))), found[:, number]


def leaves(head, ground):
    """The short hair: leaves in rows from the edge of the hair up, each row over the one below and its leaves between those of that one,
    shorter and narrower towards the edge, as a barber tapers them."""
    style, u = head.style, head.unit
    turn = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    reach = np.linspace(0, np.linalg.norm(head.line, axis=1).max(), 160)
    rays = np.stack([np.sin(turn), -np.cos(turn)], axis=1)[:, None] * reach[None, :, None]
    inside = head.skull.read(head.up, rays)
    for number, (level, wide, long, apart) in enumerate(style["rows"]):
        # The farthest place from the crown on each ray that is still that far within the edge.
        deep = inside >= level * u
        last = np.where(deep.any(axis=1), len(reach) - 1 - np.argmax(deep[:, ::-1], axis=1), 0)
        line = rays[np.arange(len(turn)), last]
        loop = np.concatenate([line, line[:1]])
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ground.at(loop), axis=0), axis=1))])
        count = int(round(far[-1] / (apart * u)))
        dice = Dice(style, 10 + number, count)
        at = ((np.arange(count) + 0.5 * (number % 2)) * far[-1] / count + dice.draw(-0.12, 0.12) * apart * u) % far[-1]
        spots = np.stack([np.interp(at, far, loop[:, k]) for k in (0, 1)], axis=1)
        keep = np.flatnonzero((head.long(spots) < 0.42) & (np.linalg.norm(spots, axis=1) > 0.5) & (head.within(spots) > 0.08 * u))
        spots, dice.own = spots[keep], [dice.own[k] for k in keep]
        size, hand = dice.draw(0.85, 1.18), patches(head, spots)
        # Before the ear it falls, the lowest row over the edge of the hair, and behind it it is combed back.
        falls = 0.25 * (number > 0)
        back = falls + (1 - falls) * ramp(head.skull.at(spots)[:, 1], head.ear_front - 0.3 * u, head.ear_back)
        along = flow(ground, spots, back * dice.draw(0.7, 1.1))
        turns = windings(hand * np.radians(dice.draw(6, 16)), hand * np.radians(dice.draw(18, 42)))
        found, length = ways(head, ground, spots, along, u * long * size, turns, 0.16 * u * dice.draw(0.1, 1.9), np.full(len(spots), 0.35), bare := [])
        # From the front one looks along the sides of the head: the edge of a leaf towards the face lies down, or one looks under it.
        lean = np.where(crossed(unit(found[1, :, len(STEPS) // 2]), unit(found[2, :, len(STEPS) // 2]))[:, 1] < 0, 1.0, -1.0)
        for k, random in enumerate(dice.own):
            # Thin by the edge: there the hair is short, and a thick lock would stand on the skin like a shelf.
            thin = 0.45 + 0.55 * ramp(head.within(ground.disc(found[0, k])), 0, 0.7 * u)
            lift = u * (-0.09 * (1 - bare[k]) * (1 - ramp(STEPS, 0, 0.28)) + thin * style["loose"] * (0.015 * random.uniform(-1, 1) + 0.13 * STEPS))
            half = u * wide * size[k] * min(1, 0.5 + 0.5 * length[k] / (u * long * size[k]))
            # Before the ear there is room for no more than the sideburn.
            _, back, high = found[0, k, -1]
            half *= 0.68 if back < head.ear_front and high < head.ear_top else 1
            yield SimpleNamespace(kind="leaf", tips=style["tips"] and SimpleNamespace(seed=(k + 1) * 0.618034 % 1, side=hand[k], swept=0.5 * style["tips"][0], straight=0.0, up=np.zeros(len(STEPS))), lift=lift, wide=half, thick=0.42 * half, points=2 if random.random() < 0.35 and number > 1 else 1, parts=(0.45, 0.85), own=1.0, deep=(0.0, 0.20),
                                  roll=lean[k] * (7 + random.uniform(-3, 3)), twist=0.0, at=rings_at(turns[k], 10), across=5, widths=ROOT + LEAF[2:] if bare[k] else LEAF, bare=bare[k], tone=int(random.integers(0, len(style["tones"]) - 1))), found[:, k]


def combed(head, ground):
    """Hair combed back from the forehead: locks side by side along the edge of the hair from one temple to the other, in two layers. Each
    begins in a point on the skin, and between two such points there is skin: that is the line of this hair, and the cover ends behind it
    (`cap`). With locks that began farther in, the cover before them looked like a band worn round the head."""
    style, u = head.style, head.unit
    count, wider, long, thick = style["combed"]
    if not count:
        return
    half = int(np.argmax(head.combed[:len(head.line) // 2] < 0.5))
    for layer in (0, 1):
        dice = Dice(style, 20 + layer, count - layer)
        at = (np.arange(count - layer) + 0.5 * (1 + layer) + dice.draw(-0.14, 0.14)) / count * 2 * half - half
        closed = np.concatenate([head.line[-half - 2:], head.line[:half + 3]])
        spots = np.stack([np.interp(at, np.arange(-half - 2, half + 3), closed[:, k]) for k in (0, 1)], axis=1)
        spots = spots - head.inward[np.round(at).astype(int)] * 0.012
        turns = windings(np.radians(dice.draw(-6, 6)), np.radians(dice.draw(-22, 22)))
        size = dice.draw(0.85, 1.15)
        found, length = ways(head, ground, spots, headings(head, spots) + dice.draw(-0.06, 0.06), u * long * size, turns, np.full(len(spots), 0.2 * u), np.zeros(len(spots)))
        room = np.linalg.norm(np.diff(ground.at(np.stack([np.interp(at + step, np.arange(-half - 2, half + 3), closed[:, k]) for step in (-half / count, half / count) for k in (0, 1)], axis=1).reshape(-1, 2, 2)), axis=1), axis=2)[:, 0] / 2
        for number, random in enumerate(dice.own):
            wide = wider * room[number]
            lift = u * (0.015 + (0.02 + 0.045 * layer) * ramp(STEPS, 0, 0.15) + (style["rise"] + random.uniform(-0.03, 0.03)) * STEPS)
            yield SimpleNamespace(kind="combed", lift=lift, wide=wide, thick=thick * wide * 2, points=int(random.integers(1, 3)), parts=(0.45, 0.85), own=1.0, deep=(0.05, 0.22), roll=random.uniform(4, 8), twist=random.uniform(-6, 6),
                                  at=np.concatenate([[0, 0.02, 0.06], np.linspace(0.14, 1, 10)]), across=5, widths=COMBED, tone=int(random.integers(0, len(style["tones"]) - 1))), found[:, number]


# ---- the shape

def up_to_the_edge(head, ground, flat, high, heading=None):
    """The rings of a lock (places on the disc, stations x points x 2, and how high over the ground each point is), cut along the edge of
    the hair: the end of a broad lock is as straight as a board, and where it meets the edge aslant a corner of it would lie on the skin.
    What lies before the edge goes in along the heading of a lock that comes out of it, or else the shortest way."""
    for _ in range(10):
        out = 0.01 * head.unit - head.within(ground.disc(ground.at(flat) + ground.normal(flat) * high[:, :, None]))
        if out.max() < 0.01 * head.unit:
            break
        inside = flat + head.deeper(flat) * (out / ground.radius(flat))[..., None] if heading is None else ground.disc(ground.at(flat) + heading[:, None] * out[..., None])
        flat = np.where(out[..., None] > 0, inside, flat)
    return flat


def broad(ground, guide, one, random, head=None):
    """A broad lock along its guide: one smooth surface laid on the round of the hair, that parts into `points` as it nears its end. Each
    point is a closed piece (as `base.lock` gives it) that has the shape of the whole at the root, edge to edge with the next, and little
    by little one of its own: narrower, round, shorter than the next one. A lock whose root is `bare` lies flat there."""
    x = one.at
    curve = lambda table: np.clip(base.through(*(np.array(row, float) for row in zip(*table)), x), 0.015, None)
    whole, taper, lift = curve(one.widths), curve(TAPER), np.interp(x, STEPS, one.lift)
    alone, apart = ramp(x, *one.parts), ramp(x, 0.45, 1.0)
    ring_x, _ = base.lens(np.zeros(1), one.across, 1, 0, 0.0, 0.0)
    edges = np.concatenate([[0], np.cumsum(random.uniform(0.7, 1.3, one.points))])
    tips, length = getattr(one, "tips", None), np.linalg.norm(np.diff(guide[0], axis=0), axis=1).sum()
    if tips and one.points == 2:
        # One point and a smaller one beside it: two alike are the tail of a fish.
        edges = np.array([0, 0.68, 1]) if tips.seed < 0.5 else np.array([0, 0.32, 1])
    edges = 2 * edges / edges[-1] - 1
    tilt, bare = np.radians(one.roll + one.twist * x), getattr(one, "bare", 0.0)
    # As thick at the root as farther on, those that come out of the edge side by side would leave black holes between them.
    thick = one.thick * (1 - 0.75 * bare * (1 - ramp(x, 0, 0.30)))
    for k in range(one.points):
        place, half = (edges[k] + edges[k + 1]) / 2, (edges[k + 1] - edges[k]) / 2
        way = x * (1 - (0.18 * random.uniform(0, 1) if one.points > 1 else 0) * apart)
        if tips:
            taper = pointed(x, length, head.unit, (tips.seed + 0.618034 * k) % 1)
            way = x * (1 - (0.24 if half < 0.4 else 0) * apart)
        middle, heading, out = (np.stack([np.interp(way, STEPS, row[:, i]) for i in range(3)], axis=1) for row in guide)
        spot = place + half * ring_x
        across = (place * (1 + 0.10 * apart ** 2))[:, None] + half * ring_x[None] * ((1 + 0.10 * alone) * (taper * alone + 1 - alone))[:, None]
        if tips:
            # Where a lock parts its points go from each other, else the way it winds.
            across = across + (np.sign(place) if one.points > 1 else tips.side) * min(tips.swept * half, 0.32 * head.unit / one.wide) * (swept(x) / whole)[:, None]
        flat = ground.disc(middle[:, None] + crossed(unit(heading), unit(out))[:, None] * (one.wide * whole[:, None] * across)[:, :, None])
        # The height of the whole lock where this one lies in it, one soft hill, and little by little that of a lock by itself.
        _, height = base.lens(x, one.across, 1, 1, one.deep, 0.5 * random.random())
        hill = np.append(np.clip(1 - np.abs(spot[:-1]) ** 2.4, 0, 1) ** 0.75, -0.32)
        high = (thick * (1 - alone) * base.fullness(whole))[:, None] * hill + (thick * one.own * alone * base.fullness(taper))[:, None] * height
        # One edge of it lies under its neighbour.
        high = high - (np.sin(tilt) * one.wide * whole)[:, None] * across + (lift + 0.1 * one.wide * random.uniform(-1, 1) * apart ** 2)[:, None]
        if tips:
            high = high + (np.interp(x, STEPS, tips.up) * (0.7 + 0.6 * ((tips.seed + 0.4142 * k) % 1)) * np.clip((x - 0.45) / 0.55, 0, 1) ** 2)[:, None]
        if head is not None and one.kind == "under":
            # One of these put a square patch on a temple.
            flat = up_to_the_edge(head, ground, flat, high)
        elif head is not None and bare:
            near = x < 0.4
            flat[near] = up_to_the_edge(head, ground, flat[near], high[near], unit(heading)[near])
        ring = ground.at(flat) + ground.normal(flat) * high[:, :, None]
        if tips and tips.straight:
            # From a third of its length on it leaves the head and goes on through the air, more or less straight.
            line, bent = straightened(guide, tips.straight)
            middle, heading = (np.stack([np.interp(way, STEPS, row[:, i]) for i in range(3)], axis=1) for row in (line, bent))
            heading = unit(heading)
            out = unit(out - heading * (out * heading).sum(axis=1, keepdims=True))
            free = middle[:, None] + crossed(heading, out)[:, None] * (one.wide * whole[:, None] * across)[:, :, None] + out[:, None] * high[:, :, None]
            ring = ring + ramp(x, 0.30, 0.50)[:, None, None] * (free - ring)
        points, faces, maps, beneath = base.closed(ring, ring[0].mean(axis=0), ring[-1].mean(axis=0), x, (spot + 1) / 2, one.across)
        # A root is dark for lying under another lock. One that shows is as light as the rest of the hair.
        shade = (1 - 0.45 * bare) * (1 - getattr(one, "light", 0.0))
        yield points, faces, [tuple((u, v * shade) for u, v in corners) for corners in maps], beneath


def cap(head, ground, columns=76, rows=11):
    """The closed cover under the locks: columns from the top of the head to its edge. It comes down to the skin on the edge itself, and
    one more row goes in under the skin beyond it: up to the edge no scalp shows. It is as light as the locks along the edge, where it
    shows: dark there too, it looked like a band worn round the head."""
    if head.style["bald"]:
        return band(head, ground, columns, rows)
    pick = np.round(np.linspace(0, len(head.line), columns, endpoint=False)).astype(int)
    share = np.concatenate([1 - (1 - np.linspace(0, 1, rows - 1)[1:-1]) ** 1.35, [1.0, 1.025]])
    line = head.line[pick]
    line = line + head.inward[pick] * (0.13 * head.unit * head.combed[pick] / head.skull.radius(line))[:, None]
    # The columns start where they reach the edge without leaving the hair. Behind deep temples that is not the top of the head: from there
    # the cover went over the bare skin of the temples, a band before the hair.
    middle = np.zeros(2)
    while middle[1] < 1.2 and head.within(middle + (line - middle) * share[:-1, None, None]).min() < -0.02 * head.unit:
        middle[1] += 0.1
    spots = middle + (line - middle) * share[:, None, None]
    # Two millimetres over the skin at the least: at one, spots of scalp came through where the skin is not as round as the skull.
    points = head.skull.clear(ground.at(spots) - 0.02 * head.unit * ground.normal(spots), 0.03 * head.unit)
    points[-2], points[-1] = head.skull.at(spots[-2], 0.032 * head.unit), head.skull.at(spots[-1], -0.035 * head.unit)
    v, pole, faces, maps = 0.90 - head.style["hem"] * ramp(share, 0.6, 1.0), len(share) * columns, [], []
    for k in range(columns):
        n = (k + 1) % columns
        faces.append((pole, k, n))
        maps.append(((0.5, 0.98), (0.4, v[0]), (0.6, v[0])))
        for row in range(len(share) - 1):
            a, b = row * columns, (row + 1) * columns
            faces.append((a + k, b + k, b + n, a + n))
            maps.append(((0.4, v[row]), (0.4, v[row + 1]), (0.6, v[row + 1]), (0.6, v[row])))
    return np.concatenate([points.reshape(-1, 3), ground.at(middle[None])]), faces, maps, [False] * len(faces)


def band(head, ground, columns, rows):
    """The cover of a horseshoe of hair: a strip from its upper edge to its lower one, down to the skin on both and a little under it
    beyond them, from one temple round the back to the other."""
    half = len(head.line) // 2
    way = np.linspace(0, 1, columns // 2 + 1)[:-1]
    left = np.concatenate([[1.0], way[:0:-1]])
    line = lambda place: np.stack([np.interp(place, np.arange(half + 1), head.line[:half + 1, k]) for k in (0, 1)], axis=1)
    upper, lower = line(left * head.temple), line(half - left * (half - head.temple))
    share = np.linspace(0, 1, rows)[:, None, None]
    spots = upper * (1 - share) + lower * share
    beyond = 0.03 * head.unit / np.linalg.norm(head.skull.at(lower) - head.skull.at(upper), axis=1).clip(0.3 * head.unit)[:, None]
    spots = np.concatenate([(upper - (lower - upper) * beyond)[None], spots, (lower + (lower - upper) * beyond)[None]])
    spots = np.concatenate([spots, (line(np.zeros(1)) * (1 - share[:, 0]) + line(np.full(1, float(half))) * share[:, 0])[[0, *range(rows), -1], None], spots[:, ::-1] * (-1, 1)], axis=1)
    points = head.skull.clear(ground.at(spots) - 0.02 * head.unit * ground.normal(spots), 0.015 * head.unit)
    for row, height in ((0, -0.035), (1, 0.02), (-2, 0.02), (-1, -0.035)):
        points[row] = head.skull.at(spots[row], height * head.unit)
    count, v, faces, maps = spots.shape[1], 0.35 + 0.55 * np.sin(np.linspace(0, np.pi, len(spots))), [], []
    for row in range(len(spots) - 1):
        for k in range(count - 1):
            a, b = row * count + k, (row + 1) * count + k
            faces.append((a, b, b + 1, a + 1))
            maps.append(((0.4, v[row]), (0.4, v[row + 1]), (0.6, v[row + 1]), (0.6, v[row])))
    return points.reshape(-1, 3), faces, maps, [False] * len(faces)


def shown(points, faces, grain, count=84, solid=None):
    """What of a mesh can be seen from outside, by one who goes round it and looks up from below as far as a child does. Every triangle is
    read at places about as near to each other as `grain` (metres), and from each of `count` sides, and of those all round at the height of
    the head, the places with nothing before them show: (from how many sides each does, where it is, the number of its triangle). `solid`
    is what stands in the way and is not asked about, points and triangles: with no head under it, all of the inside of the hair would show
    through the face."""
    corners, asked = points[faces], len(faces)
    if solid is not None:
        rest = solid[0][solid[1]]
        corners = np.concatenate([corners, rest, rest[:, ::-1]])
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1) / grain
    places, owner = [], []
    for low, steps in ((0, 3), (3, 5), (5, 8), (8, 14)):
        some = np.flatnonzero((longest > low) & ((longest <= steps) | (steps == 14)))
        first, second = np.meshgrid(*[(np.arange(steps) + 1 / 3) / steps] * 2)
        inner = first + second < 1
        shares = np.stack([1 - first[inner] - second[inner], first[inner], second[inner]], axis=1)
        places.append(np.einsum("sk,tkx->tsx", shares, corners[some]).reshape(-1, 3))
        owner.append(np.repeat(some, len(shares)))
    places, owner = np.concatenate(places), np.concatenate(owner)
    # Half the figures do for this, and each measure in a row of its own: a third of the time.
    at = ((places - places.mean(axis=0)) / grain).T.astype(np.float32)
    turned = crossed(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    seen = np.zeros(len(places), int)
    number = np.arange(count) + 0.5
    height, turn = 1 - 1.65 * number / count, np.pi * (1 + 5 ** 0.5) * number
    # And all round from where a head is looked at most, its own height and a little over it: between two of the others there is a way into
    # a gap under a lock, and one looked through the hair there.
    height = np.concatenate([height, np.zeros(72), np.full(36, 0.2)])
    turn = np.concatenate([turn, np.radians(np.arange(0, 360, 5)), np.radians(np.arange(0, 360, 10))])
    for way in np.stack([np.sqrt(1 - height ** 2) * np.cos(turn), np.sqrt(1 - height ** 2) * np.sin(turn), height], axis=1):
        right = unit(crossed(np.array([0, 0, 1.0]), way))
        faced = np.flatnonzero((turned @ way > 0)[owner])
        across, up, near = np.stack([right, crossed(way, right), way]).astype(np.float32) @ at.take(faced, axis=1)
        cell = (across - across.min()).astype(np.int32)
        cell += (cell.max() + 1) * (up - up.min()).astype(np.int32)
        most = np.full(cell.max() + 1, -np.inf, np.float32)
        np.maximum.at(most, cell, near)
        seen[faced] += near > most.take(cell) - 0.6
    mine = owner < asked
    return seen[mine], places[mine], owner[mine]


def seen(made, cover, grain, head=None):
    """The hair without what nobody can see: most of a lock lies on the one below it, and all of its under side on the `head` (points,
    triangles). `made` as `base.Mass.made` gives it, its first `cover` faces those of the cover, which stay: they are what no gap goes
    through. If still too many are left, those that show least go."""
    corners = np.array([len(face) for face in made.faces])
    owner = np.repeat(np.arange(len(made.faces)), corners - 2)
    triangles = np.array([(face[0], face[step], face[step + 1]) for face in made.faces for step in range(1, len(face) - 1)])
    size = np.linalg.norm(crossed(made.points[triangles[:, 1]] - made.points[triangles[:, 0]], made.points[triangles[:, 2]] - made.points[triangles[:, 0]]), axis=1)
    found, _, place = shown(made.points, triangles, grain, solid=head)
    shows = np.bincount(owner, np.bincount(place, found, len(triangles)) / np.bincount(place, minlength=len(triangles)) * size) / np.bincount(owner, size)
    size = np.bincount(owner, size)
    shows[:cover] = np.inf
    order = np.argsort(-shows * size, kind="stable")
    keep = np.zeros(len(shows), bool)
    keep[order[np.cumsum((corners - 2)[order]) <= TRIANGLES_MOST]] = True
    keep &= shows >= 0.015
    faces = [face for face, stays in zip(made.faces, keep) if stays]
    used = np.zeros(len(made.points), bool)
    used[np.concatenate(faces)] = True
    number = np.cumsum(used) - 1
    return SimpleNamespace(points=made.points[used], faces=[tuple(number[list(face)].tolist()) for face in faces], uv=made.uv[np.repeat(keep, corners)], tag=made.tag[used], piece=made.piece[used],
                           triangles=int((corners - 2)[keep].sum()))


def grow(points, faces, eyes, brow, style, hat=None):
    """The hair of a head (skin n x 3 in metres, triangles, the point between the eyes and how far apart they are, the height of the
    brows, the points and triangles of the hat if one is worn): `made` as `base.Mass.made` gives it, tagged by the number of the lock (0 the cover), `whole` the same with what nobody sees,
    `locks`, `head` and `ground`."""
    head = Head(np.asarray(points, float), np.asarray(faces), eyes, brow, style)
    ground, over, mass = head.mass(), dome(head), base.Mass(np.ones(len(style["tones"])))
    hat = hat and Hat(head.skull, *hat)
    pressed = lambda points: hat.under(points, 0.05 * head.unit) if hat else points
    cover = cap(head, ground)
    mass.add((pressed(cover[0]), *cover[1:]), int(np.argsort(style["tones"])[len(style["tones"]) // 2]))
    locks = []
    for one, guide in (*under(head, ground), *leaves(head, ground), *combed(head, ground), *curls(head, over)):
        # What a hat hides from the root to the point is not made.
        if hat and np.isfinite(hat.inside(ground.disc(guide[0]))).all():
            continue
        random = np.random.default_rng((style["seed"], 3, len(locks)))
        locks.append(one)
        # To which side of it, half way, a lock lies higher, or farther back where it lies level: there its map ends, with the light edge.
        middle = len(STEPS) // 2
        higher = float(crossed(unit(guide[1, middle]), unit(guide[2, middle])) @ (0, 0.5, 1)) > 0
        for points, *rest in broad(over if one.kind == "curl" else ground, guide, beside_the_ears(head, one, guide), random, head):
            flip = bool(random.integers(2))
            mass.add((pressed(head.skull.clear(points, 0.012 * head.unit)), *rest), one.tone, flip=not higher if style["rim"] else flip, tag=len(locks))
    whole = mass.made()
    return SimpleNamespace(made=seen(whole, len(cover[1]), 0.042 * head.unit, head.solid), whole=whole, locks=locks, head=head, ground=ground)


def maps(style, size=1024):
    """The colour map and the normal map of a cut, as `base.strand_maps` gives them."""
    return base.strand_maps(style["palette"], style["tones"], size=size, seed=style["seed"], contrast=style["contrast"], bump=style["bump"], rim=style["rim"], under=style["under"])


# ---- in the scene

def between(places, corners):
    """What a place on a triangle has of each of its corners (n x 3, together one), for places (n x 3) and corners (n x 3 x 3)."""
    first, second, to = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], places - corners[:, 0]
    a, b, c, d, e = ((one * other).sum(axis=1) for one, other in ((first, first), (first, second), (second, second), (to, first), (to, second)))
    under = np.maximum(a * c - b * b, 1e-24)
    one, two = (c * d - b * e) / under, (a * e - b * d) / under
    shares = np.clip(np.stack([1 - one - two, one, two], axis=1), 0, 1)
    return shares / shares.sum(axis=1, keepdims=True)


def carried(body, corners, shares):
    """The bones that carry each point of the hair, {bone: shares}: as they carry the skin it grows over, whole with the head and at the
    nape a little with the neck. `corners` (n x 3) are the points of the body round the place under it and `shares` what that place has of
    each. The nearest point of the skin alone would not do: they are far apart at the nape, and when the neck bends the skin between
    them would come through the edge of the hair."""
    names = [group.name for group in body.vertex_groups]
    own, place = np.unique(corners, return_inverse=True)
    found = {}
    for row, number in enumerate(own):
        for item in body.data.vertices[int(number)].groups:
            if item.weight > 0.004:
                found.setdefault(names[item.group], np.zeros(len(own)))[row] = item.weight
    total = np.maximum(sum(found.values()), 1e-9)
    return {bone: ((weight / total)[place.reshape(corners.shape)] * shares).sum(axis=1) for bone, weight in found.items()}


def covers(points, faces, top):
    """Whether a mesh lies over a point: one of its triangles, seen from above, holds it."""
    corners = points[faces][:, :, :2] - top[:2]
    turned = np.stack([corners[:, k, 0] * corners[:, k - 1, 1] - corners[:, k, 1] * corners[:, k - 1, 0] for k in range(3)], axis=1)
    # (One that stands upright holds nothing, though the point be in line with it.)
    holds = ((turned >= 0).all(axis=1) | (turned <= 0).all(axis=1)) & (np.abs(turned.sum(axis=1)) > 1e-12)
    return bool((holds & (points[faces][:, :, 2].min(axis=1) > top[2])).any())


def hat_of(scene, crown):
    """What the character wears over the hair, as one mesh (points, triangles): what goes over the crown of the head, and so not glasses
    that are pushed up on it. None if nothing does."""
    worn = [(scene.points(obj), scene.triangles(obj)[0]) for obj in scene.worn]
    worn = [one for one in worn if covers(*one, crown)]
    starts = np.cumsum([0] + [len(points) for points, _ in worn])
    return (np.concatenate([points for points, _ in worn]), np.concatenate([faces + start for (_, faces), start in zip(worn, starts)])) if worn else None


def apply(scene):
    from mathutils.bvhtree import BVHTree
    from toon_hair_locks import take_off

    start, style, body, at = time.time(), PEOPLE[scene.name], scene.body, scene.marks()
    skin, sides = scene.points(body), scene.triangles(body)[0]
    hair = grow(skin, sides, (at.middle, at.unit), scene.points(scene.brows)[:, 2].max(), style, hat_of(scene, at.crown)).made
    tree = BVHTree.FromPolygons(skin.tolist(), sides.tolist())
    below = [tree.find_nearest(point) for point in hair.points.tolist()]
    corners = sides[[number for _, _, number, _ in below]]
    weights = carried(body, corners, between(np.array([place for place, _, _, _ in below]), skin[corners]))
    take_off(scene, scene.hair)
    obj = scene.add_mesh("Acc_Hair_Short", hair.points, hair.faces, hair.uv, scene.material("Hair_Short", roughness=style["roughness"], two_sided=False), weights)
    colour, normal = maps(style)
    scene.write_map(obj, colour, name="hair-short-colour")
    scene.write_map(obj, normal, "Normal", name="hair-short-normal")
    scene.say("short hair:", len(np.unique(hair.tag)) - 1, "locks,", hair.triangles, "triangles,", round(1000 * (hair.points[:, 2].max() - at.crown[2])), "mm over the skull; moves with", ", ".join(weights), f"({time.time() - start:.1f} s)")
