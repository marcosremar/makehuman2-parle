"""
    License information: data/licenses/makehuman_license.txt

    Hair of large sculpted locks, down to the chin or the shoulders, parted at one side (`toon_hair` gives it to the people of PEOPLE).
    The old hair of the cast is a shell drawn on the skull; this one stands off it. It is grown on the head that is in the scene: a
    volume round the skull (`toon_hair_base.Volume`), a dark cap that closes the scalp, two layers of plain locks that close what
    the ones over them leave open, and then what is seen: a few broad locks that leave the parting and run over the volume, each one
    smooth surface that parts into points only near its end (`sheaf`), shorter ones over them, and the fringe swept over one brow. All
    of one width and one length they read as a row of cords; it is the few broad ones, the deep steps between them and the uneven ends
    that read as hair. Each lock is laid by itself, so at the end two rules go over all of them: a lock that only fills does not come out
    through one that lies over it, and an end of which one sees no more than a flake is pulled in (`tucked`, `tidied`).

    Lengths are shares of the head and tables go round it every 45 degrees (`toon_hair_base`), so a style is only numbers: another
    person gets hair by a new entry in PEOPLE. Nothing here is taken from a Character Creator file, and nothing of the hair the
    character came with is kept (`take_off`).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_hair_base as base  # noqa: E402

# How wide a broad lock is along its length: broad from the parting on, so that no scalp lies open there.
BROAD = ((0, 0.66), (0.10, 0.84), (0.28, 0.98), (0.55, 1.0), (0.74, 0.93), (0.85, 0.77), (0.92, 0.57), (0.965, 0.36), (0.99, 0.17), (1.0, 0.02))
# The layers that only fill what the locks over them leave open, the outermost first.
FILLING = ("temple", "inner", "middle", "under")
# How far a filling lock stays under the one over it (shares of the head). And when what shows of an end is a flake: when it is shorter
# than the first, or than twice its lock is broad, and its breadth between the two others. What is narrower is the rim of a lock that looks
# out beside another; a short broad one belongs to the edge of the hair.
UNDER, FLAKE = 0.006, (0.16, 0.015, 0.05)
ASKED = ("sink", "rise", "most", "aside", "sway", "waves", "phase", "arch", "flick", "swell", "together")
# How wide a broad lock is as a whole, and each of the points it parts into: like brushes, broad, then a round taper.
SHEAF = ((0, 0.66), (0.10, 0.84), (0.28, 0.98), (0.55, 1.0), (0.80, 0.96), (1.0, 0.86))
# The ones that leave the parting at the forehead start narrow: a broad root there stands out over the skin as a block.
SHEAF_FRONT = ((0, 0.26), (0.10, 0.56)) + SHEAF[2:]
TAPER = ((0, 1.0), (0.45, 1.0), (0.64, 0.96), (0.78, 0.84), (0.88, 0.66), (0.95, 0.43), (0.985, 0.22), (1.0, 0.04))
# The same for hair that was cut straight: the points stay broad until shortly before the end.
BLUNT = ((0, 1.0), (0.60, 1.0), (0.76, 0.98), (0.86, 0.90), (0.93, 0.72), (0.97, 0.48), (0.99, 0.26), (1.0, 0.05))
# From the root to the tip. The lighter stretch near the root is the soft band the light leaves round a crown: with hair this rough no
# lock shines by itself.
BROWN = ((0.0, (0.165, 0.092, 0.052)), (0.12, (0.275, 0.162, 0.094)), (0.25, (0.500, 0.318, 0.196)), (0.42, (0.362, 0.217, 0.130)), (0.75, (0.422, 0.258, 0.158)), (1.0, (0.500, 0.318, 0.200)))
DARK = ((0.0, (0.113, 0.083, 0.067)), (0.12, (0.186, 0.139, 0.110)), (0.25, (0.349, 0.273, 0.226)), (0.42, (0.246, 0.189, 0.154)), (0.75, (0.286, 0.220, 0.182)), (1.0, (0.333, 0.260, 0.216)))
FAIR = ((0.0, (0.151, 0.098, 0.062)), (0.12, (0.260, 0.177, 0.116)), (0.25, (0.505, 0.365, 0.248)), (0.42, (0.391, 0.273, 0.180)), (0.75, (0.532, 0.390, 0.266)), (1.0, (0.690, 0.530, 0.375)))
# What a person's numbers may leave out.
CUT = {
    # The sides of the parting on which the hair is combed back from the hairline and over the ear (1 the character's left, -1 the right).
    "bare": (1,),
    # The locks that close the hollow beside the face: from which azimuth to which, on the right and on the left.
    "inner_at": ((-1, 52, 88), (1, 60, 92)),
    # How far before the first broad lock on each side the locks under them begin (degrees, on the left and on the right). Who wears the hair
    # behind the ears has them begin after it, or they hang over the ear.
    "ahead": (14, 12),
    # How the broad locks, the shorter ones and the layers under them swing on their way down: to the sides, and out and in (shares of the
    # head), and how many waves they make from the root to the end.
    "waves": ((0.085, 0.0, 0.85), (0.050, 0.0, 0.85), (0.014, 0.0, 0.9)),
    # Whether they swing as one, as wavy hair does, or each for itself; and how far the waves of the one are ahead of those on the other
    # side of the head (shares of a wave): with none the hair is drawn in all round at one height, as by a string.
    "together": False, "drift": 0.0,
    # How far under the chin the skin is measured (shares of the head): hair that goes down the back has to know the back. And how near it
    # may come to the skin there; none: as near as the volume lets it. The back moves in the clips: hair that hangs down to it needs more
    # room than hair that ends at the neck.
    "down": 0.3, "off": None,
    # How far the broad locks lean, in degrees, at the forehead and at the crown: the front edge of each lies over the back edge of the one
    # before it, as in hair that falls to the side; or, below 0, each over the one behind it, as in hair combed back.
    "roll": (9.5, 4.0),
    # How wide they are at the parting and a tenth of the way on (shares of their breadth), and how far beside it they begin (places of the
    # plan; below 0 beyond it, so that the two sides meet in a crease and one does not look into the parting).
    "root": (0.66, 0.84), "beside": 0.012,
    # How high the locks of the crown stand up at once (share of the hair over the scalp).
    "stand": 0.50,
    # The dark cap under the locks: how many columns it has round the head, and how deep its edge goes into the skin (share of the head).
    # Where no lock lies over that edge it is the hairline one sees, and a little over the skin it looks like a broken line.
    "cap": (40, 0.0),
    # From where to where on their way they part into points, and how those narrow to their ends.
    "parts": (0.34, 0.80), "taper": TAPER,
    # How much the ends follow the neck and not the head, so that they trail when that turns: how much at the most, from how far over the
    # chin, and how far down from there it comes to that (shares of the head). Hair that comes down to the back needs all of it, or it goes
    # into the back when the head is thrown back; and a long way to it, or it bends like a hinge.
    "neck": (1.0, 0.35, 0.60),
}
PEOPLE = {
    "lucia": {
        **CUT,
        # Azimuths of the tables:  back  -135   right  -45   face    45   left   135
        "lift": ((0.190,) * 8, (0.182, 0.184, 0.186, 0.190, 0.186, 0.180, 0.176, 0.178), (0.168, 0.162, 0.156, 0.160, 0.136, 0.130, 0.134, 0.152),
                 (0.160, 0.160, 0.158, 0.128, 0.080, 0.092, 0.122, 0.146), (0.150, 0.172, 0.190, 0.122, 0.054, 0.080, 0.140, 0.152)),
        "wide": ((0.520, 0.610, 0.680, 0.545, 0.500, 0.450, 0.610, 0.580), (0.465, 0.575, 0.680, 0.560, 0.500, 0.445, 0.605, 0.540), (0.375, 0.475, 0.585, 0.530, 0.500, 0.415, 0.525, 0.450),
                 (0.335, 0.400, 0.495, 0.465, 0.500, 0.380, 0.445, 0.385)),
        "levels": ((0.360,) * 8, (0.200,) * 8, (0.050,) * 8, (-0.030, -0.050, -0.090, -0.125, -0.150, -0.115, -0.080, -0.045)),
        # How far down from the crown the scalp goes, by how far round from the face: the hairline (places of the plan).
        "hairline": ((0, 40, 62, 80, 110, 140, 180), (0.300, 0.305, 0.360, 0.450, 0.560, 0.620, 0.620)),
        # The parting: its azimuth, and how far from the crown it runs (places of the plan) from the forehead back.
        "part": 22.0, "part_front": 0.305, "part_back": 0.03,
        # The broad locks that leave the parting. Each: the azimuth it falls at, where on the parting it starts (0 the forehead, 1 the
        # crown), half its breadth (share of the head), into how many points it parts, how far those curl out (or in, below 0), how long
        # it is (1 = to the ends), and how many degrees its ends turn to the face (or to the back, below 0). One that does not fall straight
        # from the parting, but goes round behind the ear, says after these where it is led by: two places, each an azimuth and how far out.
        "masters": ((-60, 0.10, 0.190, 3, -0.02, 0.95, 8), (-97, 0.28, 0.215, 3, 0.13, 0.94, 5), (-136, 0.52, 0.200, 3, 0.03, 0.94, -4), (-170, 0.90, 0.175, 2, 0.10, 0.95, 13),
                    (80, 0.13, 0.185, 3, -0.02, 0.98, 8), (116, 0.36, 0.205, 3, 0.13, 0.94, 3), (155, 0.68, 0.185, 3, 0.01, 0.95, -8)),
        # Shorter ones that lie over those, so that the hair ends at more than one height: the same numbers.
        "short": ((-86, 0.17, 0.105, 2, 0.05, 0.84, 15), (-124, 0.43, 0.100, 2, 0.07, 0.80, 17), (100, 0.20, 0.100, 2, 0.04, 0.76, -14), (139, 0.52, 0.095, 2, 0.07, 0.87, 18)),
        # The fringe, from the forehead back, swept over one brow and each ending lower and farther aside than the one before: the azimuth
        # it ends at, half its breadth, how long it is, how near to the outside of the hair it lies, and into how many points it parts.
        "fringe": ((-20, 0.070, 0.520, 0.88, 2), (-46, 0.110, 0.680, 1.02, 3)),
        "middle": 12, "under": 11, "inner": 3, "temple": 4,
        "wide_lock": 0.098, "thick_lock": 0.060, "palette": BROWN, "tones": (0.78, 0.83, 0.87, 0.91, 0.95, 0.98, 1.0, 1.03, 1.06), "broad": (0.90, 0.96, 1.02), "seed": 11, "roughness": 0.68, "bump": 0.40, "contrast": 0.7,
    },
    # Parted in the middle, straight and dark, combed back behind both ears and down to the neck.
    "dona-rosa": {
        **CUT,
        "lift": ((0.120,) * 8, (0.135, 0.135, 0.130, 0.110, 0.100, 0.110, 0.130, 0.135), (0.142, 0.135, 0.105, 0.065, 0.050, 0.065, 0.105, 0.135), (0.140, 0.120, 0.060, 0.020, 0.015, 0.020, 0.060, 0.120), (0.130, 0.120, 0.050, 0.015, 0.010, 0.015, 0.050, 0.120)),
        "wide": ((0.470, 0.500, 0.460, 0.400, 0.400, 0.400, 0.460, 0.500), (0.420, 0.480, 0.450, 0.400, 0.400, 0.400, 0.450, 0.480), (0.360, 0.445, 0.430, 0.400, 0.400, 0.400, 0.430, 0.445), (0.330, 0.405, 0.390, 0.380, 0.380, 0.380, 0.390, 0.405)),
        "levels": ((0.360,) * 8, (0.200,) * 8, (0.040,) * 8, (-0.130, -0.110, -0.080, -0.080, -0.080, -0.080, -0.080, -0.110)),
        "hairline": ((0, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 110, 140, 180), (0.355, 0.360, 0.385, 0.425, 0.450, 0.470, 0.488, 0.505, 0.520, 0.535, 0.550, 0.580, 0.620, 0.620)), "cap": (72, 0.012),
        "off": 0.02, "part": 0.0, "part_front": 0.330, "part_back": -0.120, "beside": -0.022, "root": (0.54, 0.74), "stand": 0.25, "roll": (-8.9, -5.0), "ahead": (-6, -6),
        # The first on each side comes down to the hairline all the way from the forehead to the ear, and goes behind that.
        "masters": ((-122, 0.0, 0.160, 3, -0.03, 0.95, 2, (-60, 0.615), (-135, 0.433)), (-137, 0.24, 0.170, 3, -0.03, 0.97, 2), (-153, 0.50, 0.170, 3, -0.02, 0.98, -3), (-169, 0.77, 0.150, 2, -0.02, 0.96, -2),
                    (121, 0.0, 0.160, 3, -0.03, 0.94, 2, (60, 0.615), (135, 0.433)), (136, 0.23, 0.170, 3, -0.03, 0.98, 2), (152, 0.48, 0.170, 3, -0.02, 0.97, -3), (171, 0.75, 0.150, 2, -0.02, 0.99, 2)),
        # One on each side fills what the first two leave open between them behind the ear.
        "short": ((-129.5, 0.12, 0.100, 2, 0.0, 0.92, 0), (128.5, 0.12, 0.100, 2, 0.0, 0.93, 0)),
        "fringe": (), "waves": ((0.030, 0.0, 0.8), (0.030, 0.0, 0.8), (0.014, 0.0, 0.9)), "parts": (0.60, 0.95), "taper": BLUNT,
        "middle": 9, "under": 8, "inner": 0, "temple": 0,
        "wide_lock": 0.098, "thick_lock": 0.036, "palette": DARK, "tones": (0.78, 0.83, 0.87, 0.91, 0.95, 0.98, 1.0, 1.03, 1.06), "broad": (0.90, 0.96, 1.02), "seed": 4, "roughness": 0.62, "bump": 0.40, "contrast": 0.7,
    },
    # Long and wavy, a light brown, parted in the middle and falling before the ears; her glasses are pushed up on it.
    "sandra": {
        **CUT,
        "lift": ((0.170,) * 8, (0.168, 0.168, 0.166, 0.160, 0.150, 0.160, 0.166, 0.168), (0.165, 0.160, 0.145, 0.125, 0.105, 0.125, 0.145, 0.160), (0.160, 0.155, 0.135, 0.095, 0.050, 0.095, 0.135, 0.155), (0.155, 0.165, 0.150, 0.095, 0.030, 0.095, 0.150, 0.165)),
        "wide": ((0.500, 0.580, 0.600, 0.500, 0.450, 0.500, 0.600, 0.580), (0.480, 0.590, 0.620, 0.520, 0.450, 0.520, 0.620, 0.590), (0.450, 0.590, 0.600, 0.520, 0.450, 0.520, 0.600, 0.590), (0.430, 0.560, 0.500, 0.460, 0.450, 0.460, 0.500, 0.560)),
        "levels": ((0.360,) * 8, (0.120,) * 8, (-0.130,) * 8, (-0.560, -0.480, -0.290, -0.290, -0.290, -0.290, -0.290, -0.480)), "down": 0.8, "off": 0.05,
        "hairline": ((0, 40, 62, 80, 110, 140, 180), (0.270, 0.275, 0.320, 0.400, 0.500, 0.560, 0.560)),
        "cap": (60, 0.012), "part": 4.0, "part_front": 0.270, "part_back": 0.0, "roll": (11.0, 7.0),
        "masters": ((-62, 0.06, 0.150, 2, 0.05, 0.94, 6), (-92, 0.28, 0.180, 3, 0.06, 0.97, 4), (-126, 0.50, 0.185, 3, 0.05, 0.97, 0), (-160, 0.80, 0.180, 3, 0.05, 0.98, 4),
                    (64, 0.08, 0.150, 2, 0.05, 0.97, 6), (95, 0.30, 0.180, 3, 0.06, 0.94, 4), (129, 0.54, 0.185, 3, 0.05, 0.98, 0), (166, 0.86, 0.180, 3, 0.05, 0.95, -4)),
        "short": ((-76, 0.14, 0.090, 2, 0.06, 0.74, 8), (-110, 0.40, 0.095, 2, 0.06, 0.84, 8), (80, 0.17, 0.090, 2, 0.06, 0.80, 8), (113, 0.42, 0.095, 2, 0.06, 0.76, 8), (148, 0.66, 0.095, 2, 0.06, 0.85, 8)),
        "fringe": ((-44, 0.060, 0.520, 0.95, 2), (46, 0.060, 0.560, 0.95, 2)),
        "waves": ((0.062, 0.036, 2.9), (0.062, 0.036, 2.9), (0.030, 0.022, 2.9)), "together": True, "drift": 0.20, "parts": (0.58, 0.96), "taper": BLUNT,
        "middle": 12, "under": 10, "inner": 2, "temple": 0,
        "wide_lock": 0.098, "thick_lock": 0.045, "palette": FAIR, "tones": (0.78, 0.83, 0.87, 0.91, 0.95, 0.98, 1.0, 1.03, 1.06), "broad": (0.90, 0.96, 1.02), "seed": 7, "roughness": 0.66, "bump": 0.40, "contrast": 0.7,
    },
}


def run(volume, plan, sink=0.0, rise=(1.0, 0.0), most=1.0, aside=0.0, sway=0.0, waves=1.0, phase=0.0, arch=0.0, flick=0.0, swell=0.0, together=False):
    """A path of the plan (n x 2) laid on the volume: its points and the way out at each. `aside` metres it runs beside the path, one
    number or one for each point; `sway` metres it swings to the sides, more and more, and `swell` metres out and in with it, as a wave
    does (counted along the path, or, `together`, by how far down the hair a place is, so that locks side by side swing as one); `sink` metres under the outside; `rise` =
    (share of the way from the scalp it starts at, how much of the path it takes to come up to the share `most`); `arch` metres it
    stands over the volume on its first half, `flick` metres its tip curls out on the last third."""
    count = len(plan)
    x = np.linspace(0, 1, count)
    ahead = base.unit(np.gradient(plan, axis=0))
    beside = np.stack([ahead[:, 1], -ahead[:, 0]], axis=1)
    # The plan is stretched toward the ends of the hair: how many metres a step to the side makes there.
    metres = np.linalg.norm(volume.outside(plan + 0.01 * beside) - volume.outside(plan - 0.01 * beside), axis=1) / 0.02
    down = np.hypot(*plan.T) if together else x
    off = aside + sway * np.sin(2 * np.pi * (waves * down + phase)) * base.smooth_step(down, 0.25, 0.5 if together else 0.9)
    plan = plan + beside * (off / np.maximum(metres, 1e-6))[:, None]
    out = volume.normal(plan)
    share = rise[0] + (most - rise[0]) * base.smooth_step(x, 0, rise[1]) if rise[1] else np.full(count, most)
    over = arch * np.sin(np.pi * np.clip(x / 0.6, 0, 1)) ** 2 + flick * np.clip((x - 0.66) / 0.34, 0, 1) ** 2 - sink * base.smooth_step(x, 0, 0.15)
    over = over + swell * np.cos(2 * np.pi * (waves * down + phase)) * base.smooth_step(down, 0.25, 0.5 if together else 0.6)
    # At the nape the hair lies close to the neck: a lock that sinks or curls in there stops short of the skin.
    room = share * np.linalg.norm(volume.outside(plan) - volume.skin(plan), axis=1)
    return volume.between(plan, share) + out * np.maximum(over, -0.7 * room)[:, None], out


def bow(path, start):
    """The path (n x 3) with its last stretch, from the share `start` of it on, as one clean bend to the same end: the sway and the curl
    of a lock together could fold its tip over."""
    first = int(round(start * (len(path) - 1)))
    begin, end, x = path[first], path[-1], np.linspace(0, 1, len(path) - first)[:, None]
    ahead = begin + base.unit(begin - path[first - 3]) * 0.55 * np.linalg.norm(end - begin)
    return np.concatenate([path[:first], (1 - x) ** 2 * begin + 2 * x * (1 - x) * ahead + x * x * end])


def turned(piece):
    """A piece (as `base.lock` gives it) whose faces look the other way, every point and every corner of the map where it was."""
    points, faces, maps, beneath = piece
    back = lambda around: (around[0], *around[:0:-1])
    return points, [back(face) for face in faces], [back(corners) for corners in maps], beneath


def sheaf(volume, one, random):
    """A broad lock: one smooth surface laid on the round of the head from the parting down, that parts into `points` as it nears its
    ends. Each point is a closed lock of its own that has the shape of the whole at the root, edge to edge with the next, and little by
    little one of its own: narrower, round, with its own length and curl. Gives one piece (as `base.lock`) for each."""
    words = {name: getattr(one, name) for name in ASKED if hasattr(one, name)}
    count, rows = one.points, len(one.plan)
    x = np.linspace(0, 1, rows)
    whole = np.clip(base.through(*(np.array(row, float) for row in zip(*one.widths)), x), 0.015, None)
    alone, apart = base.smooth_step(x, *one.parts), base.smooth_step(x, 0.45, 1.0)
    taper = np.clip(base.through(*(np.array(row, float) for row in zip(*one.taper)), x), 0.015, None)
    # Where a lock combed back along the forehead has its front edge, that comes down to the skin: else one looks under it.
    down = one.hem * (1 - base.smooth_step(x, 0.42, 0.62))
    ring_x, _ = base.lens(np.zeros(1), one.across, one.under, 0, 0.0, 0.0)
    # Every point has its rings at the same places of the way, or they would not lie edge to edge.
    along = base.even(run(volume, one.plan, **words)[0], one.stations, x, bends=1.5, ends=1.5)[1][:, 0]
    at = lambda rows: np.stack([np.interp(along, x, column) for column in rows.reshape(len(x), -1).T], axis=1).reshape(len(along), *rows.shape[1:])
    edges = np.concatenate([[0], np.cumsum(random.uniform(0.7, 1.3, count))])
    edges = 2 * edges / edges[-1] - 1
    for k in range(count):
        place, half = (edges[k] + edges[k + 1]) / 2, (edges[k + 1] - edges[k]) / 2
        # The points of one lock are not of one breadth, nor of one length, and each turns its own way.
        length, away, curl = 1 + one.uneven * random.uniform(-1, 1), one.spread * place + random.uniform(-0.05, 0.05), one.curl * random.uniform(-1, 1)
        # A tip that curls out turns up again as well.
        plan = one.plan * (1 + (length - 1) * apart - one.hook * np.clip((x - 0.74) / 0.26, 0, 1) ** 2)[:, None]
        lines, outs = [], []
        for across in ring_x:
            mine = (place + away * apart * apart) + half * across * (1 + one.lap * alone) * (taper * alone + 1 - alone)
            most = words.get("most", 1.0) - 0.90 * down * np.clip((one.front * (place + half * across) - 0.1) / 0.9, 0, 1) ** 2 if one.hem else words.get("most", 1.0)
            points, out = run(volume, plan, **{**words, "aside": words.get("aside", 0) + one.wide * whole * mine, "flick": words.get("flick", 0) + curl, "most": most})
            lines.append(points), outs.append(out)
        lines, outs = np.stack(lines, axis=1), base.unit(np.stack(outs, axis=1))
        middle = lines[:, :one.across + 1].mean(axis=1)
        lines = lines + (bow(middle, 0.62) - middle)[:, None]
        own, mine_taper, tilt = at(alone), at(taper), np.radians(one.roll + one.twist * along)
        _, height = base.lens(along, one.across, one.under, 1, one.deep, 0.5 * random.random())
        # The height of the whole lock where this one lies in it: one soft hill, and a furrow that grows between its points.
        spot = place + half * ring_x
        hill = np.clip(1 - np.abs(spot) ** 2.4, 0, 1) ** 0.75
        hill[one.across + 1:] = -0.32
        thick = one.thick * base.fullness(at(whole))
        high = (1 - own)[:, None] * hill * thick[:, None] + own[:, None] * height * (one.thick * one.own * base.fullness(mine_taper))[:, None]
        high = high - (np.sin(tilt) * one.wide * at(whole))[:, None] * spot
        lines, outs = at(lines), at(outs)
        # Square to the way it goes: where a tip curls out, the way out of the head is no longer the way out of the lock. Each line across
        # by itself, so that the edge one point shares with the next stays one.
        ahead = base.unit(np.gradient(lines, axis=0))
        ring = lines + base.unit(outs - ahead * (outs * ahead).sum(axis=2, keepdims=True)) * high[:, :, None]
        # `run` counts to the right of the way and `base.lock` to the left of it, so these rings go round the other way: left as `closed`
        # gives them the faces look inwards, and the game, which draws the front of a face only, shows the inside of the lock.
        yield turned(base.closed(ring, ring[0].mean(axis=0), ring[-1].mean(axis=0), along, (spot + 1) / 2, one.across))


def cap(volume, border, hollow, columns=40, deep=0.0, rows=9, share=0.62):
    """The dark skin of hair that closes the scalp under the locks: a shell between the skull and the outside of the hair that comes
    down to the scalp at `border` (how far from the crown it goes, by azimuth in degrees) and lies lower where `hollow` (places of the
    plan -> 0..1) is small, along the parting. With `deep` (metres) it goes on beyond that edge and into the skin."""
    azimuth = np.arange(columns) * 360 / columns - 180
    edge = border(azimuth)
    points, faces, maps = [volume.between(np.zeros((1, 2)), np.array([share * hollow(np.zeros((1, 2)))[0]]))], [], []
    for row in range(1, rows + 1):
        x = row / rows
        places = volume.place(azimuth, edge * x)
        points.append(volume.between(places, 0.10 + (share * hollow(places) - 0.10) * (1 - base.smooth_step(x, 0.45, 1.0))))
    if deep:
        rows, places = rows + 1, volume.place(azimuth, edge + 0.03)
        points.append(volume.skin(places) - volume.normal(places) * deep)
    points = np.concatenate(points)
    for k in range(columns):
        n = (k + 1) % columns
        faces.append((0, 1 + k, 1 + n))
        maps.append(((0.5, 0.98), (0.4, 0.9), (0.5, 0.9)))
        for row in range(rows - 1):
            a, b = 1 + row * columns, 1 + (row + 1) * columns
            faces.append((a + k, b + k, b + n, a + n))
            maps.append(((0.4, 0.9 - 0.08 * row), (0.4, 0.82 - 0.08 * row), (0.5, 0.82 - 0.08 * row), (0.5, 0.9 - 0.08 * row)))
    return points, faces, maps, [True] * len(faces)


def plans(volume, style, random):
    """Every lock of the style: its path in the plan and how it is built, the lowest layer first."""
    part, size = style["part"], volume.head.size
    line = np.array([np.sin(np.radians(part)), np.cos(np.radians(part))])
    wide, thick = style["wide_lock"] * size, style["thick_lock"] * size
    shake = lambda much: random.uniform(-much, much)
    border = lambda azimuth: np.interp(abs(azimuth), *style["hairline"])
    masters, (low_sway, low_swell, low_waves), one_beat = style["masters"], style["waves"][2], style["together"]
    beat = lambda own, azimuth: 0.05 * np.sin(9 * own) + style["drift"] * np.sin(np.radians(azimuth)) if one_beat else own
    broad = ((0, style["root"][0]), (0.10, style["root"][1])) + SHEAF[2:]
    first, last = min(one[0] for one in masters if one[0] > 0) - style["ahead"][0], 360 + max(one[0] for one in masters if one[0] < 0) + style["ahead"][1]
    # Two layers that only close what the broad locks leave open: broad too, darker, falling straight.
    for layer, count, start, sink in (("under", style["under"], 0.50, 0.075), ("middle", style["middle"], 0.27, 0.034)):
        for k in range(count):
            azimuth = first + (last - first) * (k + 0.5) / count + shake(3)
            # Toward the face on each side: right of the back that is a smaller azimuth, left of it a bigger one.
            fore = -1 if azimuth < 180 else 1
            path = base.bend(volume.place(azimuth, start), volume.place(azimuth, start + 0.2), volume.place(azimuth - fore * (6 + shake(4)), 0.75), volume.place(azimuth + fore * (4 + shake(4)), 0.93 + shake(0.03)))
            yield SimpleNamespace(layer=layer, plan=path, sink=sink * size, rise=(0.7, 0.25), sway=low_sway * size, swell=low_swell * size, waves=low_waves, phase=beat(random.random(), azimuth), together=one_beat, wide=wide * 1.35, thick=thick * 0.8, roll=shake(7), twist=shake(10),
                                  tone=(0, 2) if layer == "under" else (1, 4), stations=9 if layer == "under" else 12, across=5 if layer == "under" else 6, under=1, grooves=1, widths=BROAD)
    # Close to the face on both sides, so that between it and the long locks there is hair and not a hollow.
    for sign, near, far in style["inner_at"]:
        for k in range(style["inner"]):
            azimuth = sign * (near + (far - near) * k / max(style["inner"] - 1, 1) + shake(2))
            start = border(azimuth)
            path = base.bend(volume.place(azimuth - sign * 2, start - 0.02), volume.place(azimuth, start + 0.12), volume.place(azimuth + sign * 6, 0.80), volume.place(azimuth - sign * shake(4), 0.93 + shake(0.03)))
            yield SimpleNamespace(layer="inner", plan=path, rise=(0.10, 0.35), most=0.54 + 0.10 * k / style["inner"], sway=0.014 * size, waves=1.0, phase=random.random(), wide=wide * 1.05, thick=thick * 0.7, roll=sign * -6.0, twist=shake(10),
                                  tone=(1, 4), stations=12, across=6, under=1, grooves=1, widths=BROAD)
    # From the hairline of a bare side up and back over the ear, under the locks of the parting.
    for sign, k in ((sign, k) for sign in style["bare"] for k in range(style["temple"])):
        q = k / max(style["temple"] - 1, 1)
        root = part + 5 * sign + (86 * sign - part - 5 * sign) * q
        path = base.bend(volume.place(root, border(root) + 0.012), volume.place(root + sign * 16, border(root) - 0.05), volume.place(root + sign * (34 - 8 * q), 0.60), volume.place(root + sign * (44 - 14 * q) + shake(3), 0.97 + shake(0.04)))
        yield SimpleNamespace(layer="temple", plan=path, rise=(0.05, 0.50), most=0.80, sway=0.014 * size, waves=0.9, phase=random.random(), wide=wide * 1.10, thick=thick * 0.7, roll=-7.0 * sign, twist=shake(8),
                              tone=(3, 6), stations=15, across=7, under=1, grooves=2, widths=BROAD)
    for number, (azimuth, along, half, points, flick, reach, lean, *led) in enumerate(masters + style["short"]):
        short = number >= len(masters)
        sign = 1 if azimuth > 0 else -1
        square = sign * np.array([line[1], -line[0]])
        root = line * (style["part_front"] + (style["part_back"] - style["part_front"]) * along) + square * style["beside"]
        away = base.unit((1 - along) * square + along * volume.place(azimuth, 1.0))
        ahead, before = (volume.place(*place) for place in led) if led else (root + away * 0.26, volume.place(azimuth + sign * 15, 0.60 * min(reach / 0.9, 1)))
        path = base.bend(root, ahead, before, volume.place(azimuth - sign * lean, reach))
        # The locks of the crown stand up at once; those of the forehead come out of the skin.
        up = min(along / 0.35, 1)
        phase, tone, (sway, swell, waves) = 0.12 + 0.13 * number + shake(0.05), int(random.integers(4, len(style["tones"]) - 2)), style["waves"][short]
        yield SimpleNamespace(layer="short" if short else "master", points=points, plan=path, rise=(0.05 + style["stand"] * up, 0.30 - 0.10 * up), sway=sway * size, swell=swell * size, waves=waves, phase=beat(phase, azimuth), together=one_beat, arch=0.012 * size,
                              sink=-0.022 * size if short else 0, flick=flick * size, hook=0.22 * max(flick, 0), curl=0.02 * size, uneven=0.06, spread=0.14, lap=0.10, parts=(style["parts"][0] + shake(0.08), style["parts"][1]), taper=style["taper"], front=-sign, hem=max(1 - along / 0.15, 0) if led else 0,
                              wide=half * size, thick=thick * (0.80 + 0.9 * half), own=0.85,
                              roll=sign * (style["roll"][0] + (style["roll"][1] - style["roll"][0]) * along + shake(2.5)), twist=sign * (-4 + shake(6)), stations=18 if short else 24, across=6, under=1, deep=(0.0, 0.25), broad=int(random.integers(len(style["broad"]))),
                              widths=broad if up > 0.6 else SHEAF_FRONT)
    for k, (azimuth, half, reach, most, points) in enumerate(style["fringe"]):
        # Out of the parting to the side, then down: the shortest nearest to the forehead, the next over it and farther back.
        sign = 1 if azimuth > 0 else -1
        root, end = line * (style["part_front"] + 0.012 - 0.022 * k) + sign * np.array([line[1], -line[0]]) * 0.004, volume.place(azimuth, reach)
        path = base.bend(root, root + np.array([sign * 0.11, 0.075 - 0.012 * k]), end - 0.32 * base.unit(end - root) * np.linalg.norm(end - root) - np.array([sign * 0.02, 0.05]), end)
        yield SimpleNamespace(layer="fringe", points=points, plan=path, most=most, sink=0, rise=(0.12, 0.30), sway=0.012 * size, waves=0.8, phase=0.3 + shake(0.05), flick=0.0, hook=0.0, curl=0.012 * size, uneven=0.16, spread=0.22, lap=0.10,
                              parts=(0.30, 0.75), taper=TAPER, front=1, hem=0, wide=half * size, thick=thick * (0.6 + 2.0 * half), own=0.9, roll=-6.0 * sign, twist=8.0 * sign, stations=16, across=6, under=1, deep=(0.0, 0.25), broad=int(random.integers(len(style["broad"]))), widths=SHEAF_FRONT)


def off_the_skin(head, points, room, most=0.08):
    """The points under the chin that lie in the neck or in the back, or nearer to them than `room` metres, moved straight away from the axis
    of the head till they are out: the volume knows the body at the heights of its levels only, and between two of them a back may stand
    out further. No more than `most` of the head: hair that lies deeper in a shoulder has to end above it, not to stand off beside it."""
    away = points[:, :2] - head.axis
    far = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
    lack = head.reach(np.degrees(np.arctan2(away[:, 0], -away[:, 1])), points[:, 2]) + room - far
    push = np.clip(lack, 0, most * head.size) * base.smooth_step(head.chin[2] + 0.10 * head.size - points[:, 2], 0, 0.10 * head.size)
    return points + np.pad(away / far[:, None] * push[:, None], ((0, 0), (0, 1)))


def spots(corners, grain):
    """Places on triangles (t x 3 x any), no further apart than `grain`: how much of each corner is in them (n x 3), whose they are (n)."""
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
    # In rows along the longest edge: most triangles of a lock are long and thin.
    turn = (edges.argmax(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = np.moveaxis(np.take_along_axis(corners, turn[:, :, None], axis=1), 1, 0)
    long = np.maximum(edges.max(axis=1), 1e-9)
    along, rest = (b - a) / long[:, None], c - a
    high = np.linalg.norm(rest - along * (rest * along).sum(axis=1, keepdims=True), axis=1)
    steps = np.ceil(np.stack([long, high], axis=1) / grain).clip(1, 60).astype(int)
    shares, owner = [], []
    for columns, rows in np.unique(steps, axis=0):
        some = np.flatnonzero((steps == (columns, rows)).all(axis=1))
        x, y = np.meshgrid((np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows)
        x, y = (x * (1 - y)).ravel(), y.ravel()
        shares.append(np.moveaxis(np.stack([1 - x - y, x, y], axis=1)[:, np.argsort(turn[some], axis=1)], 0, 1).reshape(-1, 3))
        owner.append(np.repeat(some, len(x)))
    return np.concatenate(shares), np.concatenate(owner)


class Sheet:
    """The outside of some locks: the triangle furthest out of the head at each place round it. The places are those of a plan of the head
    seen from above, as in `toon_hair_base.Volume`, but in metres from the crown down."""

    def __init__(self, head, wide):
        self.head, self.cell, self.wide = head, 0.012 * head.size, wide
        self.count = int(2 * wide / self.cell) + 2
        self.far, self.owner, self.corners = np.full(self.count ** 2, -np.inf), np.full(self.count ** 2, -1), np.zeros((0, 3, 3))

    def flat(self, points):
        """Where the points (n x 3) lie on the plan (n x 2), how far out of the head they are there, and which way that is: away from the
        middle of the skull, and under that straight away from the axis."""
        away, turning = points - self.head.middle, 0.55 * self.head.size
        beside, low = np.hypot(away[:, 0], away[:, 1]), away[:, 2] < 0
        down = np.where(low, np.pi / 2 * turning - away[:, 2], np.arctan2(beside, away[:, 2]) * turning)
        return away[:, :2] * (1, -1) * (down / np.maximum(beside, 1e-9))[:, None], np.where(low, beside, np.linalg.norm(away, axis=1)), base.unit(away * np.where(low[:, None], (1, 1, 0), 1))

    def cells(self, places):
        column, row = np.clip(((places + self.wide) / self.cell).astype(int), 0, self.count - 1).T
        return column * self.count + row

    def add(self, corners):
        """More triangles (t x 3 x 3); those that look into the head do not count."""
        places, _, way = (rows.reshape(len(corners), 3, -1) for rows in self.flat(corners.reshape(-1, 3)))
        out = (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * way.sum(axis=1)).sum(axis=1) > 0
        corners = corners[out]
        # As close as the plan needs them, which is stretched toward the ends of the hair.
        shares, owner = spots(np.concatenate([corners, places[out]], axis=2), 0.85 * self.cell)
        places, far, _ = self.flat(np.einsum("sk,skx->sx", shares, corners[owner]))
        order = np.argsort(far)
        cell, most, whose = self.cells(places)[order], np.full(len(self.far), -np.inf), np.full(len(self.far), -1)
        most[cell], whose[cell] = far[order], owner[order]
        better = most > self.far
        self.far, self.owner = np.where(better, most, self.far), np.where(better, whose + len(self.corners), self.owner)
        self.corners = np.concatenate([self.corners, corners])

    def before(self, points):
        """How far the points stand out before the sheet (below 0 under it, -inf where there is none), and which way out is."""
        places, far, way = self.flat(points)
        cell = self.cells(places)
        there = self.owner[cell] >= 0
        a, b, c = np.moveaxis(self.corners[self.owner[cell[there]]], 1, 0)
        normal, found = base.unit(np.cross(b - a, c - a)), np.full(len(points), -np.inf)
        # Where the triangle itself is on that way, not only its cell.
        exact = far[there] + (normal * (a - points[there])).sum(axis=1) / np.maximum((normal * way[there]).sum(axis=1), 0.2)
        found[there] = far[there] - np.clip(exact, self.far[cell[there]] - 2 * self.cell, self.far[cell[there]] + self.cell)
        return found, way


def parts_of(made, sizes):
    """How a hair is put together, a cap and then pieces as `base.closed` gives them (`sizes`: of each its stations, and into how many the
    outside and the under side are cut): `corners` (its triangles), `piece` and `lock` (of each point), `row` (of each triangle: between which two
    stations it lies on the outside of its piece, -1 if elsewhere), and for each piece `rings` (the points of its outside, stations - 1 x
    across + 1), `tips` (its last point) and `wide` (how many points a ring has)."""
    cut = np.array([len(face) for face in made.faces]) - 2
    corners = np.array([(face[0], face[step], face[step + 1]) for face in made.faces for step in range(1, len(face) - 1)])
    first, rings, tips, wide = np.unique(made.piece, return_index=True)[1][1:], [], [], []
    rows = [np.full(len(made.faces) - sum(stations * (across + under + 1) for stations, across, under in sizes), -1)]
    for start, (stations, across, under) in zip(first, sizes):
        wide.append(across + under + 3)
        rings.append(start + np.arange(stations - 1)[:, None] * wide[-1] + np.arange(across + 1))
        tips.append(start + (stations - 1) * wide[-1])
        # The faces of a ring one after the other, the outside first; the last ring of them closes the root.
        row = np.repeat(np.arange(stations)[:, None], across + under + 1, axis=1)
        row[:, across:], row[-1] = -1, -1
        rows.append(row.ravel())
    return SimpleNamespace(corners=corners, piece=made.piece, lock=made.tag, row=np.repeat(np.concatenate(rows), cut), rings=rings, tips=tips, wide=wide)


def pushed_in(parts, points, corners, lack, ways):
    """The points of the hair, some of them moved in: `corners` says which ones (n x 3, the corners of n triangles), `lack` how far each of
    those has to go (n x 3), against which of the `ways` (n x 3). What is near on the same lock goes along, all the points it parts into,
    or the lock gets a dent there, its under side comes out through the outside, and it comes apart where it is one surface."""
    need, way = np.zeros(len(points)), np.zeros((len(points), 3))
    # In this order what is asked of a point last is the most.
    order = np.argsort(lack, axis=None)
    need[corners.ravel()[order]], way[corners.ravel()[order]] = lack.ravel()[order], ways[order // 3]
    for lock in np.unique(parts.lock[need > 0]):
        own = np.flatnonzero(parts.lock == lock)
        share = need[own] - 0.5 * np.linalg.norm(points[own][:, None] - points[own][None], axis=2)
        need[own], way[own] = share.max(axis=1).clip(0), way[own[share.argmax(axis=1)]]
    return points - way * need[:, None]


def tucked(head, parts, points, layer, rounds=8):
    """The points of the hair, those of the FILLING locks moved in to where they lie under what is over them; `layer` names the one of each
    point. The broad locks bend in toward their ends and the filling ones follow the volume: there they came out through them, as plates
    over half a cheek."""
    triangles, room = parts.corners, UNDER * head.size
    whose = layer[triangles[:, 0]]
    sheet = Sheet(head, np.abs(points - head.middle).max() + 0.6 * head.size)
    sheet.add(points[triangles[~np.isin(whose, FILLING + ("cap",))]])
    for name in FILLING:
        mine = triangles[whose == name]
        if not len(mine):
            continue
        shares, owner = spots(points[mine], sheet.cell)
        for _ in range(rounds):
            lack, way = sheet.before(np.einsum("sk,skx->sx", shares, points[mine[owner]]))
            bad = lack > -0.95 * room
            if not bad.any():
                break
            points = pushed_in(parts, points, mine[owner[bad]], (lack[bad] + room)[:, None] * np.minimum(1, 3 * shares[bad]), way[bad])
        if name != FILLING[-1]:
            sheet.add(points[mine])
    return points


def patches(picture, most=0.7):
    """The patches of a picture (h x w, who is seen in each cell): in which one each cell is (h x w), and for each of those how many cells it
    has and who is round it, along `most` of its edge or more (0 if nobody is)."""
    who = np.pad(picture, 1)
    cells = np.arange(who.size).reshape(who.shape)
    who, mark = who.ravel(), cells.ravel().copy()
    a, b = np.concatenate([[cells[:, 1:].ravel(), cells[:, :-1].ravel()], [cells[1:].ravel(), cells[:-1].ravel()]], axis=1)
    alike = who[a] == who[b]
    while True:
        # The highest number of the two goes to both, and from there to all that had theirs.
        highest, new = np.maximum(mark[a[alike]], mark[b[alike]]), mark.copy()
        np.maximum.at(new, mark[a[alike]], highest)
        np.maximum.at(new, mark[b[alike]], highest)
        new = new[new[mark]]
        if np.array_equal(new, mark):
            break
        mark = new
    # Along the edges between patches: how often each of them meets whom.
    mine, theirs = np.concatenate([mark[a[~alike]], mark[b[~alike]]]), np.concatenate([who[b[~alike]], who[a[~alike]]])
    least, span = theirs.min(initial=0), np.ptp(theirs) + 1 if len(theirs) else 1
    met, times = np.unique(mine * span + theirs - least, return_counts=True)
    round_it = np.zeros(who.size, int)
    chief = times >= most * np.bincount(mine, minlength=who.size)[met // span]
    round_it[met[chief] // span] = met[chief] % span + least
    return mark[cells[1:-1, 1:-1]], np.bincount(mark, minlength=who.size), round_it


def looked_at(head, parts, points, filling):
    """The hair as one sees it who goes round the head and looks a little down on it or a little up. Gives of the end of each piece how long
    it shows along the piece, as far as a third of its breadth does, and how wide (n x 2, metres; the middle value of the sides from which
    it shows at all, 0 if from none). And where a piece comes through another: a patch close before that other lock and with it round about.
    Which corners, how far they have to go, and the way to the eye (as `pushed_in` takes them)."""
    grain, corners = 0.012 * head.size, points[parts.corners]
    shares, owner = spots(corners, grain)
    turned = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(turned, axis=1)
    places = np.asarray(np.concatenate([np.einsum("sk,skx->sx", shares, corners[owner]), head.skin[::4]]) - head.middle, np.float32)
    area = (size / 2 / np.bincount(owner, minlength=len(corners)))[owner]
    # Whom one sees at each place: a lock by its number, 0 for what is no lock.
    mine, fills = parts.piece[parts.corners[:, 0]], np.append(False, filling)
    whose = np.zeros(len(places), int)
    whose[:len(owner)] = mine[owner]
    # The rows of all the pieces one after the other: each is what lies between two stations of a lock.
    count = np.array([len(rings) for rings in parts.rings])
    first, long, least = np.cumsum(count) - count, [], []
    for rings, tip in zip(parts.rings, parts.tips):
        middle = np.concatenate([points[rings].mean(axis=1), points[tip][None]])
        long.append(np.linalg.norm(np.diff(middle, axis=0), axis=1))
        broad = np.append(np.linalg.norm(points[rings[:, 0]] - points[rings[:, -1]], axis=1), 0)
        least.append(np.maximum((broad[1:] + broad[:-1]) / 6, 0.006 * head.size) * long[-1])
    row, found, wrong = np.where(parts.row >= 0, first[mine - 1] + parts.row, -1)[owner], [[] for _ in count], []
    for tilt in (-12, 10):
        for azimuth in range(0, 360, 40):
            turn, lean = np.radians(azimuth), np.radians(tilt)
            way = np.array([np.sin(turn) * np.cos(lean), -np.cos(turn) * np.cos(lean), np.sin(lean)])
            right = np.array([np.cos(turn), np.sin(turn), 0])
            faced = turned @ way > 0
            here = np.concatenate([np.flatnonzero(faced[owner]), np.arange(len(owner), len(places))])
            across, up, near = np.stack([right, np.cross(way, right), way]).astype(np.float32) @ places[here].T
            across, up = (((some - some.min()) / (1.25 * grain)).astype(int) for some in (across, up))
            cell, shape = up * (across.max() + 1) + across, (up.max() + 1, across.max() + 1)
            order, picture, most = np.argsort(near), np.zeros(shape, int), np.full(shape, -np.inf, np.float32)
            picture.flat[cell[order]], most.flat[cell[order]] = whose[here[order]], near[order]
            shows = near > most.flat[cell] - grain
            # An end that shows.
            some = here[shows & (here < len(owner))]
            seen = np.bincount(row[some][row[some] >= 0], area[some][row[some] >= 0], count.sum())
            for piece, (start, rows) in enumerate(zip(first, count)):
                there = seen[start:start + rows] > least[piece]
                # The very tip is too thin to be found.
                if there[-3:].any():
                    hidden = np.flatnonzero(~there[:np.flatnonzero(there)[-1]])
                    begin = hidden[-1] + 1 if len(hidden) else 0
                    found[piece].append((long[piece][begin:].sum(), seen[start + begin:start + rows].sum() / long[piece][begin:].sum()))
            # A patch in the middle of another lock, whose outside is close behind and not too much aslant to judge by. Between two others a
            # lock shows by right, and so does a short one that lies on a broad one all along: it has to be a small patch. But of locks that
            # only fill, taken together, there is to be none at all in the middle of a broad one.
            patch, count_of, round_it = patches(picture)
            other = np.where(count_of[patch] < FLAKE[0] * FLAKE[2] / 0.015 ** 2, round_it[patch], 0)
            patch, count_of, round_it = patches(np.where(fills[picture], -1, picture))
            other = np.where(fills[picture] & (round_it[patch] > 0), round_it[patch], other).flat[cell]
            below = (other > 0) & (whose[here] == other)
            below[below] = (row[here[below]] >= 0) & (turned[owner[here[below]]] @ way > 0.3 * size[owner[here[below]]])
            order = order[below[order]]
            behind = np.full(shape, -np.inf, np.float32)
            behind.flat[cell[order]] = near[order]
            out = near - behind.flat[cell]
            bad = (other > 0) & (whose[here] != other) & (whose[here] != 0) & (out > 0) & (out < 0.06 * head.size)
            wrong.append((here[bad], out[bad], np.tile(way, (bad.sum(), 1))))
    # Of all the sides from which one sees a place too far out, the one from which it is the least.
    some, out, ways = (np.concatenate(rows) for rows in zip(*wrong))
    order = np.lexsort((out, some))
    order = order[np.unique(some[order], return_index=True)[1]]
    some, lack = some[order], (out[order, None] + UNDER * head.size) * np.minimum(1, 3 * shares[some[order]])
    return np.array([np.median(rows, axis=0) if rows else (0.0, 0.0) for rows in found]), (parts.corners[owner[some]], lack, ways[order])


def tidied(head, parts, points, layer, rounds=6):
    """The points of the hair without two faults that one sees at once: a lock that comes through the one over it, as a corner in the middle
    of its smooth outside, is moved in; and an end of which no more than a FLAKE shows is pulled in. A tip that looks out from under
    another lock for a centimetre does not read as hair, it hangs there and catches the light. (What the filling locks show in the gaps
    between the others is what they are for.)"""
    filling = np.isin(layer[parts.tips], FILLING)
    broad = np.array([np.linalg.norm(points[rings[:, 0]] - points[rings[:, -1]], axis=1).max() for rings in parts.rings])
    for step in range(1, rounds + 1):
        ends, wrong = looked_at(head, parts, points, filling)
        shows, wide = ends.T
        flakes = np.flatnonzero(~filling & (shows > 0) & (shows < np.minimum(2 * broad, FLAKE[0] * head.size)) & (wide > FLAKE[1] * head.size) & (wide < FLAKE[2] * head.size))
        if not len(flakes) and not len(wrong[1]):
            break
        points = pushed_in(parts, points, *wrong)
        for piece in flakes:
            mine = parts.piece == piece + 1
            # Further each time: what comes next may look out beside the other lock as well.
            points[mine] = pulled_in(points[mine], parts.wide[piece], shows[piece] + 0.03 * step * head.size)
    return points


def pulled_in(points, wide, much):
    """The points of a piece (as `base.closed` gives them, `wide` to a ring) that ends `much` metres sooner: on its last stretch, three times
    as long as that, the rings slide back along it, the more the nearer to the end, and keep their shape."""
    rings, end = points[:-4].reshape(-1, wide, 3), points[-4]
    middle = np.concatenate([rings.mean(axis=1), end[None]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    much = min(much, along[-1] / 3)
    back = along - much * base.smooth_step(along, along[-1] - 3 * much, along[-1])
    moved = np.stack([np.interp(back, along, column) for column in middle.T], axis=1) - middle
    return np.concatenate([(rings + moved[:-1, None]).reshape(-1, 3), points[-4:-2] + moved[-1], points[-2:]])


def strips(style):
    """How light each strip of the map is and how wide next to the others: narrow ones for the locks, then broad ones for the bodies."""
    return style["tones"] + style["broad"], np.array([1.0] * len(style["tones"]) + [3.0] * len(style["broad"]))


def grow(head, style):
    """The whole hair of a style on a head: `made` as `toon_hair_base.Mass.made` gives it, `volume`, `locks` (their plans), `parts` (see
    `parts_of`)."""
    random = np.random.default_rng(style["seed"])
    volume = base.Volume(head, style["lift"], style["wide"], style["levels"])
    mass = base.Mass(strips(style)[1])
    border = lambda azimuth: np.interp(np.abs(azimuth), *style["hairline"])
    turn = np.radians(style["part"])
    line = np.array([np.sin(turn), np.cos(turn)])
    # Along the parting the locks start low: the cap has to lie lower still.
    hollow = lambda places: 1 - 0.75 * np.exp(-((places @ np.array([line[1], -line[0]])) / 0.085) ** 2) * base.smooth_step(places @ line, -0.02, 0.10)
    mass.add(cap(volume, border, hollow, style["cap"][0], style["cap"][1] * head.size), dark=True)
    locks = list(plans(volume, style, random))
    for number, one in enumerate(locks, 1):
        if hasattr(one, "broad"):
            strip, flip = len(style["tones"]) + one.broad, bool(random.integers(2))
            for piece in sheaf(volume, one, random):
                mass.add(piece, strip, flip=flip, tag=number)
            continue
        points, out = run(volume, one.plan, **{name: getattr(one, name) for name in ASKED if hasattr(one, name)})
        piece = base.lock(points, out, one.wide, one.thick, one.stations, one.across, one.under, one.roll, one.twist, one.grooves, getattr(one, "deep", 0.24), random.random(), getattr(one, "widths", base.WIDTHS), getattr(one, "ends", 2.0))
        mass.add(piece, int(random.integers(*one.tone)), flip=bool(random.integers(2)), tag=number)
    made = mass.made()
    if style["off"] is not None:
        made.points = off_the_skin(head, made.points, style["off"] * head.size)
    parts = parts_of(made, [(one.stations, one.across, one.under) for one in locks for _ in range(getattr(one, "points", 1))])
    layer = np.array(["cap"] + [one.layer for one in locks])[made.tag]
    made.points = tidied(head, parts, tucked(head, parts, made.points, layer), layer)
    return SimpleNamespace(made=made, volume=volume, locks=locks, parts=parts)


def neck_share(head, points, style):
    """How much of each point follows the neck and not the head: the ends, as "neck" says it for a cut."""
    most, over, deep = style["neck"]
    return most * base.smooth_step(head.chin[2] + over * head.size - points[:, 2], 0.0, deep * head.size)


def take_off(scene, objects):
    """Takes meshes off the character with their materials and images. The old hair of the cast must leave nothing in the file: the
    scalp under it wears the head map of a Character Creator body, whose licence keeps it out of a character generator."""
    import bpy

    # A mesh no object wears any more still holds its materials, and they their images: each goes before what it holds.
    meshes = {obj.data for obj in objects}
    materials = {material for mesh in meshes for material in mesh.materials if material}
    images = {node.image for material in materials if material.use_nodes for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image}
    for obj in list(objects):
        scene.remove(obj)
    for blocks, holder in ((meshes, bpy.data.meshes), (materials, bpy.data.materials), (images, bpy.data.images)):
        for block in blocks:
            if block.users == int(block.use_fake_user):
                holder.remove(block)


def apply(scene):
    # It asks this module for `take_off`.
    import toon_worn

    marks = scene.marks()
    points, triangles = scene.points(scene.body), scene.triangles(scene.body)[0]
    style = PEOPLE[scene.name]
    head = base.Head(points, triangles, marks.middle, marks.chin, marks.crown, down=style["down"])
    hair = grow(head, style)
    take_off(scene, scene.hair)
    material = scene.material("Hair_Locks", roughness=style["roughness"], two_sided=False)
    neck = neck_share(head, hair.made.points, style)
    obj = scene.add_mesh("Acc_Hair_Locks", hair.made.points, hair.made.faces, hair.made.uv, material, {"Head": 1 - neck, "Neck": neck})
    toon_worn.lay_on_hair(scene, obj)
    tones, wide = strips(style)
    colour, normal = base.strand_maps(style["palette"], tones, seed=style["seed"], contrast=style["contrast"], bump=style["bump"], strips=wide)
    scene.write_map(obj, colour, name="hair-locks-colour")
    scene.write_map(obj, normal, "Normal", name="hair-locks-normal")
    scene.say("hair of locks:", len(hair.locks), "locks,", hair.made.triangles, "triangles")
