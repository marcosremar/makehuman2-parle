"""
    License information: data/licenses/makehuman_license.txt

    What is worn on the legs, for the clothes step (`toon_clothes`): cut and painted anew, on the library `toon_tailor`. Numpy alone.

    `KINDS`, at the end, has every garment by the word an outfit calls it (`toon_outfits`), and `CLOTHS` what it may be made of; the measures they are cut by are in
    `LEGS`, by the garment and then by the sex of who wears it.

    Shorts and trousers are two halves, each one sheet that is a tube below the crotch and opens above it, sewn front and back (`cut_legs`). Under a top the waist goes
    up by `waist_in` and keeps inside of it, folds and all (`raised`, `room_under`), and so it does under the old one of who gets no new one (`hangs_over`); without a top it
    ends where the old one did, that of trunks in a band on the skin (`banded`). A long leg goes round the shoe it ends on, and a short one is closed inside, onto the leg (`closed_in`).

    What has `over` in its measures needs no old garment: it is cut from the body alone, which has to be whole (`draped`).
"""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_patterns  # noqa: E402
import toon_sculpt  # noqa: E402
from toon_tailor import (  # noqa: E402
    ANGLES, FLIP, UP, Cloth, Rounds, axes_of, bent, carried_up, coons, cover, dot, eased, even_steps, evened_weights, far_from, filled, flattened, fold_lines, folds, follows, heights_on,
    laid_on, larger, lifted, met_from_the_front, missing, mixed, mottled, near, no_wider, normals_of, off_skin, open_rings, ridge, rolled, rounds, seam_on, softened, spanned, standing, stitched, strongest, turned_in, unit)

# ---- the measures

# How legs are cut, by the garment and then by the sex of who wears it. Counts are of threads of the grid: `around` columns, `low` rows from the hem to the
# fork, `high` from there to the waist. In metres `ease`, the air round a bare thigh at the hem, or at its outer side, where a loose one has as much more as it takes to fall
# straight (`PLUMB`), and at the inner one (None: long trousers, that follow the old ones), `band`, how high the band of trunks is, how far it stands off the skin and how much higher it
# sits behind than in front, `apart`, how far the insides of short legs lie into each other as one stands (less than 0), `apron`, how far below the fork the front of loose ones hangs as one flat piece, as a share of the thigh (`flat_in_front`), `waist_in`,
# how far they go up under the top, `cuff`, how high and how thick a rolled hem is, and for long ones `close`, how many of the rows lie in how much of the
# leg at the hem, where it breaks over the shoe, `slant`, how much higher the hem is in front than behind, `air`, how far a slim leg stands off the
# narrow one the file has, from the hem (0) to the fork (1), at its outer side, see `aired`, and `fall`, how much a leg hangs from the knee down instead of
# following the shin: 0 not at all, 0.5 a slim one, and 1 straight, as wide as at the knee, with the hem on the shoe (`hanging`, `lying`).
# What is cut from the body alone has `over`, how high the hem lies over the floor, or, if it is short, `over_knee`, how high over the joint of the knee, both as a share of the stature: short ones end
# as far over the knee on everybody, whether their legs are long or short, thick or thin. `room` is the air round the hips; `hangs`, how much of the way the cloth falls straight from the seat down
# (`hung_down`), `slit`, how far the hem goes up at the side, `curve`, how much higher a soft one is between the legs and at the side (`rise_of`), `flare`, how far they stand off at the sides more than
# elsewhere, and `plumb`, how wide the hem is against that. `tails` is how far the ends of the cord come out under a top, tied there in a `bow` or not ("over": pulled out over its hem). Of the shortest it is the end between the legs
# that lies there, and `rise` is how much higher the hem is at the outer side. How wide a long leg is: `loose`, see
# below. `upper` is how much higher than others they go up at the waist, as a share of the leg (`waist_of`). Of denim, `wash` is how much
# lighter than the cloth it is where it is worn palest (`washed`), and `turned` how much lighter its turned-up end is.
# How much wider a long leg is than the leg in it, and by how much nearer to the other one it lies than that does (thousandths of the stature, one breadth from side to side), by the height: 0 the joint of
# the hip, 1 the knee, 2 the ankle. Cloth lies near the thigh, breaks at the knee, and stands off the shin, the more the lower: a tube as wide all the way looks as if nobody were in it. An outfit may say
# "wide" for its `loose`.
PLUMB = 0.95
SLIM = ((0, 8, 0), (0.60, 8, -1.5), (0.76, 15, -0.5), (0.92, 20, 0), (1.04, 22, 0), (1.16, 20, -0.5), (1.26, 16, -0.5), (1.40, 20, -1), (1.56, 26, 0), (1.72, 29, -1.5), (1.84, 26, -2.5), (2, 22, -2))
WIDE = ((0, 8, 0), (0.60, 17, -1), (0.76, 32, 0), (0.92, 42, 2), (1, 45, 3), (1.16, 39, 3), (1.26, 36, 3), (1.40, 41, 3), (1.56, 52, 4), (1.72, 54, 5), (1.84, 47, 5), (2, 42, 4))
LEGS = {
    "bermudas": {
        "female": dict(around=30, low=9, high=11, thick=0.0045, folded=0.022, ease=0.0100, waves=5.0, waist_in=0.03, cuff=(0.028, 0.0038)),
        "male": dict(around=30, low=13, high=10, thick=0.0045, folded=0.022, ease=(0.0230, 0.0070), waves=5.0, waist_in=0.03, apron=0.33),
    },
    "shorts": {
        "female": dict(around=30, low=12, high=10, thick=0.0040, folded=0.012, ease=(0.0200, 0.0080), waves=5.0, waist_in=0.03, apron=0.33, over_knee=0.104, room=0.009,
                       band=(0.028, 0.0026, 0.010), hangs=0.6, apart=-0.0030, curve=(0.009, 0.014), flare=0.012, plumb=0.86, tails=0.050, bow=True),
        "male": dict(around=30, low=12, high=10, thick=0.0040, folded=0.012, ease=(0.0150, 0.0070), waves=5.0, waist_in=0.03, apron=0.33, over_knee=0.097, room=0.008, plumb=0.90,
                     band=(0.028, 0.0026, 0.012), hangs=0.6, curve=(0.009, 0.006), slit=0.008),
    },
    "trunks": {
        "male": dict(around=30, low=13, high=10, thick=0.0040, folded=0.018, ease=(0.0240, 0.0070), waves=5.0, waist_in=0.03, apron=0.33, band=(0.034, 0.0026, 0.015)),
    },
    "slacks": {
        "female": dict(around=28, low=24, high=11, thick=0.0034, folded=0.020, ease=None, waves=5.0, waist_in=0.03, slant=0.004,
                       air=((0.0, 0.0070), (0.20, 0.0100), (0.45, 0.0110), (0.70, 0.0090), (0.88, 0.0040), (1.0, 0.0))),
        "male": dict(around=26, low=26, high=9, thick=0.0036, folded=0.022, ease=None, waves=5.0, waist_in=0.03, close=(10, 0.115), slant=0.012, fall=0.5),
    },
    "trousers": {
        "female": dict(around=28, low=29, high=11, thick=0.0036, folded=0.022, ease=None, waves=5.0, waist_in=0.03, close=(8, 0.096), slant=0.004, over=0.056, room=0.008, rest=0.0, folds="straight",
                       bands=None, hangs=0.4, falls=1.0, loose=SLIM),
        "male": dict(around=28, low=30, high=10, thick=0.0036, folded=0.022, ease=None, waves=5.0, waist_in=0.03, close=(8, 0.096), slant=0.002, over=0.045, room=0.009, rest=0.0, folds="straight",
                     bands=None, hangs=0.4, falls=1.0, loose=SLIM),
    },
    "suit_trousers": {
        "female": dict(around=28, low=27, high=13, thick=0.0034, folded=0.020, ease=None, waves=5.0, waist_in=0.03, close=(8, 0.096), slant=0.0, over=0.062, room=0.007, rest=0.0, upper=0.110, hangs=0.3,
                       falls=1.0, creased=0.0034, loose=((0, 6, 0), (0.55, 12, -3), (0.64, 17, -6), (0.76, 25, -6.5), (0.84, 34, -8.5), (0.93, 40, -10.5), (1, 43, -10), (1.06, 38, -7), (1.14, 22, -4), (1.22, 13, -4),
                              (1.34, 6, -1.5), (1.44, 14, -1.5), (1.52, 24, -2), (1.62, 28, -2.5), (1.74, 19, -1), (1.84, 11, 0), (1.92, 6, 0), (2, 3, 0))),
        "male": dict(around=28, low=30, high=10, thick=0.0036, folded=0.022, ease=None, waves=5.0, waist_in=0.03, close=(8, 0.096), slant=0.004, over=0.040, room=0.008, rest=0.0, hangs=0.4, folds="broken",
                     falls=1.0, creased=0.0034, loose=((0, 8, 0), (0.60, 6, -3), (0.76, 12, -3), (0.92, 23, -7.5), (1, 23, -7.5), (1.16, 14, -5), (1.26, 9, -3), (1.38, 13, -4.5), (1.46, 19, -6.5), (1.57, 38, -5.5), (1.70, 49, -6),
                           (1.83, 35, -7), (1.92, 27, -5), (2, 25, -3))),
    },
    "jeans": {
        "female": dict(around=28, low=22, high=11, thick=0.0042, folded=0.014, ease=None, waves=5.0, waist_in=0.03, cuff=(0.036, 0.0036), slant=0.0, over=0.132, room=0.006, rest=0.0, hangs=0.3, folds="straight",
                       falls=1.0, loose=((0, 6, 0), (0.45, 11, -3), (0.60, 12, -4.5), (0.76, 19, -10.5), (0.84, 22, -11), (0.93, 28, -8.5), (1, 26, -8), (1.06, 18, -7), (1.14, 9, -4), (1.22, 4, -2.5), (1.34, 8, -3),
                              (1.44, 17, -5.5), (1.52, 23, -6.5), (2, 23, -6)),
                       wash=1.32, turned=1.04),
        "male": dict(around=28, low=30, high=10, thick=0.0040, folded=0.022, ease=None, waves=5.0, waist_in=0.03, close=(8, 0.096), slant=0.003, over=0.042, room=0.008, rest=0.0, hangs=0.4, folds="straight",
                     falls=1.0, loose=((0, 8, 0), (0.60, 10, -3), (0.76, 16, -3), (0.92, 23, -4), (1, 24, -4), (1.16, 18, -3), (1.26, 15, -2.5), (1.40, 19, -3), (1.56, 29, -3), (1.72, 34, -3), (1.84, 28, -4), (2, 24, -3)),
                     wash=1.32, turned=1.04),
    },
    "denim_shorts": {
        "female": dict(around=30, low=7, high=11, thick=0.0042, folded=0.014, ease=(0.0085, 0.0045), waves=6.0, waist_in=0.03, cuff=(0.017, 0.0040), over_knee=0.148, rise=0.105, room=0.006, hangs=0.5, apron=0.20, apart=-0.0075,
                       wash=1.22, turned=1.06),
        "male": dict(around=30, low=12, high=10, thick=0.0042, folded=0.014, ease=(0.0110, 0.0060), waves=5.0, waist_in=0.03, apron=0.33, cuff=(0.024, 0.0045), over_knee=0.050, room=0.008, hangs=0.5,
                     plumb=0.90, curve=(0.004, 0.0), wash=1.22, turned=1.06),
    },
}

# What somebody chooses besides, both from -1 to 1 (0: as the kind is): `longer`, how far down it goes, and `wider`. The two ends of either: how high the hem lies (`over` the floor, `over_knee`),
# from right under the knee to the shoe and from under the fork to the knee; and how wide a long leg is (as `loose`), from one that lies on the skin to one twice as wide as the leg in it.
ENDS = {"over": (0.205, 0.022), "over_knee": (0.180, 0.012)}
TIGHT = ((0, 3, 0), (1, 5, 0), (1.5, 6, 0), (2, 7, 0))
WIDEST = ((0, 8, 0), (0.30, 14, 0), (0.60, 27, -3), (0.92, 50, -4), (1.16, 60, -4), (1.40, 77, -5), (1.72, 100, -8), (2, 98, -8))
# How near to the fork the hem of short ones may come (metres).
UNDER_FORK = 0.028


def as_told(how):
    """The measures of a kind with what somebody chose of it: how long, how wide. Tight short ones hang from nothing: they lie on the thigh all round, and do not meet between the legs."""
    longer, wider = (float(np.clip(how.get(word) or 0.0, -1, 1)) for word in ("longer", "wider"))
    how, much = dict(how), abs(wider)
    for word, (up, down) in ENDS.items():
        if word in how:
            how[word] += abs(longer) * ((down if longer > 0 else up) - how[word])
    if not wider:
        return how
    toward = lambda word, end: how.__setitem__(word, how[word] + much * (end - how[word])) if how.get(word) else None
    if how.get("loose"):
        told, end = (np.transpose(table) for table in (WIDE if how["loose"] == "wide" else how["loose"], WIDEST if wider > 0 else TIGHT))
        level = np.unique(np.concatenate([told[0], end[0]]))
        both = [np.stack([np.interp(level, table[0], row) for row in table[1:]]) for table in (told, end)]
        how["loose"] = tuple(zip(level, *(both[0] + much * (both[1] - both[0]))))
    elif how.get("ease"):
        outer, inner = how["ease"] if np.ndim(how["ease"]) else (how["ease"], how["ease"])
        if wider > 0:
            how["ease"] = outer * (1 + 1.1 * much), inner * (1 + 0.8 * much)
            how["flare"] = how.get("flare", 0) + 0.018 * much
            how["plumb"] = how.get("plumb", PLUMB) + much * max(1.06 - how.get("plumb", PLUMB), 0)
        else:
            how["ease"] = outer + much * (0.0030 - outer), inner + much * (0.0025 - inner)
            how["straight"] = 1 - much
            toward("flare", 0.0)
            toward("apron", 0.0)
    if wider < 0:
        # (What lies on the leg draws it after.)
        toward("falls", 0.0)
        toward("room", 0.003)
        toward("hangs", 0.0)
    return how


# ---- the waist under a top

# How far what is worn under a top stays inside of it (metres), and right at its hem, where that is the step one sees.
UNDER, AT_HEM = 0.0055, 0.0030
# How far what is on the legs draws in at the most to get inside of a top that hangs over it and goes out over it by itself (`toon_tops.over_the_legs`): so many metres at the hem, and so
# much more with every metre up from there. Drawn in by all that the hem asked for, the shorts of a stout man were 4 cm narrower there than a hand's breadth lower: a waist pinched in, and
# hips that stood out from it like a shelf.
DRAWN_IN = 0.006, 0.45
# Who has a belly has narrow hips under it and thighs that stand out below them, and shorts that lay on both were a waist under his shirt that no such man has. Cloth hangs straight there: at
# the sides (the seat keeps its round) it goes out by no more than so much with every metre down, and over the hem of the shirt that is lost again within so many metres.
FROM_A_BELLY, LOST = 0.10, 0.06


def hangs_over(look, most=0.10):
    """The old top of who gets no new one, as what goes up under a top asks for it: `inside`, the rounds of its inner side, `ends`, how high it ends at each of the ANGLES, and `hem`, the
    highest of that. An old hem goes up and down by some centimetres, and the edge of the old trousers followed it: a new one is level, and at the height of the lowest place of that edge
    one would look in between them. None if the top ends well over what is on the legs, or is open: what is `most` higher than the lowest of it is no hem."""
    trunk = SimpleNamespace(points=look.top.points, triangles=look.top.triangles[look.top.part[look.top.triangles].max(axis=1) == 0])
    places = trunk.points[np.unique(trunk.triangles)]
    low = places[:, 2].min()
    belt = places[places[:, 2] < low + most][:, 1]
    middle, axes = np.array([0.0, (belt.min() + belt.max()) / 2, 0.0]), axes_of(UP)
    heights = np.arange(low - 0.004, low + most + 0.10, 0.004)
    # Its folds are finer than rounds are apart, and its hem may be ragged: of what lies around a place the nearest counts, and the lowest.
    beside = ANGLES[:, None] + (ANGLES[1] - ANGLES[0]) * np.linspace(-1, 1, 9)
    met = rounds(trunk, middle, axes, heights, beside.ravel(), outer=False).reshape(len(heights), *beside.shape)
    met = np.where(np.isfinite(met), met, np.inf)
    begins = lambda some: np.where(np.isfinite(some).any(axis=0), heights[np.isfinite(some).argmax(axis=0)], np.inf)
    hem, met = begins(met[..., 4]), met.min(axis=2)
    met[1:-1] = np.min([met[:-2], met[1:-1], met[2:]], axis=0)
    ends, hems = begins(met), hem < low + most
    rim = max(open_rings(look.bottom), key=lambda ring: ring[:, 2].mean())[:, 2]
    if hems.mean() < 0.95 or np.median(hem) > np.median(rim) + 0.03:
        return None
    inside = Rounds(middle, axes, heights, filled(np.where(np.isfinite(met), met, np.nan)))
    return SimpleNamespace(body=inside, inside=inside, ends=np.interp(ANGLES, ANGLES[hems], ends[hems], period=2 * np.pi), hem=hem[hems].max())


def hem_at(top, angle):
    """How high a top ends there: a new one at its `hem` all round, an old one as it happens to hang."""
    return np.interp(angle, ANGLES, top.ends, period=2 * np.pi) if hasattr(top, "ends") else top.hem


def room_under(top, height, angle, slope=1.2):
    """How far from the axis of the trunk what is under a top may reach: inside it, folds, folded hem and all, and below that hem out again by `slope`: steeper than
    hips go, so that they keep their round."""
    hem = hem_at(top, angle)
    gap = AT_HEM + (UNDER - AT_HEM) * eased((height - hem) / 0.03)
    return top.inside.far(np.maximum(height, hem), angle) - gap + slope * np.maximum(hem - height, 0)


# How far (metres) what goes up under a top lies off the hips there.
ON_HIPS = 0.0070


def raised(look, top, waist, soft=0.035):
    """The old shorts or trousers carried on up to a higher waist: from their upper edge on they go over, within `soft` metres, to the line of the body there, which
    the old top over them tells, and from the hem of the new one (`top` is its cut) on they lie inside of that; so do their weights, and both move as one there."""
    old, body = look.bottom, top.body
    height, angle = body.height(old.points), body.angle(old.points)
    far = np.linalg.norm((old.points - body.origin)[:, :2], axis=1)
    old = SimpleNamespace(points=body.at(height, angle, no_wider(far, room_under(top, height, angle)) - body.far(height, angle)), triangles=old.triangles, part=old.part,
                          weights=old.weights)
    rim = max(open_rings(look.bottom), key=lambda ring: ring[:, 2].mean())[:, 2].min()
    if rim > waist + 0.012:
        return old
    heights = np.arange(rim - 0.012, waist + 0.032, 0.006)
    trunk = SimpleNamespace(points=look.top.points, triangles=look.top.triangles[look.top.part[look.top.triangles].max(axis=1) == 0])
    was, last = carried_up(heights, rounds(old, body.origin, body.axes, heights))
    over = filled(rounds(trunk, body.origin, body.axes, heights)) - UNDER
    much = eased((heights[:, None] - heights[np.maximum(last, 0)]) / soft)
    line = softened(np.where(last < 0, over, (1 - much) * was + much * over), 8.0, 1.0)
    room = room_under(top, heights[:, None], ANGLES[None])
    much = eased((heights[:, None] - hem_at(top, ANGLES)) / 0.02 + 1)
    if getattr(look, "whole", False):
        from toon_tops import without_arms
        # They lie on the hips, however wide the top hangs over them: led out to it they stood off as a shelf under its hem.
        line, much = np.minimum(line, softened(spanned(filled(rounds(without_arms(look), body.origin, body.axes, heights))), 8.0, 1.0) + ON_HIPS), 0 * much
    at = body.at(heights[:, None], ANGLES[None], (1 - much) * no_wider(line, room) + much * room - body.far(heights[:, None], ANGLES[None]))
    count = len(ANGLES)
    points, triangles, part, start = [old.points], [old.triangles], [old.part], len(old.points)
    for number, columns in enumerate((np.arange(count // 2, count + 1) % count, np.arange(0, count // 2 + 1))):
        grid = start + np.arange(len(heights) * len(columns)).reshape(len(heights), len(columns))
        points.append(at[:, columns].reshape(-1, 3))
        one, two, three, four = (g.ravel() for g in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]))
        triangles += [np.stack([one, two, three], axis=1), np.stack([one, three, four], axis=1)]
        part.append(np.full(grid.size, old.part.max() + 1 + number))
        start += grid.size
    fresh = np.concatenate(points[1:])
    hung = [(shares[:, :, None] * weights[surface.triangles[triangle]]).sum(axis=1)
            for surface, weights in ((old, old.weights), (trunk, look.top.weights)) for triangle, shares, _ in (near(fresh, surface, 8),)]
    much = eased((fresh[:, 2] - rim + 0.006) / soft)[:, None]
    return SimpleNamespace(points=np.concatenate(points), triangles=np.concatenate(triangles), part=np.concatenate(part),
                           weights=np.concatenate([old.weights, (1 - much) * hung[0] + much * hung[1]]))


# ---- the cut

# Where the upper edge of what sits on the bare hips lies: so far over the joint of the hip, as a share of the leg from there to the ankle.
WAIST = 0.085
# Under a belly it goes down in front, so many metres at the most, to where the skin leans out by less than this with every metre up.
SINKS, LEANS = 0.060, 0.35


def waist_of(look, how=None):
    """How high the upper edge of shorts lies on this body, at its sides; `upper`: by so much more of the length of the leg."""
    hip = look.joints["LeftUpLeg"][2]
    return hip + (WAIST + (how or {}).get("upper", 0)) * (hip - look.joints["LeftFoot"][2])


def air_of(how, level):
    """The air round the hips, `room` (metres), by the height: 0 the joint of the hip, 1 the knee. Of a long leg it is told how wide it is (`loose`): a third of the way down none of it is left."""
    return how.get("room", 0.002) * (1 - eased(np.maximum(level, 0) / 0.35) if how.get("loose") else np.ones(np.shape(level)))


# The lap of who sits in short legs, in metres: how far behind the fork the front ends to go over it as one cloth, and how much air is left at the hem. And the share of its own way that the inside of a leg
# goes at the hem; at the fork it goes half with the other leg; and how fast what goes so gets narrower on the way down.
LAP_BEHIND, LAP_AIR, LAP_DOWN, LAP_NARROWS = 0.070, 0.0045, 1.0, 1.5
ON_THE_LAP = ("shorts", "denim_shorts")


def foot_free(weights, bones, most=0.3):
    """The weights of the skin as cloth about the ankle has them: no more than the share `most` hangs on foot and toes, for the foot turns in the end of a leg; the rest on the shin."""
    out = np.array(weights)
    for side in ("Left", "Right"):
        foot, shin = [k for k, bone in enumerate(bones) if bone.startswith((side + "Foot", side + "Toe"))], list(bones).index(side + "Leg")
        share = out[:, foot].sum(axis=1)
        kept = np.minimum(share, most) / np.maximum(share, 1e-9)
        out[:, foot] *= kept[:, None]
        out[:, shin] += share * (1 - kept)
    return out


# How much of the end of a long leg may go with the foot: of one that lies on its shoe, and of one that ends over a shoe that is open there, where the bare foot turned the hem into a point as it went down on a heel.
WITH_THE_FOOT = 0.35, 0.04


def off_the_foot(follow, cut, bones):
    """The weights of long legs, so that their ends hang on the shins and keep level."""
    return foot_free(follow, bones, WITH_THE_FOOT[0 if cut.on_shoe else 1])


def draped(look, how, sag=0.016):
    """What legs are cut from on a body that brings no old garment, or none to go by: its own skin between two heights, with every level drawn out to where cloth would lie round it (`spanned`):
    round the hips from the fork up, round each leg below it, on both sides as on the wider one. What goes in between, the seat and the fork themselves, is spanned the more the higher it is over
    the fork, and the fork hangs `sag` metres lower than that of the body. The hem lies `over` the floor or `over_knee` (`how`, shares of the stature), the waist by the joints (`waist_of`), and
    from there down the cloth gets `room`; it goes on over the waist for what is worn under a top (`waist_in`). `sink`: how much lower the waist is in front, under a belly."""
    skin, joints = look.skin, look.joints
    waist, height = waist_of(look, how), skin.points[:, 2]
    of = lambda *ends: skin.weights[:, [bone.endswith(ends) for bone in look.bones]].sum(axis=1)
    legs = [skin.weights[:, [bone.startswith(side) and bone.endswith("Leg") for bone in look.bones]].sum(axis=1) for side in ("Left", "Right")]
    trunk, weights = of("Hips", "Spine", "Spine1", "Spine2"), skin.weights
    if how.get("loose"):
        # A long leg ends about the ankle: there the skin goes with the foot already. It is measured too (`foot_free`), but cloth hangs on the shin.
        weights, legs = foot_free(weights, look.bones), [skin.weights[:, [bone.startswith((side + "Foot", side + "UpLeg", side + "Leg")) for bone in look.bones]].sum(axis=1) for side in ("Left", "Right")]
    between = (np.abs(skin.points[:, 0]) < 0.012) & (trunk > 0.25) & (height > joints["LeftLeg"][2] + 0.05)
    low = min(joints["LeftLeg"][2] + how["over_knee"] * np.ptp(height), height[between].min() - UNDER_FORK) if "over_knee" in how else height.min() + how["over"] * np.ptp(height)
    own = (legs[0] + legs[1] + trunk > 0.7) & (height > low - 0.05) & (height < waist + 0.05)
    faces = skin.triangles[own[skin.triangles].all(axis=1)]
    used, number = np.unique(faces, return_inverse=True)
    room = air_of(how, (joints["LeftUpLeg"][2] - skin.points[used, 2]) / (joints["LeftUpLeg"][2] - joints["LeftLeg"][2]))
    room = 0.002 + (room - 0.002) * eased((waist - 0.01 - skin.points[used, 2]) / 0.08)
    points, faces = skin.points[used] + room[:, None] * skin.normals[used], number.reshape(-1, 3)
    # The lowest place in the middle that still hangs on the hips: thighs that touch hang on their own bones.
    fork = points[(trunk[used] > 0.25) & (np.abs(skin.points[used, 0]) < 0.005), 2].min()
    out = points.copy()

    def hull(some, origin, axes):
        """Which of the points `some` are, how high and by which angle each lies about an axis, and the hull of every level of them."""
        frame = Rounds(origin, axes, [0.0, 1.0], np.zeros((2, len(ANGLES))))
        up = frame.height(points[some])
        levels = np.arange(up.min() - 0.005, up.max() + 0.015, 0.01)
        met = rounds(SimpleNamespace(points=points, triangles=faces[some[faces].all(axis=1)]), origin, axes, levels)
        return SimpleNamespace(some=some, up=up, angle=frame.angle(points[some]), rounds=Rounds(origin, axes, levels, spanned(filled(met))))

    def drawn(one, other, much):
        """The points of `one` out to its hull, or to that of `other` as a mirror shows it where that is wider, by as much as `much` says of each."""
        far = np.maximum(one.rounds.far(one.up, one.angle), other.rounds.far(one.up, -one.angle))
        there = np.linalg.norm(((points[one.some] - one.rounds.origin) @ one.rounds.axes.T)[:, :2], axis=1)
        out[one.some] = points[one.some] + (much[one.some] * np.maximum(far - there, 0))[:, None] * np.stack([np.sin(one.angle), np.cos(one.angle), 0 * one.angle], axis=1) @ one.rounds.axes

    hips = points[:, 2] > fork
    round_hips = hull(hips, np.array([0.0, points[hips, 1].mean(), 0.0]), axes_of(UP))
    # (The seat hangs low: it stands out farthest a hand's breadth over the fork, and up to there cloth does not go in between its two halves either.)
    drawn(round_hips, round_hips, eased((points[:, 2] - fork) / 0.030))
    # Below the knee a leg goes another way than the thigh: long ones are drawn out as they are cut (`hanging`).
    thighs = ~hips & (points[:, 2] > joints["LeftLeg"][2] + 0.04)
    round_legs = [hull(thighs & (points[:, 0] * side > 0), joints[name + "UpLeg"], axes_of(joints[name + "UpLeg"] - joints[name + "Leg"])) for name, side in (("Left", 1), ("Right", -1))]
    for one, other in (round_legs, round_legs[::-1]):
        drawn(one, other, eased((fork - points[:, 2]) / 0.05) * eased((points[:, 2] - joints["LeftLeg"][2] - 0.04) / 0.08))
    out[:, 2] -= sag * eased(1 - np.abs(points[:, 0]) / 0.05) * eased(1 - np.abs(points[:, 2] - fork) / 0.07)
    if how.get("flare"):
        # Sports shorts stand off at the sides: more and more from the waist, and all of it from a little over the fork down.
        off = points[:, :2] - round_hips.rounds.origin[:2]
        beside = (off[:, 0] / np.maximum(np.linalg.norm(off, axis=1), 1e-6)) ** 2
        out[:, 0] += how["flare"] * np.sign(off[:, 0]) * beside * eased((waist - points[:, 2]) / (0.75 * (waist - fork)))
    lower = np.arange(0.0, SINKS + 0.001, 0.004)
    middle = waist - (how["band"][0] / 2 if how.get("band") else 0) - lower
    lies = (round_hips.rounds.far(middle + 0.012, 0.0) - round_hips.rounds.far(middle - 0.012, 0.0)) / 0.024 < LEANS
    return SimpleNamespace(points=out, triangles=faces, part=np.zeros(len(out), np.int64), weights=weights[used], hem=low, waist=waist,
                           sink=lower[np.argmax(lies)] if lies.any() else SINKS)


def halves(around, low, high):
    """The grids of the two halves: `around` columns from the front to the back by the outside, `low` rows from the hem to the crotch, `high` from
    there to the waist. Below the crotch the first column is the last (the inside seam); above, one half is sewn to the other."""
    cloth, rows = Cloth(), low + high
    grids = []
    for name in ("left", "right"):
        grid = np.full((rows + 1, around + 1), -1)
        if grids:
            grid[low:, 0], grid[low:, around] = grids[0][low:, around], grids[0][low:, 0]
        else:
            grid[low:, 0] = cloth.more(high + 1)
            grid[low, around] = grid[low, 0]
            grid[low + 1:, around] = cloth.more(high)
        there = np.ones(grid.shape, bool)
        there[:low, around] = False
        grid = cloth.piece(name, grid, there)
        grid[:low, around] = grid[:low, 0]
        cloth.pieces[name].grid = grid
        grids.append(grid)
    cloth.pair(grids[0], grids[1][:, ::-1])
    return cloth, grids[0], grids[1]


def limb(places, steps=240, soft=24.0):
    """A line through the joints of a limb, its corners rounded: (steps x 3) places at even steps and the way it goes at each."""
    line = even_steps(np.asarray(places, float), steps)
    if len(places) > 2:
        reach = int(3 * soft)
        share = np.exp(-0.5 * (np.arange(-reach, reach + 1) / soft) ** 2)
        ends = np.concatenate([2 * line[0] - line[1:reach + 1][::-1], line, 2 * line[-1] - line[-reach - 1:-1][::-1]])
        line = np.stack([np.convolve(ends[:, axis], share / share.sum(), "valid") for axis in range(3)], axis=1)
    return line, unit(np.gradient(line, axis=0))


def seams_of(ring):
    """Where the seams of a long leg run, as two angles of a round of it, the inner and the outer one: in the middle between front and back as one sees it from the side. By half the way
    round they would swing to the back with the calf, and the cloth beside them would be drawn wide."""
    turn = np.linspace(-np.pi, np.pi, 721)
    ahead = (ring.at(0.0, turn) - ring.origin) @ ring.axes[1]
    middle, out = (ahead.max() + ahead.min()) / 2, []
    for side in (np.pi / 2, -np.pi / 2):
        near_ = np.flatnonzero(np.abs(turn - side) < 1.2)
        out.append(float(turn[near_[np.argmin(np.abs(ahead[near_] - middle))]]))
    return out


def broken(height, rest=0.0):
    """What the end of a long leg is wider (m) at `height` metres over its hem, by the angle: it stands on the shoe and folds softly, once more in
    front than behind. One that lies on the shoe (`rest` 1) has a single fold, a bigger and softer one."""
    wave = lambda at, wide: np.exp(-0.5 * ((height - at) / wide) ** 2)
    ahead, behind = (0.5 + 0.5 * np.cos(ANGLES)) ** 1.5, (0.5 - 0.5 * np.cos(ANGLES)) ** 2
    slim = ahead * (0.0050 * wave(0.030, 0.010) - 0.0030 * wave(0.052, 0.009) + 0.0038 * wave(0.074, 0.011)) + behind * (0.0035 * wave(0.046, 0.012) - 0.0015 * wave(0.072, 0.012))
    one = ahead * (0.0070 * wave(0.040, 0.016) - 0.0050 * wave(0.078, 0.016)) + behind * 0.0030 * wave(0.050, 0.016)
    return (1 - rest) * slim + rest * one


def settled(height):
    """The same of a leg cut from the body: it is a finger too long, and what is too much of it lies over the shoe in two soft rolls. The lower goes round in front, the upper comes from the outer side and is
    lost before it is round, so the edge of the leg is no straight line down to the hem."""
    wave = lambda at, wide: np.exp(-0.5 * ((height - at) / wide) ** 2)
    ahead, outside, behind = (0.5 + 0.5 * np.cos(ANGLES - turn) for turn in (0.0, -np.pi / 2, np.pi))
    return (ahead ** 1.5 * (0.0046 * wave(0.026, 0.010) - 0.0020 * wave(0.049, 0.010)) + outside ** 1.5 * (0.0042 * wave(0.066, 0.013) - 0.0016 * wave(0.094, 0.014) + 0.0030 * wave(0.026, 0.010))
            + behind ** 1.5 * (0.0045 * wave(0.044, 0.012) - 0.0036 * wave(0.070, 0.013)))


# Of a leg that hangs straight: how much wider than the old one its end is, how far that goes down over the edge of the shoe behind (metres), and by how much the shoe comes up
# before the ankle, for every metre before the joint, when a person stands: at rest the toes point further down.
WIDER, OVER_SHOE, TOES_UP = 1.30, 0.028, 0.13
# Low shoes are open there: how far over the edge of the opening the hem reaches (metres), and the places before it, a millimetre apart, among which that edge is looked for.
REACH, AHEAD = 0.009, np.arange(0, 0.036, 0.001)


def hanging(wide, over, knee, fall, end=None):
    """The rounds of a long leg whose cloth hangs from the knee down (`fall` 1; at 0 they stay as they are): the end is `WIDER` times what it was, or as wide as `end` says, and between it and
    the knee no side goes in: it runs straight, from the knee or from the calf where that stands out further. `wide` are the rounds from the hem up, `over` how far each is over
    the hem and `knee` how far the knee is, or whatever it hangs from (metres)."""
    count = min(max(int(np.searchsorted(over, knee, side="right")), 2) + 1, len(over))
    goal, over = wide[:count].copy(), over[:count]
    goal[0] = goal[0] * WIDER if end is None else end
    line = goal.copy()
    for low in range(count):
        for high in range(low + 1, count):
            share = ((over[low:high + 1] - over[low]) / (over[high] - over[low])).reshape(-1, *[1] * (goal.ndim - 1))
            line[low:high + 1] = np.maximum(line[low:high + 1], goal[low] + share * (goal[high] - goal[low]))
    for _ in range(3):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    out = wide.copy()
    out[:count] += fall * (line - wide[:count])
    return out


def bends(level, height, much=1.0):
    """How far (m) the cloth of a straight leg stands out where it breaks, by `level` (1 the knee) and by the `height` over the hem (metres), and by the angle: over the knee it fills a little and is taken in
    under it, behind the other way about, and at the end it settles in one soft roll. A few millimetres: the leg stays one line, but somebody's knee is in it."""
    wave = lambda at, middle, wide: np.exp(-0.5 * ((at - middle) / wide) ** 2)[:, None]
    ahead, behind = (0.5 + 0.5 * np.cos(ANGLES)) ** 2, (0.5 - 0.5 * np.cos(ANGLES)) ** 2
    knee = ahead * (0.0030 * wave(level, 0.90, 0.13) - 0.0014 * wave(level, 1.22, 0.12)) + behind * (0.0030 * wave(level, 1.08, 0.11) - 0.0016 * wave(level, 0.82, 0.12))
    ankle = (0.35 + 0.65 * behind + 0.45 * ahead) * (0.0050 * wave(height, 0.052, 0.018) - 0.0030 * wave(height, 0.098, 0.018))
    return much * (knee + ankle)


# From how far down (0 the joint of the hip, 1 the knee) a tailored leg falls by itself, and over how much of the way there it begins to; how near (metres) it lies to what stands out under it; and
# how much of the way to that straight line its inner side goes: all of it, and the two legs were one block down to the knees.
FALLS_FROM, FALLS_OVER, NEAR_THE_LEG, FALLS_INSIDE = 0.62, 0.34, 0.0050, 0.55
# How much of the air it is told to have at the hem such a leg has there: it narrows a little on its way down.
TAPERS = 0.56


# How deep somebody is from the navel to the small of the back, as a share of how tall, where being stout begins and where it is all there; how much of what the calf of such a one asks for at the hem is not
# given there, and by how much less than others the hem is as wide as the thigh (`least`) and keeps of its air (`TAPERS`).
STOUT, STOUT_NARROWS = (0.145, 0.180), (0.85, 0.08, 0.20)


def stoutly(look):
    """How stout somebody is (0..1), by the depth of the trunk at the navel."""
    at, joints = look.skin.points, look.joints
    tall, navel = np.ptp(at[:, 2]), joints["LeftUpLeg"][2] + 0.10 * (joints["LeftUpLeg"][2] - joints["LeftFoot"][2])
    trunk = at[(np.abs(at[:, 0]) < 0.018 * tall) & (np.abs(at[:, 2] - navel) < 0.030 * tall)]
    return float(eased((np.ptp(trunk[:, 1]) / tall - STOUT[0]) / (STOUT[1] - STOUT[0]))) if len(trunk) else 0.0


# How much a long leg goes out with every metre down from the hem of what hangs over it, at the sides of somebody stout, and over how much of the top that is lost again.
OUT_BELOW, LOST_ABOVE = 0.06, 0.16


def one_side(legs, m, over, look, own, theirs):
    """At the sides of somebody stout trousers and what hangs over them fall in one line. Under a belly the hips are narrow and the thighs stand out below them: a top that lay on the hips, and trousers in it, were
    a waist pinched in over riding breeches. Both go out together there, so that neither comes through the other, as it is on who stands. (`own`, `theirs`: the weights of the legs and of the top.)"""
    from toon_skirts import at_rest
    much = stoutly(look)
    if not much or m.short:
        return
    # First off the underside of the belly, in front: drawn in to be under a top that lies close there they went into it, and at the hem one saw the skin before the waistband.
    trunk = np.unique(np.concatenate([over.pieces[name].grid.ravel() for name in ("front", "back")]))
    trunk = trunk[trunk >= 0]
    for cloth, some, gap in ((legs, np.unique(m.left[m.low:]), 0.0030), (legs, np.unique(m.right[m.low:]), 0.0030), (over, trunk, 0.0080)):
        at = cloth.at[some]
        ahead = eased((0.13 - np.abs(at[:, 0])) / 0.05) * (at[:, 1] < look.joints["LeftUpLeg"][1] - 0.04) * eased((m.waist + 0.02 - at[:, 2]) / 0.04)
        cloth.at[some] = at + ahead[:, None] * (off_skin(look.skin, at, gap) - at)
    stood, top = standing(legs.at, own, look), standing(over.at, theirs, look)
    hem = float(np.median(top[np.unique(over.pieces["front"].grid[0])][:, 2]))
    fork = float(stood[np.unique(m.left[m.low])][:, 2].min())
    if hem < fork + 0.02:
        return
    heights = np.arange(fork - 0.10, hem + LOST_ABOVE + 0.01, 0.008)
    turned = lambda at: np.arctan2(np.abs(at[:, 0]), -(at[:, 1] - middle))
    middle = float(stood[np.unique(m.left[m.low:]), 1].mean())
    # How far out they go at each height, one side as the other.
    wide = np.array([np.abs(stood[(np.abs(stood[:, 2] - height) < 0.012), 0]).max(initial=0.0) for height in heights])
    under = heights <= hem + 0.004
    line = np.where(under, wide, 0.0)
    for row in range(1, len(heights)):
        line[row] = max(line[row], line[row - 1] - OUT_BELOW * (heights[row] - heights[row - 1]))
    more = np.where(under, line - wide, 0.0)
    last = int(np.flatnonzero(under)[-1])
    more[last:] = more[last] * (1 - eased((heights[last:] - heights[last]) / LOST_ABOVE))
    for _ in range(3):
        more[1:-1] = (more[:-2] + 2 * more[1:-1] + more[2:]) / 4
    for cloth, at, follow in ((legs, stood, own), (over, top, theirs)):
        some = np.flatnonzero(np.isfinite(at).all(axis=1) & (at[:, 2] > heights[0]) & (at[:, 2] < heights[-1]))
        some = np.intersect1d(some, trunk) if cloth is over else some
        places = at[some]
        beside = eased((np.sin(turned(places)) - 0.30) / 0.60)
        moved = places.copy()
        moved[:, 0] += much * np.sign(places[:, 0]) * beside * np.interp(places[:, 2], heights, more)
        cloth.at[some] = at_rest(moved, follow[some], look)


def tailored(wide, bare, centres, frames, over, level, much=1.0, least=0.60, stout=0.0):
    """The rounds of a long leg cut as a tailor does it: from the thigh to the hem every side of it is one clean line, that goes neither in at the knee nor out again at the calf. Cloth that kept
    everywhere the same air to the leg in it drew that leg after, and a trouser leg looked like a string of sausages. `wide` are the rounds from the hem up as they would lie, `bare` those of the leg
    alone, each about its place of `centres` in one of `frames`, `over` how far each is over the hem (metres), `level` how far down the leg (0 the hip, 1 the knee). Where the leg comes through the line the
    cloth lies `NEAR_THE_LEG` on it, and hangs straight down from there."""
    first = int(np.argmin(np.abs(level - FALLS_FROM)))
    if first < 3:
        return wide
    # (The leg in it bends at the knee. What is to be straight is where the sides are, not how far they lie from its middle.)
    way = np.stack([np.sin(ANGLES)[:, None] * frame[0] + np.cos(ANGLES)[:, None] * frame[1] for frame in frames])
    share = np.clip(over / over[first], 0, 1)[:, None]
    straight = (1 - share)[..., None] * centres[0] + share[..., None] * centres[first]
    off = ((centres[:, None] - straight) * way).sum(axis=2)
    side, need = wide + off, bare + off + NEAR_THE_LEG
    # (And never so narrow against the thigh that the leg is a carrot, or that one swells over it at the hip as riding breeches do.)
    side[0] = np.maximum(bare[0] + off[0] + (TAPERS - STOUT_NARROWS[2] * stout) * (wide[0] - bare[0]), (least - STOUT_NARROWS[1] * stout) * side[first])
    out = need[1:first] - side[first] * share[1:first]
    hem = np.maximum(side[0], np.minimum((out / (1 - share[1:first])).max(axis=0), need[1:first].max(axis=0)))
    # A thick leg has a thick calf too: with the line led out over it the hem was half as wide again as told, and a stout man stood in two tubes. There it goes on in to the hem, and
    # the calf lifts the cloth by itself (below).
    hem = hem - STOUT_NARROWS[0] * stout * (hem - side[0])
    line = side.copy()
    line[:first + 1] = ((1 - share) * hem + share * side[first])[:first + 1]
    # Where the calf still stands out over it the cloth goes out in one long low hill, and not in a knob as short as that is.
    over_it = np.maximum(need - line, 0) * (np.arange(len(line)) < first)[:, None]
    rows = np.arange(len(line))
    over_it = np.max([over_it[np.clip(rows + by, 0, len(line) - 1)] for by in range(-3, 4)], axis=0)
    line = line + softened(over_it, 6.0, 2.2, even=False)
    inside = 1 - (1 - FALLS_INSIDE) * eased((np.sin(ANGLES) - 0.1) / 0.6)
    return wide + much * inside * (eased((level - FALLS_FROM + FALLS_OVER) / FALLS_OVER))[:, None] * (line - wide - off)


def drawn_in(radius, by):
    """The round of a left leg (radii at the ANGLES) as it is, about the same middle, when all of it lies `by` metres nearer to the other leg."""
    aside, ahead = radius * np.sin(ANGLES) + by, radius * np.cos(ANGLES)
    order = np.argsort(angle := np.arctan2(aside, ahead))
    return np.interp(ANGLES, angle[order], np.hypot(aside, ahead)[order], period=2 * np.pi)


def top_of(surface, places):
    """How high a surface goes straight over or under each of `places` (m), -inf where it is beside them."""
    a, b, c = (surface.points[surface.triangles[:, corner]] for corner in range(3))
    flat = lambda one, two: one[..., 0] * two[..., 1] - one[..., 1] * two[..., 0]
    a_, b_, c_ = (places[:, None, :2] - corner[None, :, :2] for corner in (a, b, c))
    shares = np.stack([flat(b_, c_), flat(c_, a_), flat(a_, b_)], axis=2)
    whole = shares.sum(axis=2)
    inside = (np.abs(whole) > 1e-12) & (shares * np.sign(whole)[..., None] >= 0).all(axis=2)
    return np.where(inside, (shares * np.stack([a[:, 2], b[:, 2], c[:, 2]], axis=1)).sum(axis=2) / np.where(inside, whole, 1), -np.inf).max(axis=1)


def lying(ring, ahead, tilt, up, shoe, joint, gap, toes_up=TOES_UP):
    """How a hem lies on the shoe when a person stands, two lengths (m): how much further out it has to be in front, to lie over the edge of the opening of the shoe and not to end
    before it, and how much higher there than behind, to be `gap` over the shoe. `ring` is the hem where it would be if it were level, `ahead` how much each place of
    it is in front (-1..1), `tilt` which share of the height it takes, `up` the way that goes, `joint` that of the foot, and `toes_up` how much the shoe comes up
    against the hem (`TOES_UP`, less where the hem goes along)."""
    out = higher = 0.0
    before, tip = ahead > 0.3, int(np.argmax(ahead))
    # A leg leans: what goes up along it goes back too. So each is looked for with the other as it was found last.
    for _ in range(3):
        under = top_of(shoe, ring[tip] + higher * up - np.outer(AHEAD - REACH, (0, 1, 0))) > (shoe.points[:, 2].min() + joint[2]) / 2
        out = AHEAD[np.argmax(under)] if under.any() else 0.0
        there = ring - np.outer(out * forward(ahead), (0, 1, 0)) + np.outer(higher * tilt, up)
        need = top_of(shoe, there) + toes_up * np.maximum(joint[1] - there[:, 1], 0) + gap - ring[:, 2]
        higher = max(float((need[before] / tilt[before]).max()), 0.0)
    return float(out), higher


def forward(ahead):
    """How much of a length by which the front of a hem goes out each place of it goes, by how much in front it is (-1..1)."""
    return eased(ahead) ** 1.5


def aired(share, air):
    """What a slim leg stands off the narrow one the old garment gives (metres), by the angle, at `share` of the way from the hem to the fork: all of `air` at the outer side,
    less in front and behind, and next to nothing at the inner side: the legs of a person pass each other within a few millimetres."""
    return sided(np.interp(share, *zip(*air)), 0.20)


def sided(outer, inner):
    """A width by the angle about the left leg: all of `outer` at its outer side, less in front and behind, and `inner` of it (a share) at the side of the other leg."""
    return outer * (1 - (1 - inner) * (0.5 + 0.5 * np.sin(ANGLES)) ** 1.2)


# In the pose of the files the legs stand apart, and a hem lies square to them. Who stands at ease has the thighs so much nearer to each other, and the hem would go down to the outer side.
LEVEL = np.radians(2.5)
# Loose legs fall straight down from the widest place of the hip, however thin the thigh is in them, as one sees it from in front on somebody who stands. In the clips the thighs lean in then,
# one by three and the other by seven degrees, and with cloth that went along beside them one would be shaped like a pear. The hem is there this share of the greatest width.
LEAN = np.radians(5.0)
OUTSIDE = np.abs(ANGLES + np.pi / 2) < 0.2


def plumb(half, line, way, steps, hem, share=PLUMB):
    """How far beside the line of the leg the outer side of a loose one is at its hem (a place of that line, by its number), if it falls straight down from where the old garment goes out
    farthest at the places `steps`: from the joint of the hip to a little under the fork. The hem is there `share` of that."""
    down = np.linalg.norm(line - line[0], axis=1)
    beside = np.array([filled(rounds(half, line[step], axes_of(way[step]), [0.0]))[0, OUTSIDE].max() for step in steps])
    widest = (line[0, 0] - np.sin(LEAN) * down[steps] + np.cos(LEAN) * beside).max()
    return (share * widest - line[0, 0] + np.sin(LEAN) * down[hem]) / np.cos(LEAN)


def cut_legs(look, how, top=None, shoe=None):
    """The places of shorts or trousers on this body. `top` is the cut of the garment over them: they stay under it, and
    without one they end where the old ones did; `shoe` the left shoe (a surface with
    normals) a long leg ends on: it goes round it."""
    around, low, high = how["around"], how["low"], how["high"]
    cloth, left, right = halves(around, low, high)
    at, joints = cloth.at, look.joints
    mean = np.array([look.bottom.points[look.bottom.part == number][:, 0].mean() for number in range(look.bottom.part.max() + 1)])
    # The old garment is two halves, or, as trunks are, one piece for both legs: of that what lies on this side of the middle.
    own, both = (np.isin(look.bottom.part, np.flatnonzero(some))[look.bottom.triangles].all(axis=1) for some in (mean > 0.01, np.abs(mean) <= 0.01))
    half = SimpleNamespace(points=look.bottom.points, triangles=look.bottom.triangles[own | both & (look.bottom.points[look.bottom.triangles][:, :, 0] > 0).any(axis=1)])
    hip, knee, foot = (joints[name] for name in ("LeftUpLeg", "LeftLeg", "LeftFoot"))
    of_body = hasattr(look.bottom, "hem")
    old_hem = np.array([0, 0, look.bottom.hem]) if of_body else min(open_rings(half), key=lambda ring: ring[:, 2].mean()).mean(axis=0)
    short = old_hem[2] > knee[2]
    line, way = limb((hip, knee) if short else (hip, knee, foot + 0.3 * (foot - knee)))
    if of_body:
        old_hem = line[np.argmin(np.abs(line[:, 2] - old_hem[2]))]
    # The seam in the middle of the body, front to back: the old garment cut along the plane between the legs.
    rim = np.array([look.bottom.waist]) if hasattr(look.bottom, "waist") else max(open_rings(look.bottom), key=lambda ring: ring[:, 2].mean())[:, 2]
    band = None if top else how.get("band")
    waist = top.hem + how["waist_in"] if top else rim.mean() - band[0] if band else rim.min() - 0.004
    # Trunks sit a little higher behind: there the skin may end only just under the old ones. And they give way to a belly in front.
    sink = getattr(look.bottom, "sink", 0.0)
    lift = lambda angle: band[2] * (0.5 - 0.5 * np.cos(angle)) - sink * (0.5 + 0.5 * np.cos(angle)) ** 1.3 if band else 0.0 * angle
    middle = np.array([0.0015, float(np.mean(half.points[np.unique(half.triangles)][:, 1])), hip[2] + 0.02])
    axes = axes_of((1, 0, 0))
    seam = Rounds(middle, axes, [0.0, 1.0], np.repeat(softened(filled(rounds(half, middle, axes, [0.0])), 7.0, even=False), 2, axis=0))
    turn = np.linspace(-0.45 * np.pi, 1.45 * np.pi, 400)
    curve_ = seam.at(0.0, turn) * (0, 1, 1)
    lowest = int(np.argmin(np.where((turn > 0.2) & (turn < np.pi - 0.2), curve_[:, 2], np.inf)))
    crotch = curve_[lowest]
    front = lowest - int(np.argmax(curve_[lowest::-1, 2] >= waist + lift(0.0)))
    back = lowest + int(np.argmax(curve_[lowest:, 2] >= waist + lift(np.pi)))
    rises = [even_steps(curve_[lowest:front - 1:-1], high + 1), even_steps(curve_[lowest:back + 1], high + 1)]
    # The leg from the hem to the crotch, in rounds about its own line.
    height = lambda place: int(np.argmin(np.abs(dot(line - place, way))))
    first, last = height(old_hem), height(crotch)
    pace = np.linalg.norm(line[1] - line[0])
    end, fall = first, 0 if short or of_body else how.get("fall", 0)
    rest = how.get("rest", max(2 * fall - 1, 0)) if shoe is not None else 0
    if rest:
        # Cloth that hangs straight is long enough to lie on the shoe in front, and to go a little down over its edge behind.
        heel = shoe.points[shoe.points[:, 1] > foot[1] + 0.02, 2].max() - OVER_SHOE
        step = max(end - int(np.ceil(0.014 / pace)), 0)
        before = WIDER * filled(rounds(half, line[step], axes_of(way[step]), [0.0]))[0, np.argmin(np.abs(ANGLES))]
        instep = top_of(shoe, line[end] - np.outer(before + AHEAD[:26], (0, 1, 0))).max() + TOES_UP * before + how["thick"] - how["slant"]
        first += int(rest * max(line[end, 2] - min(heel, instep if np.isfinite(instep) else heel), 0) / pace)
    knots = ((0, 0.0), (how["close"][0], how["close"][1] / (pace * (first - last))), (low, 1.0)) if how.get("close") and not short else ((0, 0.0), (low, 1.0))
    dense = (first + (last - first) * np.interp(np.arange(low + 1), *zip(*knots))).round().astype(int)
    # Measured a little above the hem at the lowest: right at it there may be no cloth to meet any more. And a foot is no measure for a leg: of the body it is the shin.
    lowest = max(end - int(np.ceil(0.014 / pace)), 0)
    if of_body and not short:
        lowest = min(lowest, height(foot) - int(0.045 / pace))
    wide = [filled(rounds(half, line[step], axes_of(way[step]), [0.0])) for step in np.minimum(dense, lowest)]
    if of_body and not short:
        wide = np.array(wide)[:, 0]
        level, tall = np.interp(line[dense][:, 2], (foot[2], knee[2], hip[2]), (2.0, 1.0, 0.0)), np.ptp(look.skin.points[:, 2]) / 1000
        told = np.transpose(WIDE if how["loose"] == "wide" else how["loose"])
        wider, nearer = (tall * np.interp(level, told[0], much) for much in told[1:])
        # (Never narrower than the leg and the cloth on it; but farther from the other leg it may go, and the skin between the legs gives way.)
        bare = wide - air_of(how, level)[:, None]
        wide = np.array([drawn_in(one + max(much / 2, how["thick"] + 0.0010), by) for one, much, by in zip(bare, wider, nearer)])
        if how.get("falls"):
            wide = tailored(wide, bare, line[dense], [axes_of(way[step]) for step in dense], pace * (first - dense), level, how["falls"], how.get("least", 0.60), stoutly(look))
            wide = wide + bends(level, pace * (first - dense), how["falls"] * (0.6 if how.get("folds") == "broken" else 1.0))
        wide = wide[:, None]
    elif fall:
        wide = hanging(np.array(wide), pace * (first - dense), pace * (first - height(knee)), fall)
    if how["ease"]:
        # Shorts end on a bare thigh: the hem goes by it and not by how wide the old one stood, and the legs run straight up from there.
        outer, inner = how["ease"] if np.ndim(how["ease"]) else (how["ease"], how["ease"])
        skin = filled(rounds(look.skin, line[first] + 0.01 * way[first], axes_of(way[first]), [0.0], outer=False))
        if np.ndim(how["ease"]):
            falls = plumb(half, line, way, np.arange(max(last - int(0.08 / pace), 0), dense[low - 2] + 1, 3), first, how.get("plumb", PLUMB)) - skin[:, OUTSIDE].mean()
            outer += how.get("straight", 1) * max(falls - outer, 0)
        skin = skin + sided(outer, inner / outer)
        wide = [skin + (wide[low - 2] - skin) * row / (low - 2) if row < low - 2 else wide[row] for row in range(low + 1)]
    sides = None
    if of_body:
        # The seam at the side is one straight line as well, from a little over the knee to the hem: by the middle of every round alone it went back with the calf, and a stripe on it wavered.
        found = [(ring := Rounds(line[step], axes_of(way[step]), [0.0, 1.0], np.repeat(softened(wide[row], how["waves"], even=False), 2, axis=0))).at(0.0, np.array([seams_of(ring)[1]]))[0, 1] for row, step in enumerate(dense)]
        upto = max(int(np.argmin(np.abs(line[dense][:, 2] - (knee[2] + 0.55 * (hip[2] - knee[2]))))), 2) if not short else low
        slope, start = np.polyfit(np.arange(upto + 1), found[:upto + 1], 1)
        sides = np.where(np.arange(len(dense)) <= upto, start + slope * np.arange(len(dense)), found)
        # (Over that it goes on into the middle of the hip.)
        sides[upto:] += (start + slope * upto - found[upto]) * eased(1 - np.arange(len(dense) - upto) / max(len(dense) - 1 - upto, 1))
    for row, step in enumerate(dense):
        frame, centre, radius = axes_of(way[step]), line[step], softened(wide[row], how["waves"], even=False)
        if how.get("air"):
            radius = radius + aired((first - step) / (first - last), how["air"])
        if how.get("close") and not short:
            # (One that ends over the ankle lies on nothing: with all of the rolls it was a bell.)
            radius = radius + ((0.0 if getattr(look, "whole", False) else 0.60) * settled(pace * (first - step)) if of_body else broken(pace * (first - step), rest))
        ring = Rounds(centre, frame, [0.0, 1.0], np.repeat(radius, 2, axis=0))
        inner, outer = (np.pi / 2, -np.pi / 2) if short else seams_of(ring)
        if sides is not None:
            turns_ = np.linspace(-np.pi / 2 - 0.9, -np.pi / 2 + 0.9, 361)
            outer = float(turns_[np.argmin(np.abs(ring.at(0.0, turns_)[:, 1] - sides[row]))])
        inside = inner + (ring.angle(crotch) - inner) * eased(row / low)
        if short and not of_body:
            at[left[row]] = even_steps(ring.at(0.0, inside - np.linspace(0, 2 * np.pi, 240)), around + 1)
        else:
            # From the seam between the legs round the front to the one at the side, and back behind: as many threads on either way.
            ways = [even_steps(ring.at(0.0, np.linspace(*turns, 160)), around // 2 + 1) for turns in ((inside, outer), (outer, inside - 2 * np.pi))]
            at[left[row]] = np.concatenate([ways[0], ways[1][1:]])
    at[left[low:, 0]], at[left[low:, around]] = rises
    # The hips: a sheet in the frame of the crotch, the two rises and the waist, laid on the old garment.
    heights = np.arange(crotch[2] + 0.03, waist + 0.02, 0.01)
    upright = np.array([0.0, middle[1], 0.0])
    hips = Rounds(upright, axes_of(UP), heights, softened(filled(rounds(look.bottom, upright, axes_of(UP), heights)), 6.0, 1.5))
    roof = even_steps(hips.at(waist, np.linspace(0, np.pi, 200)), around + 1)
    trunk = None
    if band:
        # Bare above it: the band draws the cloth in to the skin there.
        heights = np.arange(waist - sink - 0.03, waist + band[0] + 0.03, 0.006)
        # The first skin a ray meets, and only near the old garment: the hands hang at that height.
        own, near_ = (rounds(surface, upright, axes_of(UP), heights, outer=False) for surface in (look.skin, look.bottom))
        own = np.where(np.abs(own - filled(near_)) < 0.03, own, np.nan)
        # Where it ends lower down it goes on as it was above, at each side for itself.
        for side in np.flatnonzero(np.isfinite(own).any(axis=0)):
            there = np.flatnonzero(np.isfinite(own[:, side]))
            own[:, side] = np.interp(np.arange(len(own)), there, own[there, side])
        # Nobody is quite even: the band lies on the wider side.
        own = np.fmax(own, own[:, -np.arange(len(ANGLES)) % len(ANGLES)])
        trunk = Rounds(upright, axes_of(UP), heights, softened(filled(own), 9.0, 1.0))
        turn = np.linspace(0, np.pi, 200)
        roof = even_steps(trunk.at(waist + lift(turn), turn, band[1]), around + 1)
        roof[[0, -1], 0] = 0
        at[left[-1, [0, around]]] = roof[[0, -1]]
        for rise in (0, around):
            # The two rises go over into it, the last third of their way.
            much = eased(np.linspace(-2, 1, high + 1))[:, None]
            at[left[low:, rise]] += much * (roof[0 if rise == 0 else -1] - at[left[-1, rise]])
    roof[0], roof[-1] = at[left[-1, 0]], at[left[-1, around]]
    at[left[low:]] = coons(at[left[low]], roof, at[left[low:, 0]], at[left[low:, around]])
    edges, free, pull = cloth.edges("left"), np.zeros(len(at)), np.zeros(len(at))
    # The legs are even already; from a little under the fork up the sheet finds its shape.
    free[left[low - 2:-1]], free[left[low:, [0, around]]] = 1, 0
    pull[left[1:-1]] = 0.7 * eased((np.arange(1, low + high) - low + 3) / 3)[:, None]
    # In the fork of the legs the old cloth is a crumple: there the new one goes from edge to edge by itself.
    pull[left[1:-1]] *= eased((np.linalg.norm(at[left[1:-1]] - crotch, axis=2) - 0.01) / 0.06)
    some = np.flatnonzero(free)
    for _ in range(30):
        cloth.at = cloth.at + 0.5 * free[:, None] * (cloth.mean(cloth.at, edges) - cloth.at)
        cloth.at[some] += pull[some, None] * (near(cloth.at[some], half, 12)[2] - cloth.at[some])
        cloth.at[some, 0] = np.maximum(cloth.at[some, 0], 0.002)
    free[left[1:-1]], free[left[low:, [0, around]]] = 1, 0
    cloth.evened(free, 10, edges)
    if np.ndim(how["ease"]):
        flat_in_front(cloth, left, low, hip[0], how.get("apron", 0) * (look.joints["LeftUpLeg"][2] - look.joints["LeftLeg"][2]))
    if of_body:
        flat_behind(cloth, left, low, how.get("apron", 0) * (hip[2] - knee[2]) or 0.030)
    if how.get("hangs"):
        # A long leg breaks at the knee: what falls from the seat ends there, and at the side it is as wide as told.
        hung_down(cloth, left if short else left[np.argmin(np.abs(line[dense][:, 2] - knee[2])):], how["hangs"], 1.0 if short else 0.0)
    if short and of_body:
        meeting(cloth, left[:low + 1], hip, knee, how.get("straight", 1), how.get("apart", -0.0010))
        shut_at_the_fork(cloth, left, low)
    elif of_body and getattr(look, "whole", False):
        # Long legs meet under the fork as well, down to the middle of the thighs: right under it a small gap stood open over thighs that touch, a dark hole.
        over = cloth.at[left[:low + 1]][..., 2].mean(axis=1)[:, None] - knee[2]
        meeting(cloth, left[:low + 1], hip, knee, eased((over / (crotch[2] - knee[2]) - 0.20) / 0.72), how.get("apart", -0.0040))
    if of_body and getattr(look, "whole", False):
        for _ in range(2):
            cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
            stood = standing(cloth.at, follows(cloth, look, "bottom"), look, INWARD)
            shut_below(cloth, SimpleNamespace(left=left, right=right, low=low), stood, *((9.0, 0.0022) if short else (0.150, 0.0016)))
    if how.get("rise") or how.get("curve"):
        risen(cloth, left, rise_of(how, np.linspace(0, 1, around + 1), np.ptp(cloth.at[left[0]][:, 0])), low)
        if of_body:
            # (What goes up at the outer side takes the seat along: it is laid flat once more.)
            flat_behind(cloth, left, low, how.get("apron", 0) * (hip[2] - knee[2]) or 0.030)
    if np.ndim(how["ease"]) or of_body:
        # What is cut from the body alone is out of it everywhere: also in the legs, where thick thighs fill the cloth, and at an upper edge that no band holds, for that may lie on a belly.
        rows = left[0 if of_body else low:None if of_body and not band else -1]
        cloth.at[rows] = off_skin(look.skin, cloth.at[rows].reshape(-1, 3), how["thick"]).reshape(-1, around + 1, 3)
    if of_body and short and how.get("hangs"):
        # (Once more: where the hip came through the cloth went out by itself, and under it lay a dent.)
        hung_down(cloth, left, how["hangs"])
    if top:
        under_top(cloth, left, top, short)
    if of_body and getattr(look, "whole", False):
        cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
        shut_sheets(cloth, left, low, standing(cloth.at, follows(cloth, look, "bottom"), look, INWARD))
        spread_out(cloth, left, low)
        if short or getattr(look, "whole", False):
            evened_down(cloth, left, low)
            cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
            shut_sheets(cloth, left, low, standing(cloth.at, follows(cloth, look, "bottom"), look, INWARD))
        cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
        # (More than once: what goes to another place goes with other bones there.)
        for _ in range(3):
            filled_in(cloth, left, low, standing(cloth.at, follows(cloth, look, "bottom"), look, INWARD), parts=2.0 if short else 0.9)
            cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
        one_sheet(cloth, left, low)
        # (And once more together: on who is stout the first threads lay a centimetre off the middle again, and the sky came in between the legs.)
        cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
        shut_below(cloth, SimpleNamespace(left=left, right=right, low=low), standing(cloth.at, follows(cloth, look, "bottom"), look, INWARD), *((9.0, 0.0022) if short else (0.170, 0.0022)))
        if short:
            parted(cloth, left, low, standing(cloth.at, follows(cloth, look, "bottom"), look, INWARD), how.get("parted", 0.0140 if np.ndim(how["ease"]) and how["ease"][0] > 0.0105 else 0.0110))
            # (Never into a thigh that fills the leg.)
            cloth.at[left[:low - 2]] = off_skin(look.skin, cloth.at[left[:low - 2]].reshape(-1, 3), how["thick"]).reshape(-1, around + 1, 3)
        cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
    if not short:
        # The hem is a little higher in front, and no part of the end of the leg is in the shoe.
        out, slant, soft = 0.0, how["slant"], 0.09 + 0.03 * rest
        for row in range(low):
            over = pace * (first - dense[row])
            ring, up = cloth.at[left[row]], -way[dense[row]]
            ahead = unit(ring - line[dense[row]]) @ axes_of(way[dense[row]])[1]
            # Stiff cloth leans as one; where it lies on the shoe it goes over that in a bow and hangs down beside it.
            tilt = (0.5 + 0.5 * ahead) ** (1 + rest)
            if row == 0 and rest:
                # How much of the way the hem goes with the foot by itself.
                cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
                along = follows(cloth, look, "bottom")[left[0]][:, [name.startswith(("LeftFoot", "LeftToe")) for name in look.bones]].sum(axis=1)
                out, higher = lying(ring, ahead, tilt, up, shoe, foot, how["thick"] + 0.0010, TOES_UP * (1 - along[ahead > 0.3].mean()))
                out, slant = rest * out, slant + rest * max(higher - slant, 0)
            ring = ring + eased(1 - over / soft) * ((slant * tilt)[:, None] * up + (out * forward(ahead))[:, None] * (0, -1, 0))
            cloth.at[left[row]] = off_skin(shoe, ring, how["thick"] + 0.0030) if shoe is not None and over < 0.06 + 0.04 * rest and not of_body else ring
        if of_body and shoe is not None:
            # A long hem hangs down before the instep, where a low shoe is open already.
            round_the_shoe(cloth, left, low, shoe, line[first], how["thick"] + 0.0035, look.joints["LeftFoot"][2] + 0.05)
            out_of_the_shoe(cloth, left[:low // 3], shoe, line[first], how["thick"] + 0.0010)
            # (More room about the ankle, which the foot bends; up at the calf that would be a knob.)
            end = cloth.at[left[:low // 2]]
            room = 0.0040 * eased(1.2 - (end[..., 2] - end[0, :, 2].mean()) / 0.15)
            for _ in range(2):
                cloth.at[left[:low // 2]] = off_skin(look.skin, cloth.at[left[:low // 2]].reshape(-1, 3), how["thick"] + room.ravel()).reshape(-1, around + 1, 3)
    if of_body and not short and how.get("close") and getattr(look, "whole", False):
        broken_once(cloth, left, low, 0.35 if how.get("over", 0) > 0.050 else 1.0)
        if shoe is not None:
            cloth.at[left[:low // 2]] = off_skin(shoe, cloth.at[left[:low // 2]].reshape(-1, 3), how["thick"] + 0.0024).reshape(-1, around + 1, 3)
        # (All the way up the leg, with less and less room: ended at one thread it was a step round the calf of leggings.)
        end = cloth.at[left[:low]]
        room = 0.0025 * eased(1.2 - (end[..., 2] - end[0, :, 2].mean()) / 0.15)
        cloth.at[left[:low]] = off_skin(look.skin, end.reshape(-1, 3), how["thick"] + room.ravel()).reshape(-1, around + 1, 3)
    if of_body and not short and how.get("creased"):
        ironed(cloth, left, low, how["creased"])
    cloth.at[right] = cloth.at[left[:, ::-1]] * FLIP
    return cloth, SimpleNamespace(left=left, right=right, low=low, on_shoe=shoe is not None, crotch=crotch, waist=waist, hip=hip[2], belt=waist_of(look, how), of_body=of_body, line=line[dense], way=way[dense], short=short, trunk=trunk, lift=lift,
                                  straight=fall > 0.75, floor=look.skin.points[:, 2].min())


def broken_once(cloth, grid, low, much=1.0, over=0.30):
    """The end of a long leg: it falls straight from the shin to the shoe, no part of it out before that line (where it made room for the shoe and the ankle all round it was a bulb), and breaks there once, in front:
    a fold comes round from the outer side and hangs over a hollow, the hem lies on the shoe under it. Behind it sinks a little over the heel. `much`: how deep, less for one that ends over the ankle."""
    height = cloth.at[grid[:low], 2] - cloth.at[grid[0], 2]
    last = int(np.searchsorted(height.mean(axis=1), over))
    if last < 4 or last >= low:
        return
    ring, height = cloth.at[grid[:last + 1]], height[:last + 1]
    share = np.clip(height / height[-1], 0, 1)[..., None]
    middle = ring[:, :-1].mean(axis=1)[:, None]
    away = unit((ring - middle) * (1, 1, 0))
    beyond = np.maximum(((ring - (ring[0] + share * (ring[-1] - ring[0]))) * away).sum(axis=-1), 0)
    ahead, outside, behind = np.maximum(-away[..., 1], 0), np.maximum(away[..., 0], 0), np.maximum(away[..., 1], 0)
    wave = lambda at, wide: np.exp(-0.5 * ((height - at) / wide) ** 2)
    # (It climbs from the front to the side: 5 cm over the hem there, 8 cm here.)
    lies = 0.050 + 0.034 * outside
    front = np.clip(ahead + 0.7 * outside, 0, 1) ** 1.5
    fold = front * (0.0042 * wave(lies + 0.020, 0.012) - 0.0050 * wave(lies - 0.004, 0.009)) + behind ** 2 * (0.0026 * wave(0.075, 0.016) - 0.0030 * wave(0.050, 0.011))
    cloth.at[grid[:last + 1]] = ring + (much * fold - 0.9 * beyond)[..., None] * away


def ironed(cloth, grid, low, out=0.0050):
    """The crease of pressed trousers is an edge of the leg and no line on it: down the middle of front and back its thread stands out, `out` metres, and beside it the round goes flat towards the seams."""
    around = grid.shape[1] - 1
    ring = cloth.at[grid[:low]]
    middle = ring[:, :-1].mean(axis=1)[:, None]
    away = unit((ring - middle) * (1, 1, 0))
    column = np.arange(around + 1)
    fades = eased((low - 1 - np.arange(low)) / (0.45 * low))[:, None]
    much = sum(np.interp(np.abs(column - edge), (0, 1, 2, 3, 4), (1.0, 0.25, -0.30, -0.25, 0.0)) for edge in (around // 4, 3 * around // 4))
    # (Never nearer to the leg than a millimetre and a half: it is taken in only where there is air.)
    cloth.at[grid[:low]] = ring + (out * fades * np.where(much > 0, much, 0.8 * much))[..., None] * away


# How far (metres) the end of a leg may go out over the shoe it hangs on, and over how much of the leg that comes and goes.
OUT_OVER, COMES = 0.030, 0.225


def round_the_shoe(cloth, grid, low, shoe, middle, gap, high):
    """The end of a long leg hangs down round the shoe, level: where tongue or laces stand in its way it goes out over them, straight away from the middle of the leg, and the cloth over it with it, in the soft
    bend that is called a break. (Laid on the shoe by the shortest way it went up there, and every hem had a bite out of its front.)"""
    ring = cloth.at[grid[:low // 2]]
    under = shoe.points[np.unique(shoe.triangles)]
    under = under[under[:, 2] < high]
    away, about = (under - middle)[:, :2], (ring - middle)[..., :2]
    turn, far = np.arctan2(away[:, 0], -away[:, 1]), np.linalg.norm(away, axis=1)
    own, reaches = np.arctan2(about[..., 0], -about[..., 1]), np.linalg.norm(about, axis=2)
    need = np.zeros(ring.shape[:2])
    for row in range(len(ring)):
        for column in range(ring.shape[1]):
            # What of the shoe is as high as this place, beside it.
            beside = (np.abs((turn - own[row, column] + np.pi) % (2 * np.pi) - np.pi) < 0.16) & (np.abs(under[:, 2] - ring[row, column, 2]) < 0.007)
            need[row, column] = far[beside].max(initial=0) + gap - reaches[row, column]
    need = np.clip(need, 0, OUT_OVER)
    over = ring[..., 2] - ring[0, :, 2]
    # Whatever is needed anywhere up a thread goes out as one, and is lost again farther up.
    need = np.maximum(need[:1], 0) if len(need) == 1 else (need * (over < 0.05)).max(axis=0)[None]
    for _ in range(4):
        need[:, :-1] = np.maximum(need[:, :-1], (np.roll(need[:, :-1], 1, axis=1) + 2 * need[:, :-1] + np.roll(need[:, :-1], -1, axis=1)) / 4)
    need[:, -1] = need[:, 0]
    # (More ahead than aside: it is one leg that breaks, and its threads and the crease in it stay straight.)
    out = unit(np.concatenate([about, np.zeros(about.shape[:2] + (1,))], axis=2)) * (0.3, 1, 1)
    cloth.at[grid[:low // 2]] = ring + (need * eased(1.15 * (1 - over / COMES)))[..., None] * out


def out_of_the_shoe(cloth, rows, shoe, middle, gap, lifts=0.35):
    """What is still in the shoe then, under a tall tongue, comes out of it: more by going out than by going up (`lifts` of the way up is left), and what is beside it goes a part of the way along, so that
    the hem lies over the tongue in one bow."""
    for turn in range(4):
        ring = cloth.at[rows]
        far, normal = missing(shoe, ring.reshape(-1, 3), gap)
        normal = normal * (0.3 if turn < 2 else 1, 1, 1)
        away = unit((ring - middle) * (1, 1, 0)).reshape(-1, 3) * (0.3 if turn < 2 else 1, 1, 1)
        # As far out as makes up for what it does not go up.
        aside = (normal * away).sum(axis=1)
        step = far[:, None] * (normal * (1, 1, lifts) + (np.maximum(normal[:, 2], 0) ** 2 * (1 - lifts) / np.maximum(aside, 0.35))[:, None] * away)
        step = step.reshape(ring.shape)
        if turn < 2:
            size = np.linalg.norm(step, axis=2)[:, :-1]
            most = size.max(axis=0)
            if most.max() > 0:
                # The whole thread goes along, less the higher up, and the threads beside it.
                lead = step[size.argmax(axis=0), np.arange(size.shape[1])]
                for _ in range(14):
                    beside = (np.roll(lead, 1, axis=0) + 2 * lead + np.roll(lead, -1, axis=0)) / 4
                    lead = np.where((np.linalg.norm(lead, axis=1) < np.linalg.norm(beside, axis=1))[:, None], beside, lead)
                lead = np.concatenate([lead, lead[:1]])
                step = lead * eased(1.3 * (1 - np.arange(len(rows)) / len(rows)))[:, None, None]
        cloth.at[rows] = ring + step


def flat_in_front(cloth, grid, low, aside, apron=0.0, over=0.004):
    """The front of a loose garment, whose old one may bulge there: it hangs straight down from the waist to the thighs, `aside` from the middle, and straight across from one to the
    other, so between them it stands no more than `over` metres before that line. Nor does it go in there, to the fork (the row `low`) and beside it, where an old one lies on the body: down to `apron`
    metres below the fork it is one flat piece, that bends in a little between the legs."""
    places, count = cloth.at[grid], grid.shape[1] // 2
    # The front of the thigh by the height, from the threads that run round there.
    thigh = np.array([[np.interp(aside, row[:, 0], row[:, axis]) for axis in (2, 1)] for row in places[:, :count + 1]])
    thigh = thigh[np.argsort(thigh[:, 0])]
    height, ahead = places[..., 2], -places[..., 1]
    limit = np.interp(height, thigh[:, 0], -thigh[:, 1])
    for column in range(count + 1):
        # From the waist the cloth hangs over the furthest of the thigh, as a string drawn tight would.
        top, out = height[-1, column], ahead[-1, column]
        share = (top - height[:, column, None]) / np.maximum(top - thigh[:, 0], 1e-6)[None]
        line = np.where((share >= 0) & (share <= 1), out + share * (-thigh[:, 1] - out)[None], -np.inf).max(axis=1)
        limit[:, column] = np.maximum(limit[:, column], line)
    much = eased((aside - places[..., 0]) / 0.03) * (np.arange(grid.shape[1]) <= count) * (np.arange(len(grid)) < len(grid) - 1)[:, None]
    if apron:
        over_fork = height - height[low, 0]
        sheet = limit - 0.022 * eased(-over_fork / 0.03) * np.clip(1 - places[..., 0] / 0.035, 0, 1) ** 2
        # What lies further back is the floor between the legs and their inner sides.
        fill = eased((ahead + 0.02) / 0.05) * eased(1 + over_fork / apron)
        ahead = ahead + much * fill * np.maximum(sheet - ahead, 0)
    cloth.at[grid, 1] = -(ahead + much * (no_wider(ahead, limit + over) - ahead))


def flat_behind(cloth, grid, low, apron, bend=0.012):
    """The seat as one sheet: behind, the cloth goes straight across from where one half of it stands out farthest to where the other does, from the waist to the fork (the row `low`) and `apron`
    metres farther down; there it bends in a little where the two legs meet. What lies farther in front is the floor between the legs and their inner sides."""
    behind = cloth.at[grid[:, grid.shape[1] // 2:]]
    x, y, over_fork = behind[..., 0], behind[..., 1], behind[..., 2] - behind[low, -1, 2]
    far, peak = y.max(axis=1)[:, None], np.take_along_axis(x, y.argmax(axis=1)[:, None], axis=1)
    sheet = far - bend * eased(-over_fork / 0.03) * np.clip(1 - x / 0.030, 0, 1) ** 2
    middle = cloth.at[grid[:, :-1]][..., 1].mean(axis=1)[:, None]
    much = (x < peak) * eased((y - middle) / 0.04) * eased(1 + over_fork / apron) * (np.arange(len(grid)) < len(grid) - 1)[:, None]
    cloth.at[grid[:, grid.shape[1] // 2:], 1] = y + much * np.maximum(sheet - y, 0)


# How far inward (degrees) the thighs lean on somebody who stands, at the least: in the clip everybody comes with they hang straight down. Two legs drawn to meet on thighs that lean in by 2.5 degrees, as
# in most other clips, left a light slit there, a centimetre wide at the hem; now they lie a little in each other in those, and nobody sees that.
INWARD = 0.0


def meeting(cloth, grid, hip, knee, much=1.0, apart=-0.0010):
    """Loose short legs hang side by side: on somebody who stands (`INWARD`; at rest the legs are apart) no gap opens between them from the fork to the hem. The inner half of every
    round is drawn out as far as the middle of the body, and a trifle (`apart`) over it, the farther in a place lies the farther; or `much` of that way (one for all, or one for each round), where they are tight."""
    turn = np.arctan2((knee - hip)[0], -(knee - hip)[2]) + np.radians(INWARD)
    c, s = np.cos(turn), np.sin(turn)
    way = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    there = hip + (cloth.at[grid] - hip) @ way.T
    x, middle = there[..., 0], there[:, :-1, 0].mean(axis=1)[:, None]
    times = 1 + much * np.maximum((middle - apart) / np.maximum(middle - x.min(axis=1)[:, None], 1e-6) - 1, 0)
    there[..., 0] = np.where(x < middle, middle - (middle - x) * times, x)
    cloth.at[grid] = hip + (there - hip) @ way


def shut_below(cloth, m, stood, high=0.110, over=0.0016, most=0.022):
    """The legs of trousers from the fork `high` metres down meet on who stands (`stood`: the places of the cloth then, by their own weights). `meeting` draws them as if a leg turned as one: right under the
    fork the cloth goes half with the hips, and there a hole as large as a coin stayed open, through which one saw the light."""
    for grid, side in ((m.left, 1), (m.right, -1)):
        there = side * stood[grid[:m.low + 1]][..., 0]
        middle, least = there[:, :-1].mean(axis=1)[:, None], there.min(axis=1)[:, None]
        down = stood[grid[m.low]][:, 2].min() - stood[grid[:m.low + 1]][..., 2].mean(axis=1)[:, None]
        more = np.clip(least + over, 0, most) * eased(1.6 * (1 - down / high))
        cloth.at[grid[:m.low + 1], 0] -= side * more * np.clip((middle - there) / np.maximum(middle - least, 1e-6), 0, 1) ** 2


def shut_sheets(cloth, grid, low, stood, over=0.0008, most=0.030, deep=0.030, wide=0.070, below=0.075):
    """The front and the back of the fork each closed by itself. Under who is stout the legs meet deep inside, and the two flat sheets of front and seat ended a finger beside the middle: between them one looked
    in at the floor of the garment, a dark hole. What is seen from in front, or from behind, no more than `deep` behind the farthest of its round, goes to the middle of who stands (`stood`: all places then), the more
    the nearer it is, from a little over the fork (the row `low`) to `below` metres under it."""
    fork = stood[grid[low, 0], 2]
    for row in range(low + 5):
        ring = grid[min(row, len(grid) - 2)]
        there, much = stood[ring], eased(1.5 * (1 - max(fork - stood[ring][:, 2].mean(), 0) / below))
        if much <= 0:
            continue
        for side in (-1, 1):
            ahead = side * there[:, 1]
            seen = ahead > ahead.max() - deep
            # (Above the fork the seam itself is in the middle already, and lies far in on the floor.)
            least = there[seen, 0].min()
            more = np.clip(least + (over if row < low else 0.0), 0, most) * much
            share = np.where(seen, np.clip(1 - (there[:, 0] - least) / wide, 0, 1) ** 1.5, 0)
            cloth.at[ring, 0] -= more * share


def filled_in(cloth, grid, low, stood, wide=0.058, hollow=0.013, above=0.075, parts=0.9):
    """The cloth goes straight across the fork, in front and behind: closed at the middle, the two sheets still sank in there by a hand's breadth, and one saw a black hole in the shape of a kite. Within
    `wide` metres of the middle each round lies no more than `hollow` behind the line that its front (its seat) has beside that, its threads at even steps up to the middle; over the fork the less the
    farther up, to `above` metres. Under it the legs part: there it may lie farther in by `parts` metres for each it is lower, until the leg itself is before that and nothing is moved any more."""
    fork, half = stood[grid[low, 1:-1], 2].mean(), grid.shape[1] // 2
    for row in range(max(low - 8, 1), len(grid) - 1):
        high = stood[grid[row]][:, 2].mean() - fork
        much = eased(1.8 * (1 - high / above)) if high > 0 else 1.0
        if much <= 0:
            continue
        for side, ring in ((-1, grid[row][:half]), (1, grid[row][:half:-1])):
            # From the seam in the middle out: thread 0 of a leg is deep inside, and stays there; over the fork it is the seam that one sees.
            there = stood[ring]
            out = np.flatnonzero(there[:, 0] > wide)
            if not len(out) or out[0] < 3:
                continue
            last, first = int(out[0]), 1 if row <= low else 0
            some = np.arange(first, last)
            x = np.linspace(-0.0012 if row <= low else there[0, 0], there[last, 0], last - first + 1)[:-1]
            if row == low + 1:
                # (The place under the seam is the floor, deep inside: the thread beside it lies close to the seam here, or one looked in through the one square between them.)
                x[1:] = np.linspace(0.0012, there[last, 0], last - first)[:-1]
            ahead = side * there[last, 1]
            # (As it goes on from beside, so it comes in: with that slope, and no edge.)
            want = ahead - (hollow + parts * max(-high, 0)) * (1 - np.clip(x / there[last, 0], 0, 1)) ** 2
            more = want - side * there[some, 1]
            # (The end of the seam itself stood out before the cloth beside it, and higher than that: it lies in the sheet, and as high as its round goes there.)
            more = np.maximum(more, more * eased(1.4 - x / 0.024) if row >= low else 0)
            slope = (there[last, 2] - there[3, 2]) / max(there[last, 0] - there[3, 0], 1e-3) if last > 3 else 0.0
            level = np.where(some < 3, there[3, 2] + slope * (x - there[3, 0]) - there[some, 2], 0) * (row > low)
            share = 1.0 if row >= low else eased(more.max() / 0.012)
            # (Aside also where nothing sinks in: on who is stout two full thighs ended a finger beside the middle, a black slit down from the fork.)
            aside = max(share, eased(1.7 * (1 + high / 0.150)))
            cloth.at[ring[some]] += much * np.stack([aside * (x - there[some, 0]), share * side * more, share * level], axis=1)


def one_sheet(cloth, grid, low, times=10, threads=9):
    """The two sheets about the fork made even in themselves, up and across, so that no round stands out before the next: how far ahead and how high each place is, not how far aside. Under the fork the thread
    in the middle is the first beside the seam, which is the floor there."""
    rows = np.arange(max(low - 5, 0), min(low + 9, len(grid)))
    much = 0.5 * np.minimum(eased((rows - rows[0]) / 3), eased((rows[-1] - rows) / 4))[:, None, None] * eased(1.3 * (1 - np.arange(threads) / (threads - 1)))[None, :, None]
    for way in (1, -1):
        sheet = np.stack([(grid[row] if way > 0 else grid[row, ::-1])[(1 if row <= low else 0):][:threads] for row in rows])
        for _ in range(times):
            at = cloth.at[sheet][..., 1:]
            across, up = np.concatenate([at[:, 1:2], at, at[:, -1:]], axis=1), np.concatenate([at[:1], at, at[-1:]])
            cloth.at[sheet, 1:] = at + much * ((across[:, :-2] + across[:, 2:] + up[:-2] + up[2:]) / 4 - at)


def parted(cloth, grid, low, stood, gap, wide=0.060):
    """The ends of short legs go round, each by itself: in front and behind they part, by `gap` metres from the middle at the hem and less up to the fork, and only deep between them they meet, so that no light
    falls through. Flat across from one to the other they were a skirt."""
    ring = stood[grid[:low]]
    fork, hem = stood[grid[low, 1:-1], 2].mean(), ring[0, :, 2].mean()
    want = gap * np.clip((fork - ring[..., 2].mean(axis=1)) / (fork - hem), 0, 1) ** 1.6
    least = ring[..., 0].min(axis=1)
    # (The first thread is the seam between the legs: from there to the front and to the back.)
    deep = eased((np.abs(ring[..., 1] - ring[:, :1, 1]) - 0.004) / 0.045)
    cloth.at[grid[:low], 0] += np.maximum(want - least, 0)[:, None] * deep * eased(1 - (ring[..., 0] - least[:, None]) / wide)


def spread_out(cloth, grid, low, most=3.0):
    """Where the threads of a round lie far apart behind, as in the deep fork of who is stout (one step from the seat to the seam between the legs was fifteen centimetres), they are set at even steps along the line they
    lie on: what is painted there was drawn out into rags. Rounds that are even already stay as they are."""
    half = grid.shape[1] // 2
    for row in range(max(low - 7, 1), min(low + 5, len(grid) - 1)):
        some = grid[row, half:]
        line = cloth.at[some]
        step = np.linalg.norm(np.diff(line, axis=0), axis=1)
        much = eased(step.max() / max(step.mean(), 1e-6) - most) * eased((row - low + 7.5) / 3) * eased((low + 5.5 - row) / 3)
        if much > 0:
            cloth.at[some[1:-1]] += much * (even_steps(line, len(some)) - line)[1:-1]


def evened_down(cloth, grid, low, times=8, columns=9):
    """Each round about the fork is closed and spread by itself, and from one to the next the edge jumped: behind, the two legs met in a ragged line with dark teeth. The threads beside the seam are made
    even along themselves, those next to it the most; the seam itself stays."""
    rows = np.arange(max(low - 9, 1), min(low + 5, len(grid) - 1))
    count = grid.shape[1]
    much = np.concatenate([[0], np.linspace(1, 0, columns)])
    much = 0.5 * np.concatenate([much, np.zeros(count - 2 * len(much)), much[::-1]])[None, :, None] * np.minimum(eased((rows - rows[0] + 1) / 3), eased((rows[-1] + 1 - rows) / 3))[:, None, None]
    for _ in range(times):
        cloth.at[grid[rows]] += much * ((cloth.at[grid[rows - 1]] + cloth.at[grid[rows + 1]]) / 2 - cloth.at[grid[rows]])


def shut_at_the_fork(cloth, grid, low, columns=5):
    """In front, right under the end of the seam between the legs, the second thread of each leg lay a finger off the middle, and one looked between the two into the dark: it goes to where the first one is."""
    for row in range(low - 2, low + 1):
        ring = grid[row]
        more = np.minimum(cloth.at[ring[0], 0] - 0.0020 - cloth.at[ring[1], 0], 0)
        cloth.at[ring[1:columns + 1], 0] += more * (1 - np.arange(columns) / columns)


def hung_down(cloth, grid, behind, beside=1.0):
    """Loose cloth falls from what stands out furthest, the hip at the side and the seat behind: from there to the hem it goes straight, and not in under it: at the side all of the way
    (or the share `beside`), `behind` a share of it."""
    places = cloth.at[grid]
    out = unit((places[0] - places[0, :-1].mean(axis=0)) * (1, 1, 0))
    # Not at the inner side, where the legs of a person pass each other.
    much = np.maximum(beside * eased(out[:, 0] / 0.7), behind * eased(out[:, 1] / 0.7)) * eased((out[:, 0] + 0.5) / 0.4)
    far, height = dot(places, out[None]), places[..., 2]
    line = far.copy()
    for low in range(len(far) - 2):
        for high in range(low + 2, len(far)):
            share = np.clip((height[low + 1:high] - height[low]) / np.maximum(height[high] - height[low], 1e-6), 0, 1)
            line[low + 1:high] = np.maximum(line[low + 1:high], far[low] + share * (far[high] - far[low]))
    step = much * (line - far)
    for _ in range(3):
        # Where the side goes over into the back no edge may be left between what hangs and what does not.
        step[:, 1:-1] = (step[:, :-2] + 2 * step[:, 1:-1] + step[:, 2:]) / 4
    cloth.at[grid] = places + step[..., None] * out


def rise_of(how, share, wide):
    """How much higher than told the hem of short legs lies (metres), by the share of the way round a leg, from between the legs by the front to the side (0.5) and behind back again. The shortest end
    higher at the outer side, by `rise`: in front they go up to it late and steeply, behind, where they go under the seat, evenly, so that they are lowest a little before the seam between the legs: right on it two cuffs that meet hung down as lumps. Others have a soft hem: with a `curve` it is a little higher between
    the legs, and at the side, where it goes round into the seam. And it lies level on somebody who stands (`LEVEL`): so it goes up to the side all the way over the leg, `wide` metres broad."""
    if how.get("rise"):
        cut = how["rise"] * np.interp(share, (0, 0.04, 0.25, 0.44, 0.56, 0.80, 1), (0.16, 0.09, 0.20, 0.94, 0.96, 0.38, 0.16))
        for _ in range(4):
            cut[1:-1] = (cut[:-2] + 2 * cut[1:-1] + cut[2:]) / 4
        return cut
    hill = lambda middle, wide: np.exp(-((share - middle) / wide) ** 2)
    return how["curve"][0] * (hill(0, 0.10) + hill(1, 0.10)) + how["curve"][1] * hill(0.5, 0.10) - 0.5 * np.tan(LEVEL) * wide * np.cos(2 * np.pi * share)


def risen(cloth, grid, cut, low):
    """Legs that end higher by `cut` (metres, one for every thread that runs up them), or lower. Every thread keeps as many places as it had. The one between the legs, the first and the last of
    a round, goes no farther than to the fork (the row `low`): from there on up it is the seam in the middle of the body."""
    for column, less in enumerate(cut[:-1]):
        thread = grid[:low + 1 if column == 0 else None, column]
        line = cloth.at[thread]
        gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        wanted = less + (gone[-1] - less) * gone / gone[-1]
        cloth.at[thread] = np.stack([np.interp(wanted, gone, line[:, axis]) for axis in range(3)], axis=1) + np.minimum(wanted, 0)[:, None] * unit(line[1] - line[0])


def slit_up(cloth, m, high, wide=0.014):
    """A small slit at the foot of the seam at the side: the hem goes up there in a round, `high` metres."""
    ring = cloth.at[m.left[0]]
    along = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1)))
    up = high * np.exp(-((along - along[m.left.shape[1] // 2]) / wide) ** 2)
    for row in range(4):
        cloth.at[m.left[row]] = cloth.at[m.left[row]] - ((1 - row / 4) * up)[:, None] * m.way[row]
    cloth.at[m.right] = cloth.at[m.left[:, ::-1]] * FLIP


def under_top(cloth, grid, top, short=True):
    """The waist kept inside the garment over it after it was evened out."""
    places = cloth.at[grid]
    height, angle = top.body.height(places), top.body.angle(places)
    far = np.linalg.norm((places - top.body.origin)[..., :2], axis=-1)
    # Only down to where the legs part.
    less = np.maximum(far - room_under(top, height, angle), 0) * eased((height - grid_low(cloth, grid)) / 0.05)
    if getattr(top, "goes_over", False):
        over = np.maximum(height - hem_at(top, angle), 0)
        less = np.minimum(less, DRAWN_IN[0] + DRAWN_IN[1] * over)
        # (Long legs lie on the thighs lower down, and what stood out over those was a shelf at the hem of the shirt.)
        if getattr(top, "belly", False) and short:
            line = far - less
            for row in range(1, len(line)):
                line[row] = np.maximum(line[row], line[row - 1] - FROM_A_BELLY * np.maximum(height[row] - height[row - 1], 0))
            beside = eased((np.sin(angle) - 0.35) / 0.45) * eased((np.cos(angle) + 0.80) / 0.50) * eased((height - grid_low(cloth, grid) + 0.02) / 0.03)
            less = less - (line - (far - less)) * beside * eased(1 - over / LOST)
    cloth.at[grid] = top.body.at(height, angle, far - less - top.body.far(height, angle))


def grid_low(cloth, grid):
    """The height of the fork of the legs in the grid of a half."""
    seam = cloth.at[grid[:, 0]][grid[:, 0] == grid[:, -1]]
    return seam[-1, 2]


def cuffed(cloth, name, side, how):
    """The end of a leg rolled up once: a band of the inside of the cloth round the hem, `cuff` metres high, thick enough to stand off the leg."""
    grid, (high, out) = cloth.pieces[side].grid, how["cuff"]
    line, normal = cloth.at[grid], cloth.normals("left", "right")[grid]
    # (Between the legs it lies flat: there two of them press on each other.)
    share = np.linspace(0, 1, grid.shape[1])
    out = out * (0.25 + 0.75 * eased(np.minimum(share, 1 - share) / 0.10))[:, None]
    gone = np.concatenate([np.zeros((1, grid.shape[1])), np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=2), axis=0)])

    def at(height, off):
        """The place `height` metres up each thread of the leg, `off` metres out of the cloth."""
        places = np.empty((grid.shape[1], 3))
        for column in range(grid.shape[1]):
            row = np.interp(height, gone[:, column], np.arange(len(grid)))
            k = min(int(row), len(grid) - 2)
            t = row - k
            places[column] = (1 - t) * line[k, column] + t * line[k + 1, column] + np.broadcast_to(off, (grid.shape[1], 1))[column] * unit((1 - t) * normal[k, column] + t * normal[k + 1, column])
        return places

    down = unit(line[0] - line[1])
    rows = [at(0.014, -0.0030), at(0.0, -0.0026) + 0.0002 * down, at(0.0, 0.0) + 0.0022 * down, at(0.0004, 0.75 * out), at(0.18 * high, out),
            at(0.80 * high, 1.12 * out), at(0.96 * high, out), at(high, 0.55 * out), at(high - 0.001, -0.0006)]
    new = np.full((len(rows), grid.shape[1]), -1)
    new[:, :-1] = cloth.piece(name, new[:, :-1])
    new[:, -1] = new[:, 0]
    new = cloth.piece(name, new)
    cloth.at[new] = np.stack(rows)
    return new


def on_the_lap(cloth, m, look, follow):
    """The weights of short legs (`follow`) as their cloth goes when somebody sits down, and the places moved so that who stands looks as before. By the skin right under it the middle of the front stayed on the
    hips while the thighs beside it came up: a hole as deep as the legs are long stood open between them, dark, with the cord hanging in it. Cloth goes over from thigh to thigh: at the front, as far back as the fork, it
    goes with the legs as much as it does on the middle of a thigh at the same height; and under the fork either leg goes a little with the other, the less the nearer to the hem."""
    bones, hip, m.lap = list(look.bones), look.joints["LeftUpLeg"], True
    legs = np.array([[bone.startswith(side) and bone.endswith(("Leg", "Foot", "ToeBase")) for bone in bones] for side in ("Left", "Right")])
    upper = [bones.index("LeftUpLeg"), bones.index("RightUpLeg")]
    stood = standing(cloth.at, follow, look)
    x, y, z = cloth.at.T
    both = follow[:, legs.any(axis=0)].sum(axis=1)
    # The thread down the middle of the thigh, and how much of it goes with the leg.
    half = m.left[:, 1:m.left.shape[1] // 2]
    thread = half[np.arange(len(half)), np.abs(cloth.at[half][..., 0] - hip[0]).argmin(axis=1)]
    order = np.argsort(z[thread])
    want = np.maximum(np.interp(z, z[thread][order], np.maximum.accumulate(both[thread][order][::-1])[::-1]), both)
    fork, hem = m.crotch[2], z[m.left[0]].mean()
    ahead = eased(1 - (y - m.crotch[1]) / LAP_BEHIND) * eased((1.35 - np.abs(x) / hip[0]) / 0.35)
    total = both + ahead * (want - both)
    low = np.clip((fork - z) / (fork - hem), 0, 1)
    down = LAP_DOWN * low ** 2
    # (Half and half at the middle of who stands: at rest the legs are apart, and by that place the two fronts parted again over the lap, a slot a finger wide.)
    aside = np.sign(x) * np.maximum(np.where(x > 0, 1, -1) * stood[:, 0] - 0.004, 0)
    # (Only close to the middle farther down: over the front of a thigh that went ahead, in a step, it held the cloth back, and the skin came through.)
    share = eased(0.5 + 0.5 * aside / np.maximum(hip[0] * (1 - LAP_NARROWS * low), 0.015))
    own = np.where(x > 0, 1.0, 0.0)
    share = share + down * (own - share)
    out = follow * ((1 - total) / np.maximum(1 - both, 1e-9))[:, None]
    near_ = np.abs(x) < hip[0]
    left = follow[:, legs[0]].sum(axis=1)
    one = np.where(near_, share, left / np.maximum(both, 1e-9))
    out[:, legs.any(axis=0)] = 0
    out[:, upper[0]], out[:, upper[1]] = total * one, total * (1 - one)
    # The end of a leg comes down on the thigh of who sits, and up to it from below: in front a small share of it stays with the hips, behind it goes with the shin. How much, its air says: the more it stands off.
    ring = cloth.at[m.left[0, :-1]]
    middle, ways = ring.mean(axis=0), unit((ring - ring.mean(axis=0)) * (1, 1, 0))
    air = np.linalg.norm(ring - near(ring, look.skin, 8)[2], axis=1) - LAP_AIR
    side = unit(np.stack([np.abs(x) - middle[0], y - middle[1], 0 * z], axis=1))[:, 1]
    knee = look.joints["LeftLeg"]
    for way, bone, arm in ((-1, "Hips", hip[2] - middle[2]), (1, "Leg", middle[2] - knee[2])):
        some = way * ways[:, 1] > 0.8
        # (So far it goes, turned by a right angle about the one joint and not the other.)
        much = np.clip(np.median(air[some]) / (arm + np.abs(ring[some, 1] - hip[1]).mean()), 0, 0.12) * np.nan_to_num(eased(way * side) * eased(low / 0.8))
        for name, leg in zip(("Left", "Right"), upper):
            part = much * out[:, leg]
            out[:, leg] -= part
            out[:, bones.index(bone if bone == "Hips" else name + bone)] += part
    out = evened_weights(cloth, np.where((both > 0)[:, None] | (ahead > 0)[:, None], out, follow), rounds=3)
    for name in ("left", "right"):
        # (The lining goes as the cloth it lies behind, and a little farther in: by weights of its own, and with half as many threads, it came out through the front in dark patches.)
        if f"{name} inside" in cloth.pieces:
            wall, lining = SimpleNamespace(points=cloth.at, triangles=cloth.triangles(name)), np.unique(cloth.pieces[f"{name} inside"].grid)
            lining = lining[(lining >= 0) & ~np.isin(lining, cloth.triangles(*[piece for piece in cloth.pieces if not piece.endswith(" inside")]))]
            triangle, shares, _ = near(cloth.at[lining], wall, 12)
            out[lining] = strongest((shares[:, :, None] * out[wall.triangles[triangle]]).sum(axis=1))
            stood[lining] -= 0.0030 * unit((shares[:, :, None] * normals_of(stood, wall.triangles)[wall.triangles[triangle]]).sum(axis=1))
    cloth.at[:] = at_rest(stood, out, look)
    return out


def at_rest(stood, follow, look):
    """The places at rest of what is at `stood` as the person stands, by these weights: `standing` the other way round."""
    nought = standing(np.zeros_like(stood), follow, look)
    turned = np.stack([standing(np.tile(axis, (len(stood), 1)), follow, look) - nought for axis in np.eye(3)], axis=2)
    return np.linalg.solve(turned, (stood - nought)[..., None])[..., 0]


def under_the_shirt(cloth, m, look, follow, shirt, goes):
    """The weights of short legs on the lap (`on_the_lap`) once more: what of their front is hidden under a shirt goes as the shirt over it (`goes`, its weights). With the thighs it came up through the front of who has a belly."""
    hem = shirt.at[shirt.pieces["front"].grid[0]]
    hem = hem[np.argsort(hem[:, 0])]
    x, y, z = cloth.at.T
    some = np.flatnonzero((z > np.interp(x, hem[:, 0], hem[:, 2])) & (y < m.crotch[1]))
    if not len(some):
        return follow
    over = SimpleNamespace(points=shirt.at, triangles=shirt.triangles("front"))
    triangle, shares, _ = near(cloth.at[some], over, 12)
    much = (eased((z[some] - np.interp(x[some], hem[:, 0], hem[:, 2])) / 0.015) * eased((m.crotch[1] - y[some]) / 0.05))[:, None]
    stood, out = standing(cloth.at, follow, look), follow.copy()
    # (And it lies a little farther in: where the shirt bends over the lap the one came through the other in specks.)
    stood[some, 1] += 0.006 * much[:, 0]
    out[some] = strongest((1 - much) * follow[some] + much * (shares[:, :, None] * goes[over.triangles[triangle]]).sum(axis=1))
    cloth.at[:] = at_rest(stood, out, look)
    return out


def skin_inside(look, cut):
    """The skin in shorts, trunks or trousers (a bool per point): that of the legs from the hem up to the fork, and in a band round a bare waist that of the hips, from there to a little under
    its edge. The old clothes covered it, so somewhere in there it ends torn, and where a body was made anew its ends may stand out farther than the new cloth hangs. None of it is in sight. On
    a whole body also that of the hips under a top (`cut.under`), up to where what is on the legs ends: a full hip stands out under a hem that hangs straight."""
    if hasattr(cut, "gives"):
        # (A skirt says so itself.)
        return cut.gives
    at, hung = look.skin.points, lambda *ends: look.skin.weights[:, [bone.endswith(ends) for bone in look.bones]].sum(axis=1) > 0.6
    inside = hung("Leg") & (at[:, 2] > cut.hem_low) & (at[:, 2] < cut.crotch[2])
    if getattr(cut, "lap", False):
        # (The skin in the fork stays on the seat as the cloth goes over the lap: on who is stout it hung out of that.)
        inside |= (np.abs(at[:, 0]) < 0.06) & hung("Leg", "Hips") & (at[:, 2] > cut.hem_low) & (at[:, 2] < cut.crotch[2] + 0.04)
    if cut.trunk:
        inside |= hung("Leg", "Hips", "Spine") & (at[:, 2] >= cut.crotch[2]) & (cut.under_edge(at) > 0.015)
    elif getattr(cut, "under", False):
        inside |= hung("Leg", "Hips", "Spine", "Spine1") & (at[:, 2] >= cut.crotch[2]) & (at[:, 2] < cut.waist + 0.015)
    return inside


def closed_in(cloth, look, m, how):
    """The inside of short legs, from the fold of the hem on to the skin: from below one looks into a wide leg, and there the file has no skin a little over the hem, and the
    wrong side of cloth is not drawn. It has a colour of its own on the map, darker than the cloth. Gives the rounds of places in the skin where it ends; `m.seen_into` is the cloth
    below them, that hides nothing of the leg."""
    foot, up, levels = m.line[0], axes_of(-m.way[0]), np.arange(0.0, 0.075, 0.003)
    # This leg alone: where its skin ends a ray would go on to the other one.
    mine = SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles[(look.skin.points[look.skin.triangles][:, :, 0] > 0).all(axis=1)])
    own = rounds(mine, foot, up, levels, outer=False)
    there = np.isfinite(own)
    # How far up the skin goes at each side of the leg, and beside it.
    ends = np.where(there.all(axis=0), levels[-1], levels[np.argmin(there, axis=0)])
    ends = np.min([np.roll(ends, k) for k in range(-5, 6)], axis=0)
    ends = softened(np.clip(ends - 0.007, 0.004, how["folded"] + 0.014)[None], 10.0, even=False)[0]
    leg = Rounds(foot, up, levels, softened(filled(own), 12.0, 1.0, even=False))
    rings, m.seen_into = [], []
    for side, turn in (("left", 1), ("right", -1)):
        wall = cloth.pieces[side].grid
        places = cloth.at[wall] * (1 if turn == 1 else FLIP)
        m.seen_into.append(wall[leg.height(places) < np.interp(leg.angle(places), ANGLES, ends, period=2 * np.pi)])
        fold = cloth.pieces[f"{side} cuff" if how.get("cuff") else f"{side} hem"].grid[0]
        angle = leg.angle(cloth.at[fold] * (1 if turn == 1 else FLIP))
        grid = np.stack([np.full(len(fold), -1), fold])
        grid[:1, :-1] = cloth.piece(f"{side} inside", grid[:, :-1])[:1]
        grid[0, -1] = grid[0, 0]
        cloth.piece(f"{side} inside", grid)
        cloth.at[grid[0]] = leg.at(np.interp(angle, ANGLES, ends, period=2 * np.pi), angle, -0.0035) * (1 if turn == 1 else FLIP)
        cloth.hidden.add(f"{side} inside")
        cloth.plain[f"{side} inside"] = "cloth"
        rings.append(grid[0])
    return rings


def lined(cloth, look, m, how, rows, off=0.0032, into=0.0100):
    """The wrong side of a leg, from the fold of the hem up along the `rows` of its grid: every second thread, a little farther in and seen from within. When somebody sits one looks into short legs, and past the heel
    into long ones as the foot goes up behind; there one saw through the cloth, for only its outer side is drawn. The last
    row goes on into the leg (`into` metres under its skin, that goes in under the cloth itself): it closes all that lies farther up."""
    normals = cloth.normals("left", "right")
    for side in ("left", "right"):
        wall = cloth.pieces[side].grid[list(rows)][:, ::2]
        fold = cloth.pieces[f"{side} cuff" if how.get("cuff") else f"{side} hem"].grid[0]
        grid = np.full((len(wall) + 2, wall.shape[1]), -1)
        grid[:, :-1] = cloth.piece(f"{side} inside", grid[:, :-1])
        grid[:, -1] = grid[:, 0]
        # (It begins behind the fold, a little under the edge of that: with half as many threads the one does not end on the other.)
        begins = cloth.at[fold[::2]]
        cloth.at[grid[0, :-1]] = (begins + 0.0028 * normals[wall[0]] + 0.007 * unit(begins - cloth.at[wall[0]]))[:-1]
        cloth.at[grid[1:-1, :-1]] = (cloth.at[wall] - off * normals[wall])[:, :-1]
        cloth.at[grid[-1, :-1]] = laid_on(look.skin, cloth.at[wall[-1, :-1]], -into)
        # Turned about: what looks inward is its right side.
        cloth.piece(f"{side} inside", grid[:, ::-1])
        cloth.hidden.add(f"{side} inside")
        cloth.plain[f"{side} inside"] = "cloth"


def banded(cloth, m, how):
    """The band round the waist of trunks: a strip that begins where the cloth is gathered, lies on the skin, thick as an elastic, and turns in under it at its upper edge.
    Gives that edge."""
    high, off, _ = how["band"]
    ring = np.concatenate([m.left[-1], m.right[-1][1:]])
    angle, rows = m.trunk.angle(cloth.at[ring]), []
    for up, more in ((0.10, 0.0016), (0.30, 0.0030), (0.62, 0.0032), (0.88, 0.0022), (1.0, 0.0004), (0.985, -0.0036), (0.72, -0.0060)):
        rows.append(m.trunk.at(m.waist + m.lift(angle) + up * high, angle, off + more))
    grid = np.full((len(rows) + 1, len(ring)), -1)
    grid[0] = ring
    grid[:, :-1] = cloth.piece("band", grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    cloth.piece("band", grid)
    cloth.at[grid[1:]] = np.stack(rows)
    cloth.at[grid[1:, -1]] = cloth.at[grid[1:, 0]]
    rolled(cloth, "band")
    return grid[5]


def tube(cloth, name, line, off, thick, sides=6, ends=(0.0, 0.0)):
    """A cord along a line of places, `off` the way off the cloth at each: a tube `thick` metres in radius (one number, or one a place) that closes at both ends."""
    along, thick = unit(np.gradient(line, axis=0)), np.broadcast_to(thick, len(line))
    off = unit(off - dot(off, along)[:, None] * along)
    turn = np.linspace(0, -2 * np.pi, sides + 1)
    rows = line[:, None] + thick[:, None, None] * (np.cos(turn)[None, :, None] * np.cross(along, off)[:, None] + np.sin(turn)[None, :, None] * off[:, None])
    rows = np.concatenate([np.repeat(line[:1, None] - 0.6 * thick[0] * along[0], sides + 1, axis=1), rows, np.repeat(line[-1:, None] + 0.6 * thick[-1] * along[-1], sides + 1, axis=1)])
    grid = np.full(rows.shape[:2], -1)
    grid[:, :-1] = cloth.piece(name, grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    # Each end is one place, not a round of them in one place: they would part when the hips turn.
    grid[0], grid[-1] = grid[0, 0], grid[-1, 0]
    cloth.piece(name, grid)
    cloth.at[grid[:, ::-1][:, :-1]] = rows[:, ::-1][:, :-1]
    cloth.hidden.add(name)
    cloth.plain[name] = "cord"
    return grid


def corded(cloth, m, how, thick=0.0024):
    """The cord of trunks, tied in front in a bow: two loops and two ends that hang down on the cloth."""
    front = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("left", "right", "band"))
    front.normals = normals_of(front.points, front.triangles)
    line = cloth.at[np.concatenate([m.left[m.low:, 0], cloth.pieces["band"].grid[1:5, 0]])]
    middle = m.waist + m.lift(0.0) + 0.45 * how["band"][0]
    share = np.linspace(0, 1, 13)
    round_ = 2 * np.pi * np.linspace(0.03, 0.97, 15)
    loop = lambda side, long, wide, down: (side * (0.004 + 0.5 * long * (1 - np.cos(round_)) * np.cos(down) + wide * np.sin(round_) * np.sin(down)),
                                           -0.5 * long * (1 - np.cos(round_)) * np.sin(down) + wide * np.sin(round_) * np.cos(down))
    hangs = lambda side, long, out: (side * (0.003 + out * share ** 0.7 * (1.25 - 0.45 * share)), -0.003 - long * share)
    for name, (x, z), knot in (("cord end one", hangs(-1, 0.066, 0.017), True), ("cord end two", hangs(1, 0.056, 0.020), True), ("cord loop one", loop(-1, 0.034, 0.0085, 0.62), False),
                               ("cord loop two", loop(1, 0.036, 0.0085, 0.50), False), ("cord knot", (np.linspace(-0.0036, 0.0036, 5), np.zeros(5)), False)):
        flat = np.stack([x, np.interp(middle + z, line[:, 2], line[:, 1]) - 0.004, middle + z], axis=1)
        over = 0.0022 if name == "cord knot" else 0.0
        near_, up = (laid_on(front, flat, lift) for lift in (0.0, 1.0))
        # The two ends of a loop go under the knot; each end of the cord has a knot of its own.
        size = thick * (np.array([1.2, 1.9, 2.1, 1.9, 1.2]) if name == "cord knot" else 1 + 0.55 * np.exp(-((share - 0.93) / 0.06) ** 2) if knot else np.ones(len(x)))
        tube(cloth, name, near_ + (thick + over + 0.0002) * unit(up - near_), unit(up - near_), size)


def tailed(cloth, m, top, long, bow=False, thick=0.0017):
    """What one sees of the cord under a top: its two ends hang out in front from under the hem, `long` metres. With a `bow` it is tied right under that: a knot, and two loops that fall down
    beside the ends."""
    front = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("left", "right"))
    front.normals = normals_of(front.points, front.triangles)
    line, share, tied = cloth.at[m.left[m.low:, 0]], np.linspace(0, 1, 9), top.hem - 0.007
    lines = []
    for name, side, size in (("cord end one", -1, 1.0), ("cord end two", 1, 0.86)):
        begins = tied if bow else top.hem + 0.004
        lines.append((name, side * (0.0050 + 0.0035 * share if not bow else 0.0016 + 0.0052 * share ** 0.6), begins + (top.hem - size * long - begins) * share, 0.0,
                      thick * (1 + 0.55 * np.exp(-((share - 0.93) / 0.06) ** 2))))
    if bow:
        round_ = 2 * np.pi * np.linspace(0.03, 0.97, 13)
        for name, side, size, leans in (("cord loop one", -1, 0.027, 0.95), ("cord loop two", 1, 0.029, 0.85)):
            ahead, aside = 0.5 * size * (1 - np.cos(round_)), 0.0068 * np.sin(round_)
            lines.append((name, side * (0.003 + ahead * np.cos(leans) + aside * np.sin(leans)), tied + 0.001 - ahead * np.sin(leans) + aside * np.cos(leans), 0.0006, np.full(13, thick)))
        lines.append(("cord knot", np.linspace(-0.0034, 0.0034, 5), np.full(5, tied), 0.0020, thick * np.array([1.2, 1.9, 2.1, 1.9, 1.2])))
    for name, x, height, over, size in lines:
        flat = np.stack([x, np.interp(height, line[:, 2], line[:, 1]) - 0.004, height], axis=1)
        near_, up = (laid_on(front, flat, lift) for lift in (0.0, 1.0))
        tube(cloth, name, near_ + (thick + over + 0.0002) * unit(up - near_), unit(up - near_), size)


def tied_over(cloth, shirt, up=0.034):
    """The cord of `tailed` pulled out over the top it hangs from (`bow="over"`): all of it goes `up` metres higher and lies on the front of that (`shirt`: its cloth), and what is lower than the
    hem hangs straight down from there. Gives the places of the cord, and the place of the top beside each of them, with which it goes."""
    own = np.unique(np.concatenate([piece.grid[piece.grid >= 0] for name, piece in cloth.pieces.items() if name.startswith("cord")]))
    front = shirt.pieces["front"].grid
    legs, over = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("left", "right")), SimpleNamespace(points=shirt.at, triangles=shirt.triangles("front"))
    x, y, z = cloth.at[own].T
    off, hem = y - met_from_the_front(legs, x, z)[:, 1], shirt.at[front[0, front.shape[1] // 2]][2]
    lies = met_from_the_front(over, x, np.maximum(z + up, hem + 0.002))
    cloth.at[own] = np.stack([x, lies[:, 1] + off, z + up], axis=1)
    some = np.unique(front[front >= 0])
    return own, some[np.linalg.norm(lies[:, None] - shirt.at[some][None], axis=2).argmin(axis=1)]


def trousers(look, how, top=None, shoe=None):
    """Shorts or trousers with their hems folded in."""
    if how.get("pattern", "plain") != "plain":
        # (A check shows every bend of the threads: on such cloth the end of a leg hangs as it is, and does not lie in rolls.)
        how = {word: much for word, much in how.items() if word != "close"}
    of_body, how = "over" in how or "over_knee" in how, as_told(how)
    # Whether a top hangs over their waist. (A jacket says how high up they are seen, its `hem`; it goes down to `low`. By the former it did not hang over them at all, no skin of the hips gave way, and the belly of a stout man
    # stood out through his trousers in the opening of the jacket.)
    covered = top is not None and (top.low if hasattr(top, "lapel") else top.hem) < waist_of(look, how)
    if of_body:
        # A top that ends higher up than they go does not hang over them.
        top = top if top and top.hem < waist_of(look, how) else None
        look.bottom = draped(look, how)
    elif top is None and look.top is not None:
        top = hangs_over(look)
        if top:
            look.bottom = raised(look, top, top.hem + how["waist_in"])
    cloth, m = cut_legs(look, how, top, shoe)
    if how.get("slit") and how.get("sculpted"):
        slit_up(cloth, m, how["slit"])
    if how.get("sculpted"):
        cloth, m = toon_sculpt.on_a_finer_net(cloth, m, halves, look.joints["LeftLeg"][2])
        m.shoe, how = shoe, {**how, "thick": max(how["thick"], toon_sculpt.HEM)}
    m.under = covered and (of_body or getattr(look, "whole", False))
    if how.get("folds") == "few" or m.short and of_body:
        # What little sky comes in between the legs drew a dark V at the fork: smooth jeans are light there as well, and short legs, whose seat goes in under who is stout, were smudged.
        m.lit = dict.fromkeys(("left", "right"), 0.20 if how.get("sculpted") and m.short else 0.45)
    if how.get("slit") and not how.get("sculpted"):
        slit_up(cloth, m, how["slit"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        if how.get("cuff"):
            cuffed(cloth, f"{name} cuff", name, how)
            rolled(cloth, f"{name} cuff")
        else:
            turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], how["folded"])
            if how.get("colours", {}).get("hem"):
                cloth.plain[f"{name} hem"] = "hem"
    # The threads run up along the side seam, as they do in a real leg: on the map it is a straight line, and a way up that leaves it draws the cloth beside it wide.
    middle = cloth.at[m.left[:, m.left.shape[1] // 2]]
    along = -m.way if m.short else unit(np.gradient(middle, axis=0))[:len(m.way)]
    if how.get("sculpted"):
        # (But not aside with it: over a broad thigh that thread goes in under the hip by half as much as up, all threads were told to go so, and in front the map lay folded over itself, dark teeth in the cloth.)
        along = unit(np.stack([-m.way[:, 0], along[:, 1], along[:, 2]], axis=1))
    up = np.concatenate([along, np.tile(UP, (len(m.left) - len(m.way), 1))])
    for name, side in (("left", 1), ("right", -1)):
        flattened(cloth, (name,), {name: np.repeat((up * (side, 1, 1))[:, None], m.left.shape[1], axis=1)}, cloth.pieces[name].grid[0], {name: m.left.shape[1] // 2})
        if how.get("sculpted"):
            toon_sculpt.unfolded(cloth, name)
    # Where the skin comes out: at the two hems, and over the band.
    m.open = [cloth.pieces["left"].grid[0], cloth.pieces["right"].grid[0]]
    m.hem_low = cloth.at[m.open[0], 2].min()
    if (m.short or shoe is None or how.get("cuff")) if of_body else m.short and not how.get("cuff"):
        if how.get("rise") and of_body and getattr(look, "whole", False):
            # Under a slanted hem that sheet, which counts from a level one, hung in sight as dark teeth; and whole skin needs none. What of the skin lies between lowest and highest hem is in sight.
            m.hem_low = max(m.hem_low, cloth.at[m.open[0], 2].max())
            lined(cloth, look, m, how, range(2, m.low, 2))
        else:
            m.open += closed_in(cloth, look, m, how)
    elif of_body and not m.short:
        height = -(cloth.at[m.left[:m.low]] @ m.way[0]).mean(axis=1)
        lined(cloth, look, m, how, [int(np.searchsorted(height, height[0] + up)) for up in ((0.054, 0.110) if how.get("close") else (0.045, 0.110))], 0.0075)  # (The first where the cloth goes in over the hem, under its fold: straight across there it came through.)
    if m.trunk:
        m.under_edge = lambda points: m.waist + m.lift(m.trunk.angle(points)) + how["band"][0] - points[:, 2]
        m.open.append(banded(cloth, m, how))
        corded(cloth, m, how)
    elif top and how.get("tails"):
        tailed(cloth, m, top, how["tails"], how.get("bow"))
    return cloth, m


# ---- paint

# The seams of shorts and trousers, on the map of a half: u in metres from the side seam (the front is less than 0), v from the waist down.
FLY, FLY_LONG = 0.034, 0.135
FRONT_POCKET = {"denim": [(-0.082, 0.0), (-0.078, -0.042), (-0.050, -0.072), (0.0, -0.086)], "chino": [(-0.044, 0.0), (-0.030, -0.070), (-0.012, -0.135), (0.0, -0.160)]}
# Where the pocket of trousers that are `sculpted` begins under the band and ends before the seam at the side: straight and aslant, far enough in front to be seen from there and long enough to come out under a shirt.
SLANTED = (-0.114, -0.036), (-0.046, -0.205)
BACK_POCKET = [(-0.056, 0.0), (0.056, 0.0), (0.054, -0.088), (0.0, -0.118), (-0.054, -0.088), (-0.056, 0.0)]
# On who is dressed by the body alone they are smaller by so much, and their points lie so far under the joints of the hip (metres): on the seat, where one sees them under a shirt that hangs out, and with their upper edge under the band.
HIGH_POCKET = 0.80, 0.064
# On the legs: from the fork of the legs out over the thighs and under the seat; on long ones also in the hollow of the knee, over it and above the hem.
# (They are told on a leg of so many rounds from its hem to the fork.)
LOW = 26
LEG_FOLDS = {
    "short": [("left", [(0.02, 0.62), (0.10, 0.675), (0.23, 0.70)], 0.0052, 0.0080), ("left", [(0.015, 0.51), (0.11, 0.555), (0.27, 0.57)], 0.0050, 0.0080),
              ("left", [(0.03, 0.42), (0.12, 0.425), (0.23, 0.40)], 0.0034, 0.0078),
              ("left", [(0.44, 0.61), (0.34, 0.57), (0.24, 0.585)], 0.0030, 0.0085)],
    "long": [("left", [(0.02, 0.80), (0.11, 0.838), (0.25, 0.853)], 0.0056, 0.0090), ("left", [(0.015, 0.755), (0.12, 0.787), (0.29, 0.792)], 0.0054, 0.0090),
             ("left", [(0.03, 0.71), (0.13, 0.712), (0.27, 0.70)], 0.0040, 0.0085),
             ("left", [(0.975, 0.79), (0.87, 0.803), (0.71, 0.795)], 0.0054, 0.0092), ("left", [(0.985, 0.745), (0.87, 0.747), (0.72, 0.735)], 0.0046, 0.0088),
             ("left", [(0.66, 0.475), (0.80, 0.445), (0.95, 0.465)], 0.0060, 0.0088), ("left", [(0.62, 0.435), (0.79, 0.403), (0.97, 0.427)], 0.0064, 0.0092),
             ("left", [(0.65, 0.387), (0.80, 0.363), (0.95, 0.375)], 0.0048, 0.0088),
             ("left", [(0.06, 0.485), (0.20, 0.455), (0.38, 0.470)], 0.0038, 0.0100), ("left", [(0.05, 0.395), (0.20, 0.378), (0.38, 0.395)], 0.0038, 0.0100),
             ("left", [(0.03, 0.085), (0.18, 0.062), (0.38, 0.085)], 0.0058, 0.0080), ("left", [(0.08, 0.130), (0.24, 0.108), (0.44, 0.125)], 0.0048, 0.0080),
             ("left", [(0.12, 0.175), (0.26, 0.158), (0.40, 0.168)], 0.0032, 0.0080),
             ("left", [(0.58, 0.075), (0.78, 0.053), (0.97, 0.075)], 0.0056, 0.0080), ("left", [(0.56, 0.123), (0.76, 0.100), (0.94, 0.115)], 0.0044, 0.0080)],
}
# Short ones that hang loose: nothing draws the cloth at the fork, it falls in long folds from the waist and from between the legs.
# They are low: twice as high they shine as silk does.
LEG_FOLDS["loose"] = [
    ("left", [(0.10, 0.88), (0.12, 0.72), (0.13, 0.52), (0.12, 0.30)], 0.0011, 0.0125), ("left", [(0.25, 0.84), (0.27, 0.58), (0.26, 0.26)], 0.0010, 0.0135),
    ("left", [(0.965, 0.52), (0.91, 0.42), (0.85, 0.22)], 0.0013, 0.0110), ("left", [(0.76, 0.84), (0.74, 0.55), (0.75, 0.24)], 0.0011, 0.0135)]


def each(left, right, much=1.0, broad=1.0):
    """A table of folds with those of either leg for itself, both told as on the left one (`much` times as high and `broad` times as wide): no cloth falls the same on both sides."""
    return [("left", line, much * high, broad * wide, "alone") for line, high, wide in left] + [("right", [(1 - u, v) for u, v in line], much * high, broad * wide, "alone") for line, high, wide in right]


# What is pressed has a crease down the leg, and little across it: at the fork, behind the knee and at the side of it, short and aslant from the seams, none over the crease (two that go on from one seam to the
# other shine like stripes on dark cloth). And they are low: higher ones shone as white patches at the knees and over the shoes of a light suit, on the side that looks to the sun.
_PRESSED = ([([(0.02, 0.800), (0.08, 0.835), (0.17, 0.852)], 0.0024, 0.0105), ([(0.975, 0.780), (0.87, 0.803), (0.76, 0.798)], 0.0026, 0.0105), ([(0.98, 0.492), (0.90, 0.448), (0.79, 0.436)], 0.0028, 0.0110),
             ([(0.51, 0.440), (0.60, 0.400), (0.70, 0.392)], 0.0022, 0.0105), ([(0.49, 0.462), (0.42, 0.432), (0.32, 0.426)], 0.0022, 0.0110)],
            [([(0.02, 0.780), (0.10, 0.812), (0.20, 0.838)], 0.0026, 0.0110), ([(0.980, 0.755), (0.88, 0.776), (0.77, 0.768)], 0.0022, 0.0105), ([(0.51, 0.486), (0.60, 0.446), (0.71, 0.436)], 0.0028, 0.0110),
             ([(0.98, 0.430), (0.90, 0.394), (0.80, 0.388)], 0.0022, 0.0105), ([(0.02, 0.440), (0.08, 0.414), (0.17, 0.408)], 0.0022, 0.0110)])
LEG_FOLDS["pressed"] = each(*_PRESSED, 0.60)
# One that ends on a shoe breaks there: a long shallow fold that runs down to the front, and a shorter one that comes to it from the other seam; the two feet do not stand alike under it.
LEG_FOLDS["broken"] = each(
    _PRESSED[0] + [([(0.02, 0.150), (0.14, 0.096), (0.34, 0.080)], 0.0042, 0.0115), ([(0.49, 0.196), (0.42, 0.158), (0.33, 0.146)], 0.0024, 0.0105), ([(0.54, 0.110), (0.74, 0.066), (0.94, 0.076)], 0.0032, 0.0105)],
    _PRESSED[1] + [([(0.49, 0.168), (0.37, 0.108), (0.17, 0.092)], 0.0042, 0.0115), ([(0.02, 0.092), (0.10, 0.064), (0.22, 0.060)], 0.0024, 0.0100), ([(0.97, 0.146), (0.80, 0.094), (0.60, 0.086)], 0.0032, 0.0105)], 0.60)
# Where a leg hangs straight the shin does not draw the cloth. It has few folds, and each has its reason: two at the fork, that go up and out over the thigh, a shallow one before the knee and two behind it, that
# come aslant from the seams, and the break over the shoe. (Twelve of them, all alike and one over the other up both seams, made a caterpillar of it.)


LEG_FOLDS["straight"] = each(
    [([(0.02, 0.790), (0.10, 0.838), (0.24, 0.868)], 0.0030, 0.0100), ([(0.015, 0.715), (0.12, 0.758), (0.30, 0.770)], 0.0026, 0.0110), ([(0.980, 0.755), (0.87, 0.790), (0.70, 0.785)], 0.0028, 0.0115),
     ([(0.02, 0.475), (0.14, 0.430), (0.33, 0.415)], 0.0034, 0.0100), ([(0.47, 0.395), (0.38, 0.362), (0.25, 0.350)], 0.0024, 0.0095),
     ([(0.985, 0.465), (0.85, 0.418), (0.62, 0.412)], 0.0044, 0.0100), ([(0.53, 0.415), (0.66, 0.366), (0.86, 0.350)], 0.0036, 0.0100),
     ([(0.02, 0.150), (0.15, 0.098), (0.36, 0.082)], 0.0040, 0.0100), ([(0.52, 0.128), (0.72, 0.074), (0.94, 0.080)], 0.0036, 0.0100)],
    [([(0.02, 0.775), (0.12, 0.812), (0.28, 0.856)], 0.0034, 0.0110), ([(0.980, 0.775), (0.84, 0.806), (0.66, 0.812)], 0.0030, 0.0105), ([(0.985, 0.700), (0.88, 0.720), (0.76, 0.712)], 0.0022, 0.0100),
     ([(0.49, 0.462), (0.36, 0.420), (0.17, 0.424)], 0.0036, 0.0105), ([(0.02, 0.385), (0.10, 0.360), (0.22, 0.356)], 0.0022, 0.0090),
     ([(0.52, 0.470), (0.68, 0.430), (0.90, 0.424)], 0.0040, 0.0100), ([(0.985, 0.395), (0.88, 0.360), (0.72, 0.352)], 0.0034, 0.0095),
     ([(0.49, 0.172), (0.36, 0.112), (0.14, 0.100)], 0.0040, 0.0105), ([(0.02, 0.080), (0.14, 0.056), (0.28, 0.058)], 0.0026, 0.0090), ([(0.97, 0.140), (0.80, 0.088), (0.60, 0.086)], 0.0036, 0.0100)], 0.42, 0.75)

# Jeans that fall straight and smooth: the pull at the fork, two soft folds at the knee and one over the hem, from either seam.
LEG_FOLDS["few"] = each(
    [([(0.02, 0.800), (0.11, 0.838), (0.25, 0.853)], 0.0020, 0.0095), ([(0.980, 0.760), (0.87, 0.792), (0.72, 0.790)], 0.0026, 0.0110), ([(0.49, 0.478), (0.38, 0.436), (0.20, 0.428)], 0.0044, 0.0105),
     ([(0.02, 0.405), (0.12, 0.374), (0.26, 0.370)], 0.0032, 0.0100), ([(0.60, 0.446), (0.77, 0.412), (0.95, 0.432)], 0.0048, 0.0105), ([(0.53, 0.386), (0.66, 0.352), (0.82, 0.350)], 0.0036, 0.0100),
     ([(0.49, 0.160), (0.37, 0.112), (0.20, 0.104)], 0.0046, 0.0105), ([(0.98, 0.120), (0.83, 0.076), (0.64, 0.080)], 0.0040, 0.0100)],
    [([(0.02, 0.770), (0.13, 0.806), (0.28, 0.838)], 0.0022, 0.0100), ([(0.985, 0.780), (0.85, 0.808), (0.70, 0.796)], 0.0026, 0.0105), ([(0.02, 0.482), (0.13, 0.440), (0.32, 0.434)], 0.0046, 0.0105),
     ([(0.49, 0.398), (0.40, 0.368), (0.28, 0.364)], 0.0030, 0.0095), ([(0.98, 0.462), (0.84, 0.420), (0.64, 0.418)], 0.0046, 0.0105), ([(0.90, 0.372), (0.78, 0.348), (0.62, 0.358)], 0.0034, 0.0095),
     ([(0.02, 0.140), (0.15, 0.090), (0.34, 0.084)], 0.0046, 0.0105), ([(0.54, 0.150), (0.70, 0.102), (0.88, 0.098)], 0.0042, 0.0105), ([(0.48, 0.075), (0.38, 0.052), (0.26, 0.056)], 0.0026, 0.0090)], 0.75, 0.85)


def by_height(told, m, how):
    """A table of folds told by the way up a leg whose rounds are evenly far apart, for one whose rounds lie closer at its end (`close`): each stays as high as it was."""
    rows, (many, metres) = len(m.left) - 1, how["close"]
    fork = LOW / (LOW + rows - m.low)
    near_ = metres / np.linalg.norm(np.diff(m.line, axis=0), axis=1).sum()
    put = lambda v: float(np.interp(v, (0, fork * near_, fork, 1), (0, many / rows, m.low / rows, 1)))
    return [(name, [(u, put(v)) for u, v in line], *rest) for name, line, *rest in told]


def twill(part, line=0.0078, lean=0.8):
    """The weave of denim (-1..1): fine slanting lines, all alike, `line` metres from one to the next and `lean` how far they lean; no finer than the map can show."""
    return np.sin(2 * np.pi * (part.u + lean * part.v) / max(line, 3.4 * part.px)).astype(np.float32)


def woven(part, number):
    """How light the weave of denim is (about 1): the unevenness of its threads, point by point of the map, and its slanting lines, faint (stronger ones looked like corduroy, for the map is no finer than two millimetres)."""
    at = lambda size: (max(size / part.px, 1.5),) * 2
    return 1 + 0.040 * twill(part) * (1 + 0.45 * mottled(part.u.shape, 41 + number, at(0.012))) + 0.085 * mottled(part.u.shape, 29 + number, at(0.0025)) + 0.035 * mottled(part.u.shape, 43 + number, at(0.014))


def washed(part, uv, fork, front, most, short, number, much=1.0, shows=1.0):
    """How light denim is against its own colour (rows x columns): palest down the middle of the front of the leg, `most` at the knee, and darker at the sides, at the hem and in the creases
    that run out from the fork. It keeps its hue: mixed with grey it looks dusty. `uv`: where the threads of the leg lie, `fork` how high that is, `front` which way the front goes from the
    side, and `number` tells one leg from the other, `much` how much of those creases there is; `shows`, how much of all this one sees: little on white cloth, which has no blue to lose."""
    edge = np.interp(part.v, uv[:, 0, 1], uv[:, 0 if uv[0, 0, 0] * front > 0 else -1, 0] * front)
    over = part.u * front / np.maximum(edge, 1e-3)
    across = np.exp(-((np.where(over > 0, over, 0.25 * over) - 0.50) / 0.34) ** 2)
    along = np.interp(part.v / fork, *zip(*(((0.0, 0.55), (0.6, 0.85), (1.0, 0.70), (1.6, 0.35)) if short else ((0.0, 0.0), (0.18, 0.18), (0.34, 0.62), (0.50, 1.0), (0.80, 0.80), (1.05, 0.45), (1.35, 0.20)))))
    light = across * along * (1 + 0.14 * mottled(part.u.shape, 5 + number, (56, 34))) + shows * 0.10 * mottled(part.u.shape, 37 + number, (30, 22))
    out = 0.76 + (most - 0.76) * np.clip(light, 0, 1)
    # From the seam in the middle three creases go up and out over the hip.
    inward, front_ = (1 - over) * edge, eased(over / 0.05)
    for row, (low, lean, long) in enumerate(((0.004, 0.10, 0.095), (0.026, 0.24, 0.085), (0.050, 0.42, 0.070))):
        off = part.v - fork - low - lean * inward - 0.004 * np.sin(inward / 0.021 + row)
        out = out - much * front_ * eased(1 - inward / long) * (0.20 * np.exp(-(off / 0.0050) ** 2) - 0.09 * np.exp(-((off - 0.0105) / 0.0060) ** 2))
    # The weave shows as fine lines. (It was a speckle of chance, and from two steps away the cloth looked mouldy.)
    return 1 + shows * (out * woven(part, number) - 1)


# How a seam is sewn, by the kind of cloth: how much darker its groove is, how far beside it the stitches run (metres; none: they are not seen), how long and wide one of them is and how far from the next.
# They are larger than on real cloth: one is to see from two steps away that something is sewn there.
SEWN = {"denim": (0.26, 0.0040, 0.0062, 0.0017, 0.0024), "chino": (0.30, 0.0040, 0.0050, 0.0013, 0.0020), "pressed": (0.34, None, 0, 0, 0), "swim": (0.20, None, 0, 0, 0)}


def sewn_on(sheet, part, line, deep, wide, thread, kind, away=None):
    """A seam of trousers along a line of the map, with the stitches of its cloth beside it, `away` from it if that is told. Denim is rubbed pale along the ridge there."""
    dark, beside_, long, broad, gap = SEWN[kind]
    seam_on(sheet, part, line, deep, wide, colour_deep=dark)
    if beside_ is None:
        return
    far, along = far_from(line, part, 0.02)
    if kind == "denim":
        rubbed = 0.16 * ridge(np.abs(np.where(np.isfinite(far), far, 1.0) - 0.0085), 0.0060) * (1 + 0.6 * mottled(part.u.shape, 3, (6, 6)))
        sheet.colour[part.box] = np.minimum(sheet.colour[part.box] * (1 + rubbed)[..., None], 1).astype(np.float32)
    stitched(sheet, part, far, along, beside_ if away is None else away, thread, long, gap, broad)


def loops_on(sheet, part, places, low, high, thread, kind, wide=0.0100):
    """Belt loops: straps `wide` metres broad that stand on the band, from `low` to `high` on the map, one at each of the `places`, sewn on at both ends."""
    for middle in places:
        box = np.maximum(np.abs(part.u - middle) - wide / 2, np.abs(part.v - (low + high) / 2) - (high - low) / 2)
        sheet.bump[part.box] += (0.0016 * cover(box, 2 * part.px)).astype(np.float32)
        sheet.colour[part.box] *= (1 - 0.30 * ridge(np.abs(box), 0.0032))[..., None].astype(np.float32)
        if SEWN[kind][1] is not None:
            for end in (low + 0.0035, high - 0.0035):
                stitched(sheet, part, np.where(np.abs(part.u - middle) < 0.4 * wide, np.abs(part.v - end), 1.0), part.u, 0.0, thread, 1.0, 0.0, 0.0015)


def paint_legs(sheet, cloth, m, how, colours, kind, printed=None, band_of=None):
    """Shorts of denim or trousers of plain cloth: seams, pockets, fly and hems, stitched; denim is paler where it wears, and what is `printed` on the cloth lies under all of it.
    Trunks (`kind` "swim") have no fly and no pockets behind, and their cloth is gathered at the band, whose colours `band_of` gives by the places of its part of the map."""
    # Without buttons, drawn together at the waist, as one trains and sleeps in: no fly, no loops for a belt, no pockets with a welt and a button behind.
    easy = kind != "swim" and bool(how.get("drawn"))
    denim, base = kind == "denim", np.array(colours["cloth"], np.float32) / 255
    # Denim is sewn with a thread one sees, plain cloth with one a little darker than itself.
    thread = np.array(colours["thread"], np.float32) / 255 if denim else 0.66 * base
    sort = "pressed" if how.get("pressed") else kind
    # Under a top they go on up over where a waist is: the band, and all that hangs from it, is as high as if there were none.
    drop = max(m.waist - m.belt, 0) if m.of_body and kind != "swim" else 0.0
    told = LEG_FOLDS[how.get("folds") or (("loose" if how.get("apron", 0) > 0.2 else "short") if m.short else "straight" if m.straight else "long")]
    fold = larger(folds(sheet.places, sheet.there, fold_lines(cloth, by_height(told, m, how) if m.of_body and not m.short and how.get("close") else told)))
    # (On long legs less in the bump and more in the shade: a fold that only shone was a dent in metal.)
    sheet.bump += ((0.90 if sort == "pressed" else 0.62) if m.of_body and not m.short else 1.0) * fold
    if m.of_body and not m.short:
        # (Counted as cloth that stands higher as well: its hollows get a little shade. In the bump alone, lit from in front, the legs were bare tubes.)
        # (`draped`: folds told more loudly.)
        sheet.relief += (0.45 + 0.30 * (how.get("draped") or 0.0)) * fold
        sheet.bump += 0.20 * (how.get("draped") or 0.0) * fold
    sculpted = bool(how.get("sculpted"))
    around = m.left.shape[1] - 1
    for number, name in enumerate(("left", "right")):
        part, uv, front = sheet.part(name), cloth.pieces[name].uv, -1.0 if name == "left" else 1.0
        colour = np.broadcast_to(base, part.u.shape + (3,)).copy()
        waist = uv[-1]
        order = np.argsort(waist[:, 0])
        top = lambda u: np.interp(u, waist[order, 0], waist[order, 1])
        down = lambda line: np.stack([np.asarray(line)[:, 0] * -front, np.asarray(line)[:, 1] - drop + top(np.asarray(line)[:, 0] * -front)], axis=1)
        if denim and how.get("wash"):
            colour = np.clip(colour * washed(part, uv, uv[m.low, 0, 1], front, how["wash"], m.short, number, 0.35 if how.get("folds") == "few" else 1.0, float(np.interp(base.mean(), (0.65, 0.90), (1.0, 0.25))))[..., None], 0, 1).astype(np.float32)
        elif denim:
            worn, fork = np.array(colours["worn"], np.float32) / 255, uv[m.low, 0, 1]
            spot = lambda u, v, wide, tall: np.exp(-((part.u - u * front) / wide) ** 2 - ((part.v - v) / tall) ** 2)
            pale = 0.55 * spot(-0.120, fork + 0.045, 0.070, 0.055)
            # On the thigh, and on a long leg down over the knee.
            pale = pale + (0.75 * spot(0.105, 0.62 * fork, 0.060, 0.120) if m.short else 0.50 * spot(0.085, 0.80 * fork, 0.050, 0.150) + 0.45 * spot(0.075, 0.55 * fork, 0.042, 0.070))
            colour = mixed(colour, worn, np.clip(pale + 0.10 * mottled(part.u.shape, 5 + number, (9, 5)), 0, 1))
            colour *= (1 + 0.018 * mottled(part.u.shape, 11 + number, (14, 1.6)))[..., None]
        if printed:
            colour = printed(part, colour, colours, uv, number)
        sheet.colour[part.box] = colour
        # (Over a stripe or a pattern the thread is of the colour that lies there.)
        thread = thread if denim else 0.74 * colour
        if m.of_body:
            # Between the legs each goes round into the shade of the other, from the fork to the hem: with none there, short ones were a skirt.
            # (All of what lies past the first thread beside the seam is in it: along that thread alone it was one dark line on each side of the seam.)
            inner = np.min([np.maximum(way * (part.u - np.interp(part.v, uv[:, edge, 1], uv[:, edge, 0])), 0) for edge, way in ((1, np.sign(uv[0, -1, 0] - uv[0, 0, 0])), (-2, -np.sign(uv[0, -1, 0] - uv[0, 0, 0])))], axis=0)
            shade = ((0.14 if how.get("sculpted") else 0.34) if m.short else 0.30) * np.exp(-inner / (0.010 if m.short else 0.014)) * eased((uv[m.low, 0, 1] + 0.004 - part.v) / (0.070 if m.short else 0.030))
            sheet.colour[part.box] *= (1 - shade)[..., None].astype(np.float32)
        side = np.stack([np.zeros(len(uv)), uv[:, around // 2, 1]], axis=1)
        if how.get("sculpted"):
            # (A seam that is sewn, and not a line that is drawn.)
            toon_sculpt.puckered(sheet, part, *far_from(side, part, 0.02), 0.0003 if sort == "pressed" else 0.0006)
        if how.get("sculpted") and not denim:
            seam_on(sheet, part, side, 0.0012, 0.0024, colour_deep=0.07)
        else:
            sewn_on(sheet, part, side, 0.0015, 0.0028, thread, sort)
        for edge in (uv[:, 0], uv[:, -1]):
            # (Right under the fork, where all seams meet and the map is squeezed, that of the leg would be a black patch: it begins a hand's thickness lower.)
            after = lambda line, far: line[int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)), far)) + 1:]
            for piece in (after(edge[m.low:], 0.010)[::-1], after(edge[m.low::-1], 0.030)):
                if len(piece) > 1:
                    if sculpted and m.short and not denim:
                        # (Fine and soft: the two halves of light cloth lie flat against each other.)
                        seam_on(sheet, part, piece, 0.0012, 0.0024, colour_deep=0.07)
                        continue
                    sewn_on(sheet, part, piece, 0.0012, 0.0026, thread, sort if denim else "pressed")  # (Stitched on both sides it was a stripe of three lines.)
        if not how.get("cuff"):
            # The hem, folded in and stitched.
            hem = how["folded"]
            sheet.bump[part.box] += (0.0008 * eased((hem - part.v) / 0.002 + 0.5)).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.16 * ridge(np.abs(part.v - hem - 0.0012), 0.0034))[..., None].astype(np.float32)
            # (On plain cloth no stitches: of the colour of the cloth they broke up into dashes, some seen and some not.)
            stitched(sheet, part, np.abs(part.v - hem + 0.002) if denim or SEWN[sort][1] is None else np.ones(part.u.shape), part.u - part.u.min(), 0.0, thread, *(() if SEWN[sort][1] is None else (SEWN[sort][2], SEWN[sort][4], SEWN[sort][3])))
        pocket = bent(down(FRONT_POCKET["denim" if denim else "chino"]), 10)
        if sculpted and not denim and kind != "swim":
            open_pocket(sheet, part, bent(down([SLANTED[0], (SLANTED[1][0], max(SLANTED[1][1], uv[m.low, 0, 1] - 0.004 - (uv[-1, 0, 1] - drop)))]), 24), -front)
        else:
            sewn_on(sheet, part, pocket, *((0.0036, 0.0034) if sculpted and kind != "swim" else (0.0024, 0.0030)), thread, sort)
        if not denim and kind != "swim" and not sculpted:
            # The mouth of a pocket is an edge that lies over the cloth: its shade is wider than that of a seam.
            far, _ = far_from(pocket, part, 0.02)
            sheet.colour[part.box] *= (1 - 0.20 * ridge(np.where(np.isfinite(far), far, 1.0), 0.0060))[..., None].astype(np.float32)
        # Back pockets lie half way between the side and the middle of the back.
        half = abs(uv[-1, -1 if name == "left" else 0, 0])
        if denim:
            size, under = pocket_on(cloth, m, name, int(np.argmin(np.abs(uv[-1, :, 0] + 0.54 * half * front))))
            box = size * np.asarray(BACK_POCKET) + (0.54 * half, -under)
            line = np.stack([box[:, 0] * -front, box[:, 1] + top(0.54 * half * -front)], axis=1)
            sewn_on(sheet, part, line, 0.0020, 0.0028, thread, sort)
            yoke = np.array([(0.0, 0.033 - under), (half + 0.02, 0.007 - under)])
            sewn_on(sheet, part, np.stack([yoke[:, 0] * -front, yoke[:, 1] + top(0.5 * half * -front)], axis=1), 0.0014, 0.0026, thread, sort)
        elif kind == "chino" and not easy and how.get("pattern", "plain") == "plain":
            # (By the hip as on jeans, where that is lower: under a shirt that hangs out there was a bare seat, and no trousers have that.)
            aside, up, wide = pocket_behind(cloth, m, max(0.088 + drop, m.waist - m.hip + 0.080) if m.of_body else 0.088)
            welt_on(sheet, part, part.u * -front > 0.015, (-front * aside, up), base, np.array(colours["horn"], np.float32) / 255, wide)
        if number == 0 and kind != "swim" and not easy:
            # The fly, a line that comes down beside the middle and turns into it.
            c, r = uv[-1, 0] - (0, drop), uv[m.low:, 0]
            # (One that is `sculpted` goes down nearer to the fork, or a shirt that hangs out hid all of it.)
            long = max(FLY_LONG, c[1] - uv[m.low, 0, 1] - 0.004) if sculpted else FLY_LONG
            fly = np.array([(c[0] + FLY, c[1]), (c[0] + FLY, c[1] - (long - 0.054)), (c[0] + 0.75 * FLY, c[1] - (long - 0.0189)),
                            (np.interp(c[1] - long, r[:, 1], r[:, 0]), c[1] - long)])
            sewn_on(sheet, part, bent(fly, 10), *((0.0022, 0.0028) if sculpted else (0.0010, 0.0026)), thread, sort, 0.0)
        if m.trunk:
            # How far round the band a point is, by the thread it lies on; the folds begin at the band and die out down the cloth.
            ring = cloth.pieces["band"].uv[0, :, 0][m.left.shape[1] * number - number:][:m.left.shape[1]]
            round_ = np.interp(part.u, waist[order, 0], ring[order])
            under = top(part.u) - part.v
            long = 0.030 + 0.022 * np.sin(round_ / 0.0171) * np.sin(round_ / 0.0093 + 1.0)
            sheet.bump[part.box] += (0.0012 * gathers(round_) * eased(1 - under / long) * eased(under / 0.004 + 0.4)).astype(np.float32)
        else:
            band = np.stack([waist[order, 0], waist[order, 1] - 0.035 - drop], axis=1)
            sewn_on(sheet, part, band, 0.0014, 0.0026, thread, sort)
            if drop and m.waist - m.belt > 0.006:
                seam_on(sheet, part, band + (0, 0.035), 0.0012, 0.0024, colour_deep=0.20)
            if easy:
                # The band is a tunnel with elastic in it: small folds run out from it down the cloth and up it.
                off = part.v - np.interp(part.u, band[:, 0], band[:, 1])
                sheet.bump[part.box] += (0.0011 * gathers(part.u + 0.002 * np.sin(part.u / 0.013)) * eased(1 - np.maximum(-off, 0) / (0.036 + 0.014 * np.sin(part.u / 0.019))) * (off < 0.036)).astype(np.float32)
            elif m.of_body and kind != "swim":
                low = float(np.mean(band[:, 1]))
                loops_on(sheet, part, [share * half * way for share, way in ((0.52, front), (0.30, -front))], low + 0.001, low + 0.035, thread, sort)
    if how.get("cuff"):
        paint_cuffs(sheet, cloth, colours, how.get("turned"))
    if m.trunk:
        paint_band(sheet, cloth, band_of or (lambda part: base), 0.75 * base)
    if "cloth" in sheet.plain:
        # The inside of the legs (`closed_in`), where hardly any light comes.
        x, y = sheet.plain["cloth"]
        sheet.colour[y - 5:y + 20, x - 5:x + 20] = 0.42 * base
    if not m.short:
        # Lit from in front a fold is hardly seen: it is painted as well, its ridge a little paler and the hollows beside it darker; of denim the ridge is rubbed.
        sheet.colour *= 1 + (np.clip(26 * fold, -0.16, 0.12) if denim else np.clip(34 * fold, -0.17, 0.02))[..., None]


def open_pocket(sheet, part, line, behind):
    """The slanted mouth of a pocket: the front of the leg ends there in an edge, thick with what is folded in, that lies over the cloth behind it (`behind`: 1 if that is where u grows) and throws a shade on it; a
    row of stitches runs along the edge, and at both ends it is sewn fast."""
    far, along = far_from(line, part, 0.03)
    far = np.where(np.isfinite(far), far, 1.0)
    order = np.argsort(line[:, 1])
    side, ends = np.where((part.u - np.interp(part.v, line[order, 1], line[order, 0])) * behind > 0, 1.0, -1.0), eased(np.minimum(part.v - line[:, 1].min(), line[:, 1].max() - part.v) / 0.006 + 0.5)
    lies = ends * np.where(side < 0, np.exp(-(far / 0.0110) ** 2), 0.0)
    sheet.bump[part.box] += (0.0020 * lies - 0.0016 * ends * (side > 0) * np.exp(-far / 0.0060) - 0.0007 * ends * (side < 0) * ridge(np.abs(far - 0.0070), 0.0022)).astype(np.float32)
    shade = np.where(side > 0, 0.50 * np.exp(-far / 0.0022) + 0.24 * np.exp(-far / 0.0100), 0.42 * np.exp(-far / 0.0010)) + 0.13 * (side < 0) * ridge(np.abs(far - 0.0070), 0.0018)
    sheet.colour[part.box] *= (1 - ends * np.clip(shade, 0, 0.75))[..., None].astype(np.float32)
    for end in (line[0], line[-1]):
        sheet.colour[part.box] *= (1 - 0.30 * cover(np.hypot(part.u - end[0], 2.5 * (part.v - end[1])) - 0.0035, part.px))[..., None].astype(np.float32)


def gathers(along, wide=0.0088):
    """The little folds an elastic draws cloth into, about 1 on their backs and 0 between them, by the way along it (metres): none as wide as the next."""
    return (0.5 + 0.5 * np.cos(2 * np.pi * along / wide + 1.9 * np.sin(along / 0.0113) + 1.3 * np.sin(along / 0.0067 + 1.0))) ** 0.8


def paint_band(sheet, cloth, colour_of, thread):
    """The band of trunks: gathered all along, with two rows of stitches that hold the elastic."""
    part, uv = sheet.part("band"), cloth.pieces["band"].uv
    low, high = uv[0, 0, 1], uv[5, 0, 1]
    sheet.colour[part.box] = colour_of(part)
    share = (part.v - low) / (high - low)
    sheet.bump[part.box] += (0.0011 * gathers(part.u) * eased(share / 0.10) * eased((1.05 - share) / 0.20)).astype(np.float32)
    for at in (0.30, 0.68):
        stitched(sheet, part, np.abs(share - at) * (high - low), part.u, 0.0, thread)


def leaves(part, colour, colours, uv, number, wide=0.070):
    """Leaves strewn over the cloth, each whole and as long as a hand is broad: palm fronds under broad ones with veins. They are drawn in metres on the flat cloth, so none is
    drawn long, and like on a real pair they end at the seams."""
    chance, px = np.random.default_rng(40 + number), part.px
    tones = [np.array(colours[word], np.float32) / 255 for word in ("frond", "leaf")]
    low_u, low_v = part.u.min(), part.v.min()
    rows, columns = int(np.ceil(np.ptp(part.v) / (0.86 * wide))) + 2, int(np.ceil(np.ptp(part.u) / wide)) + 2
    spots = [(low_u + (column + 0.5 * (row % 2) + chance.uniform(-0.16, 0.16)) * wide, low_v + (0.86 * row + chance.uniform(-0.14, 0.14)) * wide, (row + column + (row // 2)) % 2,
              chance.uniform(0, 2 * np.pi), chance.uniform(0.88, 1.12)) for row in range(rows) for column in range(columns)]
    for kind in (0, 1):
        tone = tones[kind]
        for u, v, mine, turn, size in spots:
            if mine != kind:
                continue
            long, broad = size * (0.098, 0.074)[kind], size * (0.029, 0.0175)[kind]
            box = tuple(slice(max(int((middle - 0.6 * long - low) / px), 0), max(int((middle + 0.6 * long - low) / px) + 1, 0)) for middle, low in ((v, low_v), (u, low_u)))
            x, y = part.u[box] - u, part.v[box] - v
            if not x.size:
                continue
            along, aside = (np.cos(turn) * x + np.sin(turn) * y) / long + 0.5, -np.sin(turn) * x + np.cos(turn) * y
            aside = aside - 0.16 * long * (along - 0.5) ** 2 * (1 if (mine + int(10 * size)) % 2 else -1)
            inside, off = np.clip(along, 0, 1), np.abs(aside)
            ends = np.maximum(-along, along - 1) * long
            edge = broad * np.sin(np.pi * inside ** (0.72 if kind else 0.80)) ** (0.85 if kind else 0.60)
            if kind:
                shape = cover(np.maximum(off - edge, ends), px)
                vein = np.abs((8 * inside - 0.75 * off / broad) % 1 - 0.5) * long / 8
                ink = tone * (1 - 0.10 * (aside > 0))[..., None]
                ink = mixed(ink, 0.60 * tone, 0.55 * cover(vein - 0.0004, px) * (off < 0.86 * edge))
                ink = mixed(ink, 0.55 * tone, cover(off - 0.0008, px))
            else:
                # A frond: the rib and narrow blades that lean to the tip, each with a point.
                blade = (np.abs((11 * inside - 1.35 * off / broad) % 1 - 0.5) - 0.36 + 0.27 * np.clip(off / np.maximum(edge, 1e-4), 0, 1) ** 1.5) * long / 11
                shape = np.maximum(cover(np.maximum(np.maximum(off - edge, ends), blade), px), cover(np.maximum(off - 0.0011, ends), px))
                ink = np.broadcast_to(tone, x.shape + (3,))
            colour[box] = mixed(colour[box], ink.astype(np.float32), shape)
    return colour


def waves(part, colour, colours, uv, number, apart=0.060):
    """Lines like the edge of the sea on sand, drawn as with a brush, a thin one under each. They go round level and meet at the seam at the side, from where both sides of a leg are
    drawn; before the seams in the middle, where they would not, each runs out."""
    tone, along = np.array(colours["wave"], np.float32) / 255, np.abs(part.u)
    seams = [np.interp(part.v, uv[:, column, 1], uv[:, column, 0]) for column in (0, -1)]
    out = eased((np.minimum(np.abs(part.u - seams[0]), np.abs(part.u - seams[1])) - 0.006) / 0.045)
    # None begins under the band, and none so near to it that only its crests would be seen.
    order = np.argsort(uv[-1, :, 0])
    top = lambda u: np.interp(u, uv[-1, order, 0], uv[-1, order, 1])
    out = out * eased((top(part.u) - part.v - 0.008) / 0.020)
    for row in range(int(max((top(0.0) - part.v.min() - 0.035) / apart - 0.45, 0)) + 1):
        shift = 2.1 * row
        middle = part.v.min() + (row + 0.45) * apart + 0.0095 * np.sin(2 * np.pi * along / 0.128 + shift) + 0.0030 * np.sin(2 * np.pi * along / 0.057 + 1.7 * shift)
        brush = 0.0042 * out * (0.30 + 0.70 * (0.5 + 0.5 * np.sin(2 * np.pi * along / 0.094 + 2.7 * shift))) - 0.0006 * (1 - out)
        colour = mixed(colour, tone, cover(np.abs(part.v - middle) - brush, part.px))
        under = middle - 0.0085 - 0.0020 * np.sin(2 * np.pi * along / 0.041 + shift)
        colour = mixed(colour, tone, 0.75 * cover(np.abs(part.v - under) - 0.0009 * (0.5 + 0.5 * np.sin(2 * np.pi * along / 0.111 + shift)) * out + 0.0006 * (1 - out), part.px))
    return colour


# How wide the stripe down the sides of shorts and trousers is, and how far before the seam its middle lies, on the thigh and from the knee down (metres): there the seam of a real leg comes to
# the front, for the foot turns out. And the parts of shorts that can have a colour of their own.
STRIPE, BEFORE, PARTS = 0.036, 0.004, ("side", "hem", "waistband")


def beside(part, number, long=False):
    """How far the places of a leg are from the edge of the stripe down its side (metres, negative on it), by the map: u from the seam at the side, the front to the left of it on the left leg and to
    the right on the right one. Of a `long` leg it lies with its middle on the seam, that is one straight line there."""
    ahead = 0.0 if long else BEFORE
    return np.abs(part.u + (1 if number == 0 else -1) * ahead) - STRIPE / 2


def paint_shorts(sheet, cloth, m, how, colours, pattern=None):
    """Shorts with a drawstring: their cloth is of one colour or of a pattern (`toon_patterns`), and a stripe down the sides, the hems and the band have colours of their own if those are
    named (`side`, `hem`, `waistband`)."""
    inks = {word: np.array(colours[word], np.float32) / 255 for word in ("cloth", *PARTS) if colours.get(word)}
    weave = toon_patterns.woven(pattern, colours, how, sheet.scale) if pattern else None

    def printed(part, colour, _, uv, number):
        if weave:
            # The two halves are sewn together in front. There both begin, half way up, so what goes across the cloth goes on over the seam.
            seam = uv[(m.low + len(uv)) // 2, 0 if number == 0 else -1, 0]
            colour = weave(part.u - seam, part.v + lifted(sheet, part))
        if "side" in inks:
            colour = mixed(colour, inks["side"], cover(beside(part, number), part.px))
        if "hem" in inks:
            colour = mixed(colour, inks["hem"], cover(part.v - how["folded"], part.px))
        return colour

    band_of = (lambda part: inks["waistband"]) if "waistband" in inks else (lambda part: weave(part.u, part.v)) if weave else None
    paint_legs(sheet, cloth, m, how, colours, "swim", printed, band_of)


# The sole of the shoes people stand on (metres), and how far up a pressed crease goes, as a share of the leg from the hem to the waist.
SOLE, PRESSED = 0.026, 0.80


def threads_at(part, uv):
    """On which thread of a leg each point of the map lies (its columns, counted from 0 and between them). Read off the map and not off the places of the cloth: the first and the last thread, on either side of the
    seam between the legs, are the same places, and the strip beside that seam was a tangle of lines."""
    height, columns = uv[..., 1].mean(axis=1), np.arange(uv.shape[1])
    row = np.interp(part.v, height, np.arange(len(height)))
    turn = 1 if uv[0, -1, 0] > uv[0, 0, 0] else -1
    out, total = np.zeros(part.u.shape), np.zeros(part.u.shape)
    for k in range(len(height)):
        much = np.maximum(1 - np.abs(row - k), 0)
        some = much > 0
        out[some] += much[some] * np.interp(turn * np.broadcast_to(part.u, out.shape)[some], turn * uv[k, :, 0], columns)
        total += much
    return out / np.maximum(total, 1e-9)


def paint_trousers(sheet, cloth, m, how, colours, pressed=False):
    """Long trousers of plain cloth. They may have a stripe down the sides (`side`) and `bands` round both legs or round the hips: (from, to, colour), in metres over the floor somebody
    stands on. `pressed`, they have a crease down the middle of each leg, in front and behind."""
    inks = {word: np.array(colours[word], np.float32) / 255 for word in ("side", "button") if colours.get(word)}
    pattern = how.get("pattern")
    weave = toon_patterns.woven(pattern, colours, how, sheet.scale) if pattern in toon_patterns.PATTERNS else None
    # (Half a stripe on: one that lay right on the seam between the legs was cut into splinters by the edge of the map.)
    apart = how.get("repeat", toon_patterns.PATTERNS[pattern].repeat) if weave else 0.0
    ring = m.open[0]
    floor = m.stood[ring][:, 2].mean() - (cloth.at[ring][:, 2].mean() - m.floor) - SOLE

    def printed(part, colour, _, uv, number):
        if weave:
            # Along the threads: they are as far apart as in the middle of the thigh all the way up, or stripes would turn aside with the cloth of the seat.
            thigh = uv[2 * m.low // 3, :, 0]
            colour = weave(np.interp(threads_at(part, uv), np.arange(len(thigh)), thigh - thigh[0 if number == 0 else -1]) + 0.5 * apart, part.v)
        if "side" in inks:
            colour = mixed(colour, inks["side"], cover(beside(part, number, True), part.px))
        for low, high, ink in how.get("bands") or ():
            up, px = heights_on(sheet, part, places=sheet.stood)
            colour = mixed(colour, np.array(ink, np.float32) / 255, cover(np.abs(up - floor - (low + high) / 2) - (high - low) / 2, px))
        if pressed:
            for column in (m.left.shape[1] // 4, 3 * m.left.shape[1] // 4):
                line = uv[:int(PRESSED * len(uv)), column].copy()
                # An iron goes straight: at the fork and over the shoe the threads give way, and the crease that ran along one went aside with it.
                one, two = m.low // 5, 7 * m.low // 10
                straight = lambda row: line[row, 0] + (line[two, 0] - line[one, 0]) / (line[two, 1] - line[one, 1]) * (line[:, 1] - line[row, 1])
                line[:, 0] = np.where(np.arange(len(line)) < one, straight(one), np.where(np.arange(len(line)) > two, straight(two), line[:, 0]))
                far, _ = far_from(line, part, 0.02)
                far = np.where(np.isfinite(far), far, 1.0)
                # An edge has two sides, that look two ways: the cloth goes up to it like a roof, and the light does the rest. (A pale line along it read as chalk.)
                fades = eased((line[-1, 1] - part.v) / 0.16)
                # (Where the cloth itself has folds the edge is soft and low: a sharp one caught the light all the way down, a pale stripe.)
                sheet.bump[part.box] += (fades * (0.0008 * np.exp(-(far / 0.0065) ** 2) if how.get("sculpted") else 0.0024 * np.maximum(1 - far / 0.0080, 0) ** 1.15)).astype(np.float32)
        return colour

    easy = not pressed and ("side" in inks or weave is not None)
    paint_legs(sheet, cloth, m, {**how, "drawn": how.get("drawn", easy), **({"folds": how.get("folds", "pressed"), "pressed": True} if pressed else {})}, {**colours, "horn": tuple(255 * inks.get("button", 0.7 * np.array(colours["cloth"], np.float32) / 255))}, "chino", printed)


def pocket_on(cloth, m, name, column):
    """The pockets behind of denim: how large they are against `BACK_POCKET`, and how far their upper edge lies under the waist (metres), at the thread `column` of the half `name` they lie on."""
    if not m.of_body:
        return 1.0, 0.085
    small, under = HIGH_POCKET
    return small, cloth.at[cloth.pieces[name].grid[-1, column], 2] - (m.hip - under - small * min(BACK_POCKET, key=lambda place: place[1])[1])


def pocket_behind(cloth, m, under=0.088):
    """Where the welts of the back pockets go: how far from the middle of the body, how high, how wide (metres). They are as wide as the seat is there, `under` the waist, and leave
    the seam in the middle free. Not measured at the waist itself: under a top that may lie far up, where the body is narrow, and the two would run together."""
    level = m.left[int(np.argmin(np.abs(cloth.at[m.left][..., 2].mean(axis=1) - m.waist + under)))]
    wide = min(0.66 * np.abs(cloth.at[level][:, 0]).max(), 0.104)
    return max(0.75 * wide, wide / 2 + 0.014), m.waist - under, wide


def welt_on(sheet, part, behind, middle, base, horn, wide=0.104, tall=0.0095, button=0.0056):
    """A back pocket of trousers: a narrow welt between two seams, and a button under it. It is drawn by the places in the world (`middle`: aside and
    up, metres) and not on the map, so it is straight and level on the body, whatever way the cloth of the seat runs."""
    aside, px = heights_on(sheet, part, (1, 0, 0), places=sheet.stood)
    up, py = heights_on(sheet, part, places=sheet.stood)
    px = np.maximum(px, py)
    x, z = aside - middle[0], up - middle[1]
    box = np.where(behind, np.maximum(np.abs(x) - wide / 2, np.abs(z) - tall / 2), 1.0)
    sheet.bump[part.box] += (0.0009 * cover(box, 2 * px) - 0.0016 * ridge(np.abs(box), 0.0026)).astype(np.float32)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.62 * base, 0.85 * cover(np.abs(box) - 0.0005, px))
    # Under the welt the pocket opens: a thin dark line in its shade.
    mouth = np.where(behind, np.maximum(np.abs(x) - wide / 2 + 0.002, np.abs(z + tall / 2 + 0.0008) - 0.0007), 1.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.40 * base, cover(mouth, px))
    disc = np.where(behind, np.hypot(x, z + tall / 2 + 0.013) - button, 1.0)
    sheet.colour[part.box] = mixed(sheet.colour[part.box], horn, cover(disc, px))
    sheet.bump[part.box] += (0.0016 * cover(disc, 2 * px) - 0.0006 * cover(disc + 0.45 * button, 2 * px)).astype(np.float32)
    for hole in ((-0.0011, 0.0011), (0.0011, 0.0011), (-0.0011, -0.0011), (0.0011, -0.0011)):
        dot_ = np.where(behind, np.hypot(x - hole[0], z + tall / 2 + 0.013 - hole[1]) - 0.0005, 1.0)
        sheet.colour[part.box] = mixed(sheet.colour[part.box], 0.45 * horn, cover(dot_, px))


def paint_cuffs(sheet, cloth, colours, turned=None):
    """The cuffs show the inside of the denim: paler, plainer, the seams of the leg across them and the stitched hem along their upper edge. `turned`: they are the cloth itself, so many
    times as light."""
    worn, base, thread = (np.array(colours[word], np.float32) / 255 for word in ("worn", "cloth", "thread"))
    inside = np.minimum(turned * base, 1) if turned else 0.55 * worn + 0.45 * np.array([0.86, 0.90, 0.94], np.float32)
    for number, name in enumerate(("left cuff", "right cuff")):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        colour = np.broadcast_to(inside, part.u.shape + (3,)).copy()
        colour *= (woven(part, 2 + number) if turned else 1 + 0.020 * mottled(part.u.shape, 31 + number, (14, 1.6)))[..., None]
        # A little darker where the roll turns in, so the band reads as one.
        low, high = uv[3, 0, 1], uv[-2, 0, 1]
        colour = mixed(colour, base, 0.45 * eased(1 - np.minimum(part.v - low, high - part.v) / 0.004))
        # (And where the two of them meet between the legs each goes round into the shade: in one colour they were a single band over both.)
        inner = np.minimum(np.abs(part.u - uv[:, 0, 0].mean()), np.abs(part.u - uv[:, -1, 0].mean()))
        colour = colour * (1 - 0.55 * np.exp(-inner / 0.0060))[..., None].astype(np.float32)
        sheet.colour[part.box] = colour
        for column in (0, uv.shape[1] // 2, uv.shape[1] - 1):
            sewn_on(sheet, part, uv[:, column], 0.0012, 0.0026, thread, "denim")
        stitched(sheet, part, np.abs(part.v - high + 0.0065), part.u, 0.0, thread, 0.0062, 0.0024, 0.0017)


# ---- the words

# What legs may be made of, by the word: what paints it, the colours it asks for besides those of the garment, how rough it is (`rough`: what tells denim from
# cotton once the seams are out of sight) and how much darker the hollow of a fold is (`hollow`: dark cloth needs more of it to be seen).
CLOTHS = {
    "denim": SimpleNamespace(paint=functools.partial(paint_legs, kind="denim"), colours=("worn", "thread"), rough=0.80, hollow=0.18),
    "chino": SimpleNamespace(paint=functools.partial(paint_legs, kind="chino"), colours=("horn",), rough=0.84, hollow=0.32),
    "leaves": SimpleNamespace(paint=functools.partial(paint_legs, kind="chino", printed=leaves), colours=("horn", "leaf", "frond"), rough=0.84, hollow=0.24),
}
SWIM = {
    "plain": SimpleNamespace(paint=functools.partial(paint_legs, kind="swim"), colours=(), rough=0.66, hollow=0.26),
    "waves": SimpleNamespace(paint=functools.partial(paint_legs, kind="swim", printed=waves), colours=("wave",), rough=0.66, hollow=0.26),
}
# `may`: the colours an outfit can name and need not.
TROUSERS = {"plain": SimpleNamespace(paint=paint_trousers, colours=(), may=("side", "button"), rough=0.84, hollow=0.30)}
# Those of pyjamas and of a cook have a pattern all over them.
TROUSERS.update({word: SimpleNamespace(paint=paint_trousers, colours=about.colours, may=("side", "button"), rough=0.88, hollow=0.24) for word, about in toon_patterns.PATTERNS.items()})
SUIT = {"plain": SimpleNamespace(paint=functools.partial(paint_trousers, pressed=True), colours=(), rough=0.97, hollow=0.30)}
SHORTS = {"plain": SimpleNamespace(paint=paint_shorts, colours=(), may=PARTS, rough=0.66, hollow=0.26)}
SHORTS.update({word: SimpleNamespace(paint=functools.partial(paint_shorts, pattern=word), colours=about.colours, may=PARTS, rough=0.66, hollow=0.26)
               for word, about in toon_patterns.PATTERNS.items()})
# Every garment by its word: `how`, its measures by the sex of who wears it; `cut`, what makes the cloth and its cut from them; `colours`, those an outfit has
# to name for it; `patterns`, what it may be made of.
KINDS = {
    "bermudas": SimpleNamespace(how=LEGS["bermudas"], cut=trousers, colours=("cloth",), patterns=CLOTHS),
    "slacks": SimpleNamespace(how=LEGS["slacks"], cut=trousers, colours=("cloth",), patterns=CLOTHS),
    "trousers": SimpleNamespace(how=LEGS["trousers"], cut=trousers, colours=("cloth",), patterns={**CLOTHS, **TROUSERS}),
    "suit_trousers": SimpleNamespace(how=LEGS["suit_trousers"], cut=trousers, colours=("cloth",), patterns=SUIT),
    "jeans": SimpleNamespace(how=LEGS["jeans"], cut=trousers, colours=("cloth",), patterns=CLOTHS),
    "denim_shorts": SimpleNamespace(how=LEGS["denim_shorts"], cut=trousers, colours=("cloth",), patterns=CLOTHS),
    "trunks": SimpleNamespace(how=LEGS["trunks"], cut=trousers, colours=("cloth", "cord"), patterns=SWIM),
    "shorts": SimpleNamespace(how=LEGS["shorts"], cut=trousers, colours=("cloth", "cord"), patterns=SHORTS),
}
