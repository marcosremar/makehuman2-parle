"""
    License information: data/licenses/makehuman_license.txt

    The sliders of the cartoon editor: body and face. Each is a FIELD, a smooth rule of space that says how far every place moves when its slider stands at 1:

        step = SLIDERS["nose_wide"].field(points, marks)        # points n x 3: metres, at rest, the face to -y, the character's right at -x
        now  = points + value * step                            # and the same for every other slider: they are only added up

    There is one rule for all that is there: skin, the lining of the mouth, teeth, eyes, brows, hair, clothes, shoes, what is worn, and the joints of the skeleton.
    What touches goes the same way, so nothing comes apart, and what lies over the skin stays over it. A field is worked out once for a person; to drag a slider is
    then one multiplication. The file for the game gets the same fields in Blender (`tools/toon_own.py`), so it is what the screen showed.

    The rules are told in measures of the person themselves: on a face in eye distances from the middle between the eyes, on a trunk by its own width and depth at
    each height, on a limb by its bones. `measured` reads those off a figure once (nose, mouth, jaw, ears, how wide the trunk is ...) and adds them to its `marks`;
    without them middling ones do.

    The rules of the sliders, where each acts and how it fades, are our own. The middling measures of the face and the ends of its sliders (`ENDS`) come from our own two
    standard heads. Those of the body, and its weight tables, were set with measures of finished people whose bodies had been fitted to reference characters; they are to be chosen anew on
    standard bodies of our own. How far a slider goes: a face as far as it is still beautiful, by eye; a body at 1 a feature is plainly a caricature of itself and still drawn well, for this is an editor for cartoons. The other end lies nearer (-0.6 to -0.9) wherever less can be
    taken away than added: a nose at half its breadth is a blade already, at one and a half it is a broad nose. A belly has hardly anything to lose, so its slider ends at -0.25.

    Three things are kept by all of them:

      - The two sides are alike, because a place on the right is asked as its mirror image on the left. A slider with two sides has two more behind it, `<name>_left`
        and `<name>_right` (the character's own left and right), that move one side alone and are added to it.
      - An eye is never bent. What a rule of the face does where an eye is, it does to all of the eye alike (`with_eyes_whole`): the globe stays round and behind its
        lids. Only the sliders of the eyes shape the lids, and those slide them over the globe, which stays.
      - An arm goes as a whole with the shoulder it hangs from (`with_arms`): a wider chest does not stretch the hand beside it.

    What an expression does is carried along by `carried`: lids that shut still shut, at both ends of every slider, and the moves of a mouth stay as large as they were.

    Ends that lie so far out do not all go together. Before the steps are added up `held` lets go of those sliders that would turn skin over, as far as is needed, and `off_globes` keeps the
    lids off the eyes behind them; both as slowly as what is in the way grows, so that nothing jumps under the hand.
"""
import json
import os
import re
from dataclasses import dataclass, field as made
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from zlib import crc32

import numpy as np

SIDES = ("Left", "Right")
# The keys of a mouth keep the moves they have, for a mouth in a shorter face would open less (`tools/parle_polish.py` does the same); all others end where they did.
MOUTH_KEYS = ("viseme_", "jawOpen", "mouth", "tongue")


# ---- curves

def rise(value, low, high):
    """0 up to `low`, 1 from `high` on, with no corner between (and falling where `high` lies under `low`)."""
    share = np.minimum(np.maximum((np.asarray(value, float) - low) / (high - low), 0), 1)
    return share * share * (3 - 2 * share)


def even(value, low, high, soft=0.18):
    """As `rise`, but nearly straight between, round only at both ends (`soft`, a share of the way): where little skin has to give much, no part of it gives far more than the rest."""
    share = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    bend = lambda part: np.where(part < soft, part * part / (2 * soft), part - soft / 2)
    return np.where(share < 0.5, bend(share), 1 - soft - bend(1 - share)) / (1 - soft)


def bump(far):
    """1 at 0, nothing from 1 on, with no corner anywhere."""
    left = np.maximum(1 - np.square(far, dtype=float), 0)
    return left * left * left


def hill(value, low, top, high):
    """Up from `low` to 1 at `top`, and down again to `high`."""
    return rise(value, low, top) * rise(value, high, top)


def ramp(value, low, high):
    """0 up to `low`, then growing into a slope of 1 at `high`, and on with it: a bend instead of a corner at the middle of the two."""
    share = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    return (high - low) * share ** 3 * (1 - share / 2) + np.clip(value - high, 0, None)


def stretch(value, low, high, soft):
    """0 up to `low`, 1 from `high` on, straight between, with bends for corners: what lies between is made longer everywhere alike."""
    return (ramp(value, low - soft, low + soft) - ramp(value, high - soft, high + soft)) / (high - low)


def kept(far):
    """What a size is multiplied by, so far from the middle (1: on the skin): it grows with the distance up to the skin, and goes no further with what lies over it. So a loose shirt keeps the
    room it has, instead of standing off more and more."""
    third = np.square(far, dtype=float)
    return 1 / np.cbrt(np.sqrt(1 + third * third * third))


def line(value, places, heights):
    """A curve through a few places, without corners and never beyond the heights beside it; level before the first and after the last."""
    x, y = np.asarray(places, float), np.asarray(heights, float)
    gaps = np.diff(x)
    slope = np.diff(y) / gaps
    turn = np.zeros(len(x))
    same = slope[:-1] * slope[1:] > 0
    one, two = 2 * gaps[1:] + gaps[:-1], gaps[1:] + 2 * gaps[:-1]
    inner = np.zeros(len(x) - 2)
    inner[same] = (one + two)[same] / (one[same] / slope[:-1][same] + two[same] / slope[1:][same])
    turn[1:-1] = inner
    value = np.minimum(np.maximum(np.asarray(value, float), x[0]), x[-1])
    def exact(value):
        at = np.clip(np.searchsorted(x, value, side="right") - 1, 0, len(x) - 2)
        t, gap = (value - x[at]) / gaps[at], gaps[at]
        return ((1 + 2 * t) * y[at] + t * gap * turn[at]) * (1 - t) ** 2 + ((3 - 2 * t) * y[at + 1] + (t - 1) * gap * turn[at + 1]) * t * t
    if value.size < 3000:
        return exact(value)
    # Of many places each is read from a row of 4096, which is as good to a hundred thousandth and takes a third of the time.
    row = exact(np.linspace(x[0], x[-1], 4097))
    at = (value - x[0]) * (4096 / (x[-1] - x[0]))
    under = np.minimum(at.astype(np.int32), 4095)
    return row[under] + (at - under) * (row[under + 1] - row[under])


# ---- where things are

# One more whenever `measured` tells something else, so that what somebody kept of it is measured again.
MEASURE = 4

# What is taken where a figure does not tell. The face: the middle between our two standard heads (`tools/toon_heads.py`), rounded. The trunk and the limbs below: rounded medians of finished people that
# had been fitted to reference characters, still to be replaced by our own standard bodies.
# The face, of which only the eyes, the tip of the nose, the chin and the crown are known then (`toon_glb.marks`), in eye distances from the middle between the eyes.
TYPICAL = {"ball": (0.5, 0.003, 0.0, 0.331), "wing": (0.176, 0.260, -0.040), "mouth_half": 0.360, "jaw": (0.866, 0.578), "ear": (1.326, 1.075, -0.125), "ear_half": (0.174, 0.315), "side": 1.26}
# Places on the map of the skin that all people of MakeHuman have in common (u, v from below), on the left side of the character.
SPOTS = {"tip": (0.87319, 0.48317), "wing": (0.87316, 0.49817), "under": (0.88432, 0.48317), "corner": (0.90896, 0.50605), "jaw": (0.93180, 0.58589), "chin": (0.94177, 0.48317),
         "lobe": (0.86402, 0.61290)}               # where the lobe of the ear meets the cheek: it stays there however large the ear is or how it stands
# A trunk, from the joints of the hips (0) to that of the neck (1): half its width, where its front and its back are, in thousandths of the stature.
TRUNK = ((-0.30, 95, -50, 45), (-0.10, 95, -55, 75), (0.05, 80, -55, 65), (0.20, 70, -55, 45), (0.36, 55, -55, 45), (0.52, 70, -55, 55), (0.68, 80, -55, 75), (0.84, 80, -35, 75), (1.0, 35, -20, 60))
# Half the thickness of the limbs in thousandths of the stature, by level: a leg from the hip (0) by the knee (1) to the ankle (2), an arm from the shoulder (0) by the elbow (1) to the wrist (2).
LEG = ((0.0, 55), (0.3, 55), (0.7, 40), (1.0, 26), (1.3, 28), (1.7, 20), (2.0, 18))
ARM = ((0.0, 24), (0.4, 18), (1.0, 17), (1.3, 17), (1.9, 10), (2.2, 25))


def spot(place, triangles, uv, points):
    """The place of the map (u, v from below) on a skin; None if nothing of it lies there."""
    corners = uv[triangles] if uv.ndim == 2 else uv
    near = np.flatnonzero((np.abs(corners - place) < 0.05).all(axis=(1, 2)))
    if not len(near):
        return None
    a, one, two = corners[near, 0], corners[near, 1] - corners[near, 0], corners[near, 2] - corners[near, 0]
    size = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    size = np.where(np.abs(size) < 1e-14, np.nan, size)
    off = np.asarray(place) - a
    second, third = (off[:, 0] * two[:, 1] - off[:, 1] * two[:, 0]) / size, (one[:, 0] * off[:, 1] - one[:, 1] * off[:, 0]) / size
    inside = np.nan_to_num(np.min([second, third, 1 - second - third], axis=0), nan=-9.0)
    best = int(inside.argmax())
    if inside[best] < -0.5:
        return None
    share = np.clip([1 - second[best] - third[best], second[best], third[best]], 0, 1)
    return share @ points[triangles[near[best]]] / share.sum()


def ball_of(points):
    """The ball through the points of an eye: its middle and radius. Twice more without what stands off it (what is tucked behind the skin)."""
    mine = points
    for _ in range(3):
        found = np.linalg.lstsq(np.c_[2 * mine, np.ones(len(mine))], (mine ** 2).sum(axis=1), rcond=None)[0]
        middle, radius = found[:3], float(np.sqrt(max(found[3] + found[:3] @ found[:3], 1e-12)))
        near = np.abs(np.linalg.norm(mine - middle, axis=1) - radius) < 0.02 * radius
        if near.sum() < 30:
            break
        mine = mine[near]
    return middle, radius


def singly(rows):
    """Each row once, in order: what `np.unique(rows, axis=0)` gives, in less time."""
    rows = rows[np.lexsort(rows.T[::-1])]
    return rows[np.r_[True, (rows[1:] != rows[:-1]).any(axis=1)]]


def measured(marks, skin, triangles, eyes, uv=None, opened=None, clothes=None, patches=False):
    """The same marks, with `marks.told`: a plain dict of what the rules here ask of a person besides. `skin` (n x 3) and its `triangles`, `eyes` the points of both globes, `uv` where the skin lies on
    the map as a GLB has it (v from above; for each point, or for each corner of each triangle), `opened` the skin with the jaw open (key `jawOpen`), `clothes` the points of top, bottom and dress: under them the old cast has no skin;
    `patches`: the net is a finished one, finer in places."""
    skin, eyes, triangles = np.asarray(skin, float), np.asarray(eyes, float), np.asarray(triangles)
    middle, unit = np.asarray(marks.middle, float), float(marks.unit)
    there = lambda points: (np.asarray(points, float) - middle) / unit
    local, used = there(skin), np.unique(triangles)
    told = {}
    # The eyes: both as one.
    globes = there(eyes)
    if len(globes):
        balls = [ball_of(globes[mine] * (side, 1, 1)) for side, mine in ((1, globes[:, 0] > 0), (-1, globes[:, 0] <= 0)) if mine.sum() > 30]
        if balls:
            told["ball"] = [float(value) for value in (*np.mean([ball[0] for ball in balls], axis=0), np.mean([ball[1] for ball in balls]))]
    # The places the map tells, if it is the map of MakeHuman: then the tip of the nose lies where the nose stands out most.
    found, nose = {}, np.asarray(marks.nose, float)
    if uv is not None:
        flat = np.asarray(uv, float) * (1, -1) + (0, 1)
        mirror = lambda place: (place[0], 2 * SPOTS["tip"][1] - place[1])
        for name, place in SPOTS.items():
            both = [spot(place, triangles, flat, local), spot(mirror(place), triangles, flat, local)]
            both = [one * (1, 1, 1) if side == 0 else one * (-1, 1, 1) for side, one in enumerate(both) if one is not None]
            if both:
                found[name] = np.mean(both, axis=0)
        # Under a flat nose full lips stand out further: then what was taken for the tip of the nose is a lip, and the map knows better, if its places lie as they do on a face.
        level = lambda name: found[name][2]
        if len(found) == len(SPOTS) and abs(found["tip"][0]) < 0.06 and 0.08 < found["wing"][0] < 0.5 and level("chin") < level("corner") < level("under") < level("tip") < -0.2 \
                and there(marks.nose)[2] < level("under") + 0.04 and found["tip"][1] < found["wing"][1] - 0.05:
            nose = found["tip"] * unit + middle
        elif "tip" not in found or np.linalg.norm(found["tip"] - there(marks.nose)) > 0.25:
            found = {}
    skin_front = local[used]
    skin_front = skin_front[skin_front[:, 1] < 0.6]
    tip, chin = there(nose), there(marks.chin)
    if "wing" in found:
        told["wing"] = [float(value) for value in found["wing"]]
    if "under" in found:
        told["under"] = float(found["under"][2])
    if "jaw" in found:
        told["jaw"] = [float(value) for value in found["jaw"]]
    if "chin" in found:
        told["chin"] = [float(value) for value in found["chin"]]
    if "lobe" in found:
        told["lobe"] = [float(value) for value in found["lobe"]]
    if "corner" in found:
        told["corner"] = [float(value) for value in found["corner"]]
        told["mouth"] = told["corner"][2]
    if opened is not None:
        once = singly(np.round(np.c_[local[used], there(opened)[used]], 5))
        meets, corner = mouth_line(once[:, :3], once[:, 3:])
        if meets is not None and chin[2] < meets < tip[2]:
            told["mouth"] = meets
            if corner is not None and "corner" not in told:
                told["corner"] = corner
    level = told.get("mouth", 0.57 * tip[2] + 0.43 * chin[2])
    near = skin_front[(np.abs(skin_front[:, 0]) < 0.10) & (np.abs(skin_front[:, 2] - level) < 0.14)]
    if len(near):
        told["mouth_front"] = float(near[:, 1].min())
    # The ears: what stands off the side of the head, between the eyes and the mouth.
    # Each place once: how often a file has a point (it splits them along the seams of its map) must not count.
    outer = singly(np.round(local[used] * np.where(local[used][:, :1] < 0, (-1, 1, 1), (1, 1, 1)), 5))
    ring = lambda low, high: outer[(outer[:, 2] > low) & (outer[:, 2] < high) & (outer[:, 1] < 1.7)]
    above = ring(0.38, 0.75)
    if len(above) > 6:
        if patches:
            # The outermost point of each patch, seen from the side, and not all points alike: the net of a finished brow is finer than that of a temple, most points lie in front, where a head
            # is narrow, and what stood off was half the skull with the ear. (Not where a head is being built, on the net of MakeHuman: every rule there was tuned with the other count.)
            patch = np.unique(np.floor(above[:, 1:] / 0.12), axis=0, return_inverse=True)[1].ravel()
            outermost = np.full(patch.max() + 1, -np.inf)
            np.maximum.at(outermost, patch, above[:, 0])
            side = float(np.percentile(outermost, 96))
        else:
            side = float(np.percentile(above[:, 0], 96))
        told["side"] = side
        ear = ring(-0.75, 0.33)
        ear = ear[(ear[:, 0] > side + 0.015) & (ear[:, 1] > 0.55)]
        if len(ear) > 12:
            low, high = ear.min(axis=0), ear.max(axis=0)
            told["ear"], told["ear_half"] = [float(value) for value in (low + high) / 2], [float(value) for value in ((high - low) / 2)[1:]]
    joints = getattr(marks, "joints", None)
    if joints and "Neck" in joints and "LeftUpLeg" in joints:
        body = Body(marks)
        rows, size = [], body.stature / 1000
        bare, cloth = (np.unique(np.round(np.asarray(points, float).reshape(-1, 3), 5), axis=0) for points in (skin[used], () if clothes is None else clothes))
        for level, half, front, back in TRUNK:
            z, found = body.hip[2] + level * (body.neck[2] - body.hip[2]), []
            for points in (bare, cloth):
                cut = points[np.abs(points[:, 2] - z) < 7 * size]
                cut = body.mirrored(cut[body.arm_share(cut) < 0.25])
                # Scraps of skin that look out under clothes are no measure.
                if len(cut) >= 10 and cut[:, 0].max() > 0.55 * half * size and np.ptp(cut[:, 1]) > 0.55 * (back - front) * size:
                    found.append(np.array([cut[:, 0].max(), cut[:, 1].min(), cut[:, 1].max()]))
            if len(found) == 2:
                # Cloth that lies far outside of the skin has none beneath it there: a neckline shows a chest from the front and not its back.
                found = [np.where((found[1] - found[0]) * (1, -1, 1) > 12 * size, found[1], found[0])]
            rows.append([level, *(float(value) for value in found[0])] if found else None)
        # Where nothing was cut, what is typical, as wide against it as the levels beside.
        typical = np.array(TRUNK)[:, 1:] * body.stature / 1000
        share = [np.array(row[1:]) / typical[index] for index, row in enumerate(rows) if row]
        usual = np.clip(np.median(share, axis=0), 0.6, 2.0) if share else np.ones(3)
        told["trunk"] = [row or [TRUNK[index][0], *(float(value) for value in typical[index] * usual)] for index, row in enumerate(rows)]
        (_, waist, belly, _), (_, _, bust, _), hip = told["trunk"][4], told["trunk"][6], told["trunk"][2][1]
        told["woman"] = float(rise((belly - bust) / size / 10 - 5 * (waist / hip - 0.7), 0.0, 0.45))
        told["leg"], told["arm"] = limbs(bare, cloth, SimpleNamespace(**{word: value for word, value in vars(marks).items() if word not in ("_known", "_spots")}))
    out = SimpleNamespace(**{word: value for word, value in vars(marks).items() if word not in ("_known", "_spots")})
    out.told, out.nose = told, nose
    return out


def limbs(bare, cloth, marks):
    """Half the thickness of a leg and of an arm, as the rules count it, at each of the levels of `LEG` and `ARM`: of the skin, or of what covers it. ([[level, metres], ...] twice.)"""
    out = []
    spots = [Spot(points, marks, "any") for points in (bare, cloth)]
    for typical, arm, near, most in ((LEG, False, 0.05, 130), (ARM, True, 0.06, 80)):
        size, rows = spots[0].body.stature / 1000, []
        for level, half in typical:
            found = None
            for spot in spots:
                along, off = (spot.on_arm[0], spot.on_arm[1]) if arm else (spot.leg_level, spot.on_leg[0])
                far = np.linalg.norm(off, axis=1)[(np.abs(along - level) < near) & ((spot.arm > 0.9) if arm else (spot.arm < 0.2))]
                far = far[far < most * size]
                if found is None and len(far) > 14:
                    found = float(np.median(far))
            rows.append([level, found])
        there = [row[1] / (half * size) for row, (_, half) in zip(rows, typical) if row[1]]
        usual = float(np.clip(np.median(there), 0.6, 2.0)) if there else 1.0
        out.append([[level, found or half * size * usual] for (level, found), (_, half) in zip(rows, typical)])
    return out


def mouth_line(rest, opened):
    """(the level where the lips meet on the middle line, the place of their corner on the left), from what a jaw that opens does (eye distances): what lay together there goes apart. None for
    what cannot be told."""
    near = np.flatnonzero((np.abs(rest[:, 0]) < 0.7) & (rest[:, 2] < -0.5) & (rest[:, 2] > -1.6) & (rest[:, 1] < 0.1))
    down = (rest - opened)[near, 2]
    if not len(near) or down.max() < 0.03:
        return None, None
    middle = np.abs(rest[near, 0]) < 0.08
    level, back, most = rest[near, 2], rest[near, 1], down[middle].max() if middle.any() else 0.0
    lips = middle & (back < back[middle & (down > 0.5 * most)].min(initial=9) + 0.15)
    lower, upper = lips & (down > 0.7 * most), lips & (down < 0.15 * most)
    if most < 0.03 or not lower.any() or not upper.any():
        return None, None
    over = level[upper][level[upper] > level[lower].max() - 0.05]
    meets = float((level[lower].max() + over.min()) / 2) if len(over) else float(level[lower].max())
    # The corner: the last place aside where two points lie together at rest and part.
    ring = np.flatnonzero((np.abs(level - meets) < 0.22) & (rest[near, 0] > 0.08) & (back < back[lower].min() + 0.5))
    places, moves = rest[near[ring]], (opened - rest)[near[ring]]
    corner = None
    if 0 < len(ring) < 4000:
        close = ((places[:, None] - places[None]) ** 2).sum(axis=2) < 0.03 ** 2
        apart = ((moves[:, None] - moves[None]) ** 2).sum(axis=2) > 0.05 ** 2
        both = places[(close & apart).any(axis=1)]
        if len(both) > 3:
            corner = [float(value) for value in both[both[:, 0] > both[:, 0].max() - 0.03].mean(axis=0)]
    return meets, corner


def known(marks):
    """What the rules ask of a person (`told`), with what is typical where nobody measured it. Kept with the marks."""
    kept_ = getattr(marks, "_known", None)
    if kept_ is not None:
        return kept_
    told = dict(getattr(marks, "told", None) or {})
    out = SimpleNamespace(told=told)
    if hasattr(marks, "middle"):
        there = lambda place: (np.asarray(place, float) - np.asarray(marks.middle, float)) / marks.unit
        # `foot` is where the chin ends below, `chin` where it stands out most.
        out.tip, out.foot, out.crown = there(marks.nose), there(marks.chin), there(marks.crown)
        x, y, z, radius = told.get("ball", TYPICAL["ball"])
        out.ball, out.radius = np.array([x, y, z]), radius
        wing = TYPICAL["wing"]
        out.wing = np.array(told.get("wing", (wing[0], out.tip[1] + wing[1], out.tip[2] + wing[2])))
        out.mouth = told.get("mouth", 0.6 * out.tip[2] + 0.4 * out.foot[2])
        out.chin = np.array(told.get("chin", (0, out.foot[1] - 0.09, 0.25 * out.mouth + 0.75 * out.foot[2])))
        out.under = told.get("under", out.tip[2] + 0.5 * (out.mouth - out.tip[2]))
        out.front = told.get("mouth_front", out.tip[1] + 0.14)
        out.corner = np.array(told.get("corner", (TYPICAL["mouth_half"], out.front + 0.20, out.mouth)))
        jaw = TYPICAL["jaw"]
        out.jaw = np.array(told.get("jaw", (jaw[0], jaw[1], 0.6 * out.mouth + 0.4 * out.chin[2])))
        out.ear, out.ear_half, out.side = np.array(told.get("ear", TYPICAL["ear"])), np.array(told.get("ear_half", TYPICAL["ear_half"])), told.get("side", TYPICAL["side"])
        out.lobe = np.array(told.get("lobe", (out.side - 0.05, out.ear[1] - out.ear_half[0], out.ear[2] - 0.85 * out.ear_half[1])))
    if getattr(marks, "joints", None):
        out.body = Body(marks)
    marks._known = out
    return out


class Body:
    """The bones a figure is told by, right and left as one on the left side, and which part of it a place belongs to. Metres."""

    def __init__(self, marks):
        joints = marks.joints
        self.middle = float((joints["LeftUpLeg"][0] + joints["RightUpLeg"][0]) / 2) if "LeftUpLeg" in joints and "RightUpLeg" in joints else 0.0
        one = lambda name: (np.asarray(joints["Left" + name], float) * (1, 1, 1) + np.asarray(joints["Right" + name], float) * (-1, 1, 1) + (0, 0, 0)) / 2 if "Left" + name in joints and "Right" + name in joints else None
        self.hip, self.knee, self.ankle, self.toe = (one(name) for name in ("UpLeg", "Leg", "Foot", "ToeBase"))
        self.shoulder, self.elbow, self.wrist, self.finger = (one(name) for name in ("Arm", "ForeArm", "Hand", "HandMiddle1"))
        middle = lambda name, other: np.asarray(joints.get(name, other), float)
        self.neck = middle("Neck", self.shoulder * (0, 1, 1) + (0, 0, 0.05))
        self.head = middle("Head", self.neck + (0, 0, 0.08))
        self.floor = float(marks.floor)
        self.stature = float(getattr(marks, "stature", 0) or 1.35 * (self.neck[2] - self.floor))
        self.size = self.stature / 1.7
        if self.toe is None:
            self.toe = self.ankle + (0, -0.12 * self.size, -0.05 * self.size)
        if self.finger is None:
            self.finger = self.wrist + 0.4 * (self.wrist - self.elbow)
        told, size = getattr(marks, "told", None) or {}, self.stature / 1000
        self.rows = np.array(told.get("trunk") or np.array(TRUNK) * [1, size, size, size], float)
        self.legs, self.arms = (np.array(told.get(word) or np.array(typical) * [1, size], float) for word, typical in (("leg", LEG), ("arm", ARM)))
        # From 0 for the trunk of a man to 1 for that of a woman: weight goes to other places on each.
        self.woman = float(told.get("woman", 0.5))
        # The upper arm and the forearm: how long, and the way they go.
        self.upper, self.fore = self.elbow - self.shoulder, self.wrist - self.elbow
        self.upper_long, self.fore_long = np.linalg.norm(self.upper), np.linalg.norm(self.fore)
        self.upper, self.fore = self.upper / self.upper_long, self.fore / self.fore_long
        # Between an arm and the trunk beside it lies the plane that halves the angle of the two.
        flat = self.upper * (1, 0, 1)
        half = flat / np.linalg.norm(flat) + (0, 0, -1)
        half = half / np.linalg.norm(half)
        self.parting = np.array([-half[2], 0.0, half[0]])

    def mirrored(self, points):
        points = np.array(points, float).reshape(-1, 3)
        points[:, 0] = np.abs(points[:, 0] - self.middle)
        return points

    def arm_share(self, points):
        """How much a place belongs to an arm (0..1): beyond the plane between arm and trunk, and not over the shoulder."""
        off, wide = self.mirrored(points) - self.shoulder, 0.030 * self.size
        return rise(off @ self.parting, -wide, wide) * rise(off @ self.upper, -0.035 * self.size, 0.045 * self.size)


# A rule for the nose, the mouth or the eyes has nothing to say beyond these bounds: so far aside, from this level to that (eye distances), and nothing behind the ears.
ZONES = {"nose": lambda known_: (1.0, known_.chin[2] - 0.02, 0.36), "mouth": lambda known_: (3.2 * known_.corner[0], known_.mouth - 0.70, known_.tip[2] + 0.12), "eyes": lambda known_: (1.5, -0.85, 1.15)}


class Spot:
    """Places as the rules ask for them: on the left side of the character, each thing worked out once. `kind` is "eye" for a globe, which no rule may bend."""

    def __init__(self, points, marks, kind=None):
        self.marks, self.known, self.points = marks, known(marks), np.asarray(points, float).reshape(-1, 3)
        self.body, self.zones, self.done = getattr(self.known, "body", None), {}, {}
        self.kind = kind or ("eye" if hasattr(self.known, "ball") and self._all_in_the_eyes() else "any")

    def __len__(self):
        return len(self.points)

    def _all_in_the_eyes(self):
        """Whether these places are an eye and nothing else: all of them lie in one of the two balls. Of a lid only a part does."""
        return 30 < len(self) and bool((np.linalg.norm(self.off_ball, axis=1) < 1.10 * self.known.radius).all())

    @cached_property
    def upper(self):
        """(which of the places lie from the shoulders up, the same as places of their own): what a rule for the face has to look at."""
        found = np.flatnonzero(self.points[:, 2] > self.marks.chin[2] - 1.3 * self.marks.unit)
        return found, self if len(found) == len(self) else Spot(self.points[found], self.marks, self.kind)

    def within(self, zone):
        """The same for the part of a face a rule is about, by its name in `ZONES`."""
        if zone is None or self.kind == "eye":
            return self.upper
        if zone not in self.zones:
            aside, low, high = ZONES[zone](self.known)
            which, spot = self.upper
            some = np.flatnonzero((spot.x < aside) & (spot.y < 1.0) & (spot.z > low) & (spot.z < high))
            self.zones[zone] = which[some], Spot(spot.points[some], self.marks, self.kind)
        return self.zones[zone]

    # ---- the head, in eye distances

    @cached_property
    def local(self):
        out = (self.points - self.marks.middle) / self.marks.unit
        out[:, 0] = np.abs(out[:, 0])
        return out

    @cached_property
    def x(self): return self.local[:, 0]

    @cached_property
    def y(self): return self.local[:, 1]

    @cached_property
    def z(self): return self.local[:, 2]

    @cached_property
    def of_head(self):
        """1 for the head, 0 for the shoulders, over the neck between."""
        return rise(self.neck_level, -0.58, 0.02)

    @cached_property
    def neck_level(self):
        """How high over the foot of the chin, on a slant that rises to the nape."""
        foot = self.known.foot
        return self.z - foot[2] - 0.22 * np.clip(self.y - foot[1], -0.2, 1.6)

    @cached_property
    def of_face(self):
        """1 in front, less and less from the ears to the nape."""
        return rise(self.y, 1.5, 0.55)

    @cached_property
    def off_ball(self):
        """From the middle of the eye on this side."""
        return self.local - self.known.ball

    @cached_property
    def off_lids(self):
        """How far from the eye as one sees it: 1 a little outside the edges of the lids."""
        return np.hypot(self.off_ball[:, 0] / 0.34, self.off_ball[:, 2] / 0.21)

    @cached_property
    def of_eye(self):
        """How much a place belongs to an eye: its opening, the edges of the lids and what lies behind them."""
        return 1.0 if self.kind == "eye" else self.round_eye(2.05)

    def round_eye(self, reach):
        """1 for the lids and what lies behind them, nothing from `reach` on (as `off_lids` counts), nor on the middle line, where the two sides meet."""
        return rise(self.off_lids, reach, 1.0) * rise(self.y, 0.9, 0.5) * self.inner

    @cached_property
    def over_mouth(self):
        """How high over the line where the lips meet, which bends up or down to the corners."""
        known_ = self.known
        aside = np.clip(self.x / known_.corner[0], 0, 1.3)
        return self.z - known_.mouth - np.clip(known_.corner[2] - known_.mouth, -0.08, 0.08) * aside ** 2

    @cached_property
    def inner(self):
        """Nothing on the middle line, where the two sides meet, 1 a little beside it: for what goes aside there."""
        return rise(self.x, 0.0, 0.19)

    @cached_property
    def of_lips(self):
        """1 on the lips, nothing on the teeth behind them: a fuller lip has no longer teeth. The lips bend back to their corners."""
        known_ = self.known
        aside = np.clip(self.x / known_.corner[0], 0, 1.3)
        return rise(self.y - known_.front - np.clip(known_.corner[1] - known_.front, 0, 0.35) * aside ** 2, 0.20, 0.06)

    # ---- the body, in metres

    @cached_property
    def at(self): return self.body.mirrored(self.points)

    @cached_property
    def level(self):
        """Along the trunk: 0 at the joints of the hips, 1 at that of the neck."""
        return (self.at[:, 2] - self.body.hip[2]) / (self.body.neck[2] - self.body.hip[2])

    @cached_property
    def section(self):
        """The trunk at the height of each place: (half its width, its middle from front to back, half its depth)."""
        rows = self.body.rows
        half, front, back = (line(self.level, rows[:, 0], rows[:, column]) for column in (1, 2, 3))
        return half, (front + back) / 2, (back - front) / 2

    @cached_property
    def round_trunk(self):
        """How far from its middle, 1 on the skin; and what a size is multiplied by there (`kept`)."""
        half, middle, deep = self.section
        far = np.hypot(self.at[:, 0] / half, (self.at[:, 1] - middle) / deep)
        return far, kept(far)

    @cached_property
    def arm(self): return self.body.arm_share(self.points)

    @cached_property
    def on_arm(self):
        """(level along the arm, the step from its bone, how far from it against its thickness, how much the place is past the elbow)."""
        body, at = self.body, self.at
        past = rise((at - body.elbow) @ (body.upper + body.fore), -0.028 * body.size, 0.028 * body.size)
        along_one, along_two = (at - body.shoulder) @ body.upper, (at - body.elbow) @ body.fore
        level = (1 - past) * np.clip(along_one / body.upper_long, 0, 1) + past * (1 + np.clip(along_two / body.fore_long, 0, None))
        off = (1 - past)[:, None] * (at - body.shoulder - along_one[:, None] * body.upper) + past[:, None] * (at - body.elbow - along_two[:, None] * body.fore)
        thick = line(level, *body.arms.T)
        return level, off, np.linalg.norm(off, axis=1) / thick, past

    @cached_property
    def leg_level(self):
        body, z = self.body, self.at[:, 2]
        return np.where(z > body.knee[2], (body.hip[2] - z) / (body.hip[2] - body.knee[2]), 1 + (body.knee[2] - z) / (body.knee[2] - body.ankle[2]))

    @cached_property
    def on_leg(self):
        """(the step from the bone of the leg, level with the floor; how far from it against its thickness)."""
        body, level = self.body, np.clip(self.leg_level, 0, 2)
        bone = np.stack([np.interp(level, (0, 1, 2), (body.hip[axis], body.knee[axis], body.ankle[axis])) for axis in (0, 1)], axis=1)
        # A thigh is told from a little behind its bone, a calf from further behind.
        bone[:, 1] += line(level, (0, 0.4, 1, 1.35, 2), (0.006, 0.004, 0.0, 0.012, 0.004)) * body.size
        off = self.at[:, :2] - bone
        return off, np.linalg.norm(off, axis=1) / line(level, *body.legs.T)

    @cached_property
    def kept_arm(self): return kept(self.on_arm[2]) * self.arm

    @cached_property
    def kept_leg(self): return kept(self.on_leg[1]) * (1 - self.arm)

    @cached_property
    def between_legs(self):
        """Nothing on the middle line, where the two legs or the two halves of a skirt meet, 1 a little beside it."""
        return rise(self.at[:, 0], 0.0, 0.055 * self.body.size)


# ---- how the rules are put together

def vector(count, x=0.0, y=0.0, z=0.0):
    out = np.zeros((count, 3))
    out[:, 0], out[:, 1], out[:, 2] = x, y, z
    return out


def stroke(spot, middle, reach, push):
    """One push of the thumb: whole at `middle`, nothing `reach` away from it, `push` to the side, back and up. One near the middle line fades out to the side there."""
    middle = np.asarray(middle, float)
    share = bump(np.linalg.norm((spot.local - middle) / reach, axis=1))
    if middle[0] and middle[0] < reach[0]:
        # The one of the other side reaches over here as well, turned round: so the two are one smooth hill.
        share_other = bump(np.linalg.norm((spot.local * (-1, 1, 1) - middle) / reach, axis=1))
        return np.stack([(share - share_other) * push[0], (share + share_other) * push[1], (share + share_other) * push[2]], axis=1)
    return share[:, None] * np.asarray(push, float)


def round_the_globe(spot, step, eye=0.0):
    """The step without what would take the skin that lies on a globe into it or off it: there it slides round. `eye` is how far the globe itself goes."""
    if spot.kind == "eye" or not hasattr(spot.known, "ball"):
        return step
    off = spot.off_ball
    if not hasattr(spot, "near_globe"):
        far = np.maximum((off * off).sum(axis=1), 1e-9)
        spot.near_globe = rise(np.sqrt(far), 1.5 * spot.known.radius, 1.12 * spot.known.radius) * spot.inner / far
    return step - (spot.near_globe * np.einsum("ij,ij->i", step - eye, off))[:, None] * off


def with_eyes_whole(rule):
    """Where an eye is, all of it goes as the middle of its front goes."""
    def whole(spot):
        known_ = spot.known
        if not hasattr(known_, "eye"):
            known_.eye = Spot((known_.ball - (0, 0.8 * known_.radius, 0)) * spot.marks.unit + spot.marks.middle, spot.marks, "any")
        step, eye = rule(spot), rule(known_.eye)
        return round_the_globe(spot, step + (spot.of_eye if spot.kind == "eye" else spot.of_eye[:, None]) * (eye - step), eye)
    return whole


def with_arms(rule):
    """An arm goes as a whole with its shoulder."""
    def whole(spot):
        known_, body = spot.known, spot.body
        if not hasattr(known_, "shoulder"):
            known_.shoulder = Spot(body.shoulder + (body.middle, 0, 0), spot.marks, "any")
        step = rule(spot)
        return step + spot.arm[:, None] * (rule(known_.shoulder) - step)
    return whole


@dataclass(eq=False)
class Slider:
    """`field(points, marks)` gives how far each place goes at the value 1 (n x 3, metres). `label` and `ends` are words for the window, {"pt": ..., "en": ...}; the ends as (least, most).
    `both_sides`: there are two more that move one side alone. `tab` is "face" or "body". `grows`: by how much of its size it makes a head larger. `rule` is what the field is made of.
    `least` tells the low end for a figure (its `Body`) where one end for all would not do: see `ends`."""
    name: str
    group: str
    label: dict
    low: float
    high: float
    field: object
    both_sides: bool = True
    ends: dict = made(default_factory=dict)
    tab: str = "face"
    side: str = ""
    grows: float = 0.0
    rule: object = None
    least: object = None


# How much of other sliders goes with weight, on a man and on a woman; and with muscle.
WEIGHT = {"upper_arms": (0.95, 0.9), "forearms": (0.65, 0.5), "wrists": (0.35, 0.3), "thighs": (0.6, 0.75), "knees": (0.6, 0.75), "calves": (0.45, 0.45), "ankles": (0.25, 0.25), "neck_thick": (0.75, 0.55),
          "cheeks_full": (0.55, 0.7), "under_chin": (0.8, 0.6), "jaw_wide": (0.6, 0.45), "face_wide": (0.15, 0.15), "arms_open": (1.0, 0.6)}
MUSCLE = {"neck_thick": 0.35, "shoulders_wide": 0.9, "chest_wide": 0.35, "chest_deep": 0.45, "back_broad": 0.75, "upper_arms": 0.8, "forearms": 0.6, "calves": 0.5, "waist_wide": -0.08, "arms_open": 0.4}

GROUPS = {"whole": {"pt": "Corpo todo", "en": "Whole body"}, "neck": {"pt": "Pescoço e ombros", "en": "Neck and shoulders"}, "trunk": {"pt": "Tronco", "en": "Trunk"},
          "arms": {"pt": "Braços e mãos", "en": "Arms and hands"}, "legs": {"pt": "Pernas e pés", "en": "Legs and feet"},
          "head": {"pt": "Cabeça", "en": "Head"}, "face": {"pt": "Rosto", "en": "Face"}, "jaw": {"pt": "Maxilar e queixo", "en": "Jaw and chin"}, "eyes": {"pt": "Olhos", "en": "Eyes"},
          "brows": {"pt": "Sobrancelhas", "en": "Brows"}, "nose": {"pt": "Nariz", "en": "Nose"}, "mouth": {"pt": "Boca", "en": "Mouth"}, "ears": {"pt": "Orelhas", "en": "Ears"}}
SLIDERS = {}


def spot_of(points, marks, kind=None):
    """The places of a piece, kept with the marks of its person: the next slider asks for the same ones."""
    points = np.asarray(points, float).reshape(-1, 3)
    if not hasattr(marks, "_spots"):
        marks._spots = {}
    key = len(points), crc32(np.ascontiguousarray(points)), kind
    if key not in marks._spots:
        while len(marks._spots) > 40:
            marks._spots.pop(next(iter(marks._spots)))
        marks._spots[key] = Spot(points, marks, kind)
        marks._spots[key].done.update(getattr(marks, "_ready", {}).pop(key, {}))
    return marks._spots[key]


def field_of(rule, tab, side="", zone=None, keeps=False):
    """From a rule, which tells of the left side in the measures of a face or of a body, to a field: places in, steps out, both in metres. One that `keeps` works out the same places once: others
    are made of it."""
    def field(points, marks, kind=None):
        whole = spot_of(points, marks, kind)
        if field in whole.done:
            return (whole.done[field] if keeps else whole.done.pop(field)).astype(float)
        out = np.zeros((len(whole), 3))
        if tab == "body" and whole.body is None or not len(whole):
            return out
        if tab == "face":
            which, spot = whole.within(zone)
            if not len(which):
                return out
            step, across = rule(spot) * marks.unit, spot.points[:, 0] - marks.middle[0]
        else:
            which, spot, step = slice(None), whole, rule(whole)
            across = whole.points[:, 0] - whole.body.middle
        step[:, 0] *= np.where(across < 0, -1.0, 1.0)
        if side:
            # One side alone: in the middle both have half of it, so the two together are the whole.
            wide = 0.16 * marks.unit if tab == "face" else 0.03 * whole.body.size
            step *= rise(across if side == "left" else -across, -wide, wide)[:, None]
        out[which] = step
        if keeps:
            whole.done[field] = out.astype(np.float32)
        return out
    return field


def slider(name, tab, group, pt, en, least, most, low=-1.0, high=1.0, sides=False, grows=0.0):
    """Puts a rule among the sliders. The words for its ends are given as "Portuguese/English". A rule for a face treats an eye as one thing, if it is not about eyes or brows."""
    def add(rule):
        if tab == "face" and group not in ("eyes", "brows"):
            rule = with_eyes_whole(rule)
        elif group == "brows":
            bare = rule
            rule = lambda spot: round_the_globe(spot, bare(spot))
        ends = {word: (least.split("/")[index], most.split("/")[index]) for index, word in enumerate(("pt", "en"))}
        zone = {"nose": "nose", "mouth": "mouth", "eyes": "eyes", "brows": "eyes"}.get(group)
        SLIDERS[name] = Slider(name, group, {"pt": pt, "en": en}, low, high, field_of(rule, tab, "", zone, name in WEIGHT or name in MUSCLE), sides, ends, tab, "", grows, rule)
        for side, words in (("left", ("esquerdo", "left")), ("right", ("direito", "right"))) if sides else ():
            SLIDERS[f"{name}_{side}"] = Slider(f"{name}_{side}", group, {"pt": f"{pt}: lado {words[0]}", "en": f"{en}: {words[1]} side"}, low, high, field_of(rule, tab, side, zone), False, ends,
                                               tab, side, 0.0, rule)
        return rule
    return add


# ---- the body: metres. x is to the side the arm hangs on, y to the back, z up.

# Hands for sign language (the word `libras_hands` of a person): so many times the size they would have. In Libras a handshape is a word, and on a figure drawn small on a screen the
# fingers of life-sized hands run together: 1.2 is what the apps that sign with our people drew them at till now, and it looks natural on a cartoon.
HANDS = 1.2
# What the sliders `hands_big` and `tall` at 1 add to the size of a hand.
HANDS_BIG, TALL = 0.32, 0.075


def for_libras(values):
    """The sliders {name: value} with the hands `HANDS` times as large as these would make them. A hand is 1 + HANDS_BIG * hands_big + TALL * tall times its size at rest, so the slider for the
    hands, further out than a hand can drag it, says it: skin, joints, rings and gloves then go as with that slider, on the screen as in the file."""
    more = (HANDS - 1) * (1 + TALL * values.get("tall", 0.0)) / HANDS_BIG
    return {**values, **{name: HANDS * values[name] for name in ("hands_big_left", "hands_big_right") if name in values}, "hands_big": HANDS * values.get("hands_big", 0.0) + more}


@slider("tall", "body", "whole", "Altura", "Height", "mais baixo/shorter", "mais alto/taller", grows=0.02)
def tall(spot):
    """All of it larger, about the floor it stands on; the head only a little, as it is with tall people."""
    body, chin = spot.body, spot.marks.chin[2]
    ground, nape = np.array([0, body.ankle[1], body.floor]), np.array([0, body.head[1], chin])
    head = (TALL * (nape - ground) + 0.02 * (spot.at - nape))
    return TALL * (spot.at - ground) * (1 - spot.of_head[:, None]) + head * spot.of_head[:, None]


@slider("legs_long", "body", "legs", "Comprimento das pernas", "Leg length", "curtas/short", "compridas/long", low=-0.65)
@with_arms
def legs_long(spot):
    """Along the bones, so that the feet stand as far apart as such legs do; the soles stay on the floor and all that is over the hips goes up."""
    body, z = spot.body, spot.at[:, 2]
    much = 0.09 * body.stature / (body.hip[2] - body.ankle[2])
    aside = [np.interp(z, (body.ankle[2], body.knee[2], body.hip[2]), (body.ankle[axis] - body.hip[axis], body.knee[axis] - body.hip[axis], 0)) for axis in (0, 1)]
    return vector(len(spot), much * aside[0] * spot.between_legs, much * aside[1], 0.09 * body.stature * stretch(z, body.ankle[2], body.hip[2], 0.03 * body.size))


@slider("torso_long", "body", "trunk", "Comprimento do tronco", "Trunk length", "curto/short", "comprido/long", low=-0.8)
def torso_long(spot):
    return with_arms(lambda spot: vector(len(spot), z=0.034 * spot.body.stature * stretch(spot.level, 0.06, 0.92, 0.06)))(spot)


@slider("head_big", "body", "whole", "Tamanho da cabeça", "Head size", "pequena/small", "grande/large", low=-0.6, grows=0.32)
def head_big(spot):
    """About the place where the neck carries it."""
    nape = np.array([0, spot.body.head[1], spot.marks.chin[2]])
    return 0.32 * (spot.at - nape) * spot.of_head[:, None]


@slider("neck_long", "body", "neck", "Comprimento do pescoço", "Neck length", "curto/short", "comprido/long")
def neck_long(spot):
    """The head goes up as a whole; what is under it is pulled after it, the shoulders not at all."""
    return vector(len(spot), z=0.022 * spot.body.stature * rise(spot.neck_level, -1.05 + 0.45 * rise(spot.x, 0.5, 1.3), -0.02))


@slider("neck_thick", "body", "neck", "Largura do pescoço", "Neck width", "fino/thin", "grosso/thick", low=-0.7)
def neck_thick(spot):
    body = spot.body
    axis = np.interp(spot.at[:, 2], (body.neck[2], body.head[2]), (body.neck[1], body.head[1]))
    off = spot.at - np.stack([np.zeros(len(spot)), axis, spot.at[:, 2]], axis=1)
    return 0.38 * off * (kept(np.hypot(off[:, 0], off[:, 1]) / (0.036 * body.stature)) * hill(spot.neck_level, -1.25, -0.5, 0.15))[:, None]


@slider("shoulders_wide", "body", "neck", "Largura dos ombros", "Shoulder width", "estreitos/narrow", "largos/broad")
@with_arms
def shoulders_wide(spot):
    aside = line(spot.at[:, 0] / spot.body.shoulder[0], (0, 0.35, 1.0, 1.5), (0, 0.25, 1.0, 1.1))
    return vector(len(spot), x=0.022 * spot.body.stature * aside * rise(spot.level, 0.42, 0.82) * (1 - spot.of_head))


@slider("shoulders_high", "body", "neck", "Altura dos ombros", "Shoulder height", "caídos/sloping", "erguidos/raised", sides=True)
@with_arms
def shoulders_high(spot):
    return vector(len(spot), z=0.017 * spot.body.stature * rise(spot.at[:, 0], 0.25 * spot.body.shoulder[0], 1.05 * spot.body.shoulder[0])
                  * rise(spot.level, 0.45, 0.85) * (1 - spot.of_head))


def broader(spot, wide, deep, *levels):
    """The trunk broader and deeper by these shares of its size, most at the middle one of three levels."""
    far, share = spot.round_trunk
    share = share * hill(spot.level, *levels)
    return vector(len(spot), wide * spot.at[:, 0] * share, deep * (spot.at[:, 1] - spot.section[1]) * share)


@slider("chest_wide", "body", "trunk", "Largura do peito", "Chest width", "estreito/narrow", "largo/broad", low=-0.85)
@with_arms
def chest_wide(spot):
    return broader(spot, 0.30, 0.06, 0.28, 0.68, 1.04)


@slider("chest_deep", "body", "trunk", "Volume do peito", "Chest depth", "raso/flat", "cheio/full", low=-0.9)
@with_arms
def chest_deep(spot):
    return broader(spot, 0.02, 0.34, 0.26, 0.68, 1.04)


def push(spot, middle, reach, much):
    """One push of the thumb on the body, all three in thousandths of the stature: whole at `middle`, nothing `reach` away."""
    size, out = spot.body.stature / 1000, np.zeros((len(spot), 3))
    middle, reach = np.asarray(middle, float) * (size, 1, 1), np.asarray(reach, float) * size
    some = np.flatnonzero((np.abs(spot.at[:, 1:] - middle[1:]) < reach[1:]).all(axis=1) & (spot.at[:, 0] < middle[0] + reach[0]))
    here = spot.at[some]
    share, other = bump(np.linalg.norm((here - middle) / reach, axis=1)), bump(np.linalg.norm((here * (-1, 1, 1) - middle) / reach, axis=1))
    out[some] = np.stack([(share - other) * much[0] * size, (share + other) * much[1] * size, (share + other) * much[2] * size], axis=1)
    return out


def trunk_at(spot, level, column):
    """How high a level of the trunk lies, and where its front (2) or its back (3) is there."""
    body = spot.body
    return float(line(level, body.rows[:, 0], body.rows[:, column])), body.hip[2] + level * (body.neck[2] - body.hip[2])


@slider("bust_big", "body", "trunk", "Tamanho do busto", "Bust size", "pequeno/small", "grande/large", low=-0.6, sides=True)
@with_arms
def bust_big(spot):
    front, high = trunk_at(spot, 0.64, 2)
    return push(spot, (45, front, high), (68, 92, 68), (5, -32, -3))


@slider("bust_high", "body", "trunk", "Altura do busto", "Bust height", "baixo/low", "alto/high", sides=True)
@with_arms
def bust_high(spot):
    front, high = trunk_at(spot, 0.64, 2)
    return push(spot, (45, front, high), (75, 90, 92), (0, 0, 22))


@slider("back_broad", "body", "trunk", "Largura das costas", "Back width", "estreitas/narrow", "largas/broad")
@with_arms
def back_broad(spot):
    half, middle, deep = spot.section
    share = kept(spot.at[:, 0] / half) * hill(spot.level, 0.30, 0.66, 0.96) * rise((spot.at[:, 1] - middle) / deep, -0.7, 0.5)
    return vector(len(spot), 0.30 * spot.at[:, 0] * share, 0.012 * spot.body.stature * share * rise(spot.at[:, 0] / half, 0.0, 0.7))


@slider("waist_wide", "body", "trunk", "Largura da cintura", "Waist width", "fina/slim", "larga/wide", low=-0.7)
@with_arms
def waist_wide(spot):
    return broader(spot, 0.42, 0.30, -0.04, 0.34, 0.76)


@slider("belly", "body", "trunk", "Barriga", "Belly", "reta/flat", "grande/big", low=-0.25)
@with_arms
def belly(spot):
    front, high = trunk_at(spot, 0.24, 2)
    step = push(spot, (0, front, high), (105, 130, 120), (0, -44, -6))
    share = bump(np.linalg.norm((spot.at - (0, front, high)) / (0.11 * spot.body.stature, 0.12 * spot.body.stature, 0.105 * spot.body.stature), axis=1))
    step[:, 0] += 0.20 * spot.at[:, 0] * share
    return step


@slider("hips_wide", "body", "trunk", "Largura do quadril", "Hip width", "estreito/narrow", "largo/wide", low=-0.65)
@with_arms
def hips_wide(spot):
    return broader(spot, 0.30, 0.12, -0.52, -0.04, 0.38)


@slider("buttocks", "body", "trunk", "Bumbum", "Buttocks", "pequeno/small", "grande/large", low=-0.6, sides=True)
@with_arms
def buttocks(spot):
    back, high = trunk_at(spot, -0.06, 3)
    return push(spot, (52, back, high), (74, 92, 86), (5, 26, 3))


def girth(spot, much, *levels, arm):
    """A limb thicker by this share of its size, round its bone, most at the middle one of three levels."""
    if arm:
        level, off, _, _ = spot.on_arm
        return off * (much * hill(level, *levels) * spot.kept_arm)[:, None]
    off, _ = spot.on_leg
    step = np.zeros((len(spot), 3))
    step[:, :2] = off * (much * hill(spot.leg_level, *levels) * spot.kept_leg)[:, None]
    step[:, 0] *= spot.between_legs
    return step


@slider("upper_arms", "body", "arms", "Grossura dos braços", "Upper arms", "finos/thin", "grossos/thick", low=-0.85, sides=True)
def upper_arms(spot):
    return girth(spot, 0.48, -0.30, 0.45, 1.15, arm=True)


@slider("forearms", "body", "arms", "Grossura do antebraço", "Forearms", "finos/thin", "grossos/thick", low=-0.85, sides=True)
def forearms(spot):
    return girth(spot, 0.44, 0.70, 1.30, 2.02, arm=True)


@slider("wrists", "body", "arms", "Grossura dos punhos", "Wrists", "finos/thin", "grossos/thick")
def wrists(spot):
    return girth(spot, 0.32, 1.40, 1.95, 2.30, arm=True)


@slider("arms_long", "body", "arms", "Comprimento dos braços", "Arm length", "curtos/short", "compridos/long", low=-0.75)
def arms_long(spot):
    body, at, soft = spot.body, spot.at, 0.025 * spot.body.size
    upper = 0.20 * body.upper_long * stretch((at - body.shoulder) @ body.upper, 0.0, body.upper_long, soft)
    fore = 0.20 * body.fore_long * stretch((at - body.elbow) @ body.fore, 0.0, body.fore_long, soft)
    return (upper[:, None] * body.upper + fore[:, None] * body.fore) * spot.arm[:, None]


@slider("arms_open", "body", "arms", "Abertura dos braços", "Arms away", "junto ao corpo/close", "afastados/away", low=-0.75)
def arms_open(spot):
    """The arms turned outwards about the shoulders. As the skeleton keeps the headings it rests with, they stand off by as much in every clip: room for broad hips."""
    off = spot.at - spot.body.shoulder
    return 0.17 * np.stack([-off[:, 2], np.zeros(len(spot)), off[:, 0]], axis=1) * spot.arm[:, None]


@slider("hands_big", "body", "arms", "Tamanho das mãos", "Hand size", "pequenas/small", "grandes/large", low=-0.7, sides=True)
def hands_big(spot):
    return HANDS_BIG * (spot.at - spot.body.wrist) * (rise(spot.on_arm[0], 1.86, 2.12) * spot.arm)[:, None]


@slider("thighs", "body", "legs", "Grossura das coxas", "Thighs", "finas/thin", "grossas/thick", low=-0.65, sides=True)
def thighs(spot):
    return girth(spot, 0.45, -0.22, 0.38, 1.10, arm=False)


@slider("knees", "body", "legs", "Grossura dos joelhos", "Knees", "finos/thin", "grossos/thick", low=-0.65)
def knees(spot):
    return girth(spot, 0.38, 0.55, 1.0, 1.45, arm=False)


@slider("calves", "body", "legs", "Grossura das panturrilhas", "Calves", "finas/thin", "grossas/thick", low=-0.75, sides=True)
def calves(spot):
    return girth(spot, 0.42, 0.90, 1.36, 2.0, arm=False)


@slider("ankles", "body", "legs", "Grossura dos tornozelos", "Ankles", "finos/thin", "grossos/thick", low=-0.75)
def ankles(spot):
    return girth(spot, 0.46, 1.45, 1.95, 2.30, arm=False)


@slider("feet_big", "body", "legs", "Tamanho dos pés", "Foot size", "pequenos/small", "grandes/large", low=-0.8, sides=True)
def feet_big(spot):
    """Longer and broader about the ankle; the sole stays on the floor and the ankle where it is, the instep between them rises."""
    body, z = spot.body, spot.at[:, 2]
    share = rise(z, body.ankle[2] + 0.055 * body.size, body.ankle[2] - 0.015 * body.size)
    step = 0.24 * (spot.at - body.ankle) * share[:, None]
    step[:, 2] = 0.010 * body.size * hill(z, body.floor, (body.floor + body.ankle[2]) / 2, body.ankle[2] + 0.03 * body.size) * rise(spot.at[:, 1], body.ankle[1], body.toe[1])
    return step


# ---- the head: eye distances from the middle between the eyes. x to the side, y to the back, z up; the front of a face lies at about -0.3.

@slider("skull_high", "face", "head", "Altura do crânio", "Skull height", "baixo/low", "alto/high", low=-0.8)
def skull_high(spot):
    return vector(len(spot), z=0.30 * line(spot.z, (0.25, 1.0, spot.known.crown[2] + 0.1), (0, 0.55, 1.0)))


@slider("skull_wide", "face", "head", "Largura do crânio", "Skull width", "estreito/narrow", "largo/wide")
def skull_wide(spot):
    share = rise(spot.z, -0.5, 0.65) * rise(spot.y, -0.35, 0.55) * spot.of_head
    return vector(len(spot), x=0.19 * spot.x * kept(spot.x / (1.08 * spot.known.side)) * share)


@slider("skull_back", "face", "head", "Parte de trás da cabeça", "Back of the head", "reta/flat", "saliente/round", low=-0.85)
def skull_back(spot):
    share = rise(spot.y, 0.7, 2.0) * hill(spot.z - 0.10 * (spot.y - 1), -1.2, 0.35, 2.2)
    return vector(len(spot), y=0.25 * share)


@slider("forehead_high", "face", "head", "Altura da testa", "Forehead height", "baixa/low", "alta/high", low=-0.9)
def forehead_high(spot):
    """The edge of the hair goes up or down, the crown and the brows stay."""
    return vector(len(spot), z=0.26 * hill(spot.z, 0.26, 0.95, 1.66) * rise(spot.y, 1.0, 0.3))


@slider("forehead_out", "face", "head", "Testa para frente", "Forehead forward", "recuada/back", "saliente/forward")
def forehead_out(spot):
    return vector(len(spot), y=-0.20 * hill(spot.z, 0.15, 0.68, 1.35) * rise(spot.x, 1.0, 0.1) * rise(spot.y, 0.9, 0.1))


@slider("forehead_wide", "face", "head", "Largura da testa", "Forehead width", "estreita/narrow", "larga/wide", low=-0.85)
def forehead_wide(spot):
    share = hill(spot.z, 0.10, 0.70, 1.45) * rise(spot.y, 1.25, 0.35)
    return vector(len(spot), x=0.14 * line(spot.x, (0, 0.35, 0.95, 1.4), (0, 0.22, 1.0, 1.0)) * share)


@slider("temples", "face", "head", "Têmporas", "Temples", "fundas/hollow", "cheias/full")
def temples(spot):
    return stroke(spot, (spot.known.side - 0.06, 0.32, 0.36), (0.54, 0.78, 0.66), (0.16, -0.04, 0))


@slider("face_wide", "face", "face", "Largura do rosto", "Face width", "estreito/narrow", "largo/wide", low=-0.75)
def face_wide(spot):
    """The outline from the temples to the jaw; nose and mouth hardly."""
    share = hill(spot.z, spot.known.foot[2] - 0.40, -0.45, 1.05) * rise(spot.y, 2.0, 0.35)
    return vector(len(spot), x=0.20 * line(spot.x, (0, 0.35, 0.95, 1.5), (0, 0.18, 1.0, 1.0)) * share)


@slider("face_long", "face", "face", "Comprimento do rosto", "Face length", "curto/short", "comprido/long", low=-0.9)
def face_long(spot):
    chin, foot = spot.known.chin, spot.known.foot
    down = line(spot.z, (foot[2] - 0.90, foot[2] - 0.08, chin[2], -0.08), (0, 1.0, 1.0, 0))
    return vector(len(spot), z=-0.26 * down * rise(spot.y - 0.35 * np.clip(chin[2] - spot.z, 0, 1), 1.25, 0.25))


@slider("face_round", "face", "face", "Curva do rosto", "Face curve", "chato/flat", "arredondado/round")
def face_round(spot):
    """Seen from above: the middle of a round face lies further in front, its sides further back."""
    share = hill(spot.z, spot.known.foot[2] - 0.45, -0.60, 0.85) * rise(spot.y, 1.15, 0.35)
    return vector(len(spot), y=-0.12 * line(spot.x, (0, 0.32, 0.82, 1.25), (1.0, 0.62, -0.62, 0)) * share)


@slider("cheekbones_out", "face", "face", "Maçãs do rosto", "Cheekbones", "suaves/soft", "marcadas/marked", low=-0.75, sides=True)
def cheekbones_out(spot):
    return stroke(spot, (0.74, 0.02, -0.32), (0.52, 0.68, 0.47), (0.12, -0.12, 0.02))


@slider("cheekbones_high", "face", "face", "Altura das maçãs", "Cheekbone height", "baixas/low", "altas/high")
def cheekbones_high(spot):
    """What stands out there goes up, and some of its fullness with it: from the middle of the cheek to beside the lower lid."""
    return (stroke(spot, (0.82, 0.08, -0.48), (0.52, 0.75, 0.56), (0.01, 0, 0.11)) + stroke(spot, (0.82, 0.05, -0.27), (0.48, 0.66, 0.44), (0.045, -0.045, 0))
            - stroke(spot, (0.76, 0.05, -0.80), (0.50, 0.66, 0.48), (0.055, -0.045, 0)))


@slider("cheeks_full", "face", "face", "Bochechas", "Cheeks", "magras/hollow", "cheias/full", sides=True)
def cheeks_full(spot):
    return stroke(spot, (0.66, 0.02, spot.known.mouth + 0.16), (0.56, 0.72, 0.56), (0.15, -0.14, -0.04))


@slider("jaw_wide", "face", "jaw", "Largura do maxilar", "Jaw width", "estreito/narrow", "largo/wide", low=-0.9)
def jaw_wide(spot):
    foot, jaw = spot.known.foot, spot.known.jaw
    share = line(spot.z, (foot[2] - 0.65, foot[2], jaw[2], jaw[2] + 0.75), (0, 1.0, 1.0, 0)) * rise(spot.y, jaw[1] + 0.85, jaw[1] - 0.15)
    return vector(len(spot), x=0.19 * line(spot.x, (0, 0.30, jaw[0] - 0.05, jaw[0] + 0.5), (0, 0.18, 1.0, 1.0)) * share)


@slider("jaw_corner", "face", "jaw", "Ângulo do maxilar", "Jaw corner", "suave/soft", "marcado/marked", low=-0.7, sides=True)
def jaw_corner(spot):
    jaw = spot.known.jaw
    return stroke(spot, (jaw[0], jaw[1] - 0.05, jaw[2] - 0.08), (0.46, 0.58, 0.50), (0.12, 0.01, -0.10))


@slider("chin_wide", "face", "jaw", "Largura do queixo", "Chin width", "fino/pointed", "largo/broad", low=-0.75)
def chin_wide(spot):
    chin, foot, mouth = spot.known.chin, spot.known.foot, spot.known.mouth
    share = line(spot.z, (foot[2] - 0.65, foot[2], chin[2] + 0.03, mouth + 0.06), (0, 1.0, 1.0, 0)) * rise(spot.y, 0.85, 0.05)
    return vector(len(spot), x=0.14 * hill(spot.x, 0.0, 0.38, 1.08) * share)


@slider("chin_long", "face", "jaw", "Altura do queixo", "Chin height", "curto/short", "comprido/long")
def chin_long(spot):
    chin, foot, mouth = spot.known.chin, spot.known.foot, spot.known.mouth
    down = line(spot.z, (foot[2] - 0.80, foot[2] - 0.05, chin[2], mouth - 0.10, mouth + 0.22), (0, 1.0, 1.0, 0.26, 0))
    return vector(len(spot), z=-0.15 * down * rise(spot.y, 0.95, 0.0) * rise(spot.x, 1.1, 0.15))


@slider("chin_out", "face", "jaw", "Queixo para frente", "Chin forward", "recuado/back", "saliente/forward")
def chin_out(spot):
    chin, foot, mouth = spot.known.chin, spot.known.foot, spot.known.mouth
    share = line(spot.z, (foot[2] - 0.60, foot[2] - 0.02, chin[2] + 0.02, mouth - 0.05), (0, 0.85, 1.0, 0)) * rise(spot.x, 0.80, 0.08) * rise(spot.y, 0.85, 0.05)
    return vector(len(spot), y=-0.19 * share)


@slider("under_chin", "face", "jaw", "Papada", "Under the chin", "firme/firm", "cheia/full", low=-0.4)
def under_chin(spot):
    foot = spot.known.foot
    return stroke(spot, (0, foot[1] + 0.64, foot[2] - 0.03), (0.86, 0.66, 0.64), (0, -0.07, -0.26))


def on_ball(spot, much):
    """Up by `much` as a lid goes: along the ball of the eye, not through it."""
    off = spot.off_ball
    far = np.clip(np.linalg.norm(off, axis=1), 0.8 * spot.known.radius, None)
    turned = -off * (off[:, 2] / far ** 2)[:, None]
    turned[:, 2] += 1
    return turned * np.asarray(much)[:, None]


@slider("eyes_big", "face", "eyes", "Tamanho dos olhos", "Eye size", "pequenos/small", "grandes/large", sides=True)
def eyes_big(spot):
    """The globe with its lids, about a place a little nearer to the nose (between two large eyes there must be room for it) and near its front, so that it does not bulge."""
    known_ = spot.known
    centre = known_.ball - (0.10, 0.62 * known_.radius, 0)
    return 0.27 * (spot.local - centre) * (1.0 if spot.kind == "eye" else spot.round_eye(2.3)[:, None])


@slider("eyes_wide", "face", "eyes", "Largura dos olhos", "Eye width", "estreitos/narrow", "largos/wide", sides=True)
def eyes_wide(spot):
    """The globe larger, so that it fills the longer opening, and the lids slid back to where they were above and below."""
    step = 0.5 * eyes_big(spot)
    if spot.kind == "eye":
        return step
    return step - on_ball(spot, 0.5 * 0.27 * spot.off_ball[:, 2] * spot.round_eye(2.0) * rise(spot.y, 0.4, 0.1))


@slider("eyes_high", "face", "eyes", "Abertura dos olhos", "Eye opening", "semicerrados/narrowed", "bem abertos/wide open", low=-0.9, sides=True)
def eyes_high(spot):
    if spot.kind == "eye":
        return np.zeros((len(spot), 3))
    off = spot.off_ball
    much = 0.080 * line(off[:, 2], (-0.42, -0.14, -0.05, 0.11, 0.42), (0, -0.40, 0, 1.0, 0)) * rise(np.abs(off[:, 0]), 0.50, 0.12) * rise(spot.y, 0.35, 0.05)
    return on_ball(spot, much)


@slider("eyes_apart", "face", "eyes", "Distância entre os olhos", "Eye spacing", "juntos/close", "afastados/apart", low=-0.65)
def eyes_apart(spot):
    share = 1.0 if spot.kind == "eye" else line(spot.x, (0, 0.20, 0.85, 1.35), (0, 1.0, 1.0, 0)) * hill(spot.z, -0.75, 0.05, 0.95) * rise(spot.y, 0.95, 0.45)
    if spot.kind != "eye":
        share = share + spot.of_eye * (1 - share)
    return vector(len(spot), x=0.10 * share)


@slider("eyes_up", "face", "eyes", "Altura dos olhos", "Eye height", "baixos/low", "altos/high", sides=True)
def eyes_up(spot):
    if spot.kind == "eye":
        return vector(len(spot), z=0.12)
    share = line(spot.z, (-0.62, -0.16, 0.16, 0.85), (0, 1.0, 1.0, 0)) * rise(spot.x, 1.25, 0.80) * rise(spot.y, 0.95, 0.45) * (0.45 + 0.55 * rise(spot.x, 0.02, 0.22))
    return vector(len(spot), z=0.12 * (share + spot.of_eye * (1 - share)))


@slider("eyes_tilt", "face", "eyes", "Inclinação dos olhos", "Eye tilt", "caídos/drooping", "puxados/slanted", sides=True)
def eyes_tilt(spot):
    """The lids turn about the globe, which stays."""
    if spot.kind == "eye":
        return np.zeros((len(spot), 3))
    off, share = spot.off_ball, spot.round_eye(2.1) * rise(spot.y, 0.6, 0.2)
    return 0.28 * np.stack([-off[:, 2] * share, np.zeros(len(spot)), off[:, 0] * share], axis=1)


@slider("eyes_deep", "face", "eyes", "Profundidade dos olhos", "Eye depth", "saltados/bulging", "fundos/deep set")
def eyes_deep(spot):
    share = 1.0 if spot.kind == "eye" else spot.round_eye(2.2)
    return vector(len(spot), y=0.10 * share)


def of_brows(spot, over=0.0):
    """The strip of the forehead that carries the brows: from a little over the lids up. The skin between lid and brow is short, so what it gives is spread evenly over it."""
    return even(spot.off_lids - 0.35 * rise(spot.off_ball[:, 2], 0.05, -0.1), 0.56, 1.28) * rise(spot.z, 1.05 + over, 0.42) * rise(spot.z, -0.02, 0.16) * rise(spot.y, 0.9, 0.2)


@slider("brows_up", "face", "brows", "Altura das sobrancelhas", "Brow height", "baixas/low", "altas/high", low=-0.65, sides=True)
def brows_up(spot):
    if spot.kind == "eye":
        return np.zeros((len(spot), 3))
    return vector(len(spot), z=0.12 * of_brows(spot))


@slider("brows_tilt", "face", "brows", "Inclinação das sobrancelhas", "Brow tilt", "caídas/drooping", "erguidas/rising", low=-0.9, sides=True)
def brows_tilt(spot):
    if spot.kind == "eye":
        return np.zeros((len(spot), 3))
    return vector(len(spot), z=0.085 * of_brows(spot) * line(spot.x, (0.08, 0.50, 0.90, 1.25), (-0.9, 0, 1.0, 0.6)))


@slider("brows_apart", "face", "brows", "Distância entre as sobrancelhas", "Brow spacing", "juntas/close", "afastadas/apart", low=-0.8)
def brows_apart(spot):
    if spot.kind == "eye":
        return np.zeros((len(spot), 3))
    return vector(len(spot), x=0.12 * of_brows(spot) * line(spot.x, (0, 0.18, 0.40, 0.95), (0, 1.0, 0.9, 0)))


@slider("brow_bone", "face", "brows", "Osso da sobrancelha", "Brow bone", "suave/soft", "marcado/marked", low=-0.8)
@with_eyes_whole
def brow_bone(spot):
    return vector(len(spot), y=-0.15 * hill(spot.z, 0.0, 0.26, 0.72) * rise(spot.x, 1.05, 0.55) * rise(spot.y, 0.7, 0.1))


def of_nose(spot, wide=1.0, beyond=2.3):
    """How much a place belongs to the nose, seen from the front: up to the wings and a little beyond (`beyond` times as far out there is nothing of it any more), from the root to the upper lip."""
    known_ = spot.known
    half = known_.wing[0] * line(spot.z, (known_.tip[2], -0.10), (1.0, 0.72))
    return rise(spot.x / (half * wide), beyond, 1.0) * rise(spot.y, 0.35, 0.05)


@slider("nose_long", "face", "nose", "Comprimento do nariz", "Nose length", "curto/short", "comprido/long", low=-0.75)
def nose_long(spot):
    """The tip goes down and takes the mouth a little way along, or there would be no room under it. Seen from the front its share ends close beside the wings:
    the lids stay where they are, and a cheek that went along would be pushed into a fold under them, as when somebody sneers."""
    tip, under, mouth, chin = spot.known.tip, spot.known.under, spot.known.mouth, spot.known.chin
    nose = line(spot.z, (mouth + 0.10, under, under + 0.07, tip[2], 0.08), (0, 0.45, 0.85, 1.0, 0)) * of_nose(spot, 1.0, 1.65) * (1 - spot.round_eye(2.6))
    below = line(spot.z, (chin[2], mouth, under, tip[2] + 0.10), (0, 0.62, 0.60, 0)) * rise(spot.x, 0.95, 0.25) * rise(spot.y, 0.9, 0.2)
    return vector(len(spot), z=-0.21 * (below + nose * (1 - below)))


@slider("nose_wide", "face", "nose", "Largura do nariz", "Nose width", "estreito/narrow", "largo/wide", low=-0.7)
def nose_wide(spot):
    tip, under = spot.known.tip, spot.known.under
    return vector(len(spot), x=0.42 * spot.x * of_nose(spot) * line(spot.z, (under - 0.16, under + 0.03, tip[2] + 0.10, 0.02, 0.32), (0, 1.0, 1.0, 0.15, 0)))


@slider("nose_wings", "face", "nose", "Asas do nariz", "Nose wings", "coladas/tight", "abertas/flared", sides=True)
def nose_wings(spot):
    """All of the nose is made wider at that height, but for its tip; and the groove beside the wing gets deeper with it, or a tight wing would be a sharp fold."""
    tip, wing = spot.known.tip, spot.known.wing
    here = hill(spot.z, wing[2] - 0.20, wing[2] - 0.01, wing[2] + 0.19) * rise(spot.y, tip[1] + 0.05, wing[1] - 0.03)
    return vector(len(spot), x=0.33 * spot.x * of_nose(spot, 1.05, 2.0) * here) + stroke(spot, wing + (0.045, 0.05, 0.02), (0.14, 0.17, 0.18), (0, 0.048, 0))


@slider("nose_root", "face", "nose", "Raiz do nariz", "Nose root", "funda/deep", "alta/high", low=-0.8)
def nose_root(spot):
    return vector(len(spot), y=-0.15 * hill(spot.z, -0.38, -0.03, 0.34) * bump(spot.x / 0.30) * rise(spot.y, 0.5, 0.0))


@slider("nose_bridge", "face", "nose", "Curva do nariz", "Nose bridge", "côncava/scooped", "com osso/humped", low=-0.8)
def nose_bridge(spot):
    tip = spot.known.tip
    return vector(len(spot), y=-0.12 * hill(spot.z, tip[2] + 0.06, 0.52 * tip[2], 0.02) * bump(spot.x / 0.26) * rise(spot.y, 0.5, 0.0))


@slider("nose_bridge_wide", "face", "nose", "Largura do dorso", "Bridge width", "fino/thin", "largo/wide", low=-0.75)
def nose_bridge_wide(spot):
    tip = spot.known.tip
    return vector(len(spot), x=0.07 * hill(spot.x, 0.0, 0.14, 0.38) * hill(spot.z, tip[2] - 0.02, 0.45 * tip[2], 0.12) * rise(spot.y, 0.35, 0.0))


@slider("nose_tip_big", "face", "nose", "Tamanho da ponta", "Nose tip size", "pequena/small", "grande/large")
def nose_tip_big(spot):
    tip = spot.known.tip
    off = spot.local - (0, tip[1] + 0.13, tip[2])
    return 0.42 * off * bump(np.linalg.norm(off / (0.38, 0.42, 0.32), axis=1))[:, None]


@slider("nose_tip_up", "face", "nose", "Ponta do nariz", "Nose tip", "caída/drooping", "arrebitada/turned up")
def nose_tip_up(spot):
    """It turns about the place where the nose stands on the lip."""
    tip, wing = spot.known.tip, spot.known.wing
    y, z = spot.y - (wing[1] + 0.06), spot.z - wing[2]
    share = of_nose(spot, 0.95) * rise(spot.z, 0.35 * tip[2], tip[2] + 0.02) * rise(spot.z, spot.known.under - 0.10, spot.known.under + 0.02) * rise(y, 0.02, -0.16)
    return vector(len(spot), y=0.45 * z * share, z=-0.45 * y * share)


@slider("nose_out", "face", "nose", "Projeção do nariz", "Nose projection", "achatado/flat", "saliente/long", low=-0.75)
def nose_out(spot):
    tip, wing, under = spot.known.tip, spot.known.wing, spot.known.under
    out = rise(spot.y, wing[1] + 0.20, tip[1] - 0.04)
    return vector(len(spot), y=-0.22 * (0.30 + 0.70 * out) * of_nose(spot) * line(spot.z, (under - 0.10, under + 0.03, tip[2], -0.05), (0, 0.9, 1.0, 0)))


@slider("nostrils", "face", "nose", "Narinas", "Nostrils", "pequenas/small", "grandes/large")
def nostrils(spot):
    """The lower edge of the wings goes up and out, so that one sees more of the hole."""
    wing, tip, under = spot.known.wing, spot.known.tip, spot.known.under
    return stroke(spot, (0.72 * wing[0], (wing[1] + tip[1]) / 2, under + 0.045), (0.16, 0.25, 0.13), (0.038, 0.0, 0.043))


def of_mouth(spot, wide=1.0):
    """The lips and what lies behind them, seen from the front."""
    return rise(spot.x / spot.known.corner[0], 2.4 * wide, 1.05) * rise(spot.y, 1.0, 0.3)


@slider("mouth_wide", "face", "mouth", "Largura da boca", "Mouth width", "pequena/small", "larga/wide", low=-0.85)
def mouth_wide(spot):
    over = spot.over_mouth
    return vector(len(spot), x=0.28 * spot.x * of_mouth(spot) * line(over, (-0.55, -0.16, 0.10, 0.30), (0, 1.0, 1.0, 0)))


@slider("mouth_up", "face", "mouth", "Altura da boca", "Mouth height", "baixa/low", "alta/high")
def mouth_up(spot):
    known_ = spot.known
    up = line(spot.z, (known_.chin[2] - 0.05, known_.mouth - 0.12, known_.mouth + 0.06, known_.tip[2] + 0.06), (0, 1.0, 1.0, 0))
    return vector(len(spot), z=0.10 * up * rise(spot.x / known_.corner[0], 3.0, 1.0) * rise(spot.y, 1.0, 0.4))


@slider("mouth_out", "face", "mouth", "Boca para frente", "Mouth forward", "recuada/back", "saliente/forward", low=-0.85)
def mouth_out(spot):
    known_ = spot.known
    share = line(spot.z, (known_.chin[2] + 0.02, known_.mouth - 0.13, known_.mouth + 0.08, known_.under + 0.04), (0, 1.0, 1.0, 0.25))
    return vector(len(spot), y=-0.13 * share * rise(spot.z, known_.tip[2] + 0.05, known_.under) * rise(spot.x / known_.corner[0], 2.2, 0.2) * rise(spot.y, 0.95, 0.3))


def lip(spot, high, up, out):
    """A lip fuller by moving its outer edge, `high` over the line where the lips meet, which stays."""
    over = spot.over_mouth * np.sign(high)
    high = abs(high)
    share = line(over, (-0.01, high, high + 0.26), (0, 1.0, 0)) * rise(spot.x / spot.known.corner[0], 1.30, 0.35) * spot.of_lips
    full = line(over, (-0.10, 0.45 * high, high + 0.16), (0, 1.0, 0)) * rise(spot.x / spot.known.corner[0], 1.25, 0.25) * spot.of_lips
    return vector(len(spot), y=out * full, z=up * share)


@slider("lip_upper", "face", "mouth", "Lábio superior", "Upper lip", "fino/thin", "cheio/full", low=-0.85)
def lip_upper(spot):
    return lip(spot, 0.09, 0.056, -0.06)


@slider("lip_lower", "face", "mouth", "Lábio inferior", "Lower lip", "fino/thin", "cheio/full", low=-0.85)
def lip_lower(spot):
    return lip(spot, -0.15, -0.074, -0.068)


@slider("mouth_corners", "face", "mouth", "Cantos da boca", "Mouth corners", "para baixo/down", "para cima/up", sides=True)
def mouth_corners(spot):
    corner = spot.known.corner
    share = rise(spot.x / corner[0], 0.15, 1.0) * rise(spot.x / corner[0], 2.0, 1.1) * line(spot.over_mouth, (-0.45, -0.03, 0.03, 0.36), (0, 1.0, 1.0, 0)) * rise(spot.y, 0.9, 0.2)
    return vector(len(spot), z=0.085 * share)


@slider("mouth_bow", "face", "mouth", "Arco do lábio", "Lip bow", "suave/soft", "desenhado/drawn")
def mouth_bow(spot):
    """The two peaks of the upper lip and the dip between them."""
    share = line(spot.over_mouth, (0.0, 0.08, 0.28), (0, 1.0, 0)) * spot.of_lips
    return vector(len(spot), z=0.040 * share * line(spot.x / spot.known.corner[0], (0, 0.30, 0.85), (-0.75, 1.0, 0)))


def of_ear(spot):
    """How much a place belongs to an ear: beside the head, near it."""
    known_ = spot.known
    off = (spot.local[:, 1:] - known_.ear[1:]) / (known_.ear_half + 0.02)
    return rise(np.linalg.norm(off, axis=1), 2.0, 1.15) * rise(spot.x, known_.side - 0.20, known_.side + 0.12)


@slider("ears_big", "face", "ears", "Tamanho das orelhas", "Ear size", "pequenas/small", "grandes/large", low=-0.7, sides=True)
def ears_big(spot):
    known_ = spot.known
    root = np.array([known_.side - 0.02, known_.ear[1] - 0.4 * known_.ear_half[0], known_.ear[2]])
    return 0.36 * (spot.local - root) * of_ear(spot)[:, None]


@slider("ears_out", "face", "ears", "Orelhas de abano", "Ears standing off", "coladas/flat", "abertas/standing off", low=-0.35, sides=True)
def ears_out(spot):
    """They turn about their front edge."""
    known_ = spot.known
    along = np.clip(spot.y - (known_.ear[1] - known_.ear_half[0]), 0, 1.0)
    return vector(len(spot), x=0.50 * along * of_ear(spot), y=-0.13 * along * of_ear(spot))


@slider("ears_up", "face", "ears", "Altura das orelhas", "Ear height", "baixas/low", "altas/high", sides=True)
def ears_up(spot):
    known_ = spot.known
    off = (spot.local[:, 1:] - known_.ear[1:]) / (known_.ear_half + 0.02)
    return vector(len(spot), z=0.18 * rise(np.linalg.norm(off, axis=1), 2.4, 1.1) * rise(spot.x, known_.side - 0.35, known_.side))


# ---- two that change many places at once: weight and muscle

# Where weight goes on a trunk: how far its side, its front and its back go out at each level, on a man and on a woman (thousandths of the stature). Drawn by eye, in steps of five:
# a man gets a barrel, widest at the belly, while his hips give least; a woman keeps her waist, and hips and thighs give with the belly.
STOUT_MAN = ((-0.55, 0, 0, 0), (-0.30, 10, 10, 15), (-0.10, 25, 40, 30), (0.05, 45, 75, 45), (0.20, 60, 85, 50), (0.36, 65, 75, 40), (0.52, 50, 50, 30), (0.68, 25, 35, 20), (0.84, 10, 20, 15), (1.05, 0, 0, 0))
STOUT_WOMAN = ((-0.55, 0, 0, 0), (-0.30, 15, 15, 20), (-0.10, 30, 30, 30), (0.05, 40, 55, 30), (0.20, 45, 60, 30), (0.36, 45, 50, 30), (0.52, 35, 35, 30), (0.68, 20, 30, 25), (0.84, 10, 10, 15), (1.05, 0, 0, 0))


def between(man, woman, body):
    return np.asarray(man, float) + body.woman * (np.asarray(woman, float) - np.asarray(man, float))


@with_arms
def stout(spot):
    """The trunk by those tables, the arms going with their shoulders; and the legs stand a little further apart, for thick ones need the room."""
    body, size = spot.body, spot.body.stature / 1000
    rows = between(STOUT_MAN, STOUT_WOMAN, body)
    half, middle, deep = spot.section
    side, front, back = (line(spot.level, rows[:, 0], rows[:, column]) for column in (1, 2, 3))
    y, share = (spot.at[:, 1] - middle) / deep, spot.round_trunk[1] * size
    apart = float(between(13, 6, body)) * size * rise(spot.level, 0.12, -0.14) * spot.between_legs
    nape, high = trunk_at(spot, 1.0, 3)
    roll = push(spot, (0, nape, high + 22 * size), (62, 60, 52), (0, float(between(13, 5, body)), 0))
    return roll + vector(len(spot), side * spot.at[:, 0] / half * share + apart, y * (front + rise(y, -0.5, 0.5) * (back - front)) * share)


def strong(spot):
    """The thighs, below the hips: muscle makes no hips broader."""
    return girth(spot, 0.24, 0.12, 0.52, 1.08, arm=False)


def together(shares, rule):
    """The field of a slider that is made of a rule of its own and of others, so much of each: one number, or one for a man and one for a woman."""
    own = field_of(rule, "body")
    def field(points, marks, kind=None):
        body = getattr(known(marks), "body", None)
        if body is None:
            return np.zeros((len(points), 3))
        return own(points, marks, kind) + sum(float(between(much, much, body) if np.isscalar(much) else between(*much, body)) * SLIDERS[name].field(points, marks, kind) for name, much in shares.items())
    return field


def least_weight(body):
    """How thin the weight slider may make this one: down to a lean trunk as we draw one, waist and belly together 75 thousandths of the stature. Who is stout has far to go there, who is lean not."""
    size, rows = 1000 / body.stature, between(STOUT_MAN, STOUT_WOMAN, body)
    now = (line(0.36, *body.rows[:, :2].T) - line(0.20, body.rows[:, 0], body.rows[:, 2])) * size
    return -float(np.clip((now - 75) / (rows[5, 1] + rows[4, 2]), 0.25, 1.0))


for _name, _pt, _en, _ends, _shares, _rule, _low, _least in (
        ("weight", "Peso", "Weight", {"pt": ("magro", "gordo"), "en": ("thin", "heavy")}, WEIGHT, stout, -0.3, least_weight),
        ("muscle", "Músculos", "Muscle", {"pt": ("fraco", "forte"), "en": ("weak", "strong")}, MUSCLE, strong, -0.6, None)):
    SLIDERS[_name] = Slider(_name, "whole", {"pt": _pt, "en": _en}, _low, 1.0, together(_shares, _rule), False, _ends, "body", least=_least)


# The ends of the sliders of the head and the face: (least, most). Chosen BY EYE in December 2026 on our two standard heads (`tools/toon_heads.py`): each slider was drawn at the ends it had
# before, on the woman and on the man, and where one of the two was no longer a face one likes to look at, the end was taken back for both; no measure of another program or character is in it.
# Drawn anew by `tools/toon_face_sheets.py`; what must not break there is looked after by `tests/test_editor_ends.py`. The word behind each says what one saw go wrong past it.
ENDS = {
    "head_big": (-0.45, 0.55),            # a pin on broad shoulders; a mask that is worn
    "skull_high": (-0.70, 0.75), "skull_wide": (-0.60, 0.60),            # the head pinched over the ears; a mushroom
    "skull_back": (-0.70, 1.00), "forehead_high": (-0.80, 0.70), "forehead_out": (-0.80, 0.70), "forehead_wide": (-0.70, 0.60), "temples": (-0.70, 0.80),
    "face_wide": (-0.50, 0.60),            # a dent beside the eye; the head broader than high
    "face_long": (-0.55, 0.60),            # the chin gone; mouth and nose drawn out
    "face_round": (-0.80, 0.70), "cheekbones_out": (-0.70, 0.60), "cheekbones_high": (-0.80, 0.65), "cheeks_full": (-0.70, 0.75),            # knobs under the eyes; hollows of somebody ill
    "jaw_wide": (-0.65, 0.60), "jaw_corner": (-0.70, 0.70), "chin_wide": (-0.65, 0.80), "chin_long": (-0.80, 0.85),            # a wedge; jowls that stand off
    "chin_out": (-0.70, 0.65), "under_chin": (-0.40, 0.60),            # no chin; a hook; a sack
    "eyes_big": (-0.75, 0.70), "eyes_wide": (-0.90, 0.90),            # buttons; no room left for the brows
    "eyes_high": (-0.75, 0.55),            # a crumpled lid on the man; white all round the iris, a fright
    "eyes_apart": (-0.50, 0.60), "eyes_up": (-0.75, 0.75), "eyes_tilt": (-0.70, 0.75), "eyes_deep": (-0.80, 0.90),            # the nose pinched between them; a fish
    "brows_up": (-0.45, 0.60), "brows_tilt": (-0.75, 0.55), "brows_apart": (-0.70, 0.70),            # the brow on the lid; furious at rest
    "brow_bone": (-0.35, 0.80),            # the brow of the woman sinks into the skin
    "nose_long": (-0.35, 0.50), "nose_wide": (-0.60, 0.75), "nose_wings": (-0.70, 0.80),            # a snout with a fold; the lip gone; a blade
    "nose_root": (-0.60, 0.45), "nose_bridge": (-0.70, 0.50), "nose_bridge_wide": (-0.75, 0.90),            # a lump between the eyes, a knot on the bridge
    "nose_tip_big": (-0.80, 0.80), "nose_tip_up": (-0.50, 0.45), "nose_out": (-0.45, 0.45), "nostrils": (-0.80, 1.00),            # a hook, a ball; no nose at all, a spike
    "mouth_wide": (-0.50, 0.80), "mouth_up": (-0.80, 0.70), "mouth_out": (-0.60, 0.70), "lip_upper": (-0.35, 0.85), "lip_lower": (-0.45, 0.80),            # a button; a duck
    "mouth_corners": (-0.55, 0.60), "mouth_bow": (-0.80, 0.90),            # weeping, or grinning like a mask
    "ears_big": (-0.70, 1.00), "ears_out": (-0.35, 0.70), "ears_up": (-0.70, 0.70)}
# Two that at their ends together are more than a face bears, though each alone is fine there: (slider, slider), both towards their high ends. Together they get no further than `TOGETHER` ends of
# one; up to one end in all nothing is held back.
BRAKES = (("cheeks_full", "jaw_wide"), ("ears_big", "ears_out"))
TOGETHER = 1.30
for _name, (_low, _high) in ENDS.items():
    for _one in (_name, f"{_name}_left", f"{_name}_right"):
        if _one in SLIDERS:
            SLIDERS[_one].low, SLIDERS[_one].high = _low, _high


def ends(name, marks):
    """The least and the most a slider goes to on this person."""
    one, body = SLIDERS[name], getattr(known(marks), "body", None)
    return one.least(body) if one.least and body is not None else one.low, one.high


# ---- where the sliders are held back

def braked(values):
    """The same values, the pairs of `BRAKES` held back by as much as both go further than one end in all: slowly, so that nothing jumps under the hand."""
    out = values
    for pair in BRAKES:
        much = sum(max(out.get(name, 0.0), 0.0) / SLIDERS[name].high for name in pair)
        if much > 1 and min(out.get(name, 0.0) for name in pair) > 0:
            room = TOGETHER - 1
            share = (1 + room * (1 - np.exp(-(much - 1) / room))) / much
            out = {**out, **{name: float(out[name] * share) for name in pair}}
    return out


# What a piece of skin keeps at least of its size, seen from where it looked before: below the first number the sliders that squeeze it are held back, with all their might at the second.
# Nothing is left at 0: there it turns over. `FREE` is what a lid keeps from its globe at least, if it kept that much before (a share of the radius).
TIGHT, SHUT, FREE = 0.20, 0.04, 0.012


def globes(marks, values):
    """Both eyes under the sliders: [(middle at rest, radius at rest, middle now, radius now)], metres."""
    known_ = known(marks)
    if not hasattr(known_, "ball"):
        return []
    kept_ = marks.__dict__.setdefault("_globes", {})
    middles = [known_.ball * (side, 1, 1) * marks.unit + marks.middle for side in (1, -1)]
    radius = known_.radius * marks.unit
    places = np.concatenate([[middle, middle - (0, radius, 0), middle + (0, radius, 0)] for middle in middles])
    goes, grows = np.zeros((2, 3)), np.zeros(2)
    for name, value in values.items():
        if value and name in SLIDERS:
            if name not in kept_:
                found = SLIDERS[name].field(places, marks, "eye").reshape(2, 3, 3)
                kept_[name] = found[:, 0], (found[:, 2, 1] - found[:, 1, 1]) / 2
            goes, grows = goes + value * kept_[name][0], grows + value * kept_[name][1]
    return [(middle, radius, middle + slide, max(radius + more, 0.2 * radius)) for middle, slide, more in zip(middles, goes, grows)]


def off_globes(rest, points, marks, values):
    """The points that were at `rest`, none of them deeper in an eye than it was: what lay outside of it stays outside, by a hair's breadth. (The same array where nothing is to be done.)"""
    out = points
    for middle, radius, now, large in globes(marks, values):
        near = np.flatnonzero((np.abs(rest - middle) < 1.7 * radius).all(axis=1))
        if not len(near):
            continue
        before, off = np.linalg.norm(rest[near] - middle, axis=1) / radius, out[near] - now
        far = np.linalg.norm(off, axis=1)
        least = np.minimum(before, 1 + FREE) * large
        sunk = (far < least - 1e-7) & (far > 0.05 * radius)
        if sunk.any():
            out = out.copy() if out is points else out
            out[near[sunk]] = now + off[sunk] * (least[sunk] / far[sunk])[:, None]
    return out


class Held:
    """Sliders that together would turn skin over are held back, those that squeeze it most the most, and each only as far as is needed: so all their ends may lie far out, and still any number of
    them may stand there. What comes out is values again, for skin, clothes, joints and expressions alike, and for the file as for the screen. Nothing jumps: they are held back more and more
    the tighter it gets.

    It is told on some thousand places of the figure, close together in the face, each with two short ways along the skin: what the fields do to these is what they do to any triangle there.
    `whole` is a figure at rest: `points`, `triangles` and `spans`, [(piece, its points, its triangles), ...] with the `part` of each piece."""
    LOOKED_AT = ("skin", "mouth", "top", "bottom", "hair")
    WAY = 0.0008

    def __init__(self, whole, marks):
        self.marks, self.known = marks, {}
        points = np.asarray(whole.points, float)
        net = np.concatenate([np.zeros((0, 3), int)] + [whole.triangles[mine] for piece, _, mine in whole.spans if piece.part in self.LOOKED_AT]).astype(int)
        # Each place once, with the way it looks.
        used, net = np.unique(net, return_inverse=True)
        _, first, number = np.unique(np.round(points[used] * 1e5).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42]), return_index=True, return_inverse=True)
        at, net = points[used[first]], number.ravel()[net.reshape(-1, 3)]
        across = np.cross(at[net[:, 1]] - at[net[:, 0]], at[net[:, 2]] - at[net[:, 0]])
        looks = np.stack([np.bincount(net.ravel(), np.repeat(across[:, axis], 3), len(at)) for axis in range(3)], axis=1)
        size = np.linalg.norm(looks, axis=1)
        at, looks = at[size > 1e-12], looks[size > 1e-12] / size[size > 1e-12][:, None]
        # One place for each cell of a grid, and one more for each way skin looks there: 4 mm in a face and at an ear, 10 on the rest of a head, 25 on a body.
        spot = Spot(at, marks, "any")
        face = (spot.z > spot.known.foot[2] - 0.4) & (spot.z < 1.1) & ((spot.y < 0.6) | (spot.x > spot.known.side - 0.1)) & (spot.y < 1.7)
        cell = np.where(face, 0.065, np.where(spot.z > spot.known.foot[2] - 0.5, 0.16, 0.40)) * marks.unit
        keys = np.c_[np.floor(at / cell[:, None]), np.round(cell * 1e6), np.round(0.9 * looks)].astype(np.int64)
        some = np.unique(keys, axis=0, return_index=True)[1]
        self.at, self.look = at[some], looks[some].astype(np.float32)
        # Two ways along the skin, square to each other, the first across the way it looks.
        one = np.cross(self.look, np.eye(3, dtype=np.float32)[np.abs(self.look).argmin(axis=1)])
        self.one = one / np.linalg.norm(one, axis=1)[:, None]
        self.two = np.cross(self.look, self.one)
        self.places = np.concatenate([self.at, self.at + self.WAY * self.one, self.at + self.WAY * self.two])

    def __len__(self):
        return len(self.at)

    def bends(self, name):
        """What the slider at 1 does to the two ways (places x 2 x 3), as a share of their length."""
        if name not in self.known:
            here, one, two = np.split(SLIDERS[name].field(self.places, self.marks, "any"), 3)
            self.known[name] = (np.stack([one - here, two - here], axis=1) / self.WAY).astype(np.float32)
        return self.known[name]

    def left(self, values):
        """How much of its size each place keeps, seen from where it looked before."""
        ways = np.stack([self.one, self.two], axis=1)
        for name, value in values.items():
            ways += np.float32(value) * self.bends(name)
        return size_left(ways, self.look)

    def __call__(self, values):
        """{slider: value} -> the same, held back where that is needed."""
        values = braked(values)
        now = {name: float(value) for name, value in values.items() if value and name in SLIDERS}
        begun = dict(now)
        for _ in range(3):
            left = self.left(now)
            if not (left < TIGHT - 0.002).any():
                break
            now.update(self._let_go(now, np.flatnonzero(left < 2.5 * TIGHT)))
        return values if now == begun else {**values, **now}

    def _let_go(self, now, some):
        """The values of the sliders that squeeze some places too much, let go of bit by bit."""
        names = [name for name in now if np.abs(self.bends(name)[some]).max() > 0.01]
        bends = np.stack([self.bends(name)[some] for name in names])
        flat, look, rest = bends.reshape(len(names), -1), self.look[some], np.stack([self.one[some], self.two[some]], axis=1)
        much = np.array([now[name] for name in names], np.float32)
        for _ in range(60):
            ways = rest + (much @ flat).reshape(rest.shape)
            need = rise(size_left(ways, look), TIGHT, SHUT)
            tight = np.flatnonzero(need > 0.002)
            if not len(tight):
                break
            # What each slider takes from the size there, against the one that takes most.
            one, two = np.cross(ways[tight, 1], look[tight]), np.cross(look[tight], ways[tight, 0])
            takes = np.maximum(-much[:, None] * (bends[:, tight] * np.stack([one, two], axis=1)).sum(axis=(2, 3)), 0)
            much = much * (1 - 0.3 * (np.sqrt(need[tight]) * takes / (takes.max(axis=0) + 1e-9)).max(axis=1)).astype(np.float32)
        return {name: float(value) for name, value in zip(names, much)}


def figure_of(pieces):
    """A whole figure as `held` looks at it, for who has no `Figure`: `pieces` is [(part, points, triangles), ...]."""
    first = np.cumsum([0] + [len(points) for _, points, _ in pieces])
    start = np.cumsum([0] + [len(triangles) for _, _, triangles in pieces])
    spans = [(SimpleNamespace(part=part), slice(first[number], first[number + 1]), slice(start[number], start[number + 1])) for number, (part, _, _) in enumerate(pieces)]
    return SimpleNamespace(points=np.concatenate([points for _, points, _ in pieces]), triangles=np.concatenate([triangles + begun for (_, _, triangles), begun in zip(pieces, first)]), spans=spans)


def size_left(ways, look):
    a, b = ways[:, 0], ways[:, 1]
    return (a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]) * look[:, 0] + (a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]) * look[:, 1] + (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * look[:, 2]


def held(whole, marks, values):
    """The values as far as they go together on the figure `whole` (`Held`). What it needs to know of the figure is kept with its marks till the figure has other points (another garment), and the last
    answer too, which is asked for many times over."""
    if not any(values.values()) or not hasattr(marks, "middle") or getattr(marks, "joints", None) is None:
        return values
    seen, sum_ = getattr(marks, "_seen", (None, None))
    if seen is not whole.points:
        now = crc32(np.ascontiguousarray(np.round(np.asarray(whole.points, float), 5)))
        if now != sum_:
            marks._held, marks._answer = Held(whole, marks), ({}, {})
        marks._seen = whole.points, now
    asked, answer = marks._answer
    if asked != values and answer != values:
        answer = marks._held(values)
        marks._answer = dict(values), answer
    return answer


# ---- what was worked out for a person, kept beside them

def make():
    """Which make of the rules this is: what was kept by another is worked out again."""
    return crc32(Path(__file__).read_bytes())


def remember(path, pieces, steps):
    """Writes the steps of a person's pieces to `path` (.npz): `pieces` their places at rest, `steps` {slider: [n x 3 for each piece]}. In thousandths of what the slider does at most, which
    is far below a hundredth of a millimetre; the places nothing happens to cost next to nothing."""
    names, out = sorted(steps), {}
    for number, points in enumerate(pieces):
        rows = np.stack([np.asarray(steps[name][number], np.float32) for name in names]) if names else np.zeros((0, len(points), 3), np.float32)
        most = np.maximum(np.abs(rows).max(axis=(1, 2)), 1e-9) if rows.size else np.ones(len(names))
        out[f"most{number}"], out[f"rows{number}"] = most, np.round(rows / most[:, None, None] * 32000).astype(np.int16)
    keys = [[len(points), crc32(np.ascontiguousarray(np.asarray(points, float).reshape(-1, 3)))] for points in pieces]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f"{path.stem}.{os.getpid()}.half.npz")
    np.savez_compressed(half, told=np.array(json.dumps({"make": make(), "names": names, "keys": keys})), **out)
    os.replace(half, path)


def recall(path, marks):
    """Takes up what `remember` wrote: the fields then have the answer ready for those places, whoever asks. How many steps that were (0 where there is no such file, or one of another make)."""
    path = Path(path)
    if not path.is_file():
        return 0
    try:
        with np.load(path) as kept_:
            told, count = json.loads(str(kept_["told"])), 0
            if told["make"] != make():
                return 0
            marks._ready = getattr(marks, "_ready", {})
            for number, (long_, key) in enumerate(told["keys"]):
                rows, most = kept_[f"rows{number}"], kept_[f"most{number}"]
                marks._ready[long_, key, None] = {SLIDERS[name].field: row.astype(np.float32) * np.float32(much / 32000) for name, row, much in zip(told["names"], rows, most) if name in SLIDERS}
                count += len(rows)
    except (OSError, ValueError, KeyError):
        return 0
    return count


# ---- what goes with them

def step(points, marks, values, kind=None):
    """How far each place goes with the sliders at `values`, {name: value}. A name nobody knows is left alone."""
    out = np.zeros((len(points), 3))
    for name, value in values.items():
        if value and name in SLIDERS:
            out += value * SLIDERS[name].field(points, marks, kind)
    return out


def carried(key, points, move, marks, values, kind=None):
    """What a shape key does (n x 3) to a figure under the sliders, from what it does to the figure as it came. A lid that shut still shuts: a key ends where its end is carried to. Those of
    a mouth keep the move they have, or a mouth in a shorter face would open less; they only grow with the head."""
    move = np.asarray(move, float)
    if key.startswith(MOUTH_KEYS):
        return move * (1 + sum(value * SLIDERS[name].grows for name, value in values.items() if name in SLIDERS))
    kind = kind or spot_of(points, marks).kind
    going = np.flatnonzero(np.abs(move).max(axis=1) > 1e-6) if len(move) else np.zeros(0, int)
    out = move.copy()
    if len(going):
        here = np.asarray(points, float)[going]
        there = here + move[going]
        start, end = here + step(here, marks, values, kind), there + step(there, marks, values, kind)
        if kind != "eye":
            # A lid that shuts comes to lie on the globe and not in it, however large that is.
            start, end = off_globes(here, start, marks, values), off_globes(there, end, marks, values)
        out[going] = end - start
    return out


STIFF = ("glasses", "cap", "hat", "badge", "earring", "watch", "ring", "bag", "backpack", "helmet", "clip")


def is_stiff(name):
    """Whether a worn thing of that name is one that does not bend: glasses, a hat."""
    words = name.lower().replace("acc_", "").replace("-", "_").split("_")
    return any(word.rstrip("s") in STIFF or word in STIFF for word in words)


def stiff(points, step):
    """The step of a thing that does not bend: the slide, the turn and the three sizes that come nearest to what the field asks of its points. As linear in the value as the field itself."""
    points, step = np.asarray(points, float), np.asarray(step, float)
    # Each place once: a file has some twice, for their maps, and must not say more for it.
    one = np.unique(np.round(points, 5), axis=0, return_index=True)[1]
    middle, slide = points[one].mean(axis=0), step[one].mean(axis=0)
    off, zero = points - middle, np.zeros(len(points))
    turns = [np.stack(rows, axis=1) for rows in ((zero, -off[:, 2], off[:, 1]), (off[:, 2], zero, -off[:, 0]), (-off[:, 1], off[:, 0], zero))]
    parts = np.stack([off * axis for axis in np.eye(3)] + turns, axis=2)
    much = np.linalg.lstsq(parts[one].reshape(-1, 6), (step[one] - slide).ravel(), rcond=None)[0]
    return slide + parts @ much


def thing_of(name):
    """The name of the whole thing a piece belongs to. One made of several materials lies in a file, or in a scene of Blender, in pieces called "Acc_Glasses", "Acc_Glasses.001" or "Acc_Glasses+Lens"."""
    return re.sub(r"(\.\d{3})+$", "", name.split("+")[0])


def unbent(pieces, steps):
    """The steps of all the pieces of a figure, [(name, points), ...], with those of what does not bend made stiff: all pieces of one thing together, or a lens would leave its frame."""
    out, whole = list(steps), {}
    for number, (name, points) in enumerate(pieces):
        if is_stiff(thing_of(name)) and len(points):
            whole.setdefault(thing_of(name), []).append(number)
    for numbers in whole.values():
        found = stiff(np.concatenate([pieces[number][1] for number in numbers]), np.concatenate([out[number] for number in numbers]))
        for number, part in zip(numbers, np.split(found, np.cumsum([len(pieces[number][1]) for number in numbers])[:-1])):
            out[number] = part
    return out


def of_pieces(slider, pieces, marks):
    """The steps of one slider for all the pieces of a figure, [(name, points), ...], as a list."""
    return unbent(pieces, [slider.field(points, marks) for _, points in pieces])


def slide_times(marks, values):
    """What the slide of the hips in a clip is multiplied by: with longer legs a step goes further and one sits down from higher."""
    body = getattr(known(marks), "body", None)
    if body is None:
        return 1.0
    hip = body.hip + (body.middle, 0, 0)
    high = hip[2] - body.floor
    return float((high + step(hip[None], marks, values, "any")[0, 2]) / high)
