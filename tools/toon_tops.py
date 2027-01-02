"""
    License information: data/licenses/makehuman_license.txt

    What is worn on the trunk, for the clothes step (`toon_clothes`): cut and painted anew, on the library `toon_tailor`. Numpy alone.

    `KINDS`, at the end, has every top by the word an outfit calls it (`toon_outfits`), with what may be on its cloth; the measures they are cut by are in `TOPS`,
    by the garment and then by the sex of who wears it. A new top is a row in each, a function that cuts it and one that paints it.

    A top is a trunk of two panels sewn at the sides and the shoulders (`cut_top`), two sleeves set into them (`set_sleeves`) and a band at the neck, drawn over the
    body (`settled`), with a few folds in the mesh (`pressed`) and taken in at the waist (`taken_in`). What the others need of its cut: `hem`, its height; `body`,
    the trunk in rounds; `inside`, the same with its folds, which what is worn under it stays inside of; `front` and `back`, the grids of the panels; `collar`,
    the neck in rounds; `open`, the rounds of places the skin comes out of.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_patterns  # noqa: E402
import toon_prints  # noqa: E402
import toon_weave  # noqa: E402
from toon_prints import SHIELD, STAR, badge, blossom, diamond, leaflet, palm, placed, printed, round_, sewn_on, shape_of, smaller  # noqa: E402
from toon_tailor import (  # noqa: E402
    beside, on,
    larger,
    ANGLES, FLIP, LEVEL, UP, Cloth, Rounds, axes_of, bands, bent, blurred, but_the_chin, carried_up, coons, cover, creased, curve, dot, eased, even_steps, far_from, filled, flattened, nearest_few,
    calmer, fold_lines, folds, heights_on, laid_on, least, levelled, lifted, met_from_the_front, met_near, missing, mixed, near, no_less, no_wider, normals_of, off_skin, open_rings, over_skin, places_of, rolled, rounds,
    seam_on, softened, spanned, spread, standing, strongest, stands_at, stitched, turned_in, unfolded, unit)

# ---- the measures

# How a top is cut, by the garment and the sex of who wears it. Counts are of threads of the grid: `across` a panel, `under` the arm (each side of the side seam), `seam` on a
# shoulder, `low` rows from the hem to under the arm, `high` from there to the shoulder, `sleeve` rows of a sleeve. The rest in metres:
# `arm_out` and `arm_lean` (degrees) place the seam of the sleeve from the shoulder joint; `ease` is the air round the arm at the hem, `close` that in a long sleeve. `hem` is
# where the top ends, None for where the old one did, or how far down from the waist to the widest of the hips (0..1, see `hips_begin`).
# `hang` how straight it falls from the chest in front, at the sides and behind (0 with the body .. 1 straight, see `hanging`), `waist` how much wider than
# the body its seams leave it at the waist, as a share, and `fall` (0..1) how far it keeps away from both and hangs straight all round. `box`, for men: how wide it is at the hem
# at the least, in front, at the sides and behind, as shares of the widest place of the chest, `drawn` how much narrower than straight half-way (see `boxed`; one number or those three); `broad` = how wide a
# top is from in front that is as wide on the slim as on others, under the arms and at the hem, as shares of the height (see `as_broad`). `calm` how far (0..1) the colours of the checks go back to the
# ground they lie on: strong checks hide every fold.
# `neck` is a word of `NECKS`: "high" is a band that stands on the neck, `band` high from `band_up` over the old collar; "crew" one that lies on the body round the base of the
# neck, `crew` = how far down over the body from `CLOSED` its free edge is in front, at the sides and behind, as shares of how thick the neck is there (its mean radius), and how
# wide it is in metres; "round" one close to the neck at the sides and down in front in a U, `round` = its measures (see `rounded`); "scoop" one where a wide old neckline was.
# A top without a `sleeve` has its armholes bound, the band `bound` wide, where the old ones were. A dress ends `over_knee` over the joint
# of the knee; its `skirt`, if it has one, is (how much wider it grows all round on the way down, as a share of its length; how deep its waves are at the hem, as a share
# of how wide it is there; how many). `drape` is how deep the waves at the hem of any other top are, `yoke` how far up from the armpit to the neck the stripes go (0..1),
# `swing` is how far a top that falls straight to the waist and goes out from there in a bell stands off the hips at the sides (metres; or in front, at the sides and behind; None for no bell), `taken` how far (0..1) its sides go in with the waist, how far over the waist the bell begins and how
# far under the hem it ends (shares of how tall one is, see `swinging`), `falls` instead of that bell how far off the chest and how far off the hips one is that falls straight (metres, see `falling`; a third number for who has a belly), `off_legs` how far a top keeps off the trousers under it at the sides, how much more behind and from how far under its hem on (metres, see `over_the_legs`), `puff` how far a short sleeve
# gathered on the shoulder stands out there, for who asks for one.
# `bend` how far the row of buttons leaves the middle, `reach` how far from the neck the cloth finds its own way before it lies as the old one did.
TOPS = {
    "tee": {
        "female": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.006, arm_lean=8.0, ease=0.008, sleeve_long=0.60, under_hips=0.022, band=0.013, inside=0.5,
                       band_up=0.000, neck="round", round=(0.0088, 0.0345, 2.5, 0.0112), hang=(0.60, 0.0, 0.50), swing=(-0.006, 0.040, -0.012, 0.016), off_legs=(0.0015, 0.0060, 0.0), drape=0.003, reach=0.080, waves=6.0,
                       thick=0.0032, folded=0.016, tail=(0.020, 2)),
        "male": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.004, arm_lean=8.0, ease=0.0150, sleeve_long=0.62, under_hips=0.008, band=0.014, inside=0.5,
                     band_up=0.000, neck="round", round=(0.0088, 0.0385, 1.9, 0.0115), hang=(0.60, 0.0, 0.15), waist=0.055, fall=1.0, box=(0.97, 0.99, 0.95), drawn=0.035, drape=0.002, reach=0.070,
                     waves=6.0, thick=0.0034, folded=0.018, tail=(0.008, 2)),
    },
    "jersey": {
        "female": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.006, arm_lean=10.0, ease=0.006, hem=0.28, band=0.015,
                       band_up=0.001, neck="crew", crew=(1.15, 0.75, 0.20, 0.018), hang=(0.35, 0.0, 0.10), waist=0.050, yoke=0.50, reach=0.090,
                       stripe=(0.030, 0.011), waves=6.0, thick=0.0032, folded=0.018),
        "male": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.004, arm_lean=8.0, ease=0.0135, sleeve_more=0.010, hem=None, band=0.017,
                     band_up=0.000, neck="crew", crew=(0.52, 0.35, 0.08, 0.019), hang=(0.60, 0.0, 0.15), waist=0.055, fall=1.0, box=(0.97, 0.97, 0.95), drape=0.002, yoke=0.50, reach=0.070,
                     stripe=(0.034, 0.013), waves=6.0, thick=0.0034, folded=0.020,
                     club=(0.034, 0.010), yoke_deep=0.040, badge=(0.088, 0.055)),
    },
    "tank": {
        "male": dict(across=30, under=3, seam=5, low=14, high=8, arm_lean=8.0, hem=None, neck="crew", crew=(0.75, 0.36, 0.20, 0.012), bound=0.011, hang=(0.60, 0.0, 0.15),
                     waist=0.055, drape=0.003, reach=0.045, rib=0.0062, waves=6.0, thick=0.0032, folded=0.018),
    },
    "sundress": {
        "female": dict(across=36, under=3, seam=4, low=30, high=8, arm_lean=8.0, hem=None, over_knee=0.0, skirt=None, neck="scoop", bound=0.010, hang=(0.30, 0.0, 0.10),
                       waist=0.035, reach=0.045, waves=6.0, thick=0.0032, folded=0.020),
    },
    "camp_shirt": {
        "male": dict(across=30, under=3, seam=5, low=14, high=8, sleeve=7, arm_out=0.004, arm_lean=8.0, ease=0.0135, close=0.0065, sleeve_more=0.028, hem=None,
                     neck="high", band=0.016, band_up=-0.006, hang=(0.60, 0.0, 0.15), waist=0.055, fall=1.0, box=(0.97, 0.97, 0.95), waves=6.0, thick=0.0036, folded=0.020,
                     open=0.105, open_from=38.0, collar_columns=26, stand=(0.024, 0.034), leaf=(0.044, 0.016), leaf_rows=6, point_to=26.0, clear=0.0035,
                     button=0.0058, button_step=0.080, button_band=0.034, bend=0.0045, drape=0.002, plaid=(0.052, 0.017, 0.0030), calm=0.48, lines=(0.0125, 0.0014),
                     long=None, cuff=0.050),
    },
}
# The shirt of Rio: longer, open on the skin, its sleeves turned up to below the elbow.
# Cloth with no lines in it, only things that lie strewn over it.
STREWN = ("foliage", "slivers", "chintz", "tiedye", "dots", "confetti", "leopard")
TOPS["shirt"] = {"male": {**TOPS["camp_shirt"]["male"], "under_hips": 0.050, "long": 0.28, "cuff": 0.042, "rolled": 0.0060, "close": 0.0110,
                          "stand": (0.030, 0.056), "leaf": (0.042, 0.007), "leaf_to": 0.50, "uneven": (5.0, 0.08), "thread": 0.35, "off": (0.0085, 0.0045), "tail": (0.032, 8), "open_from": 28.0,
                          "slant": 20.0, "point_to": 10.0, "soft": 0.55, "bare": True, "bend": 0.0012,
                          "broad": (0.188, 0.180), "seen": 0.030}}
# A woman's: the same collar, buttons and turned-up sleeves on the trunk of her T-shirt.
TOPS["shirt"]["female"] = {**{word: value for word, value in TOPS["shirt"]["male"].items() if word not in ("box", "broad", "fall", "waist", "tail")},
                           **{word: TOPS["tee"]["female"][word] for word in ("arm_out", "ease", "hang", "swing", "off_legs", "drape")}, "under_hips": 0.035, "tail": (0.024, 8), "sleeve_more": 0.014, "open": 0.090}


# ---- the trunk

# How far the old clothes stood off the skin at the least (metres), measured where a file still has skin under them: 5 to 8 mm beside the neckline of a woman's
# T-shirt, 6 to 13 mm under a man's shirt.
AIR = 0.005


def hanging(heights, radius, share, hem=None):
    """Rounds of cloth that hangs: between the chest and the `hem` it falls straight where the body under it draws in, by `share` (0..1, or one for each angle);
    below the hem it goes on as it is there."""
    done, share = radius.copy(), np.broadcast_to(share, radius.shape[1:])
    first = 0 if hem is None else int(np.searchsorted(heights, hem - 1e-9))
    for angle in range(radius.shape[1]):
        line = done[:, angle]
        line[:first] = line[first]
        keep = [first]
        for row in range(first + 1, len(heights)):
            while len(keep) > 1 and ((line[keep[-1]] - line[keep[-2]]) * (heights[row] - heights[keep[-1]])
                                     <= (line[row] - line[keep[-1]]) * (heights[keep[-1]] - heights[keep[-2]])):
                keep.pop()
            keep.append(row)
        line += share[angle] * (np.interp(heights, heights[keep], line[keep]) - line)
    return done


def all_round(front, side, back):
    """One measure for each angle, from those in front, at the sides and behind."""
    return side + (front - side) * np.maximum(np.cos(ANGLES), 0) ** 2 + (back - side) * np.maximum(-np.cos(ANGLES), 0) ** 2


def of_all_sides(told):
    """A measure as it is told: one number for all round, or those in front, at the sides and behind."""
    return all_round(*told) if np.ndim(told) else told


def boxed(heights, radius, hem, chest, share, drawn=0.0):
    """The rounds of a man's top: from the widest place of the chest (under the height `chest`) it falls in a straight line to the hem, where it is as wide as `share` of
    that (one for each angle), over whatever the body does in between. A belly that stands farther out keeps its place. `drawn` = by which share of itself it goes in half-way (or one for
    each angle)."""
    wide = (radius * np.abs(np.sin(ANGLES))).max(axis=1)
    rows = np.flatnonzero((heights > 0.5 * (hem + chest)) & (heights < chest))
    row = rows[wide[rows].argmax()]
    gone = np.clip((heights[row] - heights) / (heights[row] - hem), 0, 1.1)[:, None]
    return np.where(gone > 0, np.maximum(radius, radius[row] * (1 - (1 - share) * gone - drawn * np.sin(np.pi * np.minimum(gone, 1)))), radius)


def between_the_arms(look, heights, air):
    """Half the room there is for a top between the arms of who stands, at some heights: up to the inner side of the arm that is nearer, less the `air` its sleeve takes."""
    share = look.skin.weights[:, [number for number, bone in enumerate(look.bones) if bone.startswith(("LeftArm", "LeftForeArm", "RightArm", "RightForeArm"))]].sum(axis=1)
    arms = share > 0.7
    stood = standing(look.skin.points[arms], look.skin.weights[arms], look)
    room = np.array([np.abs(stood[np.abs(stood[:, 2] - height) < 0.012, 0]).min(initial=np.inf) for height in heights]) - air
    return np.where(np.isfinite(room), room, np.max(room[np.isfinite(room)], initial=0.0))


def as_broad(look, heights, radius, hem, share, air):
    """The rounds of a loose top: from in front it is as wide as `share` tells (under the arms, at the hem; of how tall somebody is), and as the arms leave room for it, on the slim and on
    the broad alike, but nowhere tighter than a finger's breadth round the body. In front and behind half as much is added as at the sides."""
    tall = stands_at(look, 1.0) - stands_at(look, 0.0)
    gone = np.clip((look.pit - heights) / (look.pit - hem), 0, 1)
    aside = np.abs(np.sin(ANGLES))
    wide = (radius * aside).max(axis=1)
    body = (spanned(filled(rounds(without_arms(look), np.array([0.0, float(look.joints["Spine"][1]), 0.0]), axes_of(UP), heights))) * aside).max(axis=1)
    told = np.minimum(tall / 2 * (share[0] + (share[1] - share[0]) * gone), between_the_arms(look, heights, air))
    more = np.maximum(told, body + 0.012) - wide
    return radius + softened((more * eased((look.pit - heights) / 0.06))[:, None] * np.ones((1, len(ANGLES))), 99.0, 1.5) * (0.5 + 0.5 * aside ** 2)


def waist_of(heights, old, hung, hem, chest, ease, fall=0.0, air=AIR):
    """Where a top is taken in: (`hem`, the height of the waist, `chest`, half as wide as the top is to be there from the front). The waist is where the old garment
    (`old`, its rounds) is the narrowest; the body there is narrower by the `air` that one stood off it, and the top wider than the body by the share `ease`, or by
    `fall` (0..1) as wide as it hangs by itself (`hung`, its rounds). None for a body that has no waist, for it is the narrowest at one end."""
    between = np.flatnonzero((heights > hem) & (heights < chest))
    wide, free = ((rounds_ * np.abs(np.sin(ANGLES))).max(axis=1) for rounds_ in (old, hung))
    row = between[wide[between].argmin()]
    if min(row - between[0], between[-1] - row) < 2:
        return None
    return hem, heights[row], chest, (1 - fall) * (wide[row] - air) * (1 + ease) + fall * free[row]


def over_hips(look, heights, radius, middle, waist, hem, air=0.008):
    """The rounds of a dress out over the hips and the thighs, wherever the file has skin of them, and from there straight down. (Not the hands: they hang beside.)"""
    legs = look.skin.weights[:, [any(word in bone for word in ("Hips", "UpLeg", "Leg", "Foot")) for bone in look.bones]].sum(axis=1) > 0.5
    skin = rounds(part_of(look.skin, legs), middle, axes_of(UP), heights) + air
    row = int(np.searchsorted(heights, waist))
    done = np.fmax(radius, np.where(heights[:, None] < waist - 0.03, skin, np.nan))
    done[:row + 1] = hanging(heights[:row + 1], done[:row + 1], 1.0, hem)
    return softened(done, 7.0, 1.5)


def skirted(heights, radius, waist, hem, flare):
    """The rounds of a top that goes on from the waist as a wide skirt: out at once, then nearly straight to the hem, where it is wider all round by `flare` (0..1) of its
    length; before and behind by less, or it stands out from the belly like a bell as soon as she leans back."""
    gone = np.clip((waist - heights) / (waist - hem), 0, 1.1)[:, None]
    out = flare * (waist - hem) * (1 - 0.42 * np.cos(ANGLES) ** 2)
    return np.where(heights[:, None] < waist, radius[int(np.searchsorted(heights, waist))] + out * gone ** 0.78, radius)


def swinging(look, heights, radius, body, hem, swing, begins, ends, over=0.0, taken=0.0, cone=0.0):
    """The rounds of a top that falls in a bell (`body`: those of who wears it). It falls straight from under the arms to the waist, a finger's breadth and more off it, goes out softly and is as
    wide as the hips at the hem: there it stands off the widest of them by `swing` at the sides, before and behind by a third of that, or by as much as each of three numbers says (in front, at the
    sides, behind). The bell `begins` so far over the waist and `ends`
    under the hem, as shares of how tall she is; where a forearm hangs close to her it begins as much lower as the arm needs, or its side line would have a step there: more than `over`
    metres it does not go over the arm. `taken` (0..1): how far its sides go in with the waist, instead of straight down; `cone` (0..1): how far
    its sides are one straight line from under the arms to the hem, with no bell."""
    tall, side, aside = stands_at(look, 1.0) - stands_at(look, 0.0), np.sin(ANGLES) ** 2, np.abs(np.sin(ANGLES))
    rows, chest = np.arange(len(heights))[:, None], min(int(np.searchsorted(heights, look.pit - 0.022 * tall)), len(heights) - 1)
    free = (body * aside).max(axis=1)
    between = np.flatnonzero((heights > hem + 0.04) & (rows[:, 0] < chest))
    row = between[free[between].argmin()]
    # In front and behind it hangs as it did; at the sides it is as wide as under the arms.
    straight = np.where(rows < chest, np.maximum(radius + (1 - taken) * side * (radius[chest] - radius), body + 0.6 * AIR * side), radius)
    off = all_round(*swing) if np.ndim(swing) else swing * (1 - 0.67 * np.cos(ANGLES) ** 2)
    widest = np.maximum(body[(heights >= hem - 1e-9) & (rows[:, 0] <= row)].max(axis=0) + off, straight[row])
    # (Where no arm is any more its room is told as wide as the widest beside it.)
    last, room = hem - ends * tall, between_the_arms(look, heights, -over)
    room = np.where(room < room.max() - 1e-9, np.maximum(room, free), np.inf)
    begin, lowest = heights[row] + begins * tall, last + 0.06 * tall
    # (Who is the narrowest right over the hips gets the shortest bell there is.)
    for first in np.arange(begin, lowest, -0.004) if begin > lowest else [lowest]:
        bell = eased((first - heights) / (first - last))[:, None]
        done = straight + (widest - np.minimum(straight, widest)) * bell
        if cone:
            down = np.clip((heights[chest] - heights) / (heights[chest] - hem), 0, 1)[:, None]
            done = np.maximum(done, np.where(rows < chest, done + cone * side * (radius[chest] + down * (widest - radius[chest]) - done), done))
        if ((done * aside).max(axis=1) <= room)[(heights > hem) & (heights < heights[row] + begins * tall)].all():
            break
    return np.maximum(done, np.where(rows <= row, body, 0))


def falling(look, heights, radius, body, hem, chest, hips, out=1.0):
    """The rounds of a woman's top (`body`: those of who wears it) that falls straight: at the sides one line from under the arms, `chest` metres off the body there, down to the hem, where it is as wide as the hips
    are at their widest over it and `hips` metres more (less than nothing: at rest the legs are apart, and the hips are narrower as soon as she stands); it lies on whatever comes out farther than that line.
    `out` (0..1): how much of that width it keeps at the hem where the body under it draws in again: 0 is as wide there as the body at the hem, as under a belly. In front and behind it hangs as it did."""
    side, first = np.sin(ANGLES) ** 2, min(int(np.searchsorted(heights, look.pit - 0.022 * (stands_at(look, 1.0) - stands_at(look, 0.0)))), len(heights) - 1)
    right, left = np.abs(ANGLES - np.pi / 2).argmin(), np.abs(ANGLES + np.pi / 2).argmin()
    free = (body[:, right] + body[:, left]) / 2
    above = (heights >= hem - 1e-9) & (np.arange(len(heights)) <= first)
    down = np.clip((heights[first] - heights) / (heights[first] - hem), 0, 1)
    low = int(np.searchsorted(heights, hem - 1e-9))
    line = free[first] + chest + down * (out * free[above].max() + (1 - out) * free[low] + hips - free[first] - chest)
    line = np.maximum(line, np.where(above, free + hips * down, 0))
    out = np.where(np.arange(len(heights))[:, None] < first, np.maximum(radius + side * (line[:, None] - radius), body + 0.6 * AIR * side + np.minimum(hips, 0) * side * down[:, None]), radius)
    return softened(out, 9.0, 1.5)


def panels(across, under, seam, low, high):
    """The grids of a top as places shared at the seams: (cloth, front, back, left armhole, right armhole, neck). The rings go as the
    piece sewn on them needs it, columns to the right seen from outside, and end on the place they began with."""
    cloth, rows = Cloth(), low + high
    line, column = np.mgrid[0:rows + 1, 0:across + 1]
    there = (line <= low) | ((column >= under) & (column <= across - under))
    front = cloth.piece("front", np.full(there.shape, -1), there)
    shared = np.full(there.shape, -1)
    side = (line <= low) & ((column == 0) | (column == across))
    shoulder = (line == rows) & (((column >= under) & (column <= under + seam)) | ((column >= across - under - seam) & (column <= across - under)))
    turned = front[:, ::-1]
    shared[side | shoulder] = turned[side | shoulder]
    back = cloth.piece("back", shared, there)
    cloth.pair(front, front[:, ::-1])
    cloth.pair(back, back[:, ::-1])
    up, down, in_, out = np.arange(1, high + 1), rows - np.arange(1, high + 1), np.arange(under + 1), under - np.arange(1, under + 1)
    ring = lambda one, two: np.concatenate([one[low, across - in_], one[low + up, across - under], two[down, under], two[low, out]])
    left, right = ring(front, back), ring(back, front)
    inside = np.arange(under + seam, across - under - seam + 1)
    neck = np.concatenate([front[rows, inside], back[rows, inside[1:]]])
    return cloth, front, back, left, right, neck


def armhole(surface, joint, side, out, lean, pit, front_count):
    """The seam of a sleeve: where a plane by the shoulder joint cuts the old garment, evened out. `front_count` steps from under the
    arm by the front to the top of the shoulder and as many back down: (2 x front_count + 1) places, the last the first again. Under the
    arm the plane runs on into the trunk, so there the seam is closed by an oval that reaches down to `pit`, the old armpit."""
    along = np.array([side * np.cos(np.radians(lean)), 0.0, -np.sin(np.radians(lean))])
    axes = axes_of(along)
    # Angles from the front towards across: for the left arm across points down, for the right one up.
    down = np.pi / 2 * side
    radius = filled(rounds(surface, joint + out * along, axes, [0.0], outer=False))
    beside = np.where(np.abs(ANGLES) < np.pi / 2, np.interp(0.0, ANGLES, radius[0]), radius[0, 0])
    below = np.maximum(np.cos(ANGLES - down), 0)
    oval = 1 / np.sqrt((np.cos(ANGLES) / beside) ** 2 + (below / max(joint[2] - pit, 0.02)) ** 2)
    radius = softened(np.where(below > 0, np.minimum(radius, oval), radius), 4.5, even=False)
    ring = Rounds(joint + out * along, axes, [0.0, 1.0], np.repeat(radius, 2, axis=0))
    halves = []
    for way in (1, -1):
        angles = down - way * side * np.linspace(0, np.pi, 90)
        halves.append(even_steps(ring.at(0.0, angles), front_count + 1))
    return np.concatenate([halves[0], halves[1][::-1][1:]])


def over_the(skin, points):
    """How points lie to the skin: the way straight off it, how far over it they are, and which of them have skin under them. Under the old clothes it is torn or gone."""
    triangle, shares, place = near(points, skin)
    normal = unit((shares[:, :, None] * skin.normals[skin.triangles[triangle]]).sum(axis=1))
    over = dot(points - place, normal)
    return normal, over, np.linalg.norm(points - place - over[:, None] * normal, axis=1) < 0.004


def round_off(skin, ring, air):
    """A closed line of places lifted until none stands nearer to the skin than `air`. What is beside a place that has to go up goes up with it, less and less: one by one
    they made a corner in the line wherever a muscle comes near."""
    steps = np.arange(-round(0.04 * len(ring)), round(0.04 * len(ring)) + 1)
    beside = lambda values: np.stack([np.roll(values, step, axis=0) for step in steps])
    for _ in range(3):
        normal, over, there = over_the(skin, ring)
        need = np.where(there, np.clip(air - over, 0, 0.012), 0)
        if need.max() < 2e-4:
            break
        # As much as the neediest within reach, evened over the same reach: nobody gets less than it needs.
        ring = ring + beside(beside(need).max(axis=0)).mean(axis=0)[:, None] * unit(beside(normal).mean(axis=0))
    return ring


class Edge:
    """An open edge of the old top (`ring`, its places in any order) and the band that goes on the skin there, asked by the angle round its middle about `axes` (across,
    front, along). The free edge of the band is where the old edge was, evened out; its seam lies `wide` metres back on the cloth, `way` telling which way that is not.
    Or `ring` is a line on the skin and the free edge `out` metres from there over the body (one for each of `ANGLES`), with skin under it for `under` metres more. `forms`:
    only so many of the forms round the axis stay, all of each, so that it is as round after many rounds of evening as after one."""

    AIR = 0.0026

    def __init__(self, look, ring, axes, way, wide, even=False, out=None, under=0.0, forms=None):
        self.origin, self.axes, self.forms = (ring.min(axis=0) + ring.max(axis=0)) / 2, axes, forms
        for _ in range(3):
            ring = self.brought(look.skin, self.evened(ring, even))
        off = self.opening(look.top if out is None else look.skin, ring, way)
        for _ in range(0 if out is None else 8):
            # Over the bend from the neck to the chest, a little at a time.
            ring = self.brought(look.skin, self.evened(ring - out[:, None] / 8 * off, even))
            off = self.opening(look.skin, ring, way)
        for _ in range(8):
            # Under the old clothes the skin ends torn, here and there right at their edge: the band goes on there until it has skin under it.
            bare = ~np.all([over_the(look.skin, ring - deep * off)[2] for deep in np.arange(0.0, under + 0.001, 0.004)], axis=0)
            if not bare.any():
                break
            more = softened(bare[None].astype(float), 12.0 if forms is None else min(2.0 * forms, 12.0), even=even)[0].clip(0, None)
            ring = self.brought(look.skin, self.evened(ring + 0.004 * (more / more.max())[:, None] * off, even))
        self.rim, self.off = ring, off
        # Back on the cloth, and from there down to the skin as well: the old clothes stood up to 15 mm off it at their edges. The band is as wide all round.
        back = self.brought(look.skin, laid_on(look.top, self.rim - wide * off, 0.0)) - self.rim
        turned = back[-np.arange(len(back)) % len(back)] * (-1, 1, 1) if even else back
        back = softened(((back + turned) / 2).T, min(forms or 5.0, 5.0), even=False).T
        self.seam = round_off(look.skin, self.rim + wide * unit(back), self.AIR)

    @staticmethod
    def opening(cloth, ring, way):
        """Which way the open side is from each place of the edge, along the old cloth."""
        along = unit(np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0))
        off = unit(np.cross(unit(laid_on(cloth, ring, 0.01) - laid_on(cloth, ring, 0.0)), along))
        return off * np.sign(dot(off, way).sum())

    def alike(self, other):
        """Makes this edge and the one of the other arm the mirror of each other, both the middle between the two. The panels are, and a band between a seam that was
        evened out and a free edge that was not came out narrow and twisted on one side."""
        def turned(edge, line):
            angle = edge.angle(line)
            order = np.argsort(angle)
            return np.stack([np.interp(ANGLES, angle[order], line[order, axis], period=2 * np.pi) for axis in range(3)], axis=1)

        rim, seam = ((mine + turned(self, theirs * FLIP)) / 2 for mine, theirs in ((self.rim, other.rim), (self.seam, other.seam)))
        for edge, mirror in ((self, 1), (other, FLIP)):
            edge.rim, edge.seam = turned(edge, rim * mirror), turned(edge, seam * mirror)
            along = unit(np.roll(edge.rim, -1, axis=0) - np.roll(edge.rim, 1, axis=0))
            away = edge.rim - edge.seam
            edge.off = unit(away - dot(away, along)[:, None] * along)

    def past(self, points):
        """Which points lie on the side of the cloth, past the free edge of the band (a bool each)."""
        nearest = np.concatenate([((part[:, None] - self.rim[None]) ** 2).sum(axis=2).argmin(axis=1) for part in np.array_split(points, len(points) // 2000 + 1)])
        return dot(points - self.rim[nearest], self.off[nearest]) < 0

    def brought(self, skin, line, most=0.03):
        """Each place of a line straight down onto the skin, or up out of it, till it is `AIR` off it, by `most` metres. Where there is no skin, by as much as beside it."""
        normal, over, there = over_the(skin, line)
        over = np.interp(np.arange(len(over)), np.flatnonzero(there), over[there], period=len(over)) if there.any() else np.full(len(over), 0.006)
        return line - np.clip(over - self.AIR, -most, most)[:, None] * normal

    def evened(self, line, even):
        """Places round the edge as places at `ANGLES`, without the small forms; `even` makes both sides of the body the same."""
        local = (line - self.origin) @ self.axes.T
        turn = np.arctan2(local[:, 0], local[:, 1])
        order = np.argsort(turn)
        table = np.stack([np.interp(ANGLES, turn[order], value[order], period=2 * np.pi) for value in (np.hypot(local[:, 0], local[:, 1]), local[:, 2])])
        if self.forms is None:
            far, along = softened(table, 5.0, even=even)
        else:
            kept = np.fft.rfft((table + table[:, -np.arange(len(ANGLES)) % len(ANGLES)]) / 2 if even else table, axis=1)
            kept[:, self.forms + 1:] = 0
            far, along = np.fft.irfft(kept, len(ANGLES), axis=1)
        return self.origin + np.stack([far * np.sin(ANGLES), far * np.cos(ANGLES), along], axis=1) @ self.axes

    def at(self, angles, free=False):
        """Places on the seam of the band, or on its free edge."""
        line = self.rim if free else self.seam
        return np.stack([np.interp(angles, ANGLES, line[:, axis], period=2 * np.pi) for axis in range(3)], axis=-1)

    def angle(self, points):
        local = (points - self.origin) @ self.axes.T
        return np.arctan2(local[..., 0], local[..., 1])

    def height(self, points):
        return (points - self.origin) @ self.axes[2]


def bound_hole(look, side, how):
    """The edge of an armhole without a sleeve, on the left (`side` 1) or the right (-1)."""
    joint, elbow = (look.joints[("Left" if side > 0 else "Right") + word] for word in ("Arm", "ForeArm"))
    ring = min(open_rings(look.top), key=lambda some: np.linalg.norm(some.mean(axis=0) - joint))
    lean = np.radians(how["arm_lean"])
    return Edge(look, ring, axes_of(np.array([side * np.cos(lean), 0.0, -np.sin(lean)])), elbow - joint, how["bound"])


def round_hole(edge, side, front_count):
    """The seam round an armhole as `armhole` gives it: from under the arm by the front to the top of the shoulder and back down."""
    halves = [even_steps(edge.at(np.pi / 2 * side - way * side * np.linspace(0, np.pi, 90)), front_count + 1) for way in (1, -1)]
    return np.concatenate([halves[0], halves[1][::-1][1:]])


def on_the_body(look, tip, ring, wide, **more):
    """The edge of a neckline that lies on the body, and the angle at which the seam on the shoulder meets it: straight across from the armhole (`tip`). Open is what lies
    higher, from the chest, the shoulders and the back alike; on a slim neck that stands straight up the way to the middle of the ring says nothing."""
    turn = np.linalg.svd(look.collar - look.collar.mean(axis=0))[2][2]
    edge = Edge(look, ring, axes_of(unit(turn * np.sign(turn[2]) * np.array([0.0, 1.0, 1.0]))), UP, wide, even=True, **more)
    top = np.flatnonzero((ANGLES > np.radians(50)) & (ANGLES < np.radians(140)))
    return edge, ANGLES[top[np.linalg.norm(edge.seam[top] - tip, axis=1).argmin()]]


def scooped(look, how, tip):
    """A wide neckline, where the old one was."""
    return on_the_body(look, tip, look.collar, how["bound"])


# How far up the neck a round collar may close it, over the plane the old one lay in: `crew` counts from there.
CLOSED = 0.016


def crewed(look, how, tip):
    """A round neckline at the base of the neck: the pit between the collar-bones is just in sight. It is measured down from a round of the neck and not from the old collar,
    that dips behind on some people."""
    front, side, behind, wide = how["crew"]
    ahead = np.cos(ANGLES)
    # Behind it is as low as at the sides until past the muscles that go up to the neck, where a band would stand up straight and the collar look like a high one.
    out = side + (front - side) * np.maximum(ahead, 0) ** 2 + (behind - side) * np.maximum(-ahead, 0) ** 4
    ring = neck_rounds(look, look.collar).at(CLOSED, ANGLES)
    thick = np.linalg.norm(ring - ring.mean(axis=0), axis=1).mean()
    return on_the_body(look, tip, ring, wide, out=out * thick, under=0.006, forms=3)


def beside_the_neck(stands, look, out, wide, step=0.002):
    """How high the free edge of a neckband lies at the sides, by the outline of neck and shoulders one sees from in front: its seam, `wide` metres farther down that, is where the outline
    goes `out` metres farther aside than the neck does where it is the slimmest. So the opening is as much wider than the neck on everybody, whether that goes over into the shoulders at
    once or in a long slope."""
    heights = np.arange(look.joints["LeftArm"][2], look.joints["Head"][2], step)
    start = stands.points[stands.triangles].reshape(-1, 3)
    end = np.roll(stands.points[stands.triangles], -1, axis=1).reshape(-1, 3)
    # The edges of the skin that go through one of the heights, and how far to the side each does.
    some = (np.minimum(start[:, 2], end[:, 2]) < heights[-1]) & (np.maximum(start[:, 2], end[:, 2]) > heights[0]) & (start[:, 2] != end[:, 2])
    start, way = start[some], (end - start)[some]
    share = (heights[:, None] - start[:, 2]) / way[:, 2]
    aside = np.where((share >= 0) & (share <= 1), start[:, 0] + share * way[:, 0], 0.0)
    half = (aside.max(axis=1) - aside.min(axis=1)) / 2
    half = np.convolve(np.pad(half, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    slim = int(half.argmin())
    line, down = np.maximum.accumulate(half[slim::-1]), heights[slim::-1]
    along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(line), np.diff(down)))])
    return float(np.interp(np.interp(half[slim] + out, line, along) - wide, along, down))


# How much of the neck is seen at its sides between the jaw and the band of a T-shirt, at the least (metres).
SEEN_BESIDE = 0.035


def rounded(look, how, tip):
    """A round neckline close to the neck at the sides and down in front like a U, as on every tee of the owner's cast: `round` = how far aside of the neck its band ends on the shoulders
    (see `beside_the_neck`) and how far under that its free edge lies in front, as shares of how tall one is, how full the U is, how wide the band is in metres. (At the same shares of the
    height on everybody it lay too high on who has a short neck, and by where the neck turns into the shoulders too close to it where the slope is long.)
    And on the body as it stands in the clips: at rest the arms are half up and the shoulders crowd the neck; as they come down what lies on them goes a centimetre away from it."""
    aside, deep, full, wide = how["round"]
    stands = SimpleNamespace(points=standing(look.skin.points, look.skin.weights, look), triangles=look.skin.triangles)
    neck, tall = neck_rounds(SimpleNamespace(**{**vars(look), "skin": stands}), look.collar), stands_at(look, 1.0) - stands_at(look, 0.0)
    top = beside_the_neck(stands, look, aside * tall, wide)
    if getattr(look, "whole", False):
        # On who has a short neck the sides of the band ended right under the jaw, and the head sat on the shirt: there it goes out on the shoulders until so much of the neck is seen beside it, and in front half as much down.
        jaw = float(np.mean([neck.at(jaw_over(look, neck)(side), side)[2] for side in np.radians((-85.0, 85.0))]))
        short = float(np.clip(SEEN_BESIDE - (jaw - top), 0, 0.022))
        top, deep = top - short, deep - 0.5 * short / tall
    low = top - deep * tall
    # From the sides of the neck down over the chest: on every way out from the axis the first place that lies outside of the U, behind it as high along the neck as at the sides.
    heights = (top - neck.origin[2]) / neck.axes[2][2] + np.arange(0.0, -0.150, -0.002)
    far = rounds(stands, neck.origin, neck.axes, heights, outer=False)
    far = np.fmax.accumulate(filled(far), axis=0)
    at = neck.origin + far[..., None] * (np.sin(ANGLES)[:, None] * neck.axes[0] + np.cos(ANGLES)[:, None] * neck.axes[1])[None] + heights[:, None, None] * neck.axes[2]
    half = np.abs(at[0, np.abs(np.abs(ANGLES) - np.pi / 2).argmin(), 0])
    out = (np.abs(at[..., 0]) / half) ** full + (np.maximum(top - at[..., 2], 0) / (top - low)) ** full
    ahead, past = np.abs(ANGLES) < np.radians(88), out >= 1
    # (`nape`: how much farther down it lies behind, as a share of how tall one is, on who has thick shoulders up to the jaw.)
    behind = np.round(how.get("nape", 0.0) * tall * np.maximum(-np.cos(ANGLES), 0) ** 1.5 / 0.002).astype(int)
    row = np.where(ahead, np.where(past.any(axis=0), past.argmax(axis=0), len(heights) - 1), np.minimum(behind, len(heights) - 1))
    line = at[row, np.arange(len(ANGLES))]
    # Between two of the heights, where the first is still inside.
    before = np.maximum(row - 1, 0)
    share = np.clip((1 - out[before, np.arange(len(ANGLES))]) / np.maximum(out[row, np.arange(len(ANGLES))] - out[before, np.arange(len(ANGLES))], 1e-6), 0, 1)
    line = np.where((ahead & (row > 0))[:, None], at[before, np.arange(len(ANGLES))] * (1 - share[:, None]) + line * share[:, None], line)
    # One arc from the front to the nape, without a corner where it comes up onto the shoulder; and the same places of the skin at rest. All forms of it stay: evening it out round the
    # axis would make a flat boat of it.
    triangle, shares, _ = near(along_itself(line, 0.011), stands)
    line = (look.skin.points[look.skin.triangles[triangle]] * shares[:, :, None]).sum(axis=1)
    edge, _ = on_the_body(look, tip, line, wide, out=np.zeros(len(ANGLES)), under=0.006, forms=30)
    stands.normals = normals_of(stands.points, stands.triangles, places_of(stands.points))

    def clear(line):
        """Over the hollows of the neck from one crest to the next, and off the skin as it is drawn and as it stands: beside the neck it goes out as the arms come down."""
        line = round_off(look.skin, softened(line.T, 7.0, even=False).T, edge.AIR)
        triangle, shares, _ = near(line, look.skin)
        low = standing(line, (look.skin.weights[look.skin.triangles[triangle]] * shares[:, :, None]).sum(axis=1), look)
        return line + round_off(stands, low, edge.AIR) - low

    edge.rim, edge.seam = clear(edge.rim), clear(edge.seam)
    # The shoulder's seam comes to it at the side, as far behind as the armhole's top, not where the U is the nearest to that.
    top = np.flatnonzero((ANGLES > np.radians(78)) & (ANGLES < np.radians(112)))
    return edge, ANGLES[top[np.abs(edge.seam[top, 1] - tip[1]).argmin()]]


def over_the_legs(cloth, m, how, legs, slope=0.06):
    """A shirt that ends lower than where the legs part hangs outside of the trousers there (farther up it is they that keep inside of it, `toon_legs.room_under`): where they stand farther
    off the body than it does it goes out over them, and from there up no steeper than cloth hangs."""
    body, step, (off, more, under) = m.body, 0.008, how.get("off_legs", (0.0040, 0.0095, 0.024))
    heights = np.arange(m.hem - under, m.hole[0][2] - 0.02, step)
    of = lambda places, *names: rounds(SimpleNamespace(points=places.at, triangles=places.triangles(*names)), body.origin, body.axes, heights)
    own, under = of(cloth, "front", "back"), of(legs)
    for row in range(len(heights) - 2, -1, -1):
        own[row] = np.where(np.isfinite(own[row]), own[row], own[row + 1])
    # Behind there is more room: at each step the seat goes out.
    room = how["thick"] + off + more * eased((np.abs(ANGLES) - np.radians(100)) / np.radians(30))
    more = np.nan_to_num(np.maximum(under + room - own, 0))
    beside = [np.roll(more, turn, axis=1) for turn in range(-6, 7)]
    more = softened(np.max(beside, axis=0), 14.0)
    for row in range(1, len(heights)):
        # In one line to the armpits: a seat that asks for six centimetres was carried up nearly whole and given back over the last four, and whoever is stout had a shelf under the shoulder blades.
        line = more[row - 1] * (1 - step / (heights[-1] - heights[row - 1]))
        more[row] = np.maximum(more[row], np.minimum(more[row - 1] - slope * step, line))
    more = np.maximum(more, 0) * eased((heights[-1] - heights) / 0.04)[:, None]
    if more.max() < 0.0005:
        return
    some = of_the_trunk(cloth)
    some = some[cloth.at[some, 2] < heights[-1]]
    places = cloth.at[some]
    out = (places - body.origin) * (1, 1, 0)
    cloth.at[some] += Rounds(body.origin, body.axes, heights, more).far(body.height(places), body.angle(places))[:, None] * unit(out)


# What hangs over trousers stands off the seat, the belly and the hips by so much at the hem (metres), at the most, and comes back to its own line so far up.
OFF_SEAT, OFF_BELLY, OFF_HIP, UP_TO = 0.012, 0.016, 0.007, 0.190


def drawn_near(cloth, m, legs, look, off, much, high):
    """What hangs on the trunk drawn in, where it stands off more than `off` metres from what is under it, body and trousers: by `much`(up, angle) of the way (0..1) at each place so many metres `up` from the
    hem, and none of it from `high` metres on. (The places it moved, how far up each lies, and their angles.)"""
    body = m.body
    heights = np.arange(m.hem - 0.024, m.hem + high + 0.02, 0.006)
    ring = lambda surface, *names: rounds(SimpleNamespace(points=surface.at, triangles=surface.triangles(*names)), body.origin, body.axes, heights)
    own, on = filled(ring(cloth, "front", "back")), [filled(rounds(without_arms(look), body.origin, body.axes, heights))]
    on += [ring(legs)] if legs is not None else []
    on = softened(spanned(filled(np.fmax.reduce(on))), 9.0, 1.5) + off
    some = of_the_trunk(cloth)
    some = some[cloth.at[some, 2] < heights[-1]]
    places = cloth.at[some]
    turn, tall = body.angle(places), body.height(places)
    rim = np.concatenate([m.front[0], m.back[0, 1:-1]])
    rim = rim[np.argsort(body.angle(cloth.at[rim]))]
    up = tall - np.interp(turn, body.angle(cloth.at[rim]), cloth.at[rim, 2], period=2 * np.pi)
    wide, near_ = Rounds(body.origin, body.axes, heights, own).far(tall, turn), Rounds(body.origin, body.axes, heights, on).far(tall, turn)
    cloth.at[some] += (much(up, turn) * np.minimum(near_ - wide, 0))[:, None] * unit((places - body.origin) * (1, 1, 0))
    return some, up, turn


def taut(heights, far):
    """The rounds of a body as cloth hangs on them that is drawn straight from what stands out higher up to what stands out lower down (the hull of each line that goes up it)."""
    out = far.copy()
    for low in range(len(heights) - 2):
        for high in range(low + 2, len(heights)):
            share = ((heights[low + 1:high] - heights[low]) / (heights[high] - heights[low]))[:, None]
            out[low + 1:high] = np.maximum(out[low + 1:high], far[low] + share * (far[high] - far[low]))
    return out


# How much of the hollow between chest and hips a top goes straight over, at the sides, in front and behind: the rest it follows.
OVER_THE_WAIST = (0.12, 0.50, 0.30)
# And how far off the hips its hem lies there, beside its own thickness.
ON_THE_HIPS = (0.0005, 0.0060, 0.0010)
# From how narrow a waist on, beside the hips, somebody is straight, and over how much that begins; and how far of the way the hem goes in under the seat.
STRAIGHT, UNDER_THE_SEAT = (0.80, 0.12), 0.75



def falls_soft(m, how):
    """Whether a top is of thin cloth that rests on the hips with its hem: a tee or a shirt. (Ribs hold themselves; rubber, the drill of a cook and a tailored jacket stand: drawn in at the edge they had a corner over
    it.) Its sides get their form on who stands and keep it (`toon_clothes.off_the_arms`)."""
    return not (how.get("ribbed") or how.get("closes") in ("snaps", "double") or hasattr(m, "lapel"))


def to_the_figure(cloth, m, how, legs, look, own, theirs):
    """A top that hangs on the figure under it: between the chest and the hips it goes a part of the way into the waist, farther off there than at the hem, and comes to rest on the hips. Led straight from under the
    arms to the hem it was a bell on who has a waist and a box on who has none, and nobody saw a body in it. What is moved are the smoothed rounds, so the folds stay. All of it on who stands (`own`, `theirs`: the
    weights of the cloth and of what is worn under it): as the legs come together the hips grow narrower, and a hem that lay on them at rest stood out beside them in two corners."""
    from toon_skirts import at_rest
    swing = how.get("swing")
    wide = (swing[0][1] if np.ndim(swing[0]) else swing[0]) if swing else 0.0
    much = 1 - 0.6 * eased((wide - 0.050) / 0.020)
    more, ease = 0.006 if how.get("closes") in ("snaps", "double") else 0.0, 0.012
    soft_ = falls_soft(m, how)
    if how.get("ribbed") or how.get("long"):
        ease += 0.007
    body, stood = m.body, SimpleNamespace(points=standing(cloth.at, own, look), triangles=cloth.triangles("front", "back"))
    hem = float(np.median(stood.points[np.concatenate([m.front[0], m.back[0]])][:, 2]))
    high = m.hole[:, 2].min() - hem
    heights = np.arange(hem - 0.024, hem + high + 0.004, 0.012)
    ring = lambda surface: rounds(surface, body.origin, body.axes, heights)
    skin = without_arms(look)
    under = filled(ring(SimpleNamespace(points=standing(skin.points, look.skin.weights, look), triangles=skin.triangles)))
    worn = ring(SimpleNamespace(points=standing(legs.at, theirs, look), triangles=legs.triangles()))
    under = softened(spanned(np.fmax(under, np.where(np.isfinite(worn).mean(axis=1)[:, None] > 0.6, worn, np.nan))), 12.0, 1.0)
    side, front, back = np.abs(np.sin(ANGLES)) ** 2, np.maximum(np.cos(ANGLES), 0) ** 2, np.maximum(-np.cos(ANGLES), 0) ** 2
    # Who has no waist at the sides has none that a shirt would show behind: it hangs there from the shoulder blades to the seat. Drawn into the small of the back it went out again to the hem like a bell.
    breadth = np.array([row[np.abs(np.sin(ANGLES)) > 0.95].mean() for row in under[(heights > hem + 0.04) & (heights < hem + 0.5 * high)]])
    straight = eased((breadth.min() / breadth[:max(1, len(breadth) // 4)].max() - STRAIGHT[0]) / STRAIGHT[1]) if soft_ else 0.0
    over, off = OVER_THE_WAIST[0] * side + OVER_THE_WAIST[1] * front + (OVER_THE_WAIST[2] + (0.85 - OVER_THE_WAIST[2]) * straight) * back, how["thick"] + more + ON_THE_HIPS[0] * side + ON_THE_HIPS[1] * front + ON_THE_HIPS[2] * back
    # Beside the hips it lies nearer than in front and behind: there the outline is, and what stands off in it is seen as a box.
    ease = ease * (1 - np.maximum(0.78 * side, 0.6 * back))
    up = (heights - hem)[:, None]
    # Just over the hem it falls out a little and in again: so one sees that it rests on the hips, and its edge does not go on as the side of a cone.
    near_ = under + over * (taut(heights, under) - under) + off + (ease + more) * eased((up - 0.012) / 0.050) + 0.4 * ease * np.exp(-0.5 * ((up - 0.052) / 0.022) ** 2)
    if soft_:
        # At the sides the edge lies on the hips by no more than its thickness, and what is over it falls to that in one line: with a soft roll above, it was sucked in at the waist and swelled over the hips like a skin.
        near_ = np.maximum(near_ - 0.0065 * side * (1 - eased((up - 0.010) / 0.036)), under + 0.6 * how["thick"] + 0.0010)
    # (Near its end it is taken as it is: evened out over the rows, with nothing below the last, the edge was told a finger narrower than it stood, and drawn in by so much too little.)
    met = filled(ring(stood))
    now, ends_ = softened(met, 9.0, 2.0, even=False), softened(met, 14.0, 0.0, even=False)
    if soft_:
        last = 1 - eased((up - 0.020) / 0.040)
        now = now + last * np.maximum(ends_ - now, 0)
    step = np.minimum(near_ - now, 0) * much * (1 - eased((up - high + 0.110) / 0.090))
    # The edge itself goes in as far as what is just over it: smoothed with nothing below it, it kept half of its corners.
    first = int(np.argmax(heights >= hem + 0.010))
    step[:first] = np.minimum(step[:first], step[first])
    some = of_the_trunk(cloth)
    some = some[stood.points[some, 2] < heights[-1]]
    places = stood.points[some]
    gone = Rounds(body.origin, body.axes, heights, softened(step, 14.0, 1.0, even=False)).far(body.height(places), body.angle(places))
    before = cloth.at[some].copy()
    after = at_rest(places + gone[:, None] * unit((places - body.origin) * (1, 1, 0)), own[some], look)
    # But with the legs apart it lies over the trousers as well: there it goes back as far as they need, and no farther out than it was.
    heights = np.arange(m.hem - 0.024, m.hem + high + 0.004, 0.012)
    under = rounds(SimpleNamespace(points=legs.at, triangles=legs.triangles()), body.origin, body.axes, heights)
    some_worn = np.isfinite(under).mean(axis=1) > 0.6
    if some_worn.any():
        under[~some_worn] = 0.0
        under[some_worn] = softened(spanned(filled(under[some_worn])), 9.0, 0.0)
        # (Behind a trifle more: there the seat goes out as soon as somebody bends.)
        turn = body.angle(after)
        need = Rounds(body.origin, body.axes, heights, under).far(body.height(after), turn) + how["thick"] * 0.5 + 0.0030 + 0.0030 * eased((np.abs((turn + np.pi) % (2 * np.pi) - np.pi) - np.radians(95)) / np.radians(30))
        far = lambda at: np.linalg.norm((at - body.origin) * (1, 1, 0), axis=1)
        back = np.clip(need - far(after), 0, np.maximum(far(before) - far(after), 0))
        after = after + back[:, None] * unit((after - body.origin) * (1, 1, 0))
    cloth.at[some] = after
    no_sharp_bend(cloth, m)
    if soft_:
        if "left" in cloth.pieces and not getattr(m, "skirt", None):
            # (Not without sleeves, where no seam is to be seen under the arm, nor a dress, which is cut to a waist.)
            m.straight = straight
            beside_the_trunk(cloth, m, how, legs, look, straight)
        calmed(cloth, m, how, legs, look, own, theirs)
        # Behind, its edge goes in a little under the seat: led on straight down from there it stood off the thighs.
        behind = lambda turn: eased((-np.cos(turn) - 0.10) / 0.60)
        drawn_near(cloth, m, legs, look, how["thick"] + 0.0040, lambda up, turn: UNDER_THE_SEAT * behind(turn) * (1 - eased((up - 0.008) / 0.050)), 0.070)
        # And beside the hips it stands off a trifle: there it goes over from what lies on the lap to what goes with the thighs, and as who sits turned the shorts came through it.
        aside = eased((np.abs(np.sin(body.angle(cloth.at[some]))) - 0.6) / 0.3) * (1 - eased((cloth.at[some, 2] - m.hem - 0.03) / 0.08))
        cloth.at[some] += BESIDE * aside[:, None] * unit((cloth.at[some] - body.origin) * (1, 1, 0))
        # (And not cut with a ruler: it hangs a few millimetres lower here than there.)
        cloth.at[some] += waved(cloth, m, some)
    elif how.get("ribbed"):
        # Heavy knit lies over a belly in one bow: each row bent as much as it may there, and the outline had corners.
        rows = int((m.front >= 0).all(axis=1).argmin()) - 1
        places = m.front[:rows + 1]
        for _ in range(5):
            at = cloth.at[places]
            step = 0.35 * ((at[:-2] + at[2:]) / 2 - at[1:-1]) * (1, 1, 0)
            step[:, [0, -1]] = 0
            cloth.at[places[1:-1]] += step
        cloth.at[places[1:-1].ravel()] = off_skin(look.skin, cloth.at[places[1:-1].ravel()], 0.0060)
    if not (soft_ or how.get("ribbed")):
        cloth.at[some] += waved(cloth, m, some)


# How far from the lower half of an armhole the cloth is evened out (metres).
NOTCH = 0.07


def beside_the_trunk(cloth, m, how, legs, look, straight, times=30):
    """The sides of a thin top from under the arms down in one line: round whom there is more under the arm than below it, the cloth went in beneath the armhole and out again to the belly, and as the arm went up a corner
    of it stood out of the outline there, in the colour of a stripe. Each place goes to between those over and under it, the less the more of a waist there is (`straight`: 1 for none):
    that is to be seen. Never into the skin, nor into what is worn under it."""
    rows = min(len(m.front), len(m.back))
    ring = np.concatenate([m.front[:rows], m.back[:rows, 1:-1]], axis=1)
    rows = int((ring >= 0).all(axis=1).argmin()) or len(ring)
    ring = ring[:rows]
    was = cloth.at.copy()
    tall = cloth.at[ring][..., 2]
    much = eased((np.abs(np.sin(m.body.angle(cloth.at[ring]))) - 0.35) / 0.35) * eased((tall - m.hem - 0.06) / 0.08) * straight
    much[[0, -1]] = 0
    skin, faces = without_arms(look), legs.triangles()
    worn = SimpleNamespace(points=legs.at, triangles=faces, normals=normals_of(legs.at, faces))
    for number in range(times):
        at = cloth.at[ring][..., :2]
        up, down = np.linalg.norm(at[2:] - at[1:-1], axis=-1) + np.abs(tall[2:] - tall[1:-1]), np.linalg.norm(at[:-2] - at[1:-1], axis=-1) + np.abs(tall[:-2] - tall[1:-1])
        share = (down / np.maximum(up + down, 1e-9))[..., None]
        step = np.zeros_like(at)
        step[1:-1] = (1 - share) * at[:-2] + share * at[2:] - at[1:-1]
        step = 0.5 * step + 0.25 * (np.roll(step, 1, axis=1) + np.roll(step, -1, axis=1))
        cloth.at[ring, :2] += 0.5 * much[..., None] * step
        if number % 10 == 9:
            some = ring[much > 0]
            cloth.at[some] = off_skin(worn, off_skin(skin, cloth.at[some], how["thick"] + 0.0030), how["thick"] + 0.0045)
    # And round the lower half of an armhole the cloth of the chest goes over into that under the arm without a step: with the arms down that was a hard notch at the end of the seam.
    hole = np.concatenate([m.left, m.right])
    low = hole[cloth.at[hole, 2] < cloth.at[hole, 2].min() + 0.05]
    inner = np.setdiff1d(panels_of(m), np.concatenate([hole, m.neck, m.front[0], m.back[0]]))
    far = np.sqrt(((cloth.at[inner][:, None] - cloth.at[low][None]) ** 2).sum(axis=2)).min(axis=1)
    inner, far = inner[far < NOTCH], far[far < NOTCH]
    edges, soft = cloth.edges("front", "back"), (1 - eased(far / NOTCH))[:, None]
    for _ in range(14):
        cloth.at[inner] += 0.5 * soft * (cloth.mean(cloth.at, edges)[inner] - cloth.at[inner]) * (1, 1, 0.3)
    off_arm(cloth, m, how)
    taken_along(cloth, m, was, panels_of(m))


def over_what_is_worn(cloth, m, legs, look, own, theirs, air=0.0070, times=6):
    """The trunk of a thin top off every point of what is worn under it, at rest and as one stands, on who has no waist (`m.straight`). Its own places off that surface are not enough: between two of
    them the edge of a waistband came through the cloth over stout hips. (`air`: as somebody moves the cloth goes with trunk and legs otherwise than a waistband does, and came 4 mm nearer.)"""
    was, faces, panels, edges = cloth.at.copy(), cloth.triangles("front", "back"), panels_of(m), cloth.edges("front", "back")
    for _ in range(times):
        lift, most = np.zeros_like(cloth.at), np.zeros(len(cloth.at))
        for at, points in ((cloth.at, legs.at), (standing(cloth.at, own, look), standing(legs.at, theirs, look))):
            # (Not at the hem: there the cloth ends.)
            points = points[points[:, 2] > at[np.concatenate([m.front[0], m.back[0]]), 2].max() + 0.015]
            if not len(points):
                continue
            triangle, shares, place = near(points, SimpleNamespace(points=at, triangles=faces))
            normal = unit((shares[:, :, None] * normals_of(at, faces)[faces[triangle]]).sum(axis=1))
            need = dot(points - place, normal) + air * m.straight
            for one in np.flatnonzero((need > 1e-5) & (need < 0.030)):
                for corner in faces[triangle[one]]:
                    if need[one] > most[corner]:
                        most[corner], lift[corner] = need[one], need[one] * normal[one]
        if not most.any():
            break
        cloth.at[panels] += np.where(most[:, None] > 0, lift, cloth.mean(lift, edges))[panels]
    taken_along(cloth, m, was, panels)


def panels_of(m):
    """The places of the trunk, front and back."""
    return np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))


def calmed(cloth, m, how, legs, look, own, theirs, high=0.11, times=14):
    """The lower part of a thin top without the small ups and downs it has from all it was laid over: it falls over the seat and the belly in one round, and its edge is one line. (Its second row stood out over the seat,
    the first went in again: from half behind one saw a flap with corners.) Never into what is worn under it, as it is made and on who stands; what is sewn on goes along."""
    was, faces = cloth.at.copy(), legs.triangles()
    rest, stood = (SimpleNamespace(points=points, triangles=faces, normals=normals_of(points, faces)) for points in (legs.at, standing(legs.at, theirs, look)))
    panels = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    much = 1 - eased((cloth.at[:, 2] - m.hem - high) / 0.09)
    for number in range(times):
        for grid in (m.front, m.back):
            rows = int((grid >= 0).all(axis=1).argmin()) or len(grid)
            at = cloth.at[grid[:rows]][..., :2]
            beside = np.zeros_like(at)
            beside[:, 1:-1] = (at[:, :-2] + at[:, 2:]) / 2 - at[:, 1:-1]
            over = np.zeros_like(at)
            over[1:-1] = (at[:-2] + at[2:]) / 2 - at[1:-1]
            # (The edge goes on as the rows over it come down.)
            over[0] = 0.5 * ((at[1] + 0.5 * (at[1] - at[2])) - at[0])
            step = 0.35 * much[grid[:rows]][..., None] * (over + 0.5 * beside)
            step[:, [0, -1]] = 0
            cloth.at[grid[:rows], :2] += step
            # (And no point in the edge: cut over the cleft of a seat it went down there by a finger, and what is turned in came out beside it.)
            tall = cloth.at[grid[:rows], 2]
            tall[:, 1:-1] += 0.35 * much[grid[:rows]][:, 1:-1] * ((tall[:, :-2] + tall[:, 2:]) / 2 - tall[:, 1:-1])
            cloth.at[grid[:rows], 2] = tall
        if number % 4 == 3 or number == times - 1:
            low = panels[was[panels, 2] < m.hem + high + 0.09]
            cloth.at[low] = off_skin(rest, cloth.at[low], how["thick"] + 0.0015)
            places = standing(cloth.at[low], own[low], look)
            cloth.at[low] += off_skin(stood, places, how["thick"] + 0.0020) - places
    taken_along(cloth, m, was, panels)


def taken_along(cloth, m, was, panels):
    """What is sewn on the trunk goes as far as the cloth under it went since it lay as in `was`."""
    sewn = np.setdiff1d(of_the_trunk(cloth), panels)
    if not len(sewn):
        return
    off = np.sqrt(((was[sewn][:, None] - was[panels][None]) ** 2).sum(axis=2))
    some = np.argpartition(off, 3, axis=1)[:, :4]
    share = 1 / (np.take_along_axis(off, some, axis=1) + 1e-5) ** 2
    cloth.at[sewn] += ((share / share.sum(axis=1, keepdims=True))[..., None] * (cloth.at - was)[panels[some]]).sum(axis=1)


def no_sharp_bend(cloth, m, most=(np.radians(7), np.radians(14)), times=12):
    """Where the cloth goes from the chest out over a belly it does so over a hand's breadth. In one row of the mesh, that where the armholes begin, it bent by five and twenty degrees, and in the light from the side that
    edge was a short dark dash on the chest. Only out, for under it is somebody: what lies in between its neighbours comes out itself, beside an edge the rows over and under it do (`most`: how much either may bend).
    Evenly along the row, and never at the hem or near the neck: the bend from a bust up to the root of a low collar is no fold in the cloth. What is sewn on goes along: a button stayed where it was, under the cloth."""
    # (One that is tied at the neck has no neckline: there it is its upper edge.)
    was, throat = cloth.at.copy(), cloth.at[np.concatenate([grid[-1][grid[-1] >= 0] for grid in (m.front, m.back)]) if m.neck is None else m.neck]
    far = np.sqrt(((cloth.at[:, None] - throat[None]) ** 2).sum(axis=2)).min(axis=1)
    may = eased((far - 0.030) / 0.060)
    for grid in (m.front, m.back):
        inner = grid[2:-5, 1:-1]
        # (Over the armpit the rows are narrower than below it.)
        there = (grid[1:-6, 1:-1] >= 0) & (grid[3:-4, 1:-1] >= 0) & (inner >= 0) & (grid[2:-5, :-2] >= 0) & (grid[2:-5, 2:] >= 0)
        for _ in range(times):
            normal = cloth.normals("front", "back")
            low, high = cloth.at[grid[1:-6, 1:-1]], cloth.at[grid[3:-4, 1:-1]]
            up, down = np.linalg.norm(high - cloth.at[inner], axis=2), np.linalg.norm(low - cloth.at[inner], axis=2)
            share = (down / np.maximum(up + down, 1e-9))[..., None]
            lies = dot((1 - share) * low + share * high - cloth.at[inner], normal[inner])
            long = 1 / np.maximum(up, 1e-4) + 1 / np.maximum(down, 1e-4)
            out, edge = (there * np.maximum(way * lies * long - limit, 0) / long for way, limit in zip((1, -1), most))
            out[1:] = np.maximum(out[1:], 0.5 * edge[:-1])
            out[:-1] = np.maximum(out[:-1], 0.5 * edge[1:])
            out = np.pad(out, ((0, 0), (1, 1)), mode="edge")
            out = 0.25 * out[:, :-2] + 0.5 * out[:, 1:-1] + 0.25 * out[:, 2:]
            cloth.at[inner[there]] += 0.6 * (may[inner] * out)[there][:, None] * normal[inner[there]]
    panels = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    taken_along(cloth, m, was, panels)


def waved(cloth, m, some, high=0.075):
    """How far each of `some` places of a top goes with the wave of its hem: the edge of cloth that hangs is no ring, it goes out and hangs lower where a fold runs into it and lies on between. Broad ones, no two
    alike, flat beside the hips, where the outline is."""
    at = cloth.at[some]
    turn, chance = m.body.angle(at), np.random.default_rng(int(round(1e4 * (m.hem + np.ptp(at[:, 0])))))
    wave = sum(share * np.sin(many * turn + chance.uniform(0, 2 * np.pi)) for many, share in ((3, 0.45), (5, 0.45), (8, 0.25)))
    fades = 1 - eased((at[:, 2] - m.hem) / high)
    out = 0.0050 * np.maximum(wave, 0) * np.cos(turn) ** 2
    return (fades * out)[:, None] * unit((at - m.body.origin) * (1, 1, 0)) - (fades * 0.0036 * np.maximum(wave, 0))[:, None] * UP


def on_the_seat(cloth, m, how, legs, look):
    """A top falls from the bust, the belly and the seat and comes in softly under them: led on in the straight line it stood off at the hem by a hand's breadth, a bell with a corner on each hip from in front,
    a tent from the side, and a stiff tail behind who sits. At the hem it lies near to what is under it, a little farther off in front, where it falls from the belly; one that swings out with a will (`swing` over
    three centimetres at the sides) keeps half of that."""
    swing = how.get("swing")
    wide = (swing[0][1] if np.ndim(swing[0]) else swing[0]) if swing else 0.0
    keeps = 0.5 * eased((wide - 0.050) / 0.020)
    behind, ahead = (eased((way * np.cos(ANGLES) - 0.10) / 0.60) for way in (-1, 1))
    # A coat keeps farther off: there is something under it.
    more = 0.010 if how.get("closes") in ("snaps", "double") else 0.0
    off = more + how["thick"] + OFF_SEAT * behind + OFF_BELLY * ahead + OFF_HIP * (1 - np.maximum(behind, ahead))
    drawn_near(cloth, m, legs, look, off, lambda up, turn: (1 - keeps) * 0.92 * (1 - eased((up - 0.015) / (UP_TO - 0.015))), UP_TO)


def room_for_the_hips(cloth, m, how, look, trousers=0.0085):
    """A top that ends on the hips is as wide there as the trousers it hangs over need (`trousers`, metres off the skin). Where it was not, they were pressed in under its hem and came out below it at both
    sides like ears."""
    body = without_arms(look)
    hips = SimpleNamespace(at=body.points + trousers * body.normals, triangles=lambda: body.triangles)
    over_the_legs(cloth, m, how, hips)
    m.inside = measured(cloth, m)


def narrow_inside(cloth, name, most=0.010, share=0.40):
    """What is folded in at the end of a short sleeve no deeper than `most` metres, nor than a `share` of the way up to the armhole there. Under the arm the sleeve is hardly longer than its hem is deep: the edge inside lay
    over the seam, went with the trunk, and as an arm went up it came out through the sleeve in white teeth."""
    grid, sleeve = cloth.pieces[f"{name} hem"].grid, cloth.pieces[name].grid
    long = dict(zip(sleeve[0], np.linalg.norm(np.diff(cloth.at[sleeve], axis=0), axis=2).sum(axis=0)))
    for number in range(grid.shape[1]):
        edge, lip = cloth.at[grid[0, number]], cloth.at[grid[1, number]]
        deep = np.linalg.norm(edge - lip)
        cloth.at[grid[0, number]] = lip + min(1.0, max(min(most, share * long[grid[3, number]]), 0.004) / max(deep, 1e-6)) * (edge - lip)


def folded_again(cloth, m, thick):
    """The hem of a top turned in anew after the cloth was drawn on the hips and the seat: the edge inside is as far up as it was, but along the cloth that lies over it now. Led straight up from the hem it
    came out through a seat that goes in and out there, as a ragged light line."""
    grid = cloth.pieces["hem"].grid
    at, normal = cloth.at, cloth.normals("front", "back")
    column = {place: (piece, number) for piece in (m.back, m.front) for number, place in enumerate(piece[0])}
    for number, place in enumerate(grid[3]):
        piece, beside = column[place]
        line = piece[:min(12, len(piece)), beside]
        line = line[line >= 0]
        far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(at[line], axis=0), axis=1))])
        deep = min(np.linalg.norm(at[grid[0, number]] - at[grid[1, number]]), 0.95 * far[-1])
        up = np.array([np.interp(deep, far, at[line, axis]) for axis in range(3)])
        out = unit(np.array([np.interp(deep, far, normal[line, axis]) for axis in range(3)]))
        at[grid[0, number]] = up - (thick + 0.0006) * out
        # And its lip as it was made: each place of it was drawn in by its own way, and the edge had steps where one row came out under the next.
        down = unit(at[line[0]] - at[line[1]])
        out = unit(normal[line[0]] - dot(normal[line[0]], down) * down)
        at[grid[2, number]], at[grid[1, number]] = at[line[0]] - 0.45 * thick * out + 0.42 * thick * down, at[line[0]] - thick * out + 0.05 * thick * down
    # The strip of the hem stands as far off the cloth again as it was sewn: carried along place by place it had sunk into it here and there, and its edge swallowed the stitches and left a grey notch behind.
    normal = cloth.normals("front", "back")
    for name, high in getattr(cloth, "rolls", {}).items():
        sewn_on(cloth, f"{name} hem roll", name, cloth.pieces[f"{name} hem roll"].uv, high, normal)


# How far over the trousers the front of a top lies on who sits, and how deep it sags between the thighs (metres); how much more of what it goes with the legs it has from the one on its own side than from the other, over the
# thigh and beside it: with more, its hem went steeply aslant at each step; and how far under the joint of the hip the lap begins (metres).
ON_A_THIGH, SAGS, ITS_OWN, LAP = 0.009, 0.015, (0.15, 0.6), 0.060
# The chair they all sit on (metres), and how far they lean back on it (degrees): who has a broad seat sits higher over it, with the thighs going down to the knees (`seated_at`).
CHAIR, LEANS = 0.39, 8.5
# How somebody goes as it is looked at, seen from the hips: how far up the one thigh and the other are (degrees; the first number is a share of how far as they sit, the second is added), how the shins lean, and how much
# that counts. First of all as they sit. On the way down they bend forward over thighs that are as high as they get, and what lay over those stood a hand over the lap afterwards, with the hands of who sits under it.
# Then as they come up, and at two moments of a step.
SITS = (((1, 0), (1, 0), (2, 2), 9.0), ((1, 24), (1, 24), (-20, -20), 0.7), ((1, -3), (1, -3), (-28, -28), 0.3), ((0.72, 0), (0.72, 0), (-34, -34), 0.3),
        ((0, 19), (0, -11), (1, -45), 1.0), ((0, 32), (0, -8), (-14, -13), 1.0), ((0, -11), (0, 19), (-45, 1), 0.5))
# How many times the share of the bones of the back is evened out over the belly (each time by half of what lies beside a place: a hand's breadth).
EVEN = 32
# How much worse it is that it lies under them than over them.
UNDER = 2.5
# How much of what its hem has of the hips, behind, goes to the thighs.
TAIL = 0.22
# How much farther off the hips it stands at the sides, near its hem (metres).
BESIDE = 0.0025


def seated_at(look):
    """How far up to the hips the thighs of somebody are who sits on a chair (degrees, 90 is square): the joint of the hip is as high over it as they have flesh under it, and the knee stays as high as it was."""
    hip, knee, at = look.joints["LeftUpLeg"], look.joints["LeftLeg"], look.skin.points
    at = at[(np.abs(at[:, 0] - hip[0]) < 0.05) & (np.abs(at[:, 2] - hip[2] + 0.085) < 0.115)] - hip
    under = (at @ np.array([0, np.sin(np.radians(75)), -np.cos(np.radians(75))])).max()
    return np.degrees(np.arccos(np.clip((CHAIR + under - knee[2]) / np.linalg.norm(knee - hip), 0, 0.6))) - LEANS


def over_the_thighs(at, legs, theirs, look, of_legs, its_own, parts=72):
    """How much of the shins each of the places `at` of a top goes with, so that it lies on the trousers (`legs`, their weights `theirs`, `of_legs`: which bones are those of the legs) or on the bare thighs of who sits, and as
    little under or over them as may be on the way down and at a step (`SITS`). Between the thighs the cloth spans from one to the other, with a shallow sag. Looked at from the side, round the joint of the hip: how far
    out the trousers are each way. (The shins of who sits stay upright: they carry the cloth forward and up with the knees and do not turn it. With the thighs, that turn, the hem was drawn back under the front of the
    trousers; and with both of both there were five bones for a place that holds four, and the front got dents.)"""
    hip = look.joints["LeftUpLeg"]
    flat, sheets = (lambda places: np.stack([hip[2] - places[..., 2], hip[1] - places[..., 1]], axis=-1)), []
    # (Before the end of short ones the thighs themselves, or the cloth sank between them there.)
    for points, faces, follow in ((legs.at, legs.triangles(), theirs), (look.skin.points, look.skin.triangles, look.skin.weights)):
        faces = faces[np.isfinite(points[faces]).all(axis=(1, 2))]
        share, used = follow[:, of_legs].sum(axis=1), np.unique(faces)
        used = used[(points[used, 1] < hip[1] + 0.06) & (points[used, 2] > hip[2] - 0.35) & (points[used, 2] < hip[2] + 0.03)]
        if follow is not theirs:
            used = used[share[used] > 0.8]
        sheets.append((points[used] + ON_A_THIGH * normals_of(np.nan_to_num(points), faces)[used], share[used]))
    places, share = (np.concatenate(both) for both in zip(*sheets))
    worn, lies, knee = flat(places), flat(at), flat(look.joints["LeftLeg"])
    across, centres = np.abs(places[:, 0]), np.linspace(0, 2.0 * abs(hip[0]), 21)
    way = lambda places: np.arctan2(places[..., 1], places[..., 0]) / (2 * np.pi) * parts + parts / 2
    # (Past the middle of a thigh as over it: beside the hips the trousers lie close under the cloth all the way up, and its corner was thrown up there.)
    column = np.interp(np.minimum(np.abs(at[:, 0]), 1.15 * abs(hip[0])), centres, np.arange(len(centres)))

    def turned(places, degrees):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        return np.stack([c * places[..., 0] - s * places[..., 1], s * places[..., 0] + c * places[..., 1]], axis=-1)

    shins = np.linspace(0, 0.4, 41)
    edge = (1 - eased((at[:, 2] - at[:, 2].min() - 0.03) / 0.05))[:, None]
    cost = 2e-5 * shins[None] * np.ones((len(at), 1))
    sits = seated_at(look)
    for one, other, (shin, second), counts in SITS:
        one, other = (share_ * sits + more for share_, more in (one, other))
        there = worn + share[:, None] * (turned(worn, one) - worn)
        # (Each way round as far out as the farthest of the cloth there, and no hollow where the mesh has no place.)
        out, sector = np.zeros((len(centres), parts)), np.floor(way(there)).astype(int) % parts
        for row, centre in enumerate(centres):
            # (Once they are well up the lap alone: what lies higher, in the bend of the hip, is gathered up between belly and thighs, out of sight behind the cloth that comes down there.)
            mine = (np.abs(across - centre) < 0.022) & ((one < 60) | (places[:, 2] < hip[2] - LAP))
            np.maximum.at(out[row], sector[mine], np.linalg.norm(there[mine], axis=1))
        out = np.maximum(out, 0.5 * (np.roll(out, 1, axis=1) + np.roll(out, -1, axis=1)) * (out == 0))
        if other > 0:
            # Between the thighs it spans from one to the other, once they are up.
            spans = np.maximum.accumulate((out * (centres < 1.25 * abs(hip[0]))[:, None])[::-1], axis=0)[::-1]
            out = np.maximum(out, spans - SAGS * (1 - eased(centres / (0.6 * abs(hip[0]))))[:, None])
        # (Of what goes with the legs the part `its_own` has it from the one on its side.)
        both = lambda first, last: its_own[:, None] * first + (1 - its_own[:, None]) * last
        on = both(turned(knee, one) + turned(lies - knee, shin), turned(knee, other) + turned(lies - knee, second)) - lies
        goes = lies[:, None] + shins[None, :, None] * on[:, None]
        here, low = way(goes) - 0.5, np.minimum(column.astype(int), len(centres) - 2)
        first, part = np.floor(here).astype(int), here - np.floor(here)
        ring = lambda row: (1 - part) * out[row[:, None], first % parts] + part * out[row[:, None], (first + 1) % parts]
        far = (1 - (column - low))[:, None] * ring(low) + (column - low)[:, None] * ring(low + 1)
        over = np.linalg.norm(goes, axis=2) - far
        under = np.maximum(0, -over)
        # (That it lies over them counts at the hem alone: higher up it hangs before the belly.)
        cost += counts * (UNDER * under ** 2 + edge * np.maximum(0, over * (far > 0)) ** 2)
    return shins[cost.argmin(axis=1)]


def on_the_lap(cloth, m, how, follow, legs, theirs, look):
    """The weights of a top that hangs over the legs, so that on who sits its hem comes to lie on the lap. In front each place goes with the shins by as much as brings it over the thighs as they come up level, no more (`over_the_thighs`): from
    the skin alone a shirt had it from the thigh at the sides and nothing in the middle, where the skin is that of the belly, and it dived between the legs in a point. And from the one leg to the other that changes
    over the whole breadth of the front: with each side on its own leg the hem stood in a hard arch over the thigh that was ahead at each step."""
    bones, joints = list(look.bones), look.joints
    left, right = (np.array([bone.startswith(side) and "Leg" in bone for bone in bones]) for side in ("Left", "Right"))
    hip, own = joints["LeftUpLeg"], follow.copy()
    some = of_the_trunk(cloth)
    some = some[np.isfinite(cloth.at[some]).all(axis=1)]
    at = cloth.at[some]
    front = eased((np.cos(m.body.angle(at)) + 0.35) / 0.90)
    old = own[some][:, left | right].sum(axis=1)
    own_side = ITS_OWN[0] + (ITS_OWN[1] - ITS_OWN[0]) * eased((np.abs(at[:, 0]) - abs(hip[0])) / 0.045)
    share = 0.5 + 0.5 * own_side * np.sin(0.5 * np.pi * np.clip(at[:, 0] / (1.15 * abs(hip[0])), -1, 1))
    shins = over_the_thighs(at, legs, theirs, look, left | right, np.maximum(share, 1 - share))
    # What it has of the shins, in front, and of either thigh, as it was, at the sides and behind.
    was = own[some][:, left].sum(axis=1) / np.maximum(old, 1e-9)
    wanted = np.concatenate([(front * shins)[:, None], ((1 - front) * old)[:, None] * np.stack([was, 1 - was], axis=1), share[:, None]], axis=1)
    values, edges, trunk = np.zeros((len(cloth.at), 4)), cloth.edges(), np.zeros(len(cloth.at), bool)
    values[some], trunk[some] = wanted, True
    for _ in range(20):
        values[some] = 0.5 * values[some] + 0.5 * cloth.mean(values, edges)[some]
    # (Not over the seat: there it goes as the trousers do, and evened out the tail of who sits stood off them with a dark gap at its corners.)
    seat = (eased((-np.cos(m.body.angle(at)) - 0.05) / 0.45) * (old > 1e-6))[:, None]
    # (And near its hem by more than they: it hangs, and with the hips alone it stood off the thighs behind like a bell on who leans, by a hand's breadth.)
    tail = TAIL * eased((m.hem + 0.15 - at[:, 2]) / 0.13) * eased((hip[2] - m.hem) / 0.05)
    hangs = tail * (1 - old) * eased(old / 0.05)
    # (From the one to the other over the breadth of the seat: split in the middle as the trousers are, its two halves went through one another there as the legs came together.)
    halves = 0.5 + 0.5 * np.sin(0.5 * np.pi * np.clip(at[:, 0] / (1.15 * abs(hip[0])), -1, 1))
    shins, ours, theirs_, share = ((1 - seat) * values[some] + seat * np.stack([0 * old, old * was + hangs * halves, old * (1 - was) + hangs * (1 - halves), 0.5 + 0 * old], axis=1)).T
    now = shins + ours + theirs_
    rest = own[some].copy()
    rest[:, left | right] = 0
    # (Four bones hold a place: what lies on the lap has none to spare for the back.)
    backs = [bones.index(bone) for bone in ("Spine", "Spine1", "Spine2") if bone in bones]
    lies = eased(now / 0.06) * front

    def on_the_hips(shares, much):
        """That much of what the bones of the back have goes to the hips."""
        shares[:, bones.index("Hips")] += much * shares[:, backs].sum(axis=1)
        shares[:, backs] *= (1 - much)[:, None]
    # (Nor do they turn its lower end over the hips: as somebody who sits looked round, the side of the hem was drawn off the thigh and the shorts came out through it.)
    on_the_hips(rest, np.maximum(lies, eased((m.hem + 0.22 - at[:, 2]) / 0.20)))
    # (What it has less of the legs the hips get: dealt out among the rest, a little of a forearm that hangs beside a broad hip became a third, and the side of the shirt went in with the arm.)
    rest *= np.minimum(1, (1 - now) / np.maximum(rest.sum(axis=1), 1e-9))[:, None]
    rest[:, bones.index("Hips")] += 1 - now - rest.sum(axis=1)
    # Nor does a raised arm pull at the side of a shirt a hand under the armpit: what the joint of the shoulder had there goes to the back. It drew the cloth up in a corner, and a stripe with it.
    pulls = np.array(["ShoulderHelper" in bone or bone.endswith("Arm") for bone in bones])
    gives = eased((look.pit - 0.004 - at[:, 2]) / 0.045) * rest[:, pulls].sum(axis=1)
    held = rest[:, backs].sum(axis=1)
    gives = np.where(held > 1e-6, gives, 0)
    rest[:, pulls] *= (1 - gives / np.maximum(rest[:, pulls].sum(axis=1), 1e-9))[:, None]
    rest[:, backs] *= (1 + gives / np.maximum(held, 1e-9))[:, None]
    # And from there up the back gets its share by little at a time. It went from nothing to a half within three centimetres, a foot ahead of the joints on who has a belly: as soon as a movement tipped them
    # the cloth was pushed together there in a crumpled ridge, and a stripe had a ragged edge.
    trunk_ = backs + [bones.index("Hips")]
    whole = rest[:, trunk_].sum(axis=1)[:, None]
    even = np.zeros((len(cloth.at), len(bones)))
    even[np.ix_(some, trunk_)] = rest[:, trunk_] / np.maximum(whole, 1e-9)
    for _ in range(EVEN):
        beside_ = 0.5 * even[some] + 0.5 * cloth.mean(even, edges)[some]
        on_the_hips(beside_, 0.2 * lies)
        even[some] = beside_
    low = (1 - eased((at[:, 2] - look.pit + 0.04) / 0.10)) * np.maximum(front, eased((at[:, 2] - hip[2] - 0.04) / 0.08))
    rest[:, trunk_] = (1 - low)[:, None] * rest[:, trunk_] + low[:, None] * whole * even[np.ix_(some, trunk_)]
    for side, thigh, part in (("Left", ours, share), ("Right", theirs_, 1 - share)):
        rest[:, bones.index(side + "UpLeg")], rest[:, bones.index(side + "Leg")] = thigh, shins * part
    own[some] = strongest(rest)
    own[some] = strongest(front[:, None] * own[some] + (1 - front)[:, None] * clear_in_a_step(cloth, some, own, legs, theirs, look)[some])
    # (And as somebody sits, where it goes over the seat: there the trousers came through it, for they are thicker than shorts.)
    own[some] = strongest((1 - seat) * own[some] + seat * clear_in_a_step(cloth, some, own, legs, theirs, look, step=(82, 82))[some])
    # And the edge that is folded in and what is sewn on go as the cloth they lie on: evened out each by itself, the strip with the buttons sank into the shirt at a step.
    rest = np.setdiff1d(np.concatenate([some, cloth.pieces["hem"].grid[cloth.pieces["hem"].grid >= 0]]), np.concatenate([m.front.ravel(), m.back.ravel()]))
    faces = cloth.triangles("front", "back")
    triangle, shares, _ = near(cloth.at[rest], SimpleNamespace(points=cloth.at, triangles=faces))
    own[rest] = strongest((shares[:, :, None] * own[faces[triangle]]).sum(axis=1))
    # And who stands looks as before: the legs come together from how they are at rest, the shins otherwise than the thighs, and the cloth that goes with them was drawn in and back, and the shorts came through it.
    sound = np.isfinite(cloth.at).all(axis=1) & (np.abs(own - follow).sum(axis=1) > 1e-6)
    stood = at_ease(cloth.at[sound], follow[sound], look)
    upright, was = standing(cloth.at[sound], follow[sound], look), cloth.at.copy()
    for _ in range(3):
        cloth.at[sound] += stood - at_ease(cloth.at[sound], own[sound], look)
    # (With the legs turned as one the hem was three millimetres lower in front than at the sides: it is drawn up by most of that.)
    # (By the legs alone: what the side has less of the shoulder is no matter of the hem.)
    legged = eased((own + follow)[sound][:, left | right].sum(axis=1) / 0.02)
    cloth.at[sound, 2] += np.clip(0.7 * legged * (upright - standing(cloth.at[sound], own[sound], look))[:, 2], -0.0025, 0.0025)
    cloth.at[rest] = was[rest] + (shares[:, :, None] * (cloth.at - was)[faces[triangle]]).sum(axis=1)
    return own


def at_ease(points, follow, look, back=(1.4, 2.2), less=0.55):
    """Places of the clothes on somebody who just stands, with the thighs and the shins each by themselves (`standing` turns a leg as one): the thighs come together and lean `back` a little (degrees), the knees with
    them, and the shins are turned in by so much `less` and lean as well. Measured on the movement in which they stand."""
    bones, out, taken = list(look.bones), np.zeros(points.shape), np.zeros(len(points))
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        hip, knee = look.joints[side + "UpLeg"], look.joints[side + "Leg"]
        inward = np.arctan2(sign * (knee - hip)[0], -(knee - hip)[2])

        def turned(much, tilt):
            a, b = sign * much, -np.radians(tilt)
            return np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

        thigh, shin = turned(inward, back[0]), turned(less * inward, -back[1])
        for number, bone in enumerate(bones):
            if bone.startswith(side) and any(word in bone for word in ("Leg", "Foot", "Toe")):
                share = follow[:, number]
                out += share[:, None] * (hip + (points - hip) @ thigh.T if bone == side + "UpLeg" else hip + thigh @ (knee - hip) + (points - knee) @ shin.T)
                taken += share
    return out + (1 - taken)[:, None] * points


def in_a_step(points, follow, look, left, right):
    """Places of the clothes with one thigh ahead and the other behind (the turns of both, degrees)."""
    bones, out, taken = list(look.bones), np.zeros(points.shape), np.zeros(len(points))
    for side, turn in (("Left", left), ("Right", right)):
        share = follow[:, [bone.startswith(side) and "Leg" in bone or bone.startswith(side + "Foot") or bone.startswith(side + "Toe") for bone in bones]].sum(axis=1)
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        hip = look.joints[side + "UpLeg"]
        out += share[:, None] * (hip + (points - hip) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]).T)
        taken += share
    return out + (1 - taken)[:, None] * points


def clear_in_a_step(cloth, some, follow, legs, theirs, look, gap=0.005, step=(30, -20), rounds_=7, even=10):
    """The weights of a top so that the trousers do not come out through it as somebody walks: where they would, it goes as they do under it, and what is beside that a part of it."""
    faces = legs.triangles()
    faces = faces[np.isfinite(legs.at[faces]).all(axis=(1, 2))]
    worn = SimpleNamespace(points=legs.at, triangles=faces)
    triangle, shares, place = near(cloth.at[some], worn)
    beside_ = np.linalg.norm(cloth.at[some] - place, axis=1) < 0.060
    much, edges, out = np.zeros((len(cloth.at), 1)), cloth.edges(), follow.copy()
    # (Evened out over the cloth: over the fork the nearest place is of the one leg here and of the other a finger beside it, and the tail of a coat was torn into a step there.)
    below = follow.copy()
    below[some] = (shares[:, :, None] * theirs[faces[triangle]]).sum(axis=1)
    for _ in range(even):
        below[some] = 0.4 * below[some] + 0.6 * cloth.mean(below, edges)[some]
    under = below[some] / below[some].sum(axis=1, keepdims=True)
    for _ in range(rounds_):
        found = np.zeros(len(some))
        for turns in (step, step[::-1]):
            there = SimpleNamespace(points=in_a_step(legs.at, theirs, look, *turns), triangles=faces)
            there.normals = normals_of(there.points, faces)
            at = in_a_step(cloth.at[some], out[some], look, *turns)
            triangle, shares, place = near(at, there)
            over = dot(at - place, unit((shares[:, :, None] * there.normals[faces[triangle]]).sum(axis=1)))
            found = np.maximum(found, ((over < gap) & (over > -0.05) & (np.linalg.norm(at - place, axis=1) < 0.05) & beside_) * np.clip((gap - over) / 0.010, 0.3, 1))
        if not found.any():
            break
        much[some, 0] = np.minimum(1, much[some, 0] + 0.6 * found)
        for _ in range(2):
            much[some] = np.maximum(much[some], 0.8 * cloth.mean(much, edges)[some])
        out[some] = strongest((1 - much[some]) * follow[some] + much[some] * under)
    return out


def with_the_arm(cloth, how, follow, stiff=0.024):
    """The weights of a top whose short sleeves go with the arms: their hem and what is beside it (`stiff` metres) wholly, as it goes round the arm on its outer side, and from there to the seam of the armhole evenly
    more as they did. Under the arm half of the hem went with the trunk, and as an arm went up the trim was drawn out there into a broad pale band, with the lining in sight."""
    if how.get("long"):
        return follow
    out = follow.copy()
    for side in ("left", "right"):
        if side not in cloth.pieces:
            continue
        grid = cloth.pieces[side].grid
        whole = out[grid[0]]
        most = whole.max(axis=1)
        whole = whole[most >= np.quantile(most, 0.5)].mean(axis=0)
        gone = np.concatenate([np.zeros((1, grid.shape[1])), np.cumsum(np.linalg.norm(np.diff(cloth.at[grid], axis=0), axis=2), axis=0)])
        share = 1 - eased((gone - stiff) / np.maximum(gone[-1] - stiff, 0.010))[..., None]
        out[grid] = share * whole + (1 - share) * out[grid]
        for name, piece in cloth.pieces.items():
            if name.startswith(side + " ") and name not in cloth.upon:
                # What is folded in goes as the sleeve over it, or its edge came out through that.
                rest = np.setdiff1d(piece.grid[piece.grid >= 0], grid)
                faces = cloth.triangles(side)
                triangle, shares, _ = near(cloth.at[rest], SimpleNamespace(points=cloth.at, triangles=faces))
                out[rest] = (shares[:, :, None] * out[faces[triangle]]).sum(axis=1)
    return strongest(out)


def of_the_trunk(cloth):
    """The places of a top but for its sleeves and what stands round the neck."""
    return np.unique(np.concatenate([piece.grid[piece.grid >= 0] for name, piece in cloth.pieces.items() if name.split(" ")[0] not in ("left", "right", "band", "collar", "bib")]))


def level_hem(cloth, m, stood, tail=(0.0, 2), high=0.17, bell=False, mean=False):
    """The hem of a top drawn so that it is level on who stands: a body is made with its legs apart, and as they come together what hangs beside the hips goes down by a finger or two. With a
    `tail` it goes up in a bow to the seams at the sides: by how much (metres), and how near to them it begins to (2: all the way, as a tee hangs on hips, 8: the tail of a shirt).
    `stood` are the places of the cloth on who stands. What hangs straight goes up as it is; a `bell` is cut shorter, so its places go up along its own surface: carried up as it was, its
    widest part would lie where the hips are not so wide yet, and stand off them like a box. It ends as high as it does in front, or, a skirt, as in the `mean`."""
    ring = np.concatenate([m.front[0], m.back[0, 1:-1]])
    turn, z = m.body.angle(cloth.at[ring]), stood[ring, 2]
    ahead = np.abs(turn) < np.radians(25)
    order = np.argsort(turn)
    need = (z if mean else z[ahead]).mean() + tail[0] * np.abs(np.sin(ANGLES)) ** tail[1] - np.interp(ANGLES, turn[order], z[order], period=2 * np.pi)
    need = softened(need[None], 9.0)[0]
    some = of_the_trunk(cloth)
    some = some[cloth.at[some, 2] < m.hem + high]
    places = cloth.at[some]
    up = np.interp(m.body.angle(places), ANGLES, need, period=2 * np.pi) * eased((m.hem + high - places[:, 2]) / high)
    if bell:
        body, heights = m.body, np.arange(m.hem - 0.012, m.hem + high + 0.060, 0.004)
        trunk = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back"))
        own = Rounds(body.origin, body.axes, heights, filled(rounds(trunk, body.origin, body.axes, heights)))
        turn, tall = body.angle(places), body.height(places)
        cloth.at[some] += (own.far(tall + up, turn) - own.far(tall, turn))[:, None] * unit((places - body.origin) * (1, 1, 0))
    cloth.at[some, 2] += up


def along_itself(line, far):
    """A closed line evened out along itself: each place the mean of what lies about `far` metres to each side of it."""
    step = np.linalg.norm(np.roll(line, -1, axis=0) - line, axis=1)
    way = np.concatenate([[0.0], np.cumsum(step)])
    even = np.linspace(0, way[-1], 721)[:-1]
    placed = np.stack([np.interp(even, way, np.append(line[:, axis], line[0, axis])) for axis in range(3)], axis=1)
    kept = np.exp(-0.5 * (2 * np.pi * np.fft.rfftfreq(720, way[-1] / 720) * far) ** 2)
    return np.fft.irfft(np.fft.rfft(placed, axis=0) * kept[:, None], 720, axis=0)


def into_the_skin(skin, line, outward, deep):
    """The free edge of a band drawn on inward until all of it lies `deep` metres in the skin, what is beside it with it. Over a hollow of the neck it ended in the air, and the big muscle
    beside that cut it off in steps."""
    way = -unit(softened(outward.T, 9.0, even=False).T)
    steps = np.arange(-round(0.03 * len(line)), round(0.03 * len(line)) + 1)
    beside = lambda values: np.stack([np.roll(values, step) for step in steps])
    far = np.zeros(len(line))
    for _ in range(5):
        _, over, there = over_the(skin, line + far[:, None] * way)
        need = np.where(there, np.clip(over + deep, 0, 0.008), 0)
        if need.max() < 5e-4:
            break
        far += beside(beside(need).max(axis=0)).mean(axis=0)
    return line + np.minimum(far, 0.025)[:, None] * way


def lowered(ring, much):
    """The neckline of who has a short neck: in front `much` metres farther down, a quarter of it all round, the rest by leaning forward about the nape, as a collar lies on somebody stout."""
    back, front = ring[ring[:, 1].argmax()], ring[ring[:, 1].argmin()]
    angle = np.arctan2(0.75 * much, np.linalg.norm((front - back)[1:]))
    c, s, at = np.cos(angle), np.sin(angle), ring - back
    return back + np.stack([at[:, 0], c * at[:, 1] - s * at[:, 2], s * at[:, 1] + c * at[:, 2]], axis=1) - (0, 0, 0.25 * much)


def stood(look, how, _):
    """A band that stands on the neck itself. (`seen`: how much of the neck shows in front between the jaw and its upper edge, at the least, in metres. All stand-up collars were as high on who has hardly a neck:
    they ended at the jaw, nobody saw a neck in them, and on a stout man the cloth before the throat went up over his chin. The neckline goes down for it, and the band is a little lower as well.)"""
    if how.get("seen") and getattr(look, "whole", False):
        free = float(jaw_over(look, neck_rounds(look, look.collar))(0.0))
        if "stand" not in how:
            how["band_behind"] = how["band"]
            how["band"] = float(np.clip(0.75 * (free - how["seen"]) - how["band_up"], 0.62 * how["band"], how["band"]))
        much = float(np.clip(how["seen"] + how["band_up"] + (how["band"] if "stand" not in how else 0.6 * how["stand"][0]) - free, 0, 0.045))
        look = SimpleNamespace(**{**vars(look), "collar": lowered(look.collar, much)})
        neck = neck_rounds(look, look.collar)
        if "stand" not in how:
            # Over a bust the plane of so low a neckline lies nearly along the breast: there the seam goes up to where the neck begins, out of the bend between the two, and the upper edge stays.
            ahead, step = np.radians(np.arange(-60, 61, 10.0)), 0.003
            tries = how["band_up"] + np.arange(0, 0.36 * how["band"], 0.001)
            goes_out = np.array([(neck.far(up, ahead) - neck.far(up + step, ahead)).max() / step for up in tries])
            still = np.flatnonzero(goes_out < 4.0)
            seam = float(tries[still[0]] if len(still) else tries[-1])
            how["hood_up"], how["band_up"], how["band"] = how["band_up"], seam, max(how["band"] - (seam - how["band_up"]), 0.0135)
        return neck, np.radians(96)
    return neck_rounds(look, look.collar, how["polo"][1] - 0.008 if how.get("polo") else -0.03), np.radians(96)


# What the word `neck` says of a top: how its neckline is found, as (the rounds of the neck or an `Edge`, the angle at which the seams on the shoulders end there).
NECKS = {"high": stood, "crew": crewed, "round": rounded, "scoop": scooped}


class Neck(Rounds):
    """The rounds of a neck. It leans back from the axis they are measured from, that is square to the collar: `middles` has the middle of each of them (metres to the
    front). A round is made even about its own: as numbers about the axis it has a corner on either side behind, and the band stood out in one there."""

    def __init__(self, origin, axes, heights, radius, waves=2.6):
        middles = softened((radius[:, len(ANGLES) // 2] - radius[:, 0])[:, None] / 2, 99.0, 2.0, even=False)[:, 0]
        own = np.stack([self.seen_from(line, middle) for line, middle in zip(radius, middles)])
        own = softened(own, waves, 1.0)
        super().__init__(origin, axes, heights, np.stack([self.seen_from(line, -middle) for line, middle in zip(own, middles)]))
        self.middles = middles

    @staticmethod
    def seen_from(line, middle):
        """A round (its radius at `ANGLES`) as it is measured from a place `middle` metres farther to the front."""
        aside, ahead = line * np.sin(ANGLES), line * np.cos(ANGLES) - middle
        turn = np.arctan2(aside, ahead)
        order = np.argsort(turn)
        return np.interp(ANGLES, turn[order], np.hypot(aside, ahead)[order], period=2 * np.pi)

    def up(self, turn, start, height):
        """The angle about the axis at which a line that goes up the neck from the angle `turn` at the height `start` is at another height."""
        middle = lambda at_: np.interp(at_, self.heights, self.middles)
        far = self.far(np.full(turn.shape, start), turn)
        own = np.arctan2(far * np.sin(turn), far * np.cos(turn) - middle(start))
        there = turn
        for _ in range(4):
            far = self.far(np.full(turn.shape, height), there)
            out = np.hypot(far * np.sin(there), far * np.cos(there) - middle(height))
            there = np.arctan2(out * np.sin(own), out * np.cos(own) + middle(height))
        return there


def neck_rounds(look, ring, low=-0.03):
    """The skin of the neck as rounds about its own axis from `low` up, height 0 at the plane the old collar lay in (`ring`, its open edge)."""
    middle = ring.mean(axis=0)
    turn = np.linalg.svd(ring - middle)[2][2]
    turn = unit(turn * np.sign(turn[2]) * np.array([0.0, 1.0, 1.0]))
    axes, middle = axes_of(turn), middle * (0, 1, 1)
    but = but_the_chin if getattr(look, "low_chin", False) else lambda far: far
    for _ in range(3):
        far = softened(filled(but(rounds(look.skin, middle, axes, [0.0], outer=False))), 5.0)
        found = Rounds(middle, axes, [0.0, 1.0], np.repeat(far, 2, axis=0)).at(0.0, ANGLES)
        middle = found.mean(axis=0)
    heights = np.arange(low, 0.0401, 0.002)
    radius = but(rounds(look.skin, middle, axes, heights, outer=False))
    neck = Neck(middle, axes, heights, softened(filled(radius), 8.0, 1.0))
    if not (getattr(look, "whole", False) and hasattr(look.skin, "weights")):
        return neck
    # Farther up, for a collar that stands: the neck as long as it is one, and over the jaw it goes on as it was under it.
    high = np.arange(heights[-1] + 0.002, 0.0901, 0.002)
    begins = jaw_over(look, neck)(ANGLES) - 0.004
    more = rounds(look.skin, middle, axes, high, outer=False)
    last = neck.radius[-1].copy()
    for row, height in enumerate(high):
        # No faster than a neck widens: what is met above it is the head.
        here = np.where((height < begins) & np.isfinite(more[row]), more[row], last)
        more[row] = last = np.clip(here, last - 0.002, last + 0.0012)
    neck.heights, neck.radius = np.concatenate([heights, high]), np.concatenate([neck.radius, softened(more, 6.0, 2.0)])
    neck.middles = np.concatenate([neck.middles, np.full(len(high), neck.middles[-1])])
    return neck


def hips_begin(look, share):
    """The height under the waist where the old clothes have gone `share` (0..1) of the way from there to the widest of the hips."""
    trunk = SimpleNamespace(points=look.top.points, triangles=look.top.triangles[look.top.part[look.top.triangles].max(axis=1) == 0])
    middle = np.array([0.0, float(np.mean(trunk.points[np.unique(trunk.triangles)][:, 1])), 0.0])
    heights = np.arange(look.joints["LeftUpLeg"][2] - 0.03, look.pit, 0.005)
    # Over the edge of the shorts the top is asked, below its own hem the shorts.
    wide = [softened(filled(rounds(surface, middle, axes_of(UP), heights)), 6.0, 2.0) @ np.abs(np.sin(ANGLES)) for surface in (trunk, look.bottom)]
    lowest = trunk.points[np.unique(trunk.triangles)][:, 2].min() + 0.012
    line = np.where(heights > lowest, wide[0], wide[1])
    waist = int(line.argmin())
    hips = int(line[:waist + 1].argmax())
    under = np.flatnonzero(line[hips:waist + 1] >= line[waist] + share * (line[hips] - line[waist])) + hips
    return max(float(heights[under.max()]), lowest) if waist > hips else lowest


# The bones of the arms, those that help at elbow and wrist among them: with these left out an elbow beside the waist was taken for the waist.
ARM = tuple(side + part for side in ("Left", "Right") for part in ("Arm", "ForeArm", "Hand", "ElbowHelper", "WristHelper"))


def without_arms(look, most=0.3):
    """The skin but for the arms, whose hands hang beside the hips: what goes with them by less than the share `most`."""
    arms = look.skin.weights[:, [number for number, bone in enumerate(look.bones) if bone.startswith(ARM)]].sum(axis=1)
    return SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles[(arms[look.skin.triangles] < most).all(axis=1)], normals=getattr(look.skin, "normals", None))


def farther_out(surface, ring, far):
    """A closed line of places moved away from its middle, along a surface, by `far` metres: the neckline of what is worn over a collar."""
    triangle, shares, _ = near(ring, surface)
    normal = unit((shares[:, :, None] * normals_of(surface.points, surface.triangles)[surface.triangles[triangle]]).sum(axis=1))
    out = unit(np.cross(unit(np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)), normal))
    out *= np.sign(dot(out, ring - ring.mean(axis=0)).sum())
    return laid_on(surface, ring + far * out, 0.001)


def cut_top(look, how):
    """The places of a top on this body: `look` is what `gathered` found."""
    across, under, seam, low, high = (how[word] for word in ("across", "under", "seam", "low", "high"))
    cloth, front, back, left, right, neck = panels(across, under, seam, low, high)
    at, rows, joints = cloth.at, low + high, look.joints
    old = look.top
    # The trunk in rounds, from the old garment without its sleeves.
    trunk = SimpleNamespace(points=old.points, triangles=old.triangles[old.part[old.triangles].max(axis=1) == 0])
    lowest = trunk.points[np.unique(trunk.triangles)][:, 2].min()
    # Over old shorts or trousers that stay the hem comes down as far as they need it: there is no skin above their edge.
    if how.get("hem_at"):
        hem = stands_at(look, how["hem_at"])
    elif "under_hips" in how:
        # As shares of the height from soles to crown one tee ends at .51 on long trunks and at .55 on short ones; from the joints of the hips it is as far down on everybody.
        hem = joints["LeftUpLeg"][2] - how["under_hips"] * (stands_at(look, 1.0) - stands_at(look, 0.0))
    else:
        hem = hips_begin(look, how["hem"]) if how["hem"] else lowest + 0.012
    hem = min(hem, how.get("covers", np.inf))
    if "over_knee" in how:
        hem = joints["LeftLeg"][2] + how["over_knee"]
    # (`lower`: the same for one of our own figures, told with their cuts and not with the garment.)
    # (`docked`: what is cut off a tail that nobody sees, or its end shows through the skirt over it.)
    hem -= how.get("longer", 0.0) + how.get("lower", 0.0) - how.get("docked", 0.0)
    heights = np.arange(min(lowest, hem) - 0.01, joints["LeftArm"][2] + 0.02, 0.01)
    middle = np.array([0.0, float(np.mean(trunk.points[np.unique(trunk.triangles)][:, 1])), 0.0])
    was = rounds(trunk, middle, axes_of(UP), heights)
    if getattr(look, "whole", False):
        # Under the hem of the old top it is the skin that tells how wide the hips are, wherever the file has all of it.
        was = np.fmax(was, np.where(heights[:, None] < lowest + 0.012, spanned(filled(rounds(without_arms(look), middle, axes_of(UP), heights))) + AIR, np.nan))
    was = filled(was)
    radius = softened(was, how["waves"], 2.0)
    # In front it falls straighter; at the sides and behind it goes in with the waist, else a top is a box, and the hips jump out under it.
    fall, hang = how.get("fall", 0.0), all_round(*how["hang"])
    waist = waist_of(heights, was, radius, hem, look.pit - 0.02, how["waist"]) if how.get("skirt") else None
    if how.get("box"):
        # (From under the armpit: there the old garment goes out into its sleeve, and farther up it is as wide as the shoulders.)
        radius = boxed(heights, radius, hem, look.pit - 0.10 * (look.pit - hem), all_round(*how["box"]), of_all_sides(how.get("drawn", 0.0)))
    else:
        radius = hanging(heights, radius, hang + (1 - hang) * fall, waist[1] if waist else hem)
    radius = softened(radius, 99.0, 1.5)
    if "broad" in how and "falls" not in how:
        radius = as_broad(look, heights, radius, hem, how["broad"], how["ease"] + how["thick"])
    if "falls" in how:
        radius = falling(look, heights, radius, was, hem, *how["falls"])
    elif how.get("swing"):
        radius = swinging(look, heights, radius, was, hem, *how["swing"], taken=how.get("taken", 0.0), cone=how.get("cone", 0.0))
        if how.get("paunch"):
            # In front round over a small belly, the most a third of the way up; behind one soft line down from the shoulder blades, by the share `plain_back`.
            up = np.clip((heights - hem) / (look.pit - hem), 0, 1)
            radius = radius + (how["paunch"] * np.sin(np.pi * up ** 0.65) ** 1.5)[:, None] * np.maximum(np.cos(ANGLES), 0) ** 1.5
            blades = min(int(np.searchsorted(heights, look.pit)), len(heights) - 1)
            low_ = min(int(np.searchsorted(heights, hem)), blades)
            line = radius[low_] + up[:, None] * (radius[blades] - radius[low_])
            behind = how.get("plain_back", 0.0) * np.maximum(-np.cos(ANGLES), 0) ** 1.5 * (np.arange(len(heights)) < blades)[:, None]
            radius = radius + behind * np.maximum(line - radius, 0)
    if waist:
        flare, wave, count = how["skirt"]
        radius = over_hips(look, heights, skirted(heights, radius, waist[1], hem, flare), middle, waist[1], hem)
        # In waves that grow on the way down, at the hem by this share of how wide it is there.
        radius += wave * np.nanmean(radius[np.searchsorted(heights, hem)]) * np.clip((waist[1] - heights) / (waist[1] - hem), 0, 1.1)[:, None] ** 1.3 * np.cos(count * ANGLES)
    waist = None if how.get("swing") else waist_of(heights, was, radius, hem, look.pit - 0.02, how["waist"], fall)
    if "over_knee" in how and waist and not how.get("skirt"):
        radius = over_hips(look, heights, radius, middle, waist[1], hem)
    # Cloth that hangs falls in a few soft waves, none at the chest, the most at the hem; none in front, where the buttons hold it straight.
    turn = np.abs(ANGLES)
    waves = sum(high * np.exp(-0.5 * ((turn - np.radians(at_)) / np.radians(wide)) ** 2) for at_, high, wide in ((38, 0.9, 9), (72, 1.0, 11), (112, 0.8, 10), (150, 1.0, 12)))
    radius = radius + how.get("drape", 0.0) * eased((heights[-1] - 0.06 - heights) / (heights[-1] - 0.06 - hem))[:, None] * (waves - 0.45)
    # The hem rests on the hips, on what is worn there, with no more than its own thickness; that of a top that falls straight hangs free, and so does that of a dress.
    hips = carried_up(heights, rounds(look.bottom, middle, axes_of(UP), heights))[0] + how["thick"] if look.bottom and "over_knee" not in how else np.inf
    radius = radius + (0 if how.get("swing") else 1 - fall) * eased((hem + 0.07 - heights) / 0.07)[:, None] * np.minimum(np.where(np.isfinite(hips), hips, np.inf) - radius, 0)
    if "covers" in how:
        # Old shorts or trousers that stay do not keep inside of the top: it goes out round them, up to a little over their edge.
        stays, last = carried_up(heights, rounds(look.bottom, middle, axes_of(UP), heights))
        edge = heights[np.minimum(last + 2, len(heights) - 1)]
        over = eased((edge + 0.045 - heights[:, None]) / 0.040) * (last >= 0)
        radius = softened(radius + over * np.nan_to_num(np.maximum(stays + how["thick"] + 0.0035 - radius, 0)), 9.0, 0.8)
    body = Rounds(middle, axes_of(UP), heights, radius)
    # The two armholes, one the mirror of the other.
    if how.get("sleeve"):
        edges, holes = {}, [armhole(old, joints[name], side, how["arm_out"], how["arm_lean"], look.pit, under + high) for name, side in (("LeftArm", 1), ("RightArm", -1))]
    else:
        edges = {"left": bound_hole(look, 1, how), "right": bound_hole(look, -1, how)}
        edges["left"].alike(edges["right"])
        holes = [round_hole(edges[name], side, under + high) for name, side in (("left", 1), ("right", -1))]
    hole = (holes[0] + holes[1] * FLIP) / 2
    at[left], at[right] = hole, hole[::-1] * FLIP
    # The neck: a band on the skin, and the panels end where the band begins.
    count = across - 2 * under - 2 * seam
    collar, side = NECKS[how["neck"]](look, how, hole[under + high])
    if isinstance(collar, Edge):
        edges["neck"], around = collar, collar.at
    else:
        around = lambda angles: collar.at(how["band_up"], angles, 0.0012)
    part = lambda first, last, steps: even_steps(around(np.linspace(first, last, 200)), steps)
    at[neck] = np.concatenate([part(-side, side, count + 1), part(side, 2 * np.pi - side, count + 1)[1:]])
    if "wider" in how:
        at[neck[:-1]] = farther_out(old, at[neck[:-1]], how["wider"])
        at[neck[-1]] = at[neck[0]]
    if how.get("open"):
        # A shirt with its first buttons open: its edges go round the neck to the front and from there straight to the first closed button.
        bend = collar.at(how["band_up"] - 0.004, np.radians(how["open_from"]), 0.011)
        low_ = collar.at(how["band_up"], 0.0)[2] - how["open"]
        if how.get("under_chin") and getattr(look, "whole", False):
            # (`under_chin`: how far under the chin the opening ends, as a share of how tall one is, wherever the neck begins.)
            chin = collar.at(float(jaw_over(look, collar)(0.0)), 0.0)[2]
            low_ = min(chin - how["under_chin"] * (stands_at(look, 1.0) - stands_at(look, 0.0)), collar.at(how["band_up"], 0.0)[2] - 0.022)
        tip = body.at(low_, 0.0) + (0, -0.001, 0)
        if how.get("under_chin") and getattr(look, "whole", False):
            # So near to the throat the cloth lies on the skin: hung from the breast it stood out there like a beak.
            near_skin = met_from_the_front(look.skin, np.array([0.0]), np.array([low_]))[0] + (0, -0.005, 0)
            tip = tip if tip[1] > near_skin[1] else near_skin
        edge = np.concatenate([part(np.radians(how["open_from"] + 14), side, 12)[::-1] + 0, bent([bend, bend + 0.5 * (tip - bend) + (0, -0.006, 0), tip], 12)])
        edge = even_steps(edge, count // 2 + 1)
        edge[1:-1] = laid_on(old, edge[1:-1], 0.001)
        at[neck[:count + 1]] = np.concatenate([edge * FLIP, edge[::-1][1:]])
    if how.get("open") or "neck" in edges:
        at[neck] = off_skin(look.skin, at[neck], 0.0022)
    # The panels: the hem level, and up to under the arms by the rounds of the trunk.
    for grid, first in ((front, -np.pi / 2), (back, np.pi / 2)):
        top = at[grid[low]].copy()
        angle = body.angle(top)
        inner = np.arange(under, across - under + 1)
        level = top[under, 2]
        a0, a1 = angle[under], angle[across - under]
        if first > 0:
            a1 = a1 + 2 * np.pi if a1 < a0 else a1
        between = even_steps(body.at(level, np.linspace(a0, a1, 200)), len(inner))
        top[inner] = between
        a = np.unwrap(body.angle(top))
        a += 2 * np.pi * np.round((first - a[0]) / (2 * np.pi)) if abs(first - a[0]) > np.pi else 0
        base = even_steps(body.at(hem, np.linspace(first, first + np.pi, 300)), across + 1)
        b = np.unwrap(body.angle(base))
        b += 2 * np.pi * np.round((a[0] - b[0]) / (2 * np.pi))
        for row in range(low + 1):
            t = row / low
            at[grid[row]] = body.at((1 - t) * hem + t * top[:, 2], (1 - t) * b + t * a)
        at[grid[low, inner]] = between
        # Above: a sheet in the frame of the chest, the armholes, the shoulder seams and the neck, laid on the old garment afterwards.
        tip, throat = grid[rows, under], grid[rows, under + seam]
        roof = np.concatenate([np.linspace(at[tip], at[throat], seam + 1), at[grid[rows, under + seam + 1:across - under - seam]],
                               np.linspace(at[grid[rows, across - under - seam]], at[grid[rows, across - under]], seam + 1)])
        at[grid[low:, under:across - under + 1]] = coons(at[grid[low, inner]], roof, at[grid[low:, under]], at[grid[low:, across - under]], 4.0 if how["neck"] == "scoop" else 1.0)
    return cloth, SimpleNamespace(front=front, back=back, left=left, right=right, neck=neck, body=body, collar=collar, skin=look.skin, hips=joints["LeftUpLeg"][2], whole=getattr(look, "whole", False), jaw=lambda turn: jaw_over(look, collar)(turn), hem=hem, hole=hole,
                                  waist=waist, edges=edges)


# ---- the sleeves, and the whole drawn over the body

def whole_arm(look, joint, axes, long, begins=-0.03):
    """The rounds of the arm of who has skin all over, about the line from its joint (`axes`), from `begins` down to `long` and a little past it. Where arm and trunk are one a ray goes on
    through the trunk: there the arm is as thick as beside it."""
    heights = np.arange(begins, long + 0.081, 0.005)
    met = rounds(look.skin, joint, axes, heights, outer=False)
    met = np.where(met < 1.4 * np.nanmean(met[heights > long - 0.01], axis=0), met, np.nan)
    return Rounds(joint, axes, heights, softened(spanned(filled(met)), 7.0, 2.0, even=False))


def down_the_arm(arm, hole, end, rows, air):
    """The threads of a sleeve from its armhole (`hole`, places) to its hem (`end`), rows + 1 x places x 3. How far down the arm, on which side of it and how far out each runs evenly from
    the one to the other: led along the arm at both ends, those under a thick arm, where the hem hangs right below the armhole, turned back and lay in folds. None is nearer to the arm
    than `air`."""
    told = lambda places: (arm.height(places), arm.angle(places), np.linalg.norm(((places - arm.origin) @ arm.axes.T)[..., :2], axis=-1))
    (high, side, far), (low, turn, wide) = told(hole), told(end)
    side = turn + (side - turn + np.pi) % (2 * np.pi) - np.pi
    gone = np.linspace(0, 1, rows + 1)[:, None]
    high, side, far = high + gone * (low - high), side + gone * (turn - side), far + gone * (wide - far)
    skin = arm.far(high, side)
    lines = arm.at(high, side, np.maximum(far - skin, air))
    lines[0], lines[-1] = hole, end
    return lines


def set_sleeves(cloth, m, look, how):
    """Two sleeves on the armholes: pieces "left" and "right", row 0 the hem, the last row the armhole."""
    joint = look.joints["LeftArm"]
    along = unit(look.joints["LeftForeArm"] - joint)
    axes = axes_of(along)
    old = min(open_rings(look.top), key=lambda ring: np.linalg.norm(ring.mean(axis=0) - joint - 0.1 * along))
    elbow = np.linalg.norm(look.joints["LeftForeArm"] - joint)
    long = how["sleeve_long"] * elbow if "sleeve_long" in how else float((old.mean(axis=0) - joint) @ along) + how.get("sleeve_more", 0.0)
    heights = np.arange(long - 0.03, long + 0.081, 0.005)
    whole = getattr(look, "whole", False)
    arm = whole_arm(look, joint, axes, long) if whole else Rounds(joint, axes, heights, softened(spanned(filled(rounds(look.skin, joint, axes, heights, outer=False))), 7.0, 2.0, even=False))
    count, rows = len(m.left) - 1, how["sleeve"]
    turn = np.arange(count + 1) / count
    end = arm.at(long, np.pi / 2 - 2 * np.pi * turn, how["ease"])
    tip, throat = cloth.at[m.left[count // 2]], cloth.at[m.neck[len(m.neck) // 2]]
    slope = unit(tip - throat)
    top = 0.5 - 0.5 * np.cos(2 * np.pi * turn)
    leaves = unit(along + how.get("cap", 0.7) * top[:, None] * (slope - along))
    lines = down_the_arm(arm, cloth.at[m.left], end, rows, 0.8 * how["ease"])[::-1] if whole else curve(cloth.at[m.left], end, leaves, np.broadcast_to(along, end.shape), rows + 1)[::-1]
    for name, ring, places in (("left", m.left, lines), ("right", m.right, lines[:, ::-1] * FLIP)):
        grid = np.full((rows + 1, count + 1), -1)
        grid[rows] = ring
        # The first and the last column are the seam under the arm: one line of places.
        inner = cloth.piece(name, grid[:, :-1])
        grid[:, :-1], grid[:, -1] = inner, inner[:, 0]
        cloth.piece(name, grid)
        cloth.at[grid[:rows]] = places[:rows]
    cloth.pair(cloth.pieces["left"].grid[:rows], cloth.pieces["right"].grid[:rows, ::-1])
    m.arm, m.arm_long, m.arm_axes, m.set_rows = arm, long, axes, 1


def fallen(cloth, m, look, how, sinks=0.0060, waves=0.0024, reach=0.55):
    """The open end of a short sleeve hangs: it lies on the arm above and sinks away from it below, goes in and out a little, and its edge is not cut with a ruler. A ring as far off the arm everywhere was the end of a
    pipe. More and more over the last `reach` of the sleeve, on either arm in its own way; nowhere nearer to the skin than it was cut."""
    for number, name in enumerate(("left", "right")):
        chance = np.random.default_rng((getattr(m, "stamp", 0), number, 7))
        grid = cloth.pieces[name].grid
        along = unit(look.joints[name.capitalize() + "ForeArm"] - look.joints[name.capitalize() + "Arm"])
        at = cloth.at[grid[:, :-1]]
        much = (1 - eased(np.linspace(0, 1, len(grid)) / reach))[:, None, None]
        turn = 2 * np.pi * np.arange(grid.shape[1] - 1) / (grid.shape[1] - 1)
        out = at - at.mean(axis=1, keepdims=True)
        out = unit(out - dot(out, along)[..., None] * along)
        falls = unit(-UP + dot(UP, along) * along)
        under = eased(0.5 + 0.5 * out @ falls)
        wave = sum(share * np.sin(many * turn + chance.uniform(0, 2 * np.pi)) for many, share in ((2, 0.6), (3, 0.7), (5, 0.35)))
        moved = sinks * under[..., None] * falls + (waves * wave)[None, :, None] * out - (0.0030 * np.sin(turn + chance.uniform(0, 2 * np.pi)) + 0.0014 * wave)[None, :, None] * along
        at = at + much * moved
        close = np.minimum(missing(look.skin, cloth.at[grid[:-1, :-1]].reshape(-1, 3), 0.0060)[0], 0.0060)
        at[:-1] = off_skin(look.skin, at[:-1].reshape(-1, 3), 0.0060 - close).reshape(at[:-1].shape)
        cloth.at[grid[:-1, :-1]] = at[:-1]


def straight_under_the_arm(cloth, rows=4):
    """The last `rows` of a short sleeve under the arm, where they lie over each other on a round trunk: spread evenly between the ring before them and the seam. There the sleeve is but a finger long, and drawn in off
    the trunk and off the arm its rows changed places: faces that looked the other way were a black hole in the sleeve as the arm went up."""
    for name in ("left", "right"):
        if name not in cloth.pieces:
            continue
        grid = cloth.pieces[name].grid
        first, at = max(len(grid) - 1 - rows, 0), cloth.at[grid[:, :-1]]
        faces = unit(np.cross(np.roll(at, -1, axis=1)[:-1] - at[:-1], at[1:] - at[:-1]))
        # (Against the face of the ring before them: of two that lie on each other neither tells which is the wrong one.)
        wrong = (dot(faces[first:], np.broadcast_to(faces[first - 1:first], faces[first:].shape)) < 0.2).any(axis=0) & (np.linalg.norm(at[-1] - at[first], axis=1) < 0.045)
        wrong = wrong | np.roll(wrong, 1)
        much = np.maximum.reduce([share * np.roll(wrong, by) for by, share in ((0, 1.0), (1, 0.67), (-1, 0.67), (2, 0.33), (-2, 0.33))])[None, :, None]
        share = np.linspace(0, 1, len(grid) - first)[:, None, None]
        at[first:] += much * ((1 - share) * at[first] + share * at[-1] - at[first:])
        cloth.at[grid[:, :-1]] = at


def puffed(cloth, m, look, how):
    """Short sleeves gathered a little on the shoulder: from the first third on they stand out all round but under the arm and fall straight from there to the hem, which stands off as well."""
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        joint, elbow = (look.joints[name.capitalize() + bone] for bone in ("Arm", "ForeArm"))
        along, gone, turn = unit(elbow - joint), np.linspace(0, 1, len(grid))[:, None], np.linspace(0, 1, grid.shape[1])
        off = cloth.at[grid] - joint
        out = how["puff"] * eased((1 - gone) / 0.45) * (0.55 + 0.45 * eased(gone / 0.6)) * (0.15 + 0.85 * eased((0.5 - 0.5 * np.cos(2 * np.pi * turn)) / 0.6))
        cloth.at[grid[:-1]] += (out[..., None] * unit(off - dot(off, along)[..., None] * along))[:-1]


def into_the_armholes(cloth, m):
    """The first rows of two sleeves, that bend from the plane of the armhole into that of the rings about the arm. `m.bend`: how many they are, the way of the arm there, and how much
    of the slope of the shoulder they leave with at the top."""
    first, along, cap = m.bend
    for name, side, throat in (("left", 1, len(m.neck) // 2), ("right", -1, 0)):
        grid, way = cloth.pieces[name].grid, along * (side, 1, 1)
        count = grid.shape[1] - 1
        seam, ring = cloth.at[grid[-1]], cloth.at[grid[-1 - first]]
        top = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(count + 1) / count)
        leaves = unit(way + cap * top[:, None] * (unit(seam[count // 2] - cloth.at[m.neck[throat]]) - way))
        cloth.at[grid[-first:-1]] = curve(seam, ring, leaves, np.broadcast_to(way, seam.shape), first + 1)[::-1][1:-1]


def evened_caps(cloth, m, times=5):
    """The rows of `into_the_armholes` evened out among themselves, the seam and the first ring left where they are: behind a thick shoulder the seam and the ring lie so near to each other that the
    lines between them went out and back again, and there was a dent in the back of the sleeve."""
    first = m.bend[0]
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid[-first - 3:]
        at = cloth.at[grid[:, :-1]]
        for _ in range(times):
            beside = (np.roll(at, 1, axis=1) + np.roll(at, -1, axis=1))[1:-1] / 2
            at[1:-1] += 0.5 * (0.65 * (at[:-2] + at[2:]) / 2 + 0.35 * beside - at[1:-1])
        cloth.at[grid[1:-1, :-1]] = at[1:-1]


def long_sleeves(cloth, m, look, how, rows=18, first=6, begins=0.31):
    """Two sleeves with cuffs, down to the share `long` of the forearm: rings about a line that bends at the elbow as the arm does, from the share `begins` of the upper arm
    on, as wide as the old sleeves were and, farther down, as the arm asks for. The pieces are as those of `set_sleeves`; the `first` rows from the armhole bend from its plane
    into that of the rings."""
    shoulder, elbow, hand = (look.joints[name] for name in ("LeftArm", "LeftForeArm", "LeftHand"))
    begins, widest = np.array([begins, 0.47]) * np.linalg.norm(elbow - shoulder)
    # Not before the armhole has ended under the arm, where it reaches the furthest down: the rows between them would turn back.
    begins = max(begins, float(((cloth.at[m.left] - shoulder) @ unit(elbow - shoulder)).max()) + 0.020)
    line = even_steps(bent([shoulder, shoulder + 0.80 * (elbow - shoulder), elbow + 0.20 * (hand - elbow), elbow + how["long"] * (hand - elbow)], 40), 400)
    long = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    way = lambda gone: np.stack([np.interp(gone, np.linspace(0, long, len(line)), line[:, axis]) for axis in range(3)], axis=-1)
    old = look.top
    sleeve = SimpleNamespace(points=old.points, triangles=old.triangles[(old.part[old.triangles] == 1).all(axis=1)])
    cuff, roll = long - how["cuff"], how.get("rolled", 0.0)

    def axes_at(gone):
        """How a ring lies. One across the line, but for a sleeve turned up at the elbow: there the rings met inside the bend and the cloth went through itself. Its cuff stays straight, and the bend is spread over
        the hand's breadth above it."""
        if not roll:
            return axes_of(way(gone + 0.004) - way(gone - 0.004))
        share = np.clip((gone - cuff) / 0.110 + 1, 0, 1)
        return axes_of((1 - share) * unit(elbow - shoulder) + share * unit(hand - elbow))

    stations = np.linspace(begins, long, 40)
    frames = [axes_at(gone) for gone in stations]
    met = [np.concatenate([rounds(surface, way(gone), axes, [0.0], outer=outer) for gone, axes in zip(stations, frames)])
           for surface, outer in ((sleeve, True), (look.skin, False))]
    # A ray may meet the trunk or the other side of the bent arm: what is wider than a sleeve is not one.
    was, arm = (np.where(some < widest, some, np.nan) for some in met)
    if "slim" in how:
        # No fuller than so far off the arm, however wide the old sleeve was.
        # And below the elbow less and less: as far off a thin wrist as off the upper arm, every long sleeve was widest right over its cuff, the shade of a lamp.
        elbow_at = 0.92 * np.linalg.norm(elbow - shoulder)
        was = np.fmin(was, arm + how["slim"] * (1 - (0 if roll else 0.62) * eased((stations - elbow_at) / (cuff - elbow_at)))[:, None])
    radius = np.fmax(was - 0.002, arm + how["close"])
    radius = softened(filled(radius), 4.0, 2.0, even=False)
    # Above the cuff the sleeve is a little fuller, and drawn in to it. One that is rolled up is the sleeve itself, `rolled` farther out: a strip laid on it tore at the bent elbow.
    radius += (how.get("fuller", 0.0050) * eased(1 - np.abs(stations - cuff + 0.030) / 0.060) - 0.0025 * eased((stations - cuff + 0.004) / 0.008))[:, None]
    count = len(m.left) - 1
    angles = np.pi / 2 - 2 * np.pi * np.arange(count + 1) / count

    def ring(gone):
        k = float(np.interp(gone, stations, np.arange(len(stations))))
        one, share = min(int(k), len(stations) - 2), k - min(int(k), len(stations) - 2)
        far = np.interp(angles, ANGLES, (1 - share) * radius[one] + share * radius[one + 1], period=2 * np.pi) + roll * (gone > cuff)
        axes = axes_at(gone)
        return way(gone) + np.stack([far * np.sin(angles), far * np.cos(angles), np.zeros(count + 1)], axis=1) @ axes, axes[2]

    # Rows from the hem up: two close together at the edge of the cuff, the others at even steps.
    down = np.concatenate([[long], [long - how["cuff"] / 2], [cuff + 0.003, cuff - (0.0005 if roll else 0.005)], np.linspace(cuff - 0.030, begins, rows - first - 3)])
    rings = [ring(gone) for gone in down]
    lines = np.stack([places for places, _ in rings])
    for name, seam, places in (("left", m.left, lines), ("right", m.right, lines[:, ::-1] * FLIP)):
        grid = np.full((len(lines) + first, count + 1), -1)
        grid[-1] = seam
        inner = cloth.piece(name, grid[:, :-1])
        grid[:, :-1], grid[:, -1] = inner, inner[:, 0]
        cloth.piece(name, grid)
        cloth.at[grid[:-first]] = places
    cloth.pair(cloth.pieces["left"].grid[:-1], cloth.pieces["right"].grid[:-1, ::-1])
    m.arm, m.set_rows, m.bend = None, len(down), (first, rings[-1][1], how.get("cap", 0.7))
    into_the_armholes(cloth, m)


def open_edge(front, how):
    """The places of the edge round the neck of the front, from one shoulder down to the point of the opening and up to the other, and the row beside it."""
    first, last = how["under"] + how["seam"], how["across"] - how["under"] - how["seam"]
    return front[-1, first:last + 1], front[-2, first:last + 1]


def aside_of(line, normal, origin):
    """The way off an open edge into the cloth, along the cloth. One sign for the whole line: beside the point of the opening a place by itself could
    not tell out from in; and at the point it goes straight down."""
    off = unit(np.cross(unit(np.gradient(line, axis=0)), normal))
    off *= np.sign(dot(off, line - origin).sum())
    middle = len(line) // 2
    off[middle] = unit(np.array([0, 0, -1]) + normal[middle] * normal[middle, 2])
    return off


def part_of(surface, keep):
    """The part of a surface whose triangles have a corner that `keep` (a bool per point) holds."""
    return SimpleNamespace(points=surface.points, triangles=surface.triangles[keep[surface.triangles].any(axis=1)], normals=getattr(surface, "normals", None))


def holding(skin, neckline, within=0.014, most=0.003):
    """Which points of the skin hold the cloth up (a bool each), and how much air each of those asks for (metres). Only the skin right beside the neckline does:
    from there on it is out of sight and gives way itself (see `tucked`). And at the neckline it asks for no air: the cloth is sewn to the band there and cannot
    move, and when it was asked all the same the row beside it went up instead, a horn on each side of the neck."""
    apart = np.linalg.norm(skin[:, None] - neckline[None], axis=2).min(axis=1)
    return apart < within, most * eased(apart[apart < within] / within)


def straps(cloth, m, look, how, air=0.0032, step=0.009, narrow=0.035):
    """The seams on the shoulders of a top without sleeves, a line over the skin from the band at the neck to that of the armhole, and the first places beside the
    armholes and a wide neckline, a `step` from them or, on a narrow strap, less. They are sewn down there: left to itself the cloth between two edges is drawn flat,
    and the shoulder came through it. A strap that is `narrow` between its seams lies on the skin with all its places. Gives all that are sewn."""
    row, first, last = m.front[-1], how["under"], how["under"] + how["seam"]
    line = np.linspace(cloth.at[row[-first - 1]], cloth.at[row[-last - 1]], last - first + 1)
    for _ in range(4):
        line[1:-1] = off_skin(look.skin, (line[:-2] + 2 * line[1:-1] + line[2:]) / 4, air)
    left, right = row[-last - 1:-first][::-1], row[first:last + 1]
    cloth.at[left], cloth.at[right] = line, line * FLIP
    done, low, last = [left, right], how["low"], how["across"] - first - how["seam"]
    sides = [(m.left, m.front[low + 1:-1, -first - 1], m.front[low + 1:-1, -first - 2]), (m.left, m.back[low + 1:-1, first], m.back[low + 1:-1, first + 1])]
    if "neck" in m.edges:
        sides += [(m.neck, grid[-1, first + how["seam"]:last + 1], grid[-2, first + how["seam"]:last + 1]) for grid in (m.front, m.back)]
    for ring, edge, beside in sides:
        line = cloth.at[ring[:-1]]
        along = unit(np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0))
        off = unit(np.cross(unit(laid_on(look.skin, line, 0.01) - laid_on(look.skin, line, 0.0)), along))
        off *= np.sign(dot(off, line - line.mean(axis=0)).sum())
        where = {int(place): number for number, place in enumerate(ring[:-1])}
        # Beside the edge along the skin, and nothing of how far up they were: behind the neck they stood on it like a shelf.
        mine = np.array([where[int(place)] for place in edge])
        way = cloth.at[beside] - cloth.at[edge]
        apart, on = np.abs(dot(way, off[mine])), dot(way, along[mine])
        less = np.minimum(1, step / np.maximum(apart, 1e-6))
        cloth.at[beside] = off_skin(look.skin, cloth.at[edge] + np.maximum(less * apart, 0.5 * step)[:, None] * off[mine] + (less * on)[:, None] * along[mine], air)
        normal, over, there = over_the(look.skin, cloth.at[beside])
        cloth.at[beside] -= (np.maximum(over - air - 0.001, 0) * there)[:, None] * normal
        cloth.at[cloth.twin[beside]] = cloth.at[beside] * FLIP
        done += [beside, cloth.twin[beside]]
    chest = np.unique(np.concatenate([grid[low + 1:-1][grid[low + 1:-1] >= 0] for grid in (m.front, m.back)]))
    chest = chest[cloth.at[chest][:, 0] > 0]
    apart = lambda ring: np.linalg.norm(cloth.at[chest][:, None] - cloth.at[ring][None], axis=2).min(axis=1)
    strap = np.setdiff1d(chest[apart(m.neck) + apart(m.left) < narrow], np.concatenate([m.neck, m.left]))
    if len(strap):
        # Higher in the middle than at the seams, as cloth is; where the file has no skin it is left to the places round it.
        middle = np.minimum(apart(m.neck), apart(m.left))[np.isin(chest, strap)]
        normal, over, there = over_the(look.skin, cloth.at[strap])
        cloth.at[strap] -= ((over - air - 0.10 * middle) * there)[:, None] * normal
        cloth.at[cloth.twin[strap]] = cloth.at[strap] * FLIP
        done = [np.setdiff1d(np.concatenate(done), np.concatenate([strap, cloth.twin[strap]])), strap[there], cloth.twin[strap[there]]]
    return np.concatenate(done)


def along(line):
    """How far along a line each of its places is, 0..1."""
    far = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    return far / far[-1]


def rows_of(cloth, m, how):
    """The rows of the trunk between the threads beside the two armholes, each with how far along it its places are (0..1)."""
    first, last = how["under"] + 1, how["across"] - how["under"] - 1
    rows = [row for grid in (m.front, m.back) for row in grid[how["low"] + 1:-2 if "neck" in m.edges else -1, first:last + 1]]
    return [(row, along(cloth.at[row])) for row in rows]


def on_bare_skin(cloth, look, places, rows, air=0.0032):
    """What a top without sleeves needs beside its edges: the `places` of the cloth out of the skin, and the threads of its `rows` (see `rows_of`) as far from each
    other as they were cut. Lifted off the skin they come out aside, a little each time, until they lay in a fold at the armhole."""
    cloth.at[places] = off_skin(look.skin, cloth.at[places], air)
    for row, share in rows:
        line = cloth.at[row]
        cloth.at[row] = (line + np.stack([np.interp(share, along(line), line[:, axis]) for axis in range(3)], axis=1)) / 2


# For so many rounds of `settled` the same faces of the old top are asked: the cloth goes less than the size of one in them.
KEPT = 8


def settled(cloth, m, look, how):
    """The top drawn over the body: evened out between its edges while the trunk stays on its rounds and the chest, the back, the shoulders
    and the sleeves on the old garment, all without the small dents of the old one; and nowhere nearer the skin than cloth lies on it."""
    count, low, sleeves = len(cloth.at), how["low"], [name for name in ("left", "right") if name in cloth.pieces]
    edges = cloth.edges("front", "back", *sleeves)
    free = np.ones(count)
    for held in (m.neck, m.front[0], m.back[0], *(cloth.pieces[name].grid[:m.set_rows] for name in sleeves)):
        free[held] = 0
    free[np.concatenate([m.left, m.right])] = 0.4 if sleeves else 0.0
    if not sleeves:
        free[straps(cloth, m, look, how)] = 0
        rows = rows_of(cloth, m, how)
    if how.get("open"):
        # Beside the open edges the threads run along with them: left to themselves they fold over each other at the point of the opening.
        edge, beside = open_edge(m.front, how)
        line = cloth.at[edge]
        off = aside_of(line, unit(laid_on(look.top, line, 0.01) - laid_on(look.top, line, 0.0)), m.collar.origin)
        cloth.at[beside[1:-1]] = laid_on(look.top, line + 0.012 * off, 0.001)[1:-1]
        free[beside[1:-1]] = 0
        # And the threads that end near the point are spaced each by itself: drawn by their neighbours, which end higher, they climbed over it.
        middle = m.front.shape[1] // 2
        near_, wide = m.front[low + 1:-1, middle - 4:middle + 5], m.front[low + 1:-1, middle - 5:middle + 6]
        across = np.concatenate([np.stack([near_, other], axis=-1).reshape(-1, 2) for other in (wide[:, :-2], wide[:, 2:])])
        edges = edges[~np.isin(edges @ (count, 1), across @ (count, 1))]
    if how["neck"] == "round":
        # Under a deep round neckline each thread that ends at it is spaced by itself: drawn up by those beside it, that end higher, they folded over its edge.
        ends = np.flatnonzero(np.isin(m.front[-1], m.neck))[1:-1]
        near_ = m.front[low + 1:-1][:, ends]
        across = np.concatenate([np.stack([near_, m.front[low + 1:-1][:, ends + turn]], axis=-1).reshape(-1, 2) for turn in (-1, 1)])
        edges = edges[~(np.isin(edges @ (count, 1), across @ (count, 1)) | np.isin(edges @ (1, count), across @ (count, 1)))]
    # The edges that lie on the skin: the neckline, and the armholes of a top without sleeves.
    ends = m.neck if sleeves else np.concatenate([m.neck, m.left, m.right])
    collar, reach = cloth.at[ends], how.get("reach", 0.045)
    old = part_of(look.top, look.top.points[:, 2] > cloth.at[m.front[low - 2]][:, 2].min() - 0.03)
    trunk = np.unique(np.concatenate([m.front[:low - 1].ravel(), m.back[:low - 1].ravel()]))
    chest = np.unique(np.concatenate([g[low - 1:][g[low - 1:] >= 0] for g in (m.front, m.back)]))
    # Beside an edge on bare skin the cloth lies on it, and there is no sleeve to hold it up.
    beside = np.zeros(0, int) if sleeves else chest[(np.linalg.norm(cloth.at[chest][:, None] - collar[None], axis=2).min(axis=1) < 0.05) & (free[chest] > 0)]
    nape, air = holding(look.skin.points, collar)
    if sleeves and not how.get("open"):
        # A closed band hides the skin on both sides of its seam, and that gives way (`under_the_neckline`): held up by it the cloth stood in a horn beside the neck.
        nape, air = nape & False, 0.0
    skin = look.skin.points[nape]
    hold = np.zeros(count)
    for name in sleeves if not (getattr(look, "whole", False) and m.arm) else ():
        # (A short sleeve on who has skin all over is told by the arm itself, see `down_the_arm`.)
        grid = cloth.pieces[name].grid
        hold[grid] = 0.8 * eased(np.arange(len(grid)) / (0.75 * (len(grid) - 1)))[:, None]
    hold[chest] = 0.8
    laid = np.flatnonzero(hold)
    for number in range(40):
        cloth.at = cloth.at + 0.5 * free[:, None] * (cloth.mean(cloth.at, edges) - cloth.at)
        cloth.at[trunk] = m.body.at(m.body.height(cloth.at[trunk]), m.body.angle(cloth.at[trunk]))
        some = cloth.at[laid]
        far = np.sqrt(((some[:, None] - collar[None]) ** 2).sum(axis=-1)).min(axis=1)
        pull = hold[laid] * eased((far - 0.012) / reach) * (free[laid] > 0)
        if number % KEPT == 0:
            tried = nearest_few(some, old)
        cloth.at[laid] = some + pull[:, None] * (near(some, old, tried=tried)[2] - some)
        cloth.mirrored()
        if number % 8 == 7:
            over_skin(cloth, skin, free, air, "front", "back")
            off_arm(cloth, m, how)
            if not sleeves:
                on_bare_skin(cloth, look, beside, rows)
    cloth.evened(np.minimum(free * 2, 1), 8, edges)
    for _ in range(3):
        sloping(cloth, m, free)
        cloth.evened(free, 2, edges)
    for _ in range(3):
        over_skin(cloth, skin, free, air, "front", "back")
        if not sleeves:
            cloth.evened(free * np.isin(np.arange(count), beside), 3, edges, volume=False)
            on_bare_skin(cloth, look, beside, rows)
        cloth.mirrored()
    off_arm(cloth, m, how)


def below_the_neckline(cloth, m, look, neck, over=0.004):
    """Which places of the skin the trunk of a top has to go over: those of the neck and the head (`neck`: how much each goes with them) only as far up as the neckline. Over a short neck the chin and what hangs under it
    come near to the breast, and the cloth before the throat was lifted over them, in two peaks beside the collar or in a bag up to the mouth."""
    ring, at = cloth.at[m.neck], look.skin.points
    middle = ring.mean(axis=0)
    about = lambda places: np.arctan2(places[:, 0] - middle[0], middle[1] - places[:, 1])
    order = np.argsort(about(ring))
    line = np.interp(about(at), about(ring)[order], ring[order, 2], period=2 * np.pi)
    return (neck < 0.5) | (at[:, 2] < line + over)


def over_all_skin(cloth, m, look, air=0.0050, times=4):
    """The top of who has a whole skin nowhere nearer to it than `air`, trunk and sleeves. The rows between an armhole and the hem of a sleeve know nothing of the arm in between: one as
    thick as that of a heavy man, pressed against the trunk, stood through them. Lifted and evened out by turns, so that no dent stays round a place that was lifted."""
    if not getattr(look, "whole", False):
        return
    if m.arm:
        return over_arm_and_trunk(cloth, m, look, air)
    share = lambda *words: look.skin.weights[:, [number for number, bone in enumerate(look.bones) if any(word in bone for word in words)]].sum(axis=1)
    arms, hands = share("Arm", "Hand"), share("Hand")
    parts = [(("front", "back"), look.skin.points[(arms < 0.5) & below_the_neckline(cloth, m, look, share("Head", "Neck"))]), (("left", "right"), look.skin.points[(arms >= 0.5) & (hands < 0.5)])]
    for names, skin in parts:
        if any(name not in cloth.pieces for name in names):
            continue
        # The edges stay where they were laid.
        free = np.zeros(len(cloth.at))
        for name in names:
            grid = cloth.pieces[name].grid
            free[grid[grid >= 0]] = 1
        for held in (m.neck, m.left, m.right, *(cloth.pieces[name].grid[:m.set_rows] for name in names if name in ("left", "right"))):
            free[held] = 0
        # The hem goes out where the hips ask for it, but stays as level as it is.
        free[np.concatenate([m.front[0], m.back[0]])] = 1e-6
        edges = cloth.edges(*names)
        for number in range(times):
            before = cloth.at.copy()
            over_skin(cloth, skin, free, air, *names)
            cloth.mirrored()
            if number < times - 1:
                # Only near what went up.
                went = np.linalg.norm(cloth.at - before, axis=1)
                for _ in range(3):
                    beside = went.copy()
                    np.maximum.at(beside, edges[:, 0], 0.7 * went[edges[:, 1]])
                    went = beside
                cloth.evened(free * np.clip(went / 0.004, 0, 1), 2, edges, volume=False)
                cloth.mirrored()


def over_arm_and_trunk(cloth, m, look, air, times=6, wide=0.07):
    """A top with short sleeves lifted off the skin as one sheet. Behind a stout arm there is a deep hollow between it and the back, and the armhole lies at the bottom of it: cloth spans
    it. So the armholes may move here as well, and what is within `wide` metres of them, but on the shoulders, is evened out as it is lifted; the trunk minds the skin of the trunk, the
    sleeves that of the arms. At last it is smoothed there once more and lies where it lies: the skin that stands over it goes in (`toon_clothes.giving`)."""
    share = lambda *words: look.skin.weights[:, [number for number, bone in enumerate(look.bones) if any(word in bone for word in words)]].sum(axis=1)
    arms, hands = share("Arm", "Hand"), share("Hand")
    trunk, sleeves = ("front", "back"), ("left", "right")
    parts = [(trunk, look.skin.points[(arms < 0.5) & below_the_neckline(cloth, m, look, share("Head", "Neck"))]), (sleeves, look.skin.points[(arms >= 0.5) & (hands < 0.5)])]
    free = np.zeros(len(cloth.at))
    for name in trunk + sleeves:
        grid = cloth.pieces[name].grid
        free[grid[grid >= 0]] = 1
    for held in (m.neck, *(cloth.pieces[name].grid[:m.set_rows] for name in sleeves)):
        free[held] = 0
    # The hem goes out where the hips ask for it, but stays as level as it is.
    free[np.concatenate([m.front[0], m.back[0]])] = 1e-6
    holes = cloth.at[np.concatenate([m.left, m.right])]
    tip = cloth.at[m.left[len(m.left) // 2], 2]
    beside = eased(1.5 * (1 - np.sqrt(((cloth.at[:, None] - holes[None]) ** 2).sum(axis=-1)).min(axis=1) / wide)) * eased((tip - 0.02 - cloth.at[:, 2]) / 0.04) * (free > 0.5)
    edges = cloth.edges(*trunk, *sleeves)
    for number in range(times):
        before = cloth.at.copy()
        for names, skin in parts:
            over_skin(cloth, skin, free, air, *names)
        cloth.mirrored()
        if number < times - 1:
            # Beside the armholes all of it, elsewhere only near what went up.
            went = np.linalg.norm(cloth.at - before, axis=1)
            for _ in range(3):
                near_ = went.copy()
                np.maximum.at(near_, edges[:, 0], 0.7 * went[edges[:, 1]])
                went = near_
            cloth.evened(np.maximum(free * np.clip(went / 0.004, 0, 1), 0.7 * beside), 2, edges, volume=False)
            cloth.mirrored()
    for _ in range(2):
        cloth.evened(beside, 4, edges, volume=False)
        cloth.at = cloth.at + unfolded(SimpleNamespace(points=cloth.at, triangles=cloth.triangles(*trunk, *sleeves)), beside > 0)
        cloth.mirrored()
    # Near its hem a sleeve clears the arm: there one looks in, and the skin cannot give way.
    for name, side in (("left", 1.0), ("right", -1.0)):
        grid = cloth.pieces[name].grid[1:-1]
        places = cloth.at[grid] * (side, 1, 1)
        height, angle = m.arm.height(places), m.arm.angle(places)
        far, skin = np.linalg.norm(((places - m.arm.origin) @ m.arm.axes.T)[..., :2], axis=-1), m.arm.far(height, angle)
        gives = 0.030 * eased((m.arm_long - height - 0.030) / 0.030)
        cloth.at[grid] = m.arm.at(height, angle, np.maximum(far - skin, air + 0.0015 - gives)) * (side, 1, 1)


def sloping(cloth, m, free, more=0.003, soft=0.026):
    """The shoulders go down from the neck in one line: no cloth of the trunk stands higher, as far aside from the middle, than the seam on the shoulder. The old
    clothes stood up behind the neck, and from the front one saw a horn on each side of it."""
    row = m.front[-1]
    row = row[row >= 0]
    seam = cloth.at[row]
    # The seam of the left shoulder, from the tip to its end at the neck (behind that the neckline may be wider): heights by how far aside.
    seam = seam[seam[:, 0] >= seam[np.isin(row, m.neck), 0].max() - 1e-6]
    seam = seam[np.argsort(seam[:, 0])]
    place = np.unique(np.concatenate([m.front[m.front >= 0], m.back[m.back >= 0]]))
    at, ring = cloth.at[place], cloth.at[m.neck[:-1]]
    away = np.linalg.norm(at[:, None] - ring[None], axis=2)
    nearest = away.argmin(axis=1)
    line = lambda aside: np.interp(np.abs(aside), seam[:, 0], seam[:, 2])
    over = np.maximum(ring[nearest, 2] - line(ring[nearest, 0]), 0)
    most = line(at[:, 0]) + more + over * (1 - eased(away.min(axis=1) / soft))
    between = (np.abs(at[:, 0]) > seam[0, 0] * 0.8) & (free[place] > 0)
    cloth.at[place[between], 2] = no_wider(at[:, 2], most, 0.002)[between]


def off_arm(cloth, m, how):
    """The sleeves no nearer to the arm than their hem is, wherever there is an arm in them: its skin ends torn inside the sleeve."""
    for name, side in (("left", 1.0), ("right", -1.0)):
        if name not in cloth.pieces or m.arm is None:
            continue
        grid = cloth.pieces[name].grid[1:-1]
        places = cloth.at[grid] * (side, 1, 1)
        height, angle = m.arm.height(places), m.arm.angle(places)
        inside = height > m.arm.heights[0]
        far = np.linalg.norm(((places - m.arm.origin) @ m.arm.axes.T)[..., :2], axis=-1)
        more = np.where(inside, np.maximum(m.arm.far(height, angle) + 0.8 * how["ease"] - far, 0), 0)
        cloth.at[grid] = m.arm.at(height, angle, far + more - m.arm.far(height, angle)) * (side, 1, 1)


def pressed(cloth, table, still, soft=0.03):
    """Folds in the mesh itself: the places of the trunk and of the sleeves go out along their normals by the folds of a table drawn over them (see
    `folds`), less and less within `soft` metres of the places `still`, that other pieces are sewn to."""
    held = cloth.at[still]
    normal = cloth.normals(*(name for name in ("front", "back", "left", "right") if name in cloth.pieces))
    for names in (("front", "back"), ("left",), ("right",)):
        if names[0] not in cloth.pieces:
            continue
        lines = fold_lines(cloth, [row for row in table if row[0] in names])
        if not lines:
            continue
        place = np.unique(np.concatenate([cloth.pieces[name].grid.ravel() for name in names]))
        place = place[place >= 0]
        far = np.sqrt(((cloth.at[place][:, None] - held[None]) ** 2).sum(axis=-1)).min(axis=1)
        # The hollow of a crease goes in no deeper than there is air under the cloth.
        high = np.maximum(folds(cloth.at[place][:, None], np.ones((len(place), 1), bool), lines)[:, 0], -0.002) * eased((far - 0.008) / soft)
        cloth.at[place] += high[:, None] * normal[place]


def taken_in(cloth, m):
    """The trunk of a top taken in at the waist, or let out, by its seams, until it is from the front as wide there as `m.waist` says, its folds and all; the back goes
    in as much as the front, and nothing changes at the hem and at the chest."""
    if m.waist is None:
        return
    hem, waist, chest, half = m.waist
    place = np.unique(np.concatenate([grid[grid >= 0] for grid in (m.front, m.back)]))
    height = m.body.height(cloth.at[place])
    share = eased((height - hem) / (waist - hem)) * eased((chest - height) / (chest - waist))
    # Near the waist only: elsewhere it is not taken in, and a top that falls straight may be the narrowest at its hem.
    heights = np.arange(max(waist - 0.03, hem + 0.012), min(waist + 0.03, chest - 0.012), 0.004)
    for _ in range(4):
        aside = filled(rounds(SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back")), m.body.origin, m.body.axes, heights)) * np.sin(ANGLES)
        less = half / (np.ptp(aside, axis=1).min() / 2) - 1
        cloth.at[place, :2] += (share * less)[:, None] * (cloth.at[place] - m.body.origin)[:, :2]


def measured(cloth, m):
    """The trunk of a top as it is now, folds and all, in rounds: what lies under it must stay inside of them. Of the two sides, whose folds are not the same, the narrower one
    counts for both: trousers are cut for one leg and mirrored."""
    heights = np.arange(m.hem + 0.002, m.hole[:, 2].min() - 0.004, 0.006)
    surface = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back"))
    far = filled(rounds(surface, m.body.origin, m.body.axes, heights, outer=False))
    return Rounds(m.body.origin, m.body.axes, heights, np.minimum(far, far[:, -np.arange(len(ANGLES)) % len(ANGLES)]))


def swayed(cloth, m, how, long=0.30, wide=0.055):
    """The row of buttons does not hang like a ruler: the middle of the front goes a little aside and back again on its way down from the first closed button.
    Gives how far aside (metres) at a height."""
    middle = m.front.shape[1] // 2
    tip = cloth.at[m.front[-1, middle]][2]
    aside = lambda height: how["bend"] * np.sin(2 * np.pi * (tip - height) / long) * eased((tip - height) / 0.05)
    place = np.unique(m.front[m.front >= 0])
    at = cloth.at[place]
    cloth.at[place, 0] += aside(at[:, 2]) * np.exp(-0.5 * (at[:, 0] / wide) ** 2)
    return aside


# ---- what is sewn to it

def cloth_mirror(cloth, ring):
    """Where in a closed ring of places the mirror of each one is."""
    where = {int(place): column for column, place in enumerate(ring)}
    return np.array([where[int(cloth.twin[place])] for place in ring])


# The bands at the neck and round an armhole, from their seam to their free edge: (how much of the width is done, how far off the skin, metres).
BAND = ((0.04, 0.0040), (0.30, 0.0056), (0.68, 0.0056), (0.92, 0.0042), (1.0, 0.0018), (0.98, -0.0018))
# On an edge that lies on bare skin it goes deeper in: the skin gives way under the cloth, and beside it a little with it.
BOUND = BAND[:-1] + ((0.95, -0.0065),)


def over_a_throat(skin, collar, turn, how, steep=0.5):
    """How much farther out than the rounds of the neck, which are even, a band has to be where a throat stands out: gives it for a height, at each angle of `turn`. It
    comes and goes gently, along the ring and up the neck (`steep` metres a metre): with its lower half alone out it lay in a fold."""
    heights = how["band_up"] + np.linspace(0.0, 0.95, 6) * how["band"]
    need = np.stack([no_less(missing(skin, collar.at(height, turn, 0.0024), 0.0028)[0]) for height in heights])
    return lambda height: np.maximum((need - steep * np.abs(heights - height)[:, None]).max(axis=0), 0)


def seam_at_the_cloth(cloth, m, how, rows=3):
    """The seam of a low stand-up collar as high as the cloth that comes to it. So far down its plane lies nearly along the breast, and the cloth, off the skin by what is worn under it, passed over the seam and
    went back down to it: a ledge with a torn edge before the collar. The seam goes up to the cloth (`m.rise`, for each place of `m.neck`), the upper edge of the collar stays where it is."""
    ring = m.neck[:-1]
    high = {}
    for grid in (m.front, m.back):
        for places in grid[-1 - rows:].T:
            if (places >= 0).all():
                high[int(places[-1])] = float(m.collar.height(cloth.at[places[:-1]]).max()) - how["band_up"]
    rise = np.clip([high.get(int(place), 0.0) for place in ring], 0, 0.3 * how["band"])
    rise = np.minimum(no_less(rise), 0.3 * how["band"])
    rise = 0.5 * (rise + rise[cloth_mirror(cloth, ring)])
    cloth.at[ring] = m.collar.at(how["band_up"] + rise, m.collar.angle(cloth.at[ring]), 0.0034)
    m.rise = np.append(rise, rise[0])


def band_on(cloth, m, how, ring=None, more=lambda height: 0.0):
    """The band of a T-shirt on the skin of the neck: it steps up off the panels, is a little round, and its upper edge ends inside the skin,
    so there is no gap to look into in any pose. `more` gives how much farther out than the rounds of the neck it is at a height, for each place of the ring."""
    ring = m.neck if ring is None else ring
    turn = np.unwrap(m.collar.angle(cloth.at[ring[:-1]]))
    turn = np.append(turn, turn[0] + 2 * np.pi * np.sign(turn[-1] - turn[0]))
    profile = how.get("band_profile", BAND)
    rise = m.rise if ring is m.neck and hasattr(m, "rise") else 0.0
    base = how["band_up"] + rise
    grid = np.full((len(profile) + 1, len(ring)), -1)
    grid[0] = ring
    grid[:, :-1] = cloth.piece("band", grid[:, :-1])
    grid[:, -1] = grid[:, 0]
    cloth.piece("band", grid)
    tall = how["band"]
    if ring is m.neck and "band_behind" in how:
        # Low before the throat, for the jaw, but as high as it was cut at the sides and behind: as low as that all round, it went under between the shoulders and the neck of a stout woman, now a finger of it and now none.
        front = np.abs((turn + np.pi) % (2 * np.pi) - np.pi)
        free = m.jaw(turn) - 0.014 - how["band_up"] if m.whole else np.inf
        tall = np.maximum(tall, np.minimum(tall + 0.5 * (how["band_behind"] - tall) * eased((front - np.radians(30)) / np.radians(75)), free))
    for row, (share, lift) in enumerate(profile, start=1):
        height = base + share * (tall - rise)
        there = m.collar.up(turn, base, height)
        cloth.at[grid[row]] = m.collar.at(height, there) + np.asarray(lift + more(height))[..., None] * m.collar.normal(height, there)
        if ring is m.neck and "band_behind" in how and lift > 0.002:
            # (A stiff collar goes out over what is thick there as one, all of its rows and in one round: with the upper ones pushed out over the neck and the lower ones left in it, it was a crumpled roll.)
            place, normal = cloth.at[grid[row, :-1]], m.collar.normal(height, there)[:-1]
            out = np.maximum(dot(off_skin(m.skin, place, lift) - place, normal), 0)
            wall = np.max([np.roll(out, k) for k in (-1, 0, 1)], axis=0)
            for _ in range(4):
                wall = (np.roll(wall, 1) + 2 * wall + np.roll(wall, -1)) / 4
            cloth.at[grid[row, :-1]] = place + np.maximum(wall, out)[:, None] * normal
            continue
        if share < 0.5:
            # Down here the skin gives way (see `tucked`); from there on it is seen beside the band, and holds it.
            continue
        cloth.at[grid[row]] = off_skin(m.skin, cloth.at[grid[row]], lift) if lift > 0.002 else laid_on(m.skin, cloth.at[grid[row]], lift)
    cloth.pair(grid[1:], grid[1:, cloth_mirror(cloth, ring)])


def bound(cloth, m, how):
    """The bands on the edges that lie on the skin (`m.edges`: the armholes of a top without sleeves, a wide neckline), as the one at the neck: they step up off the
    panels, are a little round, and their free edge is in the skin."""
    for word, edge in m.edges.items():
        # An armhole runs round the way a sleeve wants it, which goes on away from the trunk; a band on the skin goes the other way, or its faces would look at the body.
        name, ring = {"neck": ("band", m.neck), "left": ("band left", m.left[::-1]), "right": ("band right", m.right[::-1])}[word]
        line = cloth.at[ring[:-1]]
        turn = edge.angle(line)
        rim = edge.at(turn, free=True)
        inner, outer = (unit(laid_on(m.skin, some, 0.01) - laid_on(m.skin, some, 0.0)) for some in (line, rim))
        grid = np.full((len(BOUND) + 1, len(ring)), -1)
        grid[0] = ring
        grid[:, :-1] = cloth.piece(name, grid[:, :-1])
        grid[:, -1] = grid[:, 0]
        cloth.piece(name, grid)
        # (`flat`: a neckband of thin cloth, no thicker in the middle than at its seam.)
        flat = how.get("flat") if word == "neck" else None
        profile = [(share, min(lift, 0.0040 * flat) if flat else lift) for share, lift in BOUND]
        for row, (share, lift) in enumerate(profile, start=1):
            # Between the two lies the skin, or did before it was cut away under the old top.
            places = line + share * (rim - line) + (lift - edge.AIR) * unit(inner + share * (outer - inner))
            cloth.at[grid[row, :-1]] = round_off(m.skin, places, lift) if lift > 0.002 else places if lift > 0 else into_the_skin(m.skin, places, outer, -lift)
        rolled(cloth, name)
    if "left" in m.edges:
        one, two = (cloth.pieces[f"band {name}"].grid[1:] for name in ("left", "right"))
        cloth.pair(one, two[:, ::-1])
    if "neck" in m.edges:
        cloth.pair(cloth.pieces["band"].grid[1:], cloth.pieces["band"].grid[1:, cloth_mirror(cloth, m.neck)])


def banded(cloth, m, how):
    """All the bands of a top: the one at the neck, on the neck or on the body, and those of armholes without a sleeve."""
    if "neck" not in m.edges:
        band_on(cloth, m, how)
        rolled(cloth, "band")
    if m.edges:
        bound(cloth, m, how)


# A wide polo neck, as `BAND`: from its seam up inside of the fold, out round its lower edge, up over it, softly over the top and back down inside, with air to the neck.
TURNED_OVER = ((0.10, 0.0042), (0.07, 0.0070), (0.13, 0.0095), (0.32, 0.0104), (0.58, 0.0098), (0.80, 0.0086), (0.94, 0.0070), (1.0, 0.0048), (0.96, 0.0026), (0.80, 0.0008), (0.60, -0.0018))


def polo_of(how, m):
    """The measures of a polo neck: `polo` = the share of the bare neck it ends at, and how high its seam lies there, at the root of the neck (metres over the plane of `m.collar`)."""
    share, seam = how["polo"]
    free = float(np.median(m.jaw(np.radians(np.arange(-60, 61, 10))))) - seam
    return {**how, "band_up": seam, "band": share * free, "band_profile": TURNED_OVER}


def opened_in_a_v(cloth, m, look, turn, wide, deep, fold=0.006):
    """The neckline of a shirt whose first button is open: between `wide` degrees to each side of the front it goes in two straight lines down to a point `deep` metres under the pit of the
    neck, and the band there is no more than the folded edge of the cloth."""
    grid = cloth.pieces["band"].grid[:, :-1]
    ring, wide = grid[0], np.radians(wide)
    front = np.abs((turn + np.pi) % (2 * np.pi) - np.pi)
    some = np.flatnonzero(front < wide)
    ends = cloth.at[ring[[some.min(), some.max()]]]
    middle = cloth.at[ring[front.argmin()]]
    tip = met_from_the_front(look.skin, np.array([0.0]), np.array([middle[2] - deep]))[0]
    share = (front[some] / front[some].max())[:, None]
    line = tip + share * (np.where((cloth.at[ring[some]][:, :1] - tip[0]) * (ends[0][0] - tip[0]) > 0, ends[0], ends[1]) - tip)
    line = laid_on(look.skin, line, 0.0024)
    normal = unit(laid_on(look.skin, line, 0.01) - laid_on(look.skin, line, 0.0))
    way = unit(np.gradient(line, axis=0))
    into = unit(np.cross(normal, way))
    into *= np.sign(dot(into, UP + 0 * into).sum())
    m.vee = line[np.argsort(line[:, 0])]
    # From the band round the neck to the edge of the opening without a step.
    much = eased((wide - front[some]) / np.radians(9))[:, None]
    cloth.at[ring[some]] += much * (line - cloth.at[ring[some]])
    for row, (done, lift) in enumerate(BAND, start=1):
        cloth.at[grid[row, some]] += much * (line + done * fold * into + (lift - 0.0024) * normal - cloth.at[grid[row, some]])


def under_shirt(cloth, m, look, how, outside, edge, rows=5, low=None, base=None, deep=(0.0065, 0.0025), tucked=None):
    """What shows of the T-shirt under an open shirt: its band round the neck and, in front, a bib that runs on under the edges. Or, under a jacket, down to a line of places
    `low`, close round the body, its second row `tucked` metres over the first. `deep` under the open shirt: (at the neck, and how much more down there)."""
    if low is None:
        # The lower edge of the bib: the edges of the shirt, moved on under it.
        line = cloth.at[edge]
        low = line + aside_of(line, outside.normals[edge], m.collar.origin) * 0.020
    count = 2 * (len(low) - 1)
    ring = cloth.more(count)
    side = np.radians(100)
    turn = np.concatenate([np.linspace(-side, side, count // 2 + 1), np.linspace(side, 2 * np.pi - side, count // 2 + 1)[1:-1]])
    how = polo_of(how, m) if how.get("polo") else how
    more = over_a_throat(look.skin, m.collar, turn, how)
    cloth.at[ring] = m.collar.at(how["band_up"], turn, 0.0024) + more(how["band_up"])[:, None] * m.collar.normal(how["band_up"], turn)
    mirror = np.concatenate([np.arange(count // 2 + 1)[::-1], count // 2 + np.arange(1, count // 2)[::-1]])
    cloth.pair(ring, ring[mirror])
    m.throat = np.append(ring, ring[0])
    band_on(cloth, m, how, m.throat, lambda height: np.append(more(height), more(height)[0]))
    if how.get("vee"):
        opened_in_a_v(cloth, m, look, turn, *how["vee"])
    grid = np.full((rows + 1, len(low)), -1)
    grid[rows] = m.throat[:len(low)]
    grid = cloth.piece("bib", grid)
    share = np.arange(rows)[:, None, None] / rows
    if tucked is not None:
        long = np.linalg.norm(cloth.at[grid[rows, len(low) // 2]] - low[len(low) // 2])
        share = np.append(0.0, np.linspace(tucked / long, 1, rows)[:-1])[:, None, None]
    places = (1 - share) * low + share * cloth.at[grid[rows]]
    if base:
        # Under a jacket it goes round the chest. A straight line from the opening up to the neck runs right through a bust, and from in there the nearest skin is the one at its side:
        # each place is met from in front instead.
        chest = without_arms(look)
        flat = laid_on(chest, met_near(chest, places).reshape(-1, 3), 0.0035)
        places = places + eased((1 - share) * 4) * (flat.reshape(places.shape) - places)
    else:
        under = deep[0] + deep[1] * (1 - share[..., 0])
        flat = laid_on(look.top, places.reshape(-1, 3), 0.0).reshape(places.shape)
        normals = unit(flat - laid_on(look.top, places.reshape(-1, 3), -0.01).reshape(places.shape))
        places = places + eased((1 - share) * 1.6) * (flat - under[..., None] * normals - places)
    cloth.at[grid[:rows]] = off_skin(look.skin, places.reshape(-1, 3), 0.0025).reshape(places.shape)
    # And nowhere over the shirt.
    some = grid[:rows].ravel()
    triangle, shares, place = near(cloth.at[some], outside)
    normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
    gap = cloth.at[some] - place
    over = dot(gap, normal)
    inside = np.linalg.norm(gap - over[:, None] * normal, axis=1) < 0.002
    cloth.at[some] -= np.where(inside, np.maximum(over + 0.0075, 0), 0)[:, None] * normal
    cloth.pair(grid[:rows], grid[:rows, ::-1])


def jaw_over(look, collar):
    """How high above the closed neckline the head begins, for each angle round the neck (a function, metres): what stands round the neck has to end below it."""
    at, head = look.skin.points, look.skin.weights[:, list(look.bones).index("Head")]
    some = at[(head > 0.75) & (at[:, 2] < look.joints["Head"][2] + 0.06)]
    height, turn = collar.height(some), collar.angle(some)
    steps = np.radians(np.arange(-180, 180, 10))
    apart = np.abs((turn[None] - steps[:, None] + np.pi) % (2 * np.pi) - np.pi)
    lowest = np.array([height[row < np.radians(14)].min() if (row < np.radians(14)).any() else 0.12 for row in apart])
    even = (np.roll(lowest, 1) + 2 * lowest + np.roll(lowest, -1)) / 4
    return lambda angle: np.interp(angle, steps, np.minimum(even, lowest + 0.004), period=2 * np.pi)


def collar_on(cloth, m, how, outside, lift=None):
    """The collar: a stand up the neck, a roll and a leaf that falls over it and lies on the shirt, longest at its two points in front. `lift` tells how far its leaf has to go out for
    what lies on the shirt there: (cloth, m, how, the grid of the collar) -> metres for every place of the leaf; `m.leaf_short` is then how much of its length is left."""
    columns, start = how["collar_columns"], np.radians(how["open_from"] - 2)
    # Closer together in front, where the points are.
    step = np.linspace(-1, 1, columns + 1)
    turn = np.pi + (np.pi - start) * np.sign(step) * (1 - (1 - np.abs(step)) ** how.get("to_the_points", 1.0))
    behind = np.sin(np.clip((np.minimum(turn, 2 * np.pi - turn) - start) / (np.pi - start), 0, 1) * np.pi / 2)
    stand = how["stand"][0] + (how["stand"][1] - how["stand"][0]) * behind
    # A collar that is worn open leans apart: its front edges go on up as those of the shirt under them do, and at the roll they stand `slant` degrees farther aside than at the seam.
    lean = np.radians(how.get("slant", 0.0)) * (1 - behind) ** 1.5 * np.sign(np.pi - turn)
    if m.whole:
        stand = np.clip(how.get("to_jaw", 0.88) * (m.jaw(turn + lean) - how["band_up"] + 0.004), 0.6 * how["stand"][0], stand)
        if how.get("seen"):
            # (Beside a short neck its roll was at the ears.)
            stand = np.minimum(stand, np.maximum(m.jaw(turn) - how["band_up"] + 0.004 - 0.020, 0.55 * stand))
    front = np.minimum(turn, 2 * np.pi - turn)
    wide = how["leaf"][0] + (how["leaf"][1] - how["leaf"][0]) * eased(behind / how.get("leaf_to", 0.75))
    # Worn open the two leaves do not fall alike: one points `uneven` degrees farther out than the other and is by a share longer.
    more, longer = how.get("uneven", (0.0, 0.0))
    ahead = 1 - eased((front - start) / np.radians(75))
    side = np.sign(np.pi - turn)
    wide = wide * (1 + longer * side * ahead)
    if "leaf_side" in how:
        # Two points, and beside them a leaf that is as broad all the way to the sides, where it goes in behind the collar of a jacket: how broad, and between which angles it ends.
        broad, begin, end = how["leaf_side"]
        wide = broad + (how["leaf"][0] - broad) * (1 - eased((front - start) / np.radians(30)))
        wide = how["leaf"][1] + (wide - how["leaf"][1]) * (1 - eased((np.degrees(front) - begin) / (end - begin)))
    def frame(height, out, share=0.0):
        """Places at a height over the seam, `out` off the neck, `share` of the way from there to the roll."""
        at = turn + share * lean
        return m.collar.at(height, at, 0.0) + (m.collar.at(height, at, 0.01) - m.collar.at(height, at, 0.0)) * 100 * np.asarray(out)[..., None]

    base = how["band_up"] - 0.004
    near_, ahead_ = how.get("off", (0.0062, 0.006))
    inner = near_ + ahead_ * (1 - behind)
    # No place of the stand nearer to the neck than `clear`: the rounds it is made on are even, and the neck grows wider towards the head. Round whole skin the rim stands off a little
    # more: as the arms come down from how the body is drawn, the sides of the neck go out there by some 4 mm.
    short = np.max([missing(m.skin, frame(base + share * stand, inner, share), how["clear"] + (0.0035 * share if m.whole else 0))[0] for share in (0.25, 0.5, 0.75, 1.0)], axis=0)
    inner = inner + no_less(np.concatenate([short, np.zeros(8)]))[:len(short)]
    if how.get("even"):
        # In one line round behind, over the rolls of a thick neck, whose hollows it followed in dents: first out as far as the farthest beside each place, then evened.
        wall = np.max([np.pad(inner, 3, mode="edge")[k:k + len(inner)] for k in range(7)], axis=0)
        for _ in range(12):
            wall[1:-1] = (wall[:-2] + 2 * wall[1:-1] + wall[2:]) / 4
        inner = inner + (np.maximum(wall, inner) - inner) * eased(behind / 0.35)
    # The outer edge of the leaf: from the seam at the neck out over the shirt, a step at a time. At the points it goes down the chest.
    heading = front - (start - np.radians(how["point_to"] + more * side)) * ahead
    heading = np.where(turn > np.pi, -heading, heading)
    way = np.stack([np.sin(heading), np.cos(heading), np.zeros(len(turn))], axis=1) @ m.collar.axes
    at = laid_on(outside, frame(base, inner + 0.004), 0.0)
    steps, path = 14, []
    for _ in range(steps):
        triangle, shares, place = near(at, outside)
        normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        go = unit(way - dot(way, normal)[:, None] * normal)
        at = laid_on(outside, at + go * (wide / steps)[:, None], 0.0)
        path.append(at)
    arrive = unit(path[-1] - path[-3])
    if "leaf_side" in how:
        # Cut in one line from point to point.
        line = path[-1].copy()
        for _ in range(6):
            line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        path[-1] = laid_on(outside, line, 0.0)
    elif m.whole:
        # Cut in one line from each point round behind, without the steps of the cloth it lies on.
        line = path[-1].copy()
        for _ in range(4):
            line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        if how.get("even"):
            # (Under the roll of a thick neck the way down the back stopped short in the middle, in a nick.)
            much = eased((behind[1:-1] - 0.6) / 0.3)[:, None]
            for _ in range(60):
                line[1:-1] += much * ((line[:-2] + 2 * line[1:-1] + line[2:]) / 4 - line[1:-1])
        path[-1] = laid_on(outside, line, 0.0)
    edge = laid_on(outside, path[-1], how["thick"] + 0.0012)
    roll = frame(base + stand, inner + 0.0030, 1.0)
    up = m.collar.axes[2]
    out_ = unit(frame(base + stand, inner + 0.01, 1.0) - frame(base + stand, inner, 1.0))
    leaves = unit(how.get("soft_roll", 0.35) * out_ - up)
    leaf = curve(roll, edge, leaves, arrive, how["leaf_rows"] + 1)
    rows = [leaf[::-1]]
    rows.append((roll + 0.0028 * up - 0.0022 * out_)[None])
    rows.append((roll + 0.0012 * up - 0.0050 * out_)[None])
    # Behind the leaf, where nobody sees it, the stand draws back onto the neck: as the shoulders go up in fright or in a laugh the leaf comes closer.
    hidden = 0.0045 * eased((front - np.radians(52)) / np.radians(22))
    for share in (0.55, 0.0):
        # (`flush`: its front corners stand no farther ahead than the edge of the leaf, or they look out from behind it as a second collar.)
        rows.append(frame(base + share * stand - (0.004 if share == 0 else 0), inner - 0.0004 - hidden, max(share, how.get("flush", 0.0)))[None])
    places = np.concatenate(rows)
    # Both sides are the mean of the two, and the uneven leaves differ from that by a few millimetres: each by itself on cloth that lies uneven, one fell to half of the other.
    even = (places + places[:, ::-1] * FLIP) / 2
    apart = np.linalg.norm(places - even, axis=-1, keepdims=True)
    places = even + (places - even) * (np.minimum(1, 0.005 / np.maximum(apart, 1e-9)) if more or longer else 0)
    grid = cloth.piece("collar", np.full(places.shape[:2], -1))
    cloth.at[grid] = places
    cloth.pair(grid, grid[:, ::-1])
    # The leaf lies on the shirt, not in it.
    some = grid[1:how["leaf_rows"]]
    for _ in range(2):
        triangle, shares, place = near(cloth.at[some.ravel()], outside)
        normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))
        over = dot(cloth.at[some.ravel()] - place, normal)
        cloth.at[some.ravel()] += np.maximum(how["thick"] + 0.0012 - over, 0)[:, None] * normal
    # Nor in the stand, which goes out faster than the leaf falls where the neck grows wide towards the shoulders.
    for row in some:
        height, angle = m.collar.height(cloth.at[row]), np.unwrap(m.collar.angle(cloth.at[row])) % (2 * np.pi)
        on_it = m.collar.at(height, angle, 0.0)
        out = unit(m.collar.at(height, angle, 0.01) - on_it)
        short = how["thick"] + 0.0016 - (dot(cloth.at[row] - on_it, out) - np.interp(angle, turn, inner))
        cloth.at[row] += no_less(np.where((height > base - 0.006) & (height < base + stand), np.maximum(short, 0), 0))[:, None] * out
    n = how["leaf_rows"]
    if lift is not None:
        cloth.at[grid[:n]] += lift(cloth, m, how, grid)
        wide = wide * m.leaf_short
    ring = np.concatenate([grid[n:0:-1, 0], grid[0], grid[1:n + 1, -1]])
    inside = np.concatenate([grid[n:0:-1, 1], [grid[1, 1]], grid[1, 1:-1], [grid[1, -2]], grid[1:n + 1, -2]])
    # Folded in no deeper than the leaf is long, or it comes out over the roll behind.
    most = how.get("leaf_folded", 0.012)
    deep = np.concatenate([np.full(n, most), np.minimum(most, 0.5 * wide), np.full(n, most)])[:, None] if m.whole else most
    turned_in(cloth, "collar edge", ring, inside, how["thick"], deep)
    m.collar_grid, m.rims = grid, [(ring, inside)]
    # The stand goes as the leaf before it, height for height, and the folded edge as the leaf over it.
    high, count = cloth.at[grid] @ up, grid.shape[1]
    others, shares = np.zeros((len(grid) - n - 1, count, 2), int), np.zeros((len(grid) - n - 1, count, 2))
    for column in range(count):
        row = np.interp(high[n + 1:, column], np.maximum.accumulate(high[:n + 1, column]), np.arange(n + 1.0))
        low = np.minimum(row.astype(int), n - 1)
        others[:, column] = np.stack([grid[low, column], grid[low + 1, column]], axis=1)
        shares[:, column] = np.stack([low + 1 - row, row - low], axis=1)
    rim = 2 if m.whole else 0
    if m.whole:
        # Round whole skin its rim goes as the neck in it does: what is an even mixture along the cloth let the neck out over it.
        cloth.clings, cloth.falls, cloth.stand = grid[n:n + 1 + rim], grid[:n], grid[n + 2:]
    cloth.like.append((grid[n + 1 + rim:].ravel(), others[rim:].reshape(-1, 2), shares[rim:].reshape(-1, 2)))
    folded = cloth.pieces["collar edge"].grid[:3]
    part = np.array([0.8, 0.0, 0.0])[:, None] + np.zeros(len(ring))
    cloth.like.append((folded.ravel(), np.broadcast_to(np.stack([ring, inside], axis=1), folded.shape + (2,)).reshape(-1, 2), np.stack([1 - part, part], axis=-1).reshape(-1, 2)))


def plate_at(cloth, name, start, outside, outline, rings, lift, plain, tilt=0.0):
    """A small hard thing on the place of a surface nearest to `start`, `lift` metres off it: an `outline` (n x 2, metres, once round to the left as seen from outside) drawn together by
    `rings`, (share of the outline, metres off its ground) from its foot to its middle. `tilt`: how much its lower end stands off (metres a metre)."""
    triangle, shares, place = near(np.asarray(start, float)[None], outside)
    normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))[0]
    place = place[0] + lift * normal
    right = unit(np.array([1.0, 0, 0]) - normal[0] * normal)
    up = np.cross(normal, right)
    grid = cloth.piece(name, np.full((len(rings), len(outline)), -1))
    grid = np.concatenate([grid, grid[:, :1]], axis=1)
    cloth.pieces[name].grid = grid
    outline = np.concatenate([outline, outline[:1]])
    for row, (share, high) in enumerate(rings):
        flat = share * (outline - outline[:-1].mean(axis=0)) + outline[:-1].mean(axis=0)
        cloth.at[grid[row]] = place + (high - tilt * flat[:, 1:]) * normal + flat[:, :1] * right + flat[:, 1:] * up
    cloth.hidden.add(name)
    cloth.plain[name] = plain


def button_at(cloth, name, start, outside, wide, lift, plain="button", sides=10, sewn=None):
    """A button on the place of a surface nearest to `start`, `lift` metres off it: a rim all round a dish, and in that the two threads it is `sewn` on with. (A press stud and a button of metal
    have none; nor have those too small to see it.)"""
    turn = np.linspace(0, 2 * np.pi, sides + 1)[:-1]
    ring = np.stack([np.cos(turn), np.sin(turn)], axis=1)
    sewn = wide > 0.0078 and plain == "button" if sewn is None else sewn
    rim = 0.30 * wide
    # (A shirt has many of the small ones, and nobody sees a dish in them.)
    rings = [(1.0, 0.0002), (1.0, 0.65 * rim), (0.78, rim), (0.64, 0.50 * rim), (0.0, 0.46 * rim)] if sewn else [(1.0, 0.0002), (1.0, 0.55 * rim), (0.74, 1.05 * rim), (0.0, 1.16 * rim)]
    plate_at(cloth, name, start, outside, ring * wide, rings, lift, plain)
    if sewn:
        for word, aside in (("one", -0.17), ("two", 0.17)):
            bar = np.array([(-0.30, -0.055), (0.30, -0.055), (0.30, 0.055), (-0.30, 0.055)]) + (0.0, aside)
            plate_at(cloth, f"{name} thread {word}", start, outside, bar * wide, [(1.0, 0.44 * rim), (0.0, 0.84 * rim)], lift, "button thread")


def slider_at(cloth, start, outside, lift):
    """What a zip is drawn up by: the slider over the teeth, and its pull, that hangs down from it."""
    body = np.array([(-0.0044, -0.0070), (0.0044, -0.0070), (0.0062, 0.0035), (0.0046, 0.0072), (-0.0046, 0.0072), (-0.0062, 0.0035)]) * 1.45
    plate_at(cloth, "zip slider", start, outside, body, [(1.0, 0.0), (1.0, 0.0026), (0.78, 0.0038), (0.0, 0.0040)], lift, "zip metal")
    pull = np.array([(-0.0030, -0.0270), (0.0030, -0.0270), (0.0042, -0.0235), (0.0026, -0.0030), (-0.0026, -0.0030), (-0.0042, -0.0235)]) * 1.45
    plate_at(cloth, "zip pull", start, outside, pull, [(1.0, 0.0030), (1.0, 0.0048), (0.70, 0.0056), (0.0, 0.0056)], lift, "zip metal", tilt=0.05)


def buttons_on(cloth, m, how, outside):
    """Buttons down the middle of the front."""
    top = outside.points[m.front[-1, m.front.shape[1] // 2]][2] - 0.012
    count = int(round((top - m.hem - 0.05) / how["button_step"])) + 1
    for number, height in enumerate(np.linspace(top, m.hem + 0.05, count)):
        start, lift = np.array([m.bend(height), m.body.at(height, 0.0)[1], height]), 0.0
        if "placket" in cloth.pieces:
            # On the strip as high as that lies there: between two of its rows it goes straight over the hollow of the chest, and one button was sunk in it but for its middle.
            triangle, shares, place = near(start[None], outside)
            normal = unit((shares[:, :, None] * outside.normals[outside.triangles[triangle]]).sum(axis=1))[0]
            strip = near(place + 0.012 * normal, SimpleNamespace(points=cloth.at, triangles=cloth.triangles("placket")))[2][0]
            lift = float(np.clip(dot(strip - place[0], normal) + 0.0003, 0.0031, 0.0090))
        button_at(cloth, f"button {number}", start, outside, how["button"], lift)


# The pocket of a shirt (metres): half as wide as it is, how deep at its sides and in the middle, and where its upper edge is from the lowest point of the opening.
POCKET = (0.048, 0.092, 0.108, (0.082, -0.012))
# How a band sewn on stands off the cloth, across it: (how far in from its edge, how high), metres.
STEP = ((0.0, 0.0), (0.0016, 0.0031))


def pocket_on(tip):
    """The places of a pocket on the map of the front, rows from its lower edge up (6 x 6 x 2, metres), and how high each stands: at the mouth a little more."""
    half, side, deep, (aside, down) = POCKET
    inner = STEP[1][0]
    across = np.array([-half, -half + inner, -half / 3, half / 3, half - inner, half])
    share = np.array([0.0, inner / side, 0.35, 0.70, 1 - inner / side, 1.0])[:, None]
    low = -deep + (deep - side) * np.abs(across) / half
    flat = np.stack([np.broadcast_to(across, (6, 6)), (1 - share) * low], axis=-1) + (aside, tip + down)
    high = np.zeros((6, 6))
    high[1:5, 1:5] = STEP[1][1]
    high[4, 1:5] += 0.0012
    return flat, high


def pieces_on(cloth, m, how):
    """What is sewn on the shirt and stands up from it: the band of the buttons, the pocket, and the folded hems of trunk and sleeves."""
    normals = cloth.normals("front", "back", "left", "right")
    uv, half, (inner, high) = cloth.pieces["front"].uv, how["button_band"] / 2, STEP[1]
    tip = uv[-1, uv.shape[1] // 2, 1]
    up = np.concatenate([[0.0, 0.0006], np.linspace(0.02, tip - 0.02, 18), [tip + 0.0014, tip + 0.0030]])
    flat = np.stack(np.broadcast_arrays(np.array([-half, -half + inner, half - inner, half])[None], up[:, None]), axis=-1)
    tall = np.zeros(flat.shape[:2])
    tall[1:-1, 1:3] = high
    sewn_on(cloth, "placket", "front", flat, tall, normals)
    if "sign" not in how.get("colours", ()) and not how.get("bare"):
        sewn_on(cloth, "pocket", "front", *pocket_on(tip), normals)
    # The hem of a shirt is two layers of thin cloth: three millimetres high all round it was a tube.
    high = high * (0.35 if how.get("bare") else 1.0)
    hem_rolls(cloth, how, ("front", "back") if how.get("rolled") else ("front", "back", "left", "right"), high, normals)


def hem_rolls(cloth, how, names, high, normals):
    """The hem as two layers of cloth: a strip that stands `high` metres up from the rest, down to the edge."""
    inner = STEP[1][0]
    for name in names:
        uv, wide = cloth.pieces[name].uv, how["cuff"] if how.get("long") and name in ("left", "right") else how["folded"]
        way = uv[1] - uv[0]
        way = way / np.linalg.norm(way, axis=1, keepdims=True)
        along = np.array([0.0, 0.0008, wide - inner, wide + 0.0008])
        strip = np.array([0.0, high, high, 0.0])[:, None] + np.zeros(len(way))
        sewn_on(cloth, f"{name} hem roll", name, uv[0][None] + along[:, None, None] * way[None], strip, normals)
        if name in ("front", "back"):
            cloth.rolls = {**getattr(cloth, "rolls", {}), name: strip}


def sunk(cloth, m):
    """The seam of a sleeve over the shoulder: drawn in, and after it the sleeve comes up in a soft roll; under the arm it lies as it is."""
    normals = cloth.normals("front", "back", "left", "right")
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        high = cloth.at[grid[-1]][:, 2]
        share = eased((high - high.min()) / np.ptp(high) * 1.6 - 0.5)[:, None]
        for row, out in ((-1, -0.0014), (-2, 0.0034), (-3, 0.0016)):
            cloth.at[grid[row, :-1]] += (out * share * normals[grid[row]])[:-1]


def pen_in(cloth, place, normal, up, sides=8):
    """A pen in the pocket, what one sees of it: its cap over the edge of the pocket (at `place`, `normal` the way off the cloth) and the clip in front of it."""
    normal, right = unit(normal), unit(np.cross(up, normal))
    up = np.cross(normal, right)
    turn = -np.linspace(0, 2 * np.pi, sides + 1) + np.pi / 2
    tube = lambda rows, round_, out: np.stack([place + high * up + out * normal + wide * round_ for high, wide in rows])
    cap = tube(((-0.004, 0.0040), (0.001, 0.0045), (0.021, 0.0045), (0.0245, 0.0034), (0.0255, 0.0)), np.cos(turn)[:, None] * right + np.sin(turn)[:, None] * normal, 0.0032)
    corners = np.array([(-1, 0), (-1, 1), (1, 1), (1, 0), (-1, 0)]) * (0.0014, 0.0016)
    clip = tube(((-0.0170, 0.0), (-0.0170, 1.0), (0.0190, 1.0), (0.0190, 0.0)), corners[:, :1] * right + corners[:, 1:] * normal, 0.0)
    clip += np.array([0.0020, 0.0020, 0.0070, 0.0070])[:, None, None] * normal
    for name, places in (("pen", cap), ("pen clip", clip)):
        if name not in cloth.pieces:
            grid = cloth.piece(name, np.full((len(places), places.shape[1] - 1), -1))
            cloth.pieces[name].grid = np.concatenate([grid, grid[:, :1]], axis=1)
            cloth.hidden.add(name)
            cloth.plain[name] = "pen"
        cloth.at[cloth.pieces[name].grid] = places


# ---- the garments

def level_for(how):
    """How much a top laid flat minds that its lines run level: all it can where its cloth has lines, and little where flowers or leaves lie strewn over it, that want their true size: beside
    the armhole they were drawn out to twice their width."""
    return 6.0 if how.get("pattern") in STREWN else LEVEL


def never_back(cloth, name, least=0.4):
    """No row of a panel lies below the one under it on the map. The seam of a tee on the shoulder lies before its crest: the back goes over that and down again in front, and at the seam it
    has the heights of the front, which are lower. There the last rows lay folded on the map, and the seam that is painted along it was seen twice, a wedge up to the armhole."""
    grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
    for row in range(len(grid) - 2, -1, -1):
        there = (grid[row] >= 0) & (grid[row + 1] >= 0)
        long = np.linalg.norm(cloth.at[grid[row + 1, there]] - cloth.at[grid[row, there]], axis=1)
        uv[row, there, 1] = np.minimum(uv[row, there, 1], uv[row + 1, there, 1] - least * long)


def evenly_up(cloth, m, level):
    """How far up the cloth each place of the trunk lies on the map, above the armpits, found once more so that where the cloth has to give it gives by the same share everywhere. `flattened`
    lets every thread of the grid give by as much as the next, however short it is: under the opening of a shirt, where eight rows lie in a hand's breadth, the cloth was squeezed there to half
    of its height, and the checks beside the buttons made a hook."""
    low = len(m.back) - 1 - int((m.front[:, 0] < 0).sum())
    pairs, steps, weights = [], [], []
    for name, right in (("front", 1.0), ("back", -1.0)):
        grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
        normal = cloth.normals(name)
        for one, two, was in ((grid[:, :-1], grid[:, 1:], uv[:, 1:, 1] - uv[:, :-1, 1]), (grid[:-1], grid[1:], uv[1:, :, 1] - uv[:-1, :, 1])):
            good = (one >= 0) & (two >= 0)
            one, two, was = one[good], two[good], was[good]
            n = unit(normal[one] + normal[two])
            # Level as far as the cloth goes up; where it leans back over the shoulders, up is square to the way from arm to arm.
            lean = eased((n[:, 2:] - 0.55) / 0.35)
            across = unit(np.array([right, 0, 0]) - right * n[:, :1] * n)
            rise = unit((1 - lean) * unit(UP - n[:, 2:] * n) + lean * np.cross(n, across))
            step = cloth.at[two] - cloth.at[one]
            long = np.maximum(np.linalg.norm(step, axis=1), 1e-5)
            along = dot(step, rise)
            pairs.append(np.stack([one, two], axis=1))
            steps.append(along - was)
            weights.append((1 + level * (1 - (along / long) ** 2)) * np.minimum(0.02 / long, 8.0))
    pairs = np.concatenate(pairs)
    place, number = np.unique(pairs, return_inverse=True)
    number = number.reshape(-1, 2)
    under = np.unique(np.concatenate([m.front[:low + 1].ravel(), m.back[:low + 1].ravel()]))
    more = np.zeros(len(cloth.at))
    # (`least` pins the mean of what it holds, each by itself strongly.)
    more[place] = least(len(place), number[:, 0], number[:, 1], np.concatenate(steps), np.concatenate(weights), np.flatnonzero(np.isin(place, under)))
    for name in ("front", "back"):
        piece = cloth.pieces[name]
        piece.uv[..., 1] += np.where(piece.grid >= 0, more[piece.grid], 0)


def lay_top(cloth, m, level=LEVEL):
    """The trunk and the sleeves of a top laid flat, the trunk by its height, the sleeves along the arm. That is done before the folds: the pattern goes
    into a fold with the cloth."""
    middle, rise = m.front.shape[1] // 2, {}
    for name, right in (("front", 1.0), ("back", -1.0)):
        # Below the arms a stripe is level. Over the chest and the shoulders, where the cloth leans back and up is no longer a way along it, it runs
        # from arm to arm: square to that is up the cloth.
        place = cloth.pieces[name].grid.ravel()
        normal = cloth.normals(name)[place]
        across = unit(np.array([right, 0, 0]) - right * normal[:, :1] * normal)
        above = eased((cloth.at[place][:, 2] - m.hole[0][2] - 0.02) / 0.07)[:, None]
        upright = unit(UP - normal[:, 2:] * normal)
        rise[name] = unit((1 - above) * upright + above * np.cross(normal, across))
    flattened(cloth, ("front", "back"), rise, np.concatenate([m.front[0], m.back[0]]), {"front": middle, "back": middle}, level)
    evenly_up(cloth, m, level)
    for name in ("front", "back"):
        never_back(cloth, name)
    for name, side in (("left", 1), ("right", -1)):
        if name not in cloth.pieces:
            continue
        grid = cloth.pieces[name].grid
        # Up a sleeve is along the arm: one way, or in a long one from ring to ring.
        up = -m.arm_axes[2] * (side, 1, 1) if m.arm else np.repeat(unit(np.gradient(cloth.at[grid[:, :-1]].mean(axis=1), axis=0)), grid.shape[1], axis=0)
        flattened(cloth, (name,), {name: up}, grid[0], {name: grid.shape[1] // 2}, level)
        if m.arm:
            # Under the arm the last rows of a short sleeve come down again to the pit. On the map they came back over the first, and the seam there was of the colour of the trim: a white tongue as soon as an arm went up.
            flat = cloth.pieces[name].uv
            for row in range(1, len(flat)):
                flat[row, :, 1] = np.maximum(flat[row, :, 1], flat[row - 1, :, 1] + 0.0012)


# How much of the shade in the hollow round a neck the band of a T-shirt keeps.
BAND_LIT = 0.15
# And of the shade between the arms and the trunk: that is there while the arms hang, and painted in full it was a dark stain on the side as soon as they moved.
TRUNK_LIT = {"front": 0.55, "back": 0.55, "left": 0.65, "right": 0.65}


def tee(look, how):
    """A T-shirt: trunk, sleeves, band and folded hems."""
    cloth, m = cut_top(look, how)
    set_sleeves(cloth, m, look, how)
    settled(cloth, m, look, how)
    lay_top(cloth, m, level_for(how))
    more = (GATHERS if how.get("puff") else []) + (HIP_FOLDS if how.get("folds") == "hips" else [])
    m.folds = JERSEY_FOLDS[look.sex] + more
    if getattr(look, "whole", False):
        folds_, creases = pulls(cloth, m, look)
        m.folds = folds_ + SLEEVE_FOLDS + more
        m.soft = creases + of_this_body(m, "short", SLEEVE_CREASES, 0.45, 1.25)
        how.setdefault("fabric", "fine_jersey")
        # The thin cloth of sport is of nylon, and shines a little.
        m.gleam = 0.17 if how.get("sport") else 0
    m.folds = [] if how.get("modelled") else m.folds
    pressed(cloth, m.folds, m.neck)
    taken_in(cloth, m)
    off_arm(cloth, m, how)
    if how.get("puff"):
        puffed(cloth, m, look, how)
    over_all_skin(cloth, m, look)
    if getattr(look, "whole", False):
        fallen(cloth, m, look, how)
        straight_under_the_arm(cloth)
    if how.get("pattern") in STREWN:
        # What was drawn on since, over the shoulders and under the arms, would draw the flowers out with it.
        lay_top(cloth, m, level_for(how))
    m.inside = measured(cloth, m)
    banded(cloth, m, how)
    if getattr(look, "whole", False):
        hem_rolls(cloth, how, ("front", "back"), 0.0009, cloth.normals("front", "back", "left", "right"))
    hem, above = (np.concatenate([m.front[row], m.back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", hem, above, how["thick"], how["folded"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], how["folded"])
        if getattr(look, "whole", False) and not how.get("long"):
            narrow_inside(cloth, name)
        ends = [word for word in ("trim", "sleeves") if word in how.get("colours", ())]
        if ends:
            cloth.plain[f"{name} hem"] = ends[0]
    m.open = ends_of(cloth)
    if getattr(look, "whole", False):
        # Between neck and shoulder little of the sky is seen, and a band of the colour of the sleeves' ends came out at half of it.
        m.lit = {"band": BAND_LIT, **TRUNK_LIT}
    return cloth, m


def tank(look, how):
    """A top without sleeves, down to the hips or on as a dress: a trunk, a band at the neck and one round each armhole, a folded hem."""
    cloth, m = cut_top(look, how)
    settled(cloth, m, look, how)
    # Flowers and diamonds want their true size more than a level row.
    lay_top(cloth, m, 6.0 if "over_knee" in how else LEVEL)
    m.folds = [row for row in (DRESS_FOLDS if "over_knee" in how else LOOSE_FOLDS) if row[0] in cloth.pieces]
    pressed(cloth, m.folds, np.concatenate([m.neck, m.left, m.right]))
    taken_in(cloth, m)
    m.inside = measured(cloth, m)
    banded(cloth, m, how)
    hem, above = (np.concatenate([m.front[row], m.back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", hem, above, how["thick"], how["folded"])
    m.open = ends_of(cloth)
    return cloth, m


# The collar of a shirt that is worn open, laid over the one of the table: a stand of two or three centimetres, a leaf of four that covers it behind and lies on the collar bones with its two points.
TURNED_DOWN = dict(stand=(0.015, 0.028), leaf=(0.042, 0.015), leaf_to=0.7, point_to=36.0, open_from=17.0, soft_roll=1.1, uneven=(1.0, 0.02), off=(0.0026, 0.0008), clear=0.0024, collar_columns=34)
# How deep the creases are on the woven cloth of a shirt, against those of a T-shirt.
CRISP = 0.85


def shirt(look, how):
    """A shirt with a turned-down collar, its first buttons open over a T-shirt, or `bare`, over the skin: trunk, sleeves, folded edges, collar, buttons; of the
    T-shirt only what shows, its band and a bib."""
    cloth, m = cut_top(look, how)
    (long_sleeves if how.get("long") else set_sleeves)(cloth, m, look, how)
    settled(cloth, m, look, how)
    lay_top(cloth, m, level_for(how))
    if how.get("bare"):
        # Turned down flat, of the measures a shirt has, whatever the figure is told: a collar as high as the neck is one of a play.
        how = {**how, **TURNED_DOWN}
    edge, beside = open_edge(m.front, how)
    m.folds = [row for row in SHIRT_FOLDS if row[0] in ("front", "back")] + ELBOW_FOLDS if how.get("long") else SHIRT_FOLDS
    # `soft`: by how much less deep than on the shirt of the cast of before.
    m.folds = [(name, line, high * (how.get("soft", 1.0) if name in ("front", "back") else 1.0), *rest) for name, line, high, *rest in m.folds]
    creases = None
    if getattr(look, "whole", False):
        # The trunk of a shirt on somebody's own figure is held where a T-shirt is, and by its buttons.
        trunk, creases = pulls(cloth, m, look, 0.55)
        m.folds = [(name, line, 0.85 * high, *rest) for name, line, high, *rest in trunk] + [row for row in m.folds if row[0] not in ("front", "back")]
    m.folds = [] if how.get("modelled") else m.folds
    pressed(cloth, m.folds, np.concatenate([m.neck, edge]))
    sunk(cloth, m)
    m.bend = swayed(cloth, m, how)
    taken_in(cloth, m)
    off_arm(cloth, m, how)
    over_all_skin(cloth, m, look)
    if getattr(look, "whole", False):
        if not how.get("long"):
            straight_under_the_arm(cloth)
        m.soft = [(name, line, CRISP * high, wide, way) for name, line, high, wide, way in creases + (LONG_CREASES if how.get("long") else SLEEVE_CREASES)]
        m.lit = dict(TRUNK_LIT)
    m.inside = measured(cloth, m)
    hem, above = (np.concatenate([m.front[row], m.back[row, 1:]]) for row in (0, 1))
    turned_in(cloth, "hem", hem, above, how["thick"], how["folded"])
    for name in ("left", "right"):
        grid = cloth.pieces[name].grid
        turned_in(cloth, f"{name} hem", grid[0], grid[1], how["thick"], how["folded"])
        if getattr(look, "whole", False) and not how.get("long"):
            narrow_inside(cloth, name)
    outside = SimpleNamespace(points=cloth.at.copy(), triangles=cloth.triangles("front", "back", "left", "right"))
    outside.normals = normals_of(outside.points, outside.triangles)
    # The open edges, folded in: their free side is up, so the ring goes the other way round.
    turned_in(cloth, "edge", edge[::-1], beside[::-1], how["thick"], 0.007)
    pieces_on(cloth, m, how)
    if not how.get("bare"):
        under_shirt(cloth, m, look, how, outside, edge)
    collar_on(cloth, m, how, outside)
    buttons_on(cloth, m, how, outside)
    # Edges have the colour of what they are the edge of.
    for name, word in (("collar edge", "collar"), ("left hem", "cuffs"), ("right hem", "cuffs"), ("left hem roll", "cuffs"), ("right hem roll", "cuffs"), ("edge", "placket")):
        if word in how.get("colours", ()) and name in cloth.pieces:
            cloth.plain[name] = word
    if "pen" in how.get("colours", ()):
        # About where it will be: the painter, who knows where the pocket is, puts it there.
        spot = laid_on(outside, cloth.at[m.front[-3, m.front.shape[1] // 2 + 4]][None], 0.0)[0]
        pen_in(cloth, spot, laid_on(outside, spot[None], 0.01)[0] - spot, UP)
    rolled(cloth, "collar")
    if how.get("bare"):
        m.open = [np.concatenate([edge, m.neck[:-1]]), cloth.pieces["left"].grid[0], cloth.pieces["right"].grid[0]]
        return cloth, m
    rolled(cloth, "band")
    line = cloth.pieces["bib"].grid
    flattened(cloth, ("bib",), {"bib": (0, 0.4, 1)}, line[0, line.shape[1] // 2], {"bib": line.shape[1] // 2})
    m.open = ends_of(cloth)
    return cloth, m


def lips_of(cloth, m):
    """The places of the bands on bare skin that end in it (`m.edges`): the last rows of an armhole without a sleeve and of a wide neckline."""
    names = {"neck": "band", "left": "band left", "right": "band right"}
    return np.unique(np.concatenate([cloth.pieces[names[word]].grid[-2:].ravel() for word in m.edges] + [np.zeros(0, int)]))


def ends_of(cloth):
    """Where the skin comes out of a top, as rounds of places: at the neck and at the two hems of the sleeves, or at the bands of the armholes; of a band, its edge
    that one sees and not the lip that is in the skin."""
    arms = [cloth.pieces[name].grid[0] if name in cloth.pieces else cloth.pieces[f"band {name}"].grid[-2] for name in ("left", "right")]
    return [cloth.pieces["band"].grid[-2], *arms]


def under_the_neckline(look, cut, how):
    """The skin of nape and shoulders under a top (a bool per point): what is left of the trunk below the seam of the neck band, or of a closed one below its middle, out to
    the edge of an armhole, or over the point of the shoulder where a sleeve goes on; and under a dress that of the hips, which ends torn there. None of it is in sight."""
    if hasattr(cut, "gives"):
        return cut.gives
    on = [any(word in bone for word in ("Neck", "Spine", "Shoulder") + (("Arm",) if how.get("sleeve") else ())) for bone in look.bones]
    at = look.skin.points
    below = cut.collar.past(at) if "neck" in cut.edges else cut.collar.height(at) < how["band_up"] + 0.45 * how["band"]
    out = (1.2 if how.get("sleeve") else 0.8) * look.joints["LeftArm"][0]
    gives = (look.skin.weights[:, on].sum(axis=1) > 0.6) & (np.abs(at[:, 0]) < out) & below
    if "over_knee" in how:
        hips = [any(word in bone for word in ("Hips", "UpLeg", "Spine")) for bone in look.bones]
        gives |= (look.skin.weights[:, hips].sum(axis=1) > 0.6) & (at[:, 2] > cut.hem + 0.03) & (at[:, 2] < look.pit - 0.03)
    return gives


# ---- paint

def edges_of(cloth, name, low, under):
    """The outline of a panel of a top on the map, by its seams: {name: line}."""
    grid, uv = cloth.pieces[name].grid, cloth.pieces[name].uv
    last, rows = grid.shape[1] - 1, grid.shape[0] - 1
    top = np.flatnonzero(grid[rows] >= 0)
    hole = lambda column, step: np.concatenate([uv[low, [column + step * k for k in range(under + 1)]], uv[low + 1:, column + step * under]])
    return {"side 0": uv[:low + 1, 0], "side 1": uv[:low + 1, last], "hole 0": hole(0, 1), "hole 1": hole(last, -1), "top": uv[rows, top]}


# The folds of each garment: (piece, places of its grid as shares of its columns and rows from where the fold starts, how high, how wide in metres).
# Few, large and soft, where cloth is pulled or pushed together: from the armpits, under the bust, at the waist and where the hem rests on the
# hips, in the small of the back, down a sleeve. They are in the mesh (`pressed`), and once more, finer, on the map (`creased`).
# To where a crease sinks: down, to the right hand of who wears it, to the left one.
DOWN, OVER, BACK = (0.0, 0.0, -1.0), (-1.0, 0.0, -0.35), (1.0, 0.0, -0.35)
# The gathers of a short sleeve on the shoulder: (piece, places as shares across and up, how high, how wide), all pulled from the seam.
GATHERS = [("left", ((x, 0.985), (0.5 + 1.12 * (x - 0.5), y)), high, 0.0042, "pulled") for x, y, high in (
    (0.30, 0.66, 0.0020), (0.37, 0.52, 0.0026), (0.44, 0.60, 0.0024), (0.505, 0.48, 0.0028), (0.57, 0.62, 0.0024), (0.64, 0.50, 0.0026), (0.71, 0.64, 0.0020))]
# A T-shirt is thin and lies smooth over the chest and the belly: all of its folds are short and low, a few that the hips push up from the two ends of the hem and one from each
# armpit. Two broad ones from the chest to the hem, that a shirt has, hung down a man's belly like curtains. A woman's falls from the waist to the hem in two soft flutes a side.
SLEEVE_FOLDS = [("left", [(0.10, 0.95), (0.17, 0.66), (0.22, 0.30)], 0.0062, 0.0085, "pulled"), ("left", [(0.90, 0.95), (0.83, 0.62), (0.78, 0.26)], 0.0062, 0.0085, "pulled")]
# And the creases, drawn on the map alone: few, each with one soft back and one narrow hollow, and each from where something holds the cloth. From the armpit over to the chest, short ones over the
# hip where the cloth sinks together, a flute or two up from the hem, and two on a sleeve. No side is like the other. They were broad shades with no edge before, and looked like smudges.
SLEEVE_CREASES = [
    # (From under the arm, three together on the one side and two on the other; the rest of the sleeve lies still.)
    ("left", [(0.05, 0.94), (0.17, 0.80), (0.42, 0.66)], 0.0043, 0.0097, DOWN), ("left", [(0.05, 0.88), (0.13, 0.68), (0.27, 0.48)], 0.0034, 0.0088, DOWN), ("left", [(0.05, 0.98), (0.16, 0.92), (0.30, 0.88)], 0.0022, 0.0072, DOWN),
    ("left", [(0.95, 0.90), (0.86, 0.66), (0.72, 0.46)], 0.0036, 0.0093, DOWN), ("left", [(0.95, 0.96), (0.86, 0.84), (0.74, 0.76)], 0.0026, 0.0077, DOWN),
    ("right", [(0.95, 0.92), (0.84, 0.74), (0.62, 0.56)], 0.0043, 0.0097, DOWN), ("right", [(0.95, 0.97), (0.85, 0.88), (0.70, 0.80)], 0.0031, 0.0083, DOWN),
    ("right", [(0.05, 0.92), (0.14, 0.74), (0.32, 0.58)], 0.0037, 0.0093, DOWN), ("right", [(0.05, 0.86), (0.11, 0.62), (0.21, 0.42)], 0.0027, 0.0080, DOWN),
]
# On a long sleeve: from under the armpit (at it the cloth is so drawn together that a crease from there came out as a dent behind the shoulder), and pushed together inside the elbow and over the cuff.
LONG_CREASES = [
    # From the armpit, two or three; and at the crook one zigzag, each from where the last one ended. Over the cuff the sleeve sinks on itself.
    ("left", [(0.05, 0.800), (0.18, 0.745), (0.40, 0.700)], 0.0043, 0.0100, DOWN), ("left", [(0.05, 0.765), (0.13, 0.690), (0.26, 0.640)], 0.0032, 0.0088, DOWN), ("left", [(0.95, 0.780), (0.86, 0.715), (0.74, 0.680)], 0.0032, 0.0088, DOWN),
    ("left", [(0.06, 0.590), (0.22, 0.560), (0.42, 0.535)], 0.0051, 0.0095, DOWN), ("left", [(0.44, 0.538), (0.26, 0.512), (0.08, 0.500)], 0.0043, 0.0085, DOWN), ("left", [(0.05, 0.492), (0.20, 0.462), (0.35, 0.440)], 0.0041, 0.0088, DOWN),
    ("left", [(0.95, 0.545), (0.86, 0.520), (0.76, 0.512)], 0.0031, 0.0077, DOWN), ("left", [(0.60, 0.270), (0.74, 0.245), (0.92, 0.250)], 0.0031, 0.0075, DOWN), ("left", [(0.66, 0.230), (0.78, 0.212), (0.88, 0.214)], 0.0022, 0.0065, DOWN),
    ("right", [(0.95, 0.785), (0.84, 0.720), (0.66, 0.672)], 0.0041, 0.0100, DOWN), ("right", [(0.05, 0.795), (0.13, 0.730), (0.28, 0.690)], 0.0034, 0.0090, DOWN),
    ("right", [(0.94, 0.578), (0.78, 0.552), (0.56, 0.520)], 0.0051, 0.0095, DOWN), ("right", [(0.54, 0.523), (0.72, 0.492), (0.90, 0.486)], 0.0041, 0.0085, DOWN), ("right", [(0.95, 0.474), (0.84, 0.450), (0.72, 0.436)], 0.0032, 0.0080, DOWN),
    ("right", [(0.05, 0.555), (0.14, 0.528), (0.23, 0.524)], 0.0029, 0.0075, DOWN), ("right", [(0.36, 0.262), (0.24, 0.238), (0.10, 0.242)], 0.0029, 0.0075, DOWN),
]


def pulls(cloth, m, look, coat=0.0):
    """Where the cloth of a top is held on this body, and the folds that come of it: (those in the mesh, their creases on the map), rows as in the tables above. Each begins where something holds the cloth, at an
    armpit or at a stud, and dies out on its way. No two bodies have the same ones, and no side is like the other: which one is drawn more is told by the measures of the body. (With one table for all of them,
    five women had the same two dents before the belly.)
    A `coat` (1.0) is held by the studs down its front as well, and stiff cloth breaks from them across to the armpits; a shirt by its buttons, less of it."""
    pit, hem = m.hole[:, 2].min(), m.hem
    heights = np.arange(hem, pit + 0.021, 0.008)
    far = filled(rounds(without_arms(look), m.body.origin, m.body.axes, heights))
    side, front, back = ((far * way).max(axis=1) for way in (np.abs(np.sin(ANGLES)), np.cos(ANGLES), -np.cos(ANGLES)))
    among = lambda low, high: (heights >= low) & (heights <= high)
    at = lambda values, some, best: heights[some][best(values[some])]
    chance = np.random.default_rng(int(round(1e4 * (side.sum() + 3 * front.sum() + 7 * back.sum()))))
    m.stamp = int(round(1e4 * (side.sum() + 3 * front.sum() + 7 * back.sum())))
    value = lambda values, height: float(np.interp(height, heights, values))
    mesh, map_ = [], []

    def share(name, x, z):
        """The place `x` (-1 one side seam .. 1 the other) at a height, as shares of the grid of a piece."""
        grid = cloth.pieces[name].grid
        across = 0.5 + 0.5 * np.clip(x, -0.97, 0.97)
        column = int(round(across * (grid.shape[1] - 1)))
        beside = [int(np.floor(across * (grid.shape[1] - 1))) + step for step in (0, 1)]
        rows = np.flatnonzero((grid[:, [column, *beside]] >= 0).all(axis=1))
        # (Not in the last row of all: past that there is none to go on to, and the whole fold was lost.)
        return across, min(float(np.interp(z, cloth.at[grid[rows, column], 2], rows)), rows[-1] - 0.01) / (len(grid) - 1)

    asked = []

    def asks(pull, name, *fold):
        """Something that holds the cloth, and how hard (`pull`): which of them are seen is told at the end."""
        asked.append((pull * chance.uniform(0.55, 1.45), name, fold))

    def fan(name, start, ends, high, wide=0.0085, sag=0.012, form=0.0):
        """Folds that go out from one place that holds the cloth, `start` (x, height), to each of `ends`: no two as long, the first the deepest, all on one side of a slope down to the next. Each hangs through by
        `sag`; `form`: how high the broad low swelling under the first of them is, in the mesh."""
        for number, end in enumerate(ends):
            share_ = (1.0, 0.72, 0.55, 0.42)[number]
            out = np.array(end, float) + (chance.uniform(-0.04, 0.04), chance.uniform(-0.006, 0.006))
            # (They do not all begin in one point, but side by side at it, a finger's breadth apart.)
            first_ = np.array(start, float) + (0.0, 0.0120 * (1 - number))
            down = -sag * chance.uniform(0.6, 1.3)
            points = [(1 - t) ** 2 * first_ + 2 * t * (1 - t) * (0.5 * (first_ + out) + (0, down)) + t ** 2 * out for t in (0.0, 0.33, 0.67, 1.0)]
            line = [share(name, x, max(z, hem + 0.002)) for x, z in points]
            falls = abs(out[1] - start[1]) > 1.2 * abs(out[0] - start[0]) * 0.5 * value(side, 0.5 * (out[1] + start[1]))
            if form and number == 0:
                # (It has died out before the crease has: down to the hem it bore the cloth off the hips.)
                mesh.append((name, line[:3] if falls else line, 1.6 * form, 0.0210, "pulled", "alone"))
            way = (OVER if start[0] + out[0] > 0 else BACK) if falls else DOWN
            map_.append((name, line, 3.3 * high * share_, 1.75 * wide * (1.0, 0.85, 0.75, 0.65)[number], way))

    one = 1 if chance.random() < 0.5 else -1
    u = chance.uniform
    if look.sex == "female":
        chest = at(front, among(pit - 0.10, pit + 0.02), np.argmax)
        tip = min(0.62 * 0.5 * value(side, chest) / 0.075, 0.62)
        # The bust holds the cloth, and from the armpits it is drawn to it: on the one side over it and under it, on the other less. Under that it hangs. (One that began under the bust itself or low at the side seam was a
        # dent in open cloth.)
        asks(1.4, "front", (one * 0.97, pit - u(0.012, 0.030)), [(one * (tip - u(0.10, 0.34)), chest - u(-0.020, 0.020)), (one * u(0.40, 0.56), chest - u(0.050, 0.080))], 0.0032, 0.0085, 0.006, 0.0042)
        asks(0.7, "front", (-one * 0.97, pit - u(0.016, 0.034)), [(-one * u(0.36, 0.52), chest - u(0.030, 0.060)), (-one * u(0.50, 0.64), chest - u(0.070, 0.095))], 0.0024, 0.0085, 0.006, 0.0026)
    else:
        asks(1.4, "front", (one * 0.97, pit - u(0.014, 0.034)), [(one * u(0.02, 0.30), pit - u(0.050, 0.100)), (one * u(0.36, 0.56), pit - u(0.110, 0.150))], 0.0028, 0.0085, 0.008, 0.0042)
        if not coat:
            asks(0.7, "front", (-one * 0.97, pit - u(0.020, 0.044)), [(-one * u(0.38, 0.52), pit - u(0.080, 0.110)), (-one * u(0.50, 0.64), pit - u(0.120, 0.150))], 0.0018, 0.0080, 0.004, 0.0024)
    # Behind from both armpits down to the small of the back, on the one side farther than on the other. All of them come from where one sees the cloth held: those that began at the side seam, over a hip or under a belly,
    # had nothing beside them that drew them, and were taken for stains and damage.
    asks(1.5, "back", (-one * 0.97, pit - u(0.010, 0.026)), [(-one * u(0.00, 0.24), pit - u(0.120, 0.160)), (-one * u(0.24, 0.40), pit - u(0.050, 0.080))], 0.0021, 0.0095, 0.006, 0.0038)
    asks(1.0, "back", (one * 0.97, pit - u(0.008, 0.024)), [(one * u(0.16, 0.36), pit - u(0.080, 0.130)), (one * u(0.44, 0.58), pit - u(0.120, 0.150))], 0.0018, 0.0090, 0.006, 0.0032)
    if coat:
        # Held by the studs or buttons as well: from the armpit the cloth is drawn to one of them, and lower down from the side seam to another. (Told from the stud outwards they were deepest beside it and gone halfway,
        # two stamps in open cloth.)
        asks(1.2 * coat, "front", (-one * 0.97, pit - u(0.018, 0.036)), [(-one * 0.15, pit - u(0.085, 0.110)), (-one * u(0.34, 0.50), pit - u(0.112, 0.136))], 0.0025 * coat, 0.0090, 0.008, 0.0044 * coat)
        low = hem + u(0.36, 0.50) * (pit - hem)
        asks(1.1 * coat, "front", (one * 0.97, low + u(0.014, 0.036)), [(one * 0.15, low)], 0.0024 * coat, 0.0090, 0.012, 0.0036 * coat)
    # Of all these only those that pull hardest on this body are seen, two in front and two behind (three on the front of a coat), each as a pair that comes out of one place: a single one read as a dent. Told all at once, everybody wore the same dozen.
    for name in ("front", "back"):
        for number, (pull, _, (start, ends, high, *rest)) in enumerate(sorted((some for some in asked if some[1] == name), key=lambda some: -some[0])[:3 if coat and name == "front" else 2]):
            broad = chance.uniform(1.05, 1.35)
            fan(name, start, ends, high * (1.0, 0.85, 0.7, 0.7)[number], (rest[0] if rest else 0.0085) * broad, *rest[1:])
    return mesh, map_


# How much of the shade of the folds that are in the mesh is painted on it as well, on our own figures: the light of the scene draws them by itself, and all of it again on the map was a stain.
MESH_SHADE = 0.50


def of_this_body(m, name, table, keep, broad=1.0):
    """What a table of folds on the sleeves comes to on one body: of each sleeve those `keep` (a share of them) that chance gives it, the first of the table rather than the last, all slid together a little along the arm and
    round it, some longer, some broader. The table as it stands was the same stamp on every arm of the cast. `name` tells one table from another."""
    ring = m.stamp if hasattr(m, "stamp") else 0
    out = []
    for side in ("left", "right"):
        chance = np.random.default_rng((ring, len(name), side == "left"))
        rows = [row for row in table if row[0] == side]
        slid, turned = chance.uniform(-0.035, 0.030), chance.uniform(0.0, 0.045)
        order = np.argsort(np.arange(len(rows)) * 0.55 + chance.uniform(0, 0.45 * len(rows), len(rows)))[:max(int(round(keep * len(rows))), 1)]
        for number in sorted(order):
            _, line, high, wide, *rest = rows[number]
            line = np.array(line, float)
            reach = chance.uniform(0.80, 1.25)
            line = line[0] + (line - line[0]) * (reach, chance.uniform(0.75, 1.25))
            line = line + (np.where(line[0, 0] < 0.5, turned, -turned), slid if line[0, 1] < 0.85 else min(slid, 0))
            out.append((side, [tuple(place) for place in np.clip(line, 0.02, 0.98)], high * chance.uniform(0.90, 1.15), wide * broad * chance.uniform(1.0, 1.35), *rest))
    return out


def short_of(line, by=0.005):
    """A seam up to the armhole drawn until just before it: where its shade lay on that of the armhole there was a dark spot in the armpit."""
    line = np.asarray(line, float)
    line = line[np.isfinite(line).all(axis=1)]
    line = line if line[-1, 1] > line[0, 1] else line[::-1]
    gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    end = gone[-1] - by
    return np.concatenate([line[gone < end], [[np.interp(end, gone, line[:, axis]) for axis in range(2)]]])


def darkened(sheet, part, share):
    """A piece of the map darker by a share (0..1 for each point), less on light cloth, as the shade of a seam is; who takes the paint apart (`sheet.lines`) gets it by itself."""
    if sheet.lines is None:
        sheet.colour[part.box] *= (1 - share * calmer(sheet, sheet.colour[part.box]))[..., None].astype(np.float32)
    else:
        sheet.lines[part.box] = 1 - (1 - sheet.lines[part.box]) * (1 - share.astype(np.float32))


def where_lie(sheet, cloth, names):
    """Where on the coarse map (`sheet.there`) some pieces of a cloth lie: True there."""
    out = np.zeros(sheet.there.shape, bool)
    for name in names:
        if name in cloth.pieces:
            out[tuple(slice(side.start // 2, (side.stop + 1) // 2) for side in sheet.part(name).box)] = True
    return out


def creased_apart(sheet, cloth, table):
    """The folds of a table on the map as `creased` draws them, those of the trunk on the trunk alone and those of the sleeves on the sleeves."""
    there = sheet.there
    for names in (("front", "back"), ("left", "right")):
        sheet.there = there & where_lie(sheet, cloth, names)
        creased(sheet, cloth, [row for row in table if row[0] in names])
    sheet.there = there


def draped(places, there, lines):
    """How high the cloth stands (metres) at each place for folds as they are modelled: (points of a line, how high, how wide, the way it sinks to). From behind the cloth comes up to each in a long slope, breaks over a
    narrow crest and drops into a hollow under it. It is narrow and high where it is held, and dies out broad and flat; where two meet the higher one is seen. (Ridges round on both sides looked like tubes under the
    cloth, and added up they crossed like sticks.)"""
    up, down = np.zeros(there.shape, np.float32), np.zeros(there.shape, np.float32)
    rows, columns = np.nonzero(there)
    points = places[rows, columns]
    for line, high, wide, way in lines:
        some, far, along = beside(points, line, 5.0 * wide)
        gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        on_it = np.stack([np.interp(along * gone[-1], gone, line[:, axis]) for axis in range(3)], axis=1)
        # How far along it a place is goes by the straight way from end to end, and which side it is on by what lies square to that: by the nearest place of a line that sags, what lies over its bow jumped from one half
        # of it to the other, and beside the end of a steep one the height alone told the wrong side. Both were torn edges on the chest.
        chord = unit(line[-1] - line[0])
        along = np.clip((points[some] - line[0]) @ chord / np.linalg.norm(line[-1] - line[0]), 0, 1)
        t = np.where((points[some] - on_it) @ (way - (way @ chord) * chord) > 0, 1.0, -1.0) * far / (wide * (0.60 + 0.80 * along))
        # (It comes as softly as it goes: begun within a finger's breadth it was struck into the cloth with a chisel.)
        share = 1.05 * high * eased(along / 0.30) * (1 - eased((along - 0.42) / 0.58))
        behind, before = np.exp(-(np.abs(np.minimum(t, 0)) / 1.9) ** 1.5), np.exp(-(np.maximum(t, 0) / 0.62) ** 2)
        crest, hollow = share * np.where(t < 0, behind, before), share * 0.46 * np.exp(-((t - 1.15) / 0.62) ** 2)
        at = rows[some], columns[some]
        up[at], down[at] = np.maximum(up[at], crest), np.maximum(down[at], hollow)
    return up - down


def crease_lines(cloth, rows):
    """The creases of a table as lines on the map, flat (metres, the third way 0): (line, high, wide, way), where `way` too is turned from the world into the map. On a belly the straight way between the ends of a
    line runs under the cloth and the height tells nothing of which side of a steep fold a place is on: measured in the room, folds had torn edges on every chest."""
    out = []
    for name, shares, high, wide, way in rows:
        line = on(cloth, name, bent(np.asarray(shares, float), 12), "uv")
        middle = np.clip(np.mean(shares, axis=0), 0.05, 0.95)
        steps = middle + np.array([(-0.04, 0), (0.04, 0), (0, -0.04), (0, 0.04)])
        room, flat = on(cloth, name, steps), on(cloth, name, steps, "uv")
        turned = sum(float(np.dot(way, unit(room[k + 1] - room[k]))) * unit(flat[k + 1] - flat[k]) for k in (0, 2))
        out.append((np.pad(line, ((0, 0), (0, 1))), high, wide, np.append(unit(turned), 0.0)))
    return out


# How much of the light its paint says a cloth throws back (see there).
COTTON = np.float32((0.925, 0.920, 0.905))


def softly_folded(sheet, cloth, m):
    """The creases of a top on its painted map: in the relief, and their hollows a little darker, or nobody sees them in even light."""
    # And each piece of cloth has its own: at the armpit a sleeve lies a finger from the trunk as they are cut, and the end of what is drawn from there over the chest was a dent behind the shoulder of the sleeve.
    fold = np.zeros(sheet.there.shape, np.float32)
    for name in ("front", "back", "left", "right"):
        rows = [row for row in m.soft if row[0] == name]
        if rows and name in cloth.pieces:
            piece, flat = cloth.pieces[name], np.zeros((len(cloth.at), 3))
            flat[piece.grid[piece.grid >= 0], :2] = piece.uv[piece.grid >= 0]
            # (One that begins past the edge of the cloth, in a deeper armhole than most, has no place there and is left out.)
            lines = [row for row in crease_lines(cloth, rows) if np.isfinite(row[0]).all() and np.isfinite(row[3]).all()]
            places, there = spread(sheet, flat, names=[name])
            fold += draped(places, sheet.there & there & where_lie(sheet, cloth, (name,)), lines)
    fold = larger(fold)
    sheet.bump += fold
    sheet.relief *= MESH_SHADE
    # (A shade between folds of cloth has light from the cloth beside it, warm: grey ones were smears on a white tee.)
    sheet.colour *= 1 - np.clip(-fold / 0.0030, 0, 1)[..., None] * np.float32((0.20, 0.24, 0.27)) + 0.03 * np.clip(fold / 0.0050, 0, 1)[..., None]
    # And nothing is as light as the paint of it says: white cotton throws back nine tenths. With all of it whatever looks up to the light was one white without shape, and a tee was wet porcelain.
    sheet.colour *= COTTON
    if getattr(m, "gleam", 0):
        gleaming(sheet, cloth, m)


def gleaming(sheet, cloth, m):
    """The gleam of cloth that throws the light back, rubber and nylon (`m.gleam`, 0..1), painted: where it looks up to the light from in front or from behind, and along every fold, for the relief of the map turns it.
    A shine of the material itself was a grey sheet on whichever shoulder one looked along, cut off sharply where the shade of a hood began."""
    names = [name for name in ("front", "back", "left", "right", "hood", "band") if name in cloth.pieces]
    whole = SimpleNamespace(points=m.stood, triangles=cloth.triangles(*names))
    out = np.zeros(m.stood.shape)
    for corner in range(3):
        a, b, c = (whole.points[whole.triangles[:, way]] for way in range(3))
        np.add.at(out, whole.triangles[:, corner], np.cross(b - a, c - a))
    out = unit(out + (0, 0, 1e-12))
    normal, there = spread(sheet, out, names=names)
    normal, there = unit(np.stack([larger(normal[..., axis]) for axis in range(3)], axis=-1) + (0, 0, 1e-12)), larger(there.astype(np.float32))
    up = unit(UP - dot(normal, UP)[..., None] * normal + (0, 1e-6, 0))
    aside = np.cross(up, normal)
    high = sheet.bump + 0.6 * sheet.relief
    lean = lambda axis: (np.roll(high, -2, axis=axis) - np.roll(high, 2, axis=axis)) / (4 * sheet.texel)
    normal = unit(normal - np.clip(lean(0), -0.8, 0.8)[..., None] * up - np.clip(lean(1), -0.8, 0.8)[..., None] * aside)
    glow = np.zeros(there.shape)
    for light, much in (((-0.42, -0.62, 0.66), 1.0), ((0.50, -0.70, 0.50), 0.45), ((0.25, 0.70, 0.66), 0.80)):
        turned = np.maximum(dot(normal, unit(np.array(light))), 0)
        glow += much * (0.30 * turned ** 7 + 0.70 * turned ** 38)
    here = np.zeros(there.shape, np.float32)
    for name in names:
        here[sheet.part(name).box] = 1
    sheet.colour[:] = mixed(sheet.colour, np.float32((0.88, 0.93, 1.0)), (m.gleam * np.clip(glow, 0, 1) * there * here).astype(np.float32))


def stripes_of(cloth, m, how):
    """Where the stripes of a T-shirt lie: the heights of the lowest and the highest one on the trunk, and on a sleeve, in metres along the arm, the highest,
    the last one before its hem and where they start from."""
    period, wide = how["stripe"]
    clear = how["folded"] + 0.012 + wide / 2
    first = m.hem + clear
    yoke = m.hole[0][2] + how["yoke"] * (cloth.at[m.neck][:, 2].min() - m.hole[0][2])
    last = first + period * np.floor((yoke - first) / period)
    # The seam of the sleeve in front, and how high each place of it is when the arms hang.
    front = m.left[:(len(m.left) + 1) // 2]
    meets = float(m.arm.height(cloth.at[front[np.argmin(np.abs(getattr(m, "stood", cloth.at)[front, 2] - last))]]))
    lowest = float(m.arm.height(cloth.at[cloth.pieces["left"].grid[0]]).mean()) - clear + 0.004
    return first, last, (meets, meets + period * np.floor((lowest - meets) / period), meets)


def paint_tee(sheet, cloth, m, how, colours):
    """A sailor's T-shirt: stripes by the height in the world of who stands with the arms down, so they are level all round the trunk and over the bust, up to a plain
    yoke; on the sleeves round the arm, the first where the highest one of the trunk meets the seam in front; a plain ribbed band, stitched hems."""
    white, line = (np.array(colours[word], np.float32) / 255 for word in ("cloth", "stripe"))
    period, wide = how["stripe"]
    creased_apart(sheet, cloth, m.folds)
    first, last, on_arm = stripes_of(cloth, m, how)
    for name in ("front", "back", "left", "right"):
        part = sheet.part(name)
        colour = np.broadcast_to(white, part.u.shape + (3,)).copy()
        trunk = name in ("front", "back")
        side = np.array([-1.0 if name == "right" else 1.0, 1, 1])
        far, px = heights_on(sheet, part, places=sheet.stood) if trunk else heights_on(sheet, part, m.arm.axes[2] * side, m.arm.origin * side)
        low, high, start = (first, last, first) if trunk else on_arm
        gap = (period - wide) / 2
        stripes = bands(far, period, wide, px, start) * cover(np.maximum(low - wide / 2 - gap - far, far - high - wide / 2 - gap), px)
        sheet.colour[part.box] = mixed(colour, line, stripes)
    finished(sheet, cloth, m, how, white)


# How far the ribs of a knitted neckband are apart (metres): four points of the map, less is a grey blur.
RIB = 0.0050


def finished(sheet, cloth, m, how, ground, trim=None, arms=None):
    """What every jersey top has on its pattern: hems, seams and ribbed bands. In the colour `trim`, if there is one, are the bands and the ends of the sleeves; `arms` is that of the
    sleeves, if they have their own."""
    sleeves = [name for name in ("left", "right") if name in cloth.pieces]
    for name in ("front", "back", *sleeves):
        # `cuff`: how deep the ends of the sleeves are, if not as the hem.
        hem = how.get("cuff", how["folded"]) if name in sleeves else how["folded"]
        part, thread = sheet.part(name), 0.86 * (arms if arms is not None and name in sleeves else ground)
        if trim is not None and name in sleeves:
            sheet.colour[part.box] = mixed(sheet.colour[part.box], trim, cover(part.v - hem, part.px))
            thread = 0.86 * trim
        # The hem is cloth folded in twice: it stands a little higher up to its stitches.
        sheet.bump[part.box] += (0.0007 * eased((hem - part.v) / 0.002 + 0.5)).astype(np.float32)
        flat = np.abs(part.v - (hem - 0.002))
        # Over bands of other colours and over a print the thread is a shade of what it runs over: one of the colour of the cloth was a broken line there.
        thread = 0.86 * sheet.colour[part.box] if "bands" in how or how.get("pattern") in toon_patterns.PATTERNS else thread
        if "bound" in how or not hem > 0.010:
            stitched(sheet, part, flat, part.u - part.u.min(), 0.0, thread)
            continue
        # Sewn twice, one row beside the other, and between them the cloth stands up a little.
        for down in (0.0, 0.0046):
            stitched(sheet, part, np.abs(part.v - (hem - 0.002 - down)), part.u - part.u.min(), 0.0, thread)
        fallen = eased((part.v - hem) / 0.0012) * eased((hem + 0.0050 - part.v) / 0.0038)
        darkened(sheet, part, 0.11 * fallen)
    for name in ("front", "back"):
        part, lines = sheet.part(name), edges_of(cloth, name, how["low"], how["under"])
        # (The neckline first: its thread takes the colour of the cloth, not that of the shade of another seam.)
        for word, line in reversed(lines.items()):
            if word == "top" and "neck" in m.edges:
                # The two shoulders, and between them the neckline: beside its band one sees the row that holds that down.
                shoulders = how["seam"] + 1
                seam_on(sheet, part, line[shoulders - 1:len(line) - shoulders + 1], 0.0012, 0.0024, 0.86 * sheet.colour[part.box], 0.0052, 0.14)
                for one in (line[:shoulders], line[-shoulders:]):
                    seam_on(sheet, part, one, 0.0014, 0.0026, colour_deep=0.15)
            else:
                seam_on(sheet, part, short_of(line) if word.startswith("side") else line, 0.0014 if word != "side 0" else 0.0009, 0.0026, colour_deep=0.15 if word != "side 0" else 0.10)
    for name in sleeves:
        part, uv = sheet.part(name), cloth.pieces[name].uv
        for line in (uv[-1], short_of(uv[:, 0]), short_of(uv[:, -1])):
            seam_on(sheet, part, line, 0.0014, 0.0026, colour_deep=0.15)
    for name in cloth.pieces:
        if name.split(" ")[0] == "band":
            part = sheet.part(name)
            sheet.colour[part.box] = ground * 0.985 if trim is None else trim
            ribs = eased(np.minimum(part.v - 0.003, part.v.max() - 0.004 - part.v) / 0.003)
            wave = np.cos(2 * np.pi * part.u / RIB)
            sheet.bump[part.box] += ((0.00015 if "inside" not in how else 0.00026) * wave * ribs).astype(np.float32)
            sheet.colour[part.box] *= (1 - 0.035 * np.maximum(-wave, 0) * ribs)[..., None].astype(np.float32)
            if "inside" in how:
                # Where it stands over a hollow of the neck one looks into it. As light as its face, its inner side went on up the neck there in steps.
                deep = eased((part.v - cloth.pieces[name].uv[-2, 0, 1]) / 0.0025)
                sheet.colour[part.box] *= (1 - how["inside"] * deep)[..., None].astype(np.float32)


def said(colours, *words):
    """Colours of an outfit by their names, 0..1, None for one it does not name."""
    return [np.array(colours[word], np.float32) / 255 if word in colours else None for word in words]


def paint_plain(sheet, cloth, m, how, colours):
    """Jersey of one colour; of another, if the outfit names a `trim`, the bands and the ends of the sleeves. A tank top is knitted in ribs that go up it."""
    ground, trim = said(colours, "cloth", "trim")
    creased_apart(sheet, cloth, m.folds)
    for name in ("front", "back", "left", "right"):
        if name in cloth.pieces:
            part = sheet.part(name)
            sheet.colour[part.box] = ground
            if how.get("rib"):
                wave = np.cos(2 * np.pi * part.u / how["rib"])
                sheet.bump[part.box] += (0.00030 * wave).astype(np.float32)
                sheet.colour[part.box] *= (1 - 0.030 * np.maximum(-wave, 0))[..., None].astype(np.float32)
    finished(sheet, cloth, m, how, ground, trim)


def shares_of(sheet, cloth, m, part):
    """How high each point of a piece of the map lies on who stands with the arms down, as a share of the way from the hem to the top of the shoulders beside the neck."""
    top = max(m.stood[cloth.pieces[name].grid[cloth.pieces[name].grid >= 0]][:, 2].max() for name in ("front", "back"))
    low = m.stood[np.concatenate([m.front[0], m.back[0]])][:, 2].mean()
    far, px = heights_on(sheet, part, places=sheet.stood)
    if "placket" in cloth.pieces and part.box == sheet.part("front").box:
        # Under the band of the buttons the two halves lie over each other, and right under the opening one of them ends: a line runs straight over it.
        aside = part.u[0]
        middle, left, right = np.abs(aside) < 0.030, np.abs(aside + 0.030).argmin(), np.abs(aside - 0.030).argmin()
        way = np.clip((aside[middle] - aside[left]) / (aside[right] - aside[left]), 0, 1)
        far = far.copy()
        far[:, middle] = far[:, [left]] * (1 - way) + far[:, [right]] * way
    if part.name in ("left", "right"):
        # (Round a sleeve they run straight: by its true height they were chevrons on the outside of the arm.)
        far = evenly(sheet, cloth, part, far)
    return (far - low) / (top - low), px / (top - low)


def evenly(sheet, cloth, part, far):
    """How high each point of a sleeve lies on who stands if it hung straight: as high as it does between the elbow and the shoulder, and from there by the cloth alone. With the arm down the cap of a sleeve is crumpled,
    and stripes that went by its true height broke into bits there; a real one is cut from striped cloth, and its stripes run round it.
    And as wide everywhere as the cloth is long: what was drawn on after the sleeve was laid flat gave one ring of it under the seam twice its length, and the stripe that fell there was twice as wide."""
    piece = cloth.pieces[part.name]
    rows = np.maximum.accumulate(piece.uv[..., 1].mean(axis=1)) + 1e-6 * np.arange(len(piece.grid))
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cloth.at[piece.grid], axis=0), axis=2).mean(axis=1))])
    up = np.interp(part.v, rows, long) + np.minimum(part.v - rows[0], 0) + np.maximum(part.v - rows[-1], 0)
    there = larger(sheet.there.astype(np.float32))[part.box] > 0.5
    high = part.v[there]
    some = (part.v > np.quantile(high, 0.35)) & (part.v < np.quantile(high, 0.70)) & there
    return (up + np.median(far[some] - up[some])).astype(np.float32)


def weave_on(sheet, cloth, m, part, garment):
    """The colours of a piece in the cloth `garment` tells of, (pattern, colours, cut): one colour or a pattern all over it (`toon_patterns`), upright on who stands. Stripes that lie are
    at one height all round the trunk and on both arms."""
    pattern, colours, cut = garment
    ground = np.array(colours["cloth"], np.float32) / 255
    if pattern not in toon_patterns.PATTERNS:
        return np.broadcast_to(ground, part.u.shape + (3,))
    if pattern == "dots":
        return round_dots(sheet, part, colours, cut)
    trunk, weave = part.name in ("front", "back"), toon_patterns.woven(pattern, colours, cut, sheet.scale)
    if cut.get("level"):
        far = heights_on(sheet, part, places=sheet.stood)[0]
        return weave(part.u, (far if trunk else evenly(sheet, cloth, part, far)) - m.hem)
    return weave(part.u, part.v + lifted(sheet, part) if trunk and pattern not in STREWN else part.v)


def round_dots(sheet, part, colours, cut):
    """The dots of `toon_patterns` where they are on the map, but each as round and as large as the others on the body: drawn on the map, they were broad eggs over a bust and narrow ones beside it."""
    wide = cut.get("repeat", toon_patterns.PATTERNS["dots"].repeat)
    # How the cloth lies there: what a step along the map is on the body (metres a metre).
    places = np.stack([blurred(larger(sheet.places[..., axis]), 3)[part.box] for axis in range(3)], axis=-1)
    along, up = (np.gradient(places, axis=axis) / max(float(np.abs(np.diff(way)).mean()), 1e-9) for axis, way in ((1, part.u[0]), (0, part.v[:, 0])))
    uu, vv, uv = dot(along, along), dot(up, up), dot(along, up) * np.sign(part.u[0, -1] - part.u[0, 0]) * np.sign(part.v[-1, 0] - part.v[0, 0])
    least = np.sqrt(np.maximum((uu + vv) / 2 - np.sqrt(((uu - vv) / 2) ** 2 + uv ** 2), 0.05))
    far = np.full(part.u.shape, np.inf)
    for at in (0.0, wide / 2):
        u, v = ((way - at + wide / 2) % wide - wide / 2 for way in (part.u, part.v))
        far = np.minimum(far, np.sqrt(np.maximum(uu * u * u + vv * v * v + 2 * uv * u * v, 0)))
    ground, ink = (np.array(colours[word], np.float32) / 255 for word in ("cloth", "dot"))
    # (Smaller where the cloth is drawn together, or they run into each other.)
    return mixed(np.broadcast_to(ground, part.u.shape + (3,)), ink, cover(far - 0.17 * wide * np.clip(1.35 * least, 0.6, 1.0), part.px))


def bands_on(sheet, cloth, m, how, part, shade=1.0):
    """The bands of a top (`bands`: from and to, as shares of the way from the hem to the shoulders, and a colour or a whole cloth), level on who stands, on one piece of the map."""
    share, px = shares_of(sheet, cloth, m, part)
    for low, high, band in how["bands"]:
        band = band if isinstance(band, dict) else dict(pattern="plain", colours=dict(cloth=band), cut={})
        band = weave_on(sheet, cloth, m, part, (band["pattern"], band["colours"], band.get("cut", {})))
        sheet.colour[part.box] = mixed(sheet.colour[part.box], band * shade, cover(np.maximum(low - share, share - high), px))


def paint_print(sheet, cloth, m, how, colours):
    """The T-shirts of Rio: jersey of one colour or with a pattern all over it, sleeves of another, bands round it, level on who stands and as high on the sleeves as on the
    trunk; a print on the chest and one on the back; the band of the neck and the ends of the sleeves in the colour `trim`."""
    ground, trim, arms = said(colours, "cloth", "trim", "sleeves")
    creased_apart(sheet, cloth, m.folds)
    for name in ("front", "back", "left", "right"):
        part = sheet.part(name)
        own = name in ("left", "right") and arms is not None
        sheet.colour[part.box] = arms if own else weave_on(sheet, cloth, m, part, (how["pattern"], colours, how))
        if "bands" in how:
            bands_on(sheet, cloth, m, how, part)
    if how.get("sport") and trim is not None:
        in_panels(sheet, cloth, m, how, trim)
    for word in ("front", "back"):
        if word in how:
            toon_prints.on_the_trunk(sheet, cloth, m, word, how[word])
    finished(sheet, cloth, m, how, ground, trim, arms)


def for_sport(outfit):
    """Whether a T-shirt is one to do sport in: plain, with ends of another colour, over shorts or leggings with a stripe down their sides. With a print on it, it is one to go out in."""
    top, below = outfit.get("top", {}), outfit.get("bottom", {})
    return top.get("kind") == "tee" and "trim" in top["colours"] and "side" in below.get("colours", {}) and not {"front", "back", "bands"} & {*top, *top.get("cut", {})}


def in_panels(sheet, cloth, m, how, trim):
    """The sides of a top for sport, cut from the colour of its ends: narrow at the waist and broader to the hem and to the armpit, each sewn on with a flat seam."""
    for name in ("front", "back"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        for column, way in ((0, 1), (uv.shape[1] - 1, -1)):
            edge = uv[:how["low"] + 1, column]
            up = np.linspace(0, 1, len(edge))
            line = edge + np.stack([way * (0.017 + 0.026 * np.abs(up - 0.52) ** 1.6), np.zeros(len(edge))], axis=1)
            off = way * (part.u - np.interp(part.v, line[:, 1], line[:, 0]))
            here = part.v < edge[-1, 1] + 0.012
            sheet.colour[part.box] = mixed(sheet.colour[part.box], trim, cover(off, part.px) * here)
            seam_on(sheet, part, line, 0.0010, 0.0024, 0.80 * trim, 0.0032, 0.16)


def paint_palms(sheet, cloth, m, how, colours):
    """Jersey with palm trees all over it."""
    ground, trim, white = said(colours, "cloth", "trim", "palm")
    creased_apart(sheet, cloth, m.folds)
    for name in ("front", "back", "left", "right"):
        sheet.colour[sheet.part(name).box] = ground
    printed(sheet, cloth, [[(palm, white)]], (0.050, 0.054), (0.080, 0.068), how["folded"] + 0.042)
    finished(sheet, cloth, m, how, ground, trim)


def paint_flowers(sheet, cloth, m, how, colours):
    """Small flowers in two colours all over, and between them dots."""
    ground, trim, one, two, middle = said(colours, "cloth", "trim", "flower", "other", "middle")
    creased_apart(sheet, cloth, m.folds)
    for name in ("front", "back"):
        sheet.colour[sheet.part(name).box] = ground
    apart, low = (0.046, 0.031), how["folded"] + 0.016
    dot_ = lambda u, v: round_(u, v, 0.34)
    printed(sheet, cloth, [[(blossom, one), (dot_, middle)], [(blossom, two), (dot_, middle)]], (0.017, 0.017), apart, low, clear=0.003)
    printed(sheet, cloth, [[(dot_, two)], [(dot_, one)]], (0.010, 0.010), apart, low, start=0.5, clear=0.003)
    finished(sheet, cloth, m, how, ground, trim)


def paint_diamonds(sheet, cloth, m, how, colours):
    """Diamonds, one in the other, in rows, and between them small ones that are only a line."""
    ground, trim, one, two, line = said(colours, "cloth", "trim", "diamond", "inner", "line")
    creased_apart(sheet, cloth, m.folds)
    for name in ("front", "back"):
        sheet.colour[sheet.part(name).box] = ground
    apart, low = (0.118, 0.062), how["folded"] + 0.050
    big = [(diamond, one), (smaller(diamond, 0.085), ground), (smaller(diamond, 0.135), two), (smaller(diamond, 0.270), line)]
    printed(sheet, cloth, [big], (0.062, 0.072), apart, low, whole=False)
    printed(sheet, cloth, [[(diamond, line), (smaller(diamond, 0.050), ground), (smaller(diamond, 0.200), one)]], (0.026, 0.030), apart, low, start=0.5, whole=False)
    finished(sheet, cloth, m, how, ground, trim)


# Each begins at a seam that holds the cloth, at an armpit, at the waist, at a button, and dies out in it: folds that lay in the middle of the belly looked drawn as soon as no
# checks hid them. What hangs straight is in the cut itself (`drape`).
# Of men's shirts, which fall straight from the chest.
SHIRT_FOLDS = [
    # One that falls from the chest on each side, not alike, and one drawn from an armpit to the buttons. (Three centimetres wide they were pale smooth panels low on the sides, like patches of satin.)
    ("front", [(0.900, 0.520), (0.835, 0.380), (0.800, 0.200), (0.815, 0.060)], 0.0060, 0.0150, OVER), ("front", [(0.200, 0.400), (0.235, 0.270), (0.215, 0.110)], 0.0050, 0.0140, OVER),
    ("front", [(0.035, 0.600), (0.150, 0.530), (0.330, 0.500)], 0.0070, 0.0150, DOWN),
    ("back", [(0.060, 0.600), (0.180, 0.440), (0.270, 0.260), (0.290, 0.090)], 0.0062, 0.0155, BACK), ("back", [(0.945, 0.560), (0.860, 0.400), (0.820, 0.230)], 0.0054, 0.0145, BACK),
    ("left", [(0.10, 0.95), (0.17, 0.66), (0.22, 0.30)], 0.0080, 0.0170, DOWN), ("right", [(0.88, 0.92), (0.80, 0.60), (0.76, 0.34)], 0.0070, 0.0170, DOWN),
]
# Of a tee that lies on the hips, for who asks for it (`folds="hips"`): broad soft ones from the hem over the hip upwards, no side like the other.
HIP_FOLDS = [
    ("front", [(0.900, 0.000), (0.865, 0.200), (0.790, 0.390), (0.700, 0.520)], 0.0060, 0.0230, OVER), ("front", [(0.120, 0.000), (0.150, 0.170), (0.230, 0.330), (0.330, 0.430)], 0.0050, 0.0230, (1.0, 0.0, -0.35)),
]
# Those of the shirts of the old cast.
JERSEY_FOLDS = {"male": SHIRT_FOLDS, "female": [
    ("front", [(0.955, 0.60), (0.870, 0.53), (0.800, 0.41)], 0.0090, 0.0105, "pulled"), ("front", [(0.735, 0.50), (0.700, 0.34), (0.710, 0.12)], 0.0080, 0.0140, "pulled"),
    ("front", [(0.985, 0.30), (0.880, 0.255), (0.740, 0.270)], 0.0100, 0.0110, "pulled"), ("front", [(0.985, 0.19), (0.880, 0.145), (0.760, 0.095)], 0.0090, 0.0105, "pulled"),
    ("front", [(0.270, 0.21), (0.400, 0.150), (0.520, 0.165)], 0.0060, 0.0110, "pulled", "alone"),
    ("back", [(0.045, 0.60), (0.150, 0.52), (0.220, 0.39)], 0.0090, 0.0110, "pulled"), ("back", [(0.020, 0.34), (0.200, 0.285), (0.430, 0.290)], 0.0108, 0.0120, "pulled"),
    ("back", [(0.020, 0.21), (0.190, 0.165), (0.400, 0.175)], 0.0096, 0.0115, "pulled"), ("back", [(0.300, 0.62), (0.325, 0.50), (0.310, 0.38)], 0.0065, 0.0140, "pulled"),
    ("left", [(0.10, 0.95), (0.17, 0.66), (0.22, 0.30)], 0.0062, 0.0085, "pulled"), ("left", [(0.90, 0.95), (0.83, 0.62), (0.78, 0.26)], 0.0062, 0.0085, "pulled"),
]}


def paint_club(sheet, cloth, m, how, colours):
    """A football shirt: broad upright stripes of two colours, a narrow light one between, out from the middle of the front and of the back; the sleeves of the first
    colour with two lines over the hem; a shield on the heart side. Plain shoulders for who names a colour for them (`yoke`)."""
    first, second, line, trim, yoke = said(colours, "cloth", "second", "line", "trim", "yoke")
    creased_apart(sheet, cloth, m.folds)
    wide, narrow = how["club"]
    period = 2 * (wide + narrow)
    for name in ("front", "back"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        colour = np.broadcast_to(line, part.u.shape + (3,))
        along = part.u + drawn_along(sheet, part)[0]
        colour = mixed(colour, first, bands(along, period, wide, part.px))
        colour = mixed(colour, second, bands(along, period, wide, part.px, period / 2))
        if yoke is not None:
            row, under, seam = uv[-1], how["under"], how["seam"]
            far = np.minimum(far_from(row[under:under + seam + 1], part, 0.09)[0], far_from(row[-under - seam - 1:-under], part, 0.09)[0])
            colour = mixed(colour, line, cover(far - how["yoke_deep"] - narrow, part.px))
            colour = mixed(colour, yoke, cover(far - how["yoke_deep"], part.px))
        sheet.colour[part.box] = colour
    for name in ("left", "right"):
        part = sheet.part(name)
        sheet.colour[part.box] = mixed(np.broadcast_to(yoke if yoke is not None else first, part.u.shape + (3,)), line,
                                       sum(cover(np.abs(part.v - how["folded"] - high) - 0.0035, part.px) for high in (0.010, 0.022)))
    finished(sheet, cloth, m, how, first, trim)
    uv = cloth.pieces["front"].uv
    badge(sheet, cloth, "front", (how["badge"][0], uv[how["low"], 0, 1] + how["badge"][1]), 0.058,
          [(SHIELD, line), (smaller(SHIELD, 0.040), first if yoke is None else yoke), (STAR, line)])


# A dress is longer: the same folds lie higher up in its grid.
DRESS_FOLDS = [
    ("front", [(0.950, 0.74), (0.870, 0.71), (0.800, 0.66)], 0.0060, 0.0100, "pulled"), ("front", [(0.985, 0.60), (0.880, 0.585), (0.740, 0.590)], 0.0060, 0.0100, "pulled"),
    ("back", [(0.050, 0.74), (0.150, 0.70), (0.220, 0.65)], 0.0060, 0.0105, "pulled"), ("back", [(0.020, 0.61), (0.200, 0.590), (0.430, 0.592)], 0.0070, 0.0110, "pulled"),
]

# Of a man's tank top: from the armpits and at the waist, wide and soft.
LOOSE_FOLDS = [
    ("front", [(0.955, 0.60), (0.870, 0.53), (0.800, 0.43)], 0.0085, 0.0140, "pulled"), ("front", [(0.985, 0.36), (0.880, 0.330), (0.770, 0.350)], 0.0085, 0.0125, "pulled"),
    ("front", [(0.985, 0.24), (0.890, 0.200), (0.780, 0.145)], 0.0080, 0.0130, "pulled"),
    ("front", [(0.240, 0.13), (0.350, 0.095), (0.460, 0.110)], 0.0050, 0.0120, "pulled", "alone"),
    ("back", [(0.045, 0.60), (0.150, 0.52), (0.235, 0.40)], 0.0085, 0.0145, "pulled"), ("back", [(0.015, 0.34), (0.150, 0.300), (0.320, 0.315)], 0.0090, 0.0130, "pulled"),
    ("back", [(0.020, 0.22), (0.170, 0.180), (0.350, 0.195)], 0.0080, 0.0130, "pulled"), ("left", [(0.10, 0.95), (0.17, 0.66), (0.22, 0.30)], 0.0068, 0.0100, "pulled"),
    ("left", [(0.90, 0.95), (0.83, 0.62), (0.78, 0.26)], 0.0068, 0.0100, "pulled"),
]


# Down a long sleeve: pushed together inside the elbow and over the cuff. No arm like the other: the same three on both were a stamp. (Two that were pulled from the armpit came out behind the shoulder of who is stout, as a ring there: the creases do it, `LONG_CREASES`.)
ELBOW_FOLDS = [
    ("left", [(0.08, 0.60), (0.24, 0.565), (0.42, 0.590)], 0.0075, 0.0090, "pulled", "alone"), ("left", [(0.06, 0.52), (0.20, 0.490), (0.33, 0.480)], 0.0080, 0.0090, "pulled", "alone"),
    ("left", [(0.10, 0.44), (0.24, 0.425), (0.36, 0.395)], 0.0060, 0.0090, "pulled", "alone"), ("left", [(0.60, 0.30), (0.74, 0.270), (0.90, 0.285)], 0.0050, 0.0085, "pulled", "alone"),
    ("right", [(0.94, 0.565), (0.80, 0.520), (0.60, 0.505)], 0.0085, 0.0100, "pulled", "alone"), ("right", [(0.93, 0.470), (0.79, 0.450), (0.68, 0.410)], 0.0062, 0.0088, "pulled", "alone"),
    ("right", [(0.42, 0.245), (0.28, 0.225), (0.12, 0.250)], 0.0055, 0.0085, "pulled", "alone"),
]


def plaid(u, v, px, how, base, dark, light):
    """Checks as a loom makes them: threads of one pattern up and across, each point the mean of the two that cross there."""
    period, wide, fine = how

    def threads(along):
        colour = np.broadcast_to(base, along.shape + (3,)).astype(np.float32)
        colour = mixed(colour, dark, bands(along, period, wide, px))
        return mixed(colour, light, bands(along, period, fine, px, period / 2))

    return (threads(u) + threads(v)) / 2


def paint_checks(sheet, cloth, m, how, colours):
    """A checked shirt: the checks run on over the side seams and the shoulders, level on who stands with the arms down."""
    base, dark, light = said(colours, "cloth", "dark", "light")
    dark, light = (colour + how["calm"] * (base - colour) for colour in (dark, light))
    sewn(sheet, cloth, m, how, colours, lambda part, up: plaid(part.u, part.v + up, part.px, how["plaid"], base, dark, light), 0.55 * base + 0.45 * dark)


def paint_shirt(sheet, cloth, m, how, colours):
    """A shirt of one colour, or of any cloth of `toon_patterns`; collar, placket, cuffs and yoke may have a colour of their own, there may be level bands round it, words on
    its breast (`pocket`) and a print on its back."""
    base, = said(colours, "cloth")
    woven = toon_patterns.woven(how["pattern"], colours, how, sheet.scale) if how["pattern"] in toon_patterns.PATTERNS else None
    weave = lambda part, up: woven(part.u, part.v + up) if woven else np.broadcast_to(base, part.u.shape + (3,))
    sewn(sheet, cloth, m, how, colours, weave, 0.80 * base)
    if "bands" in how:
        for name in ("front", "back", "left", "right"):
            part = sheet.part(name)
            # The seams are drawn by now: a band over them keeps their shade.
            shade = np.clip(sheet.colour[part.box].sum(axis=-1, keepdims=True) / base.sum(), 0.4, 1.1)
            bands_on(sheet, cloth, m, how, part, shade)
    if "pocket" in how:
        toon_prints.on_the_breast(sheet, cloth, m, how["pocket"])
    if "back" in how:
        toon_prints.on_the_trunk(sheet, cloth, m, "back", how["back"])


def paint_lines(sheet, cloth, m, how, colours):
    """A shirt with fine lines that go up the trunk, along the sleeves and across the collar."""
    base, line = said(colours, "cloth", "line")
    period, wide = how["lines"]
    sewn(sheet, cloth, m, how, colours, lambda part, up: mixed(np.broadcast_to(base, part.u.shape + (3,)), line, bands(part.u, period, wide, part.px)), 0.6 * base + 0.4 * line)


# How far the pattern of a piece is moved against that of its neighbour is told in shares of this: once across the checks (metres).
PLAID = 0.052


def drawn_along(sheet, part, dip=1.1, hidden=0.7):
    """How far a pattern goes aside and up (metres) where its cloth lies in folds: seen from in front its level lines dip on the back of a fold, and on both flanks, which turn away, it is
    narrower. The folds are too low for the eye to get that from the mesh, and a pattern that runs straight over them says that there are none. At both edges of the piece it is where it was."""
    relief = blurred(sheet.relief[part.box], 3)
    gone = np.cumsum(np.abs(np.gradient(relief, axis=1)), axis=1)
    return hidden * (gone - gone[:, -1:] * np.linspace(0, 1, gone.shape[1])), dip * relief


def cut_apart(sheet, part, up, off, weave, turn=0.0, aside=0.0, above=0.0):
    """What is sewn on is cut from the cloth by itself: inside of `off` (metres from its edge, negative inside) the pattern begins anew, turned (degrees) and moved."""
    rows, columns = np.nonzero(off < part.px)
    if not len(rows):
        return
    box = (slice(rows.min(), rows.max() + 1), slice(columns.min(), columns.max() + 1))
    u, v = part.u[box], part.v[box] + (up[box] if np.ndim(up) else up)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    own = weave(SimpleNamespace(u=c * u + s * v + aside, v=c * v - s * u + above, px=part.px), 0.0)
    here = (slice(part.box[0].start + box[0].start, part.box[0].start + box[0].stop), slice(part.box[1].start + box[1].start, part.box[1].start + box[1].stop))
    over = cover(off[box], part.px)
    sheet.colour[here] = mixed(sheet.colour[here], own, over)
    if getattr(sheet, "lines", None) is not None:
        # Kept apart from the colour (`toon_clothes.taken_apart`), the shade of a seam it is laid over goes as well.
        sheet.lines[here] *= 1 - over


# How far before the seam of the shoulder a yoke of a colour of its own ends (metres).
FORWARD = 0.034
# How wide the band of the buttons is along the open edges over it (metres).
OPEN_BAND = 0.015


def sewn(sheet, cloth, m, how, colours, weave, thread):
    """A shirt of the cloth `weave` gives (from a part of the map and how much higher it lies on who stands): a button band, a pocket, a yoke, stitched edges; the
    T-shirt under it plain."""
    under, sign, mark = said(colours, "under", "sign", "mark")
    # From a few steps away one does not see a thread: drawn in its full colour the rows of stitches look like dashes made with a pen.
    sheet.faint = how.get("thread", 1.0)
    own = {word: said(colours, word)[0] for word in ("collar", "placket", "cuffs", "yoke") if word in colours}
    if how.get("bare") and "collar" in own and how.get("on_shoulders", True):
        own.setdefault("yoke", own["collar"])
    cloth_of = lambda word: (lambda part, up: np.broadcast_to(own[word], part.u.shape + (3,))) if word in own else weave
    thread_of = lambda word: 0.80 * own[word] if word in own else thread
    creased_apart(sheet, cloth, m.folds)
    for name in ("front", "back", "left", "right", "collar"):
        hem = how["cuff"] if how.get("long") and name in ("left", "right") else how["folded"]
        part = sheet.part(name)
        up = lifted(sheet, part) if name in ("front", "back") else 0.0
        # (With creases of its own on the map the cloth needs less of that.)
        aside, dip = drawn_along(sheet, part, 0.5, 0.35) if getattr(m, "soft", None) else drawn_along(sheet, part)
        # (Stripes that run up show every step aside as a shake of the hand: with large folds in the mesh they need next to none of it.)
        aside = aside * (0.15 if how.get("draped") and how.get("pattern") == "stripes" and not how.get("level") else 1.0)
        sheet.colour[part.box] = (cloth_of("collar") if name == "collar" else weave)(SimpleNamespace(u=part.u + aside, v=part.v, px=part.px), up + dip)
        if name in ("left", "right"):
            cut_apart(sheet, part, up, part.v - hem, cloth_of("cuffs"), aside=0.5 * PLAID, above=0.4 * PLAID)
        if name != "collar":
            sheet.bump[part.box] += (0.0007 * eased((hem - part.v) / 0.002 + 0.5)).astype(np.float32)
            stitched(sheet, part, np.abs(part.v - (hem - 0.002)), part.u - part.u.min(), 0.0, thread_of("cuffs") if name in ("left", "right") else thread)
    for name in ("front", "back"):
        part, lines = sheet.part(name), edges_of(cloth, name, how["low"], how["under"])
        for word, line in lines.items():
            if word != "top":
                seam_on(sheet, part, line, 0.0010, 0.0022, thread, 0.0050)
    for name in ("left", "right"):
        part, uv = sheet.part(name), cloth.pieces[name].uv
        seam_on(sheet, part, uv[-1], 0.0018, 0.0034, colour_deep=0.30)
        for line in (uv[:, 0], uv[:, -1]):
            seam_on(sheet, part, line, 0.0010, 0.0022)
    # The front: the open edges, the band the buttons sit on (a man's left side lies over the right), a pocket on the heart side.
    part, uv = sheet.part("front"), cloth.pieces["front"].uv
    first, last = how["under"] + how["seam"], how["across"] - how["under"] - how["seam"]
    edge = uv[-1, first:last + 1]
    seam_on(sheet, part, edge, 0.0, 0.0022, thread, 0.0045, 0.0)
    seam_on(sheet, part, edge, 0.0, 0.0022, thread, 0.0260, 0.0)
    tip = edge[len(edge) // 2]
    band = how["button_band"]
    up = lifted(sheet, part)
    cut_apart(sheet, part, up, np.maximum(np.abs(part.u) - band / 2, part.v - tip[1] - 0.003), cloth_of("placket"))
    if how.get("bare"):
        # Open, the band goes on up both edges to the collar: ending under the opening it was a block with a square top.
        middle = len(edge) // 2
        far = np.minimum(far_from(edge[:middle + 1], part, 0.06)[0], far_from(edge[middle:], part, 0.06)[0])
        far = np.where(np.isfinite(far), far, 1.0)
        cut_apart(sheet, part, up, np.maximum(far - OPEN_BAND, tip[1] - 0.002 - part.v), cloth_of("placket"))
        beside_it = eased(1 - np.abs(far - OPEN_BAND - 0.0010) / 0.0024) * (part.v > tip[1] + 0.004)
        sheet.bump[part.box] -= (0.0010 * beside_it).astype(np.float32)
        darkened(sheet, part, 0.14 * beside_it)
    free = np.array([(-band / 2, 0.0), (-band / 2, tip[1] + 0.004)])
    seam_on(sheet, part, free, 0.0020, 0.0026, thread_of("placket"), 0.0045, 0.30)
    stitch = np.array([(band / 2 - 0.0045, 0.0), (band / 2 - 0.0045, tip[1] - 0.004)])
    seam_on(sheet, part, stitch, 0.0, 0.0022, thread_of("placket"), 0.0, 0.0)
    pocket = np.array([(-0.048, 0.0), (0.048, 0.0), (0.048, -0.092), (0.0, -0.108), (-0.048, -0.092), (-0.048, 0.0)]) + (0.082, tip[1] - 0.012)
    if "pocket" in cloth.pieces:
        line, off = levelled(part, up, pocket), np.full(part.u.shape, 1.0)
        near_ = (part.u > line[:, 0].min() - 0.004) & (part.u < line[:, 0].max() + 0.004) & (part.v > line[:, 1].min() - 0.004) & (part.v < line[:, 1].max() + 0.004)
        off[near_] = shape_of(line[:-1])(part.u[near_], part.v[near_])
        cut_apart(sheet, part, up, off, weave, turn=45.0)
        seam_on(sheet, part, line, 0.0016, 0.0030, thread, 0.0050, 0.30)
        flat, high = pocket_on(tip[1])
        sewn_on(cloth, "pocket", "front", levelled(part, up, flat.reshape(-1, 2), 1).reshape(flat.shape), high, cloth.normals("front", "back", "left", "right"))
    elif sign is not None:
        oval = lambda u, v: np.hypot(u / 0.80, v) - 0.5
        badge(sheet, cloth, "front", (0.082, tip[1] - 0.030), 0.066, [(oval, mark), (smaller(oval, 0.060), sign), (leaflet, mark)])
    if "pen" in cloth.pieces:
        at = levelled(part, lifted(sheet, part), pocket[:1] + (0.022, 0.0), 1)
        ways = placed(cloth, "front", np.concatenate([at, at + (0.0, 0.004), at + (0.004, 0.0)]))
        pen_in(cloth, ways[0], np.cross(ways[2] - ways[0], ways[1] - ways[0]), ways[1] - ways[0])
    if how.get("bare") and "collar" in colours and how.get("on_shoulders", True):
        # The yoke of the back comes a little forward over the shoulders, as on a shirt that is sewn, and ends in a seam beside theirs. (An apron of the colour of the collar, straight across the breast, was
        # hidden while the collar was as high as the neck.)
        row, under, seam = uv[-1], how["under"], how["seam"]
        far = np.minimum(far_from(row[under:under + seam + 1], part, 0.09)[0], far_from(row[-under - seam - 1:-under], part, 0.09)[0])
        far = np.where(np.isfinite(far), far, 1.0)
        cut_apart(sheet, part, up, far - FORWARD, cloth_of("yoke"))
        beside_it = eased(1 - np.abs(far - FORWARD - 0.0012) / 0.0026)
        sheet.bump[part.box] -= (0.0012 * beside_it).astype(np.float32)
        darkened(sheet, part, 0.16 * beside_it)
    # The back: the yoke across the shoulder blades.
    part, uv = sheet.part("back"), cloth.pieces["back"].uv
    yoke = np.array([(np.nanmin(uv[..., 0]), 0.0), (np.nanmax(uv[..., 0]), 0.0)]) + (0, np.nanmin(uv[-1, :, 1]) - 0.055)
    up = lifted(sheet, part)
    cut_apart(sheet, part, up, yoke[0, 1] - part.v - up, cloth_of("yoke"), aside=0.3 * PLAID, above=0.4 * PLAID)
    seam_on(sheet, part, levelled(part, lifted(sheet, part), yoke, 60), 0.0014, 0.0024, thread, 0.0040, 0.20)
    # The collar: a row of stitches along its outer edge and its two ends.
    part, uv = sheet.part("collar"), cloth.pieces["collar"].uv
    rows = how["leaf_rows"]
    line = np.concatenate([uv[rows:0:-1, 0], uv[0], uv[1:rows + 1, -1]])
    seam_on(sheet, part, line, 0.0, 0.0022, thread_of("collar"), 0.0055, 0.0)
    if "bib" in cloth.pieces:
        for name in ("band", "bib"):
            part = sheet.part(name)
            sheet.colour[part.box] = under
        part = sheet.part("band")
        sheet.bump[part.box] += (0.00022 * np.cos(2 * np.pi * part.u / 0.0042) * eased(np.minimum(part.v - 0.003, part.v.max() - 0.004 - part.v) / 0.003)).astype(np.float32)
        part, uv = sheet.part("bib"), cloth.pieces["bib"].uv
        seam_on(sheet, part, uv[-1], 0.0010, 0.0022)
    leaf = m.collar_grid
    m.over = [cloth.at[np.concatenate([leaf[how["leaf_rows"]:0:-1, 0], leaf[0], leaf[1:how["leaf_rows"] + 1, -1]])]]


# ---- the words

# Every top by its word: `how`, its measures by the sex of who wears it; `cut`, what makes the cloth and its cut from them; `colours`, those an outfit has to
# name for it; `patterns`, what may be on its cloth, also by the word: what paints it, the colours it asks for besides, how rough the cloth is (`rough`: what
# tells cotton from denim once the pattern is out of sight), how much darker the hollow of a fold is (`hollow`: dark cloth needs more of it to be seen) and how much of that
# its back is lighter (`back`). `laid` says that it is cut from the old top as `toon_under.laid_down` lays that on the body, and not as it lies, crumpled on a shoulder;
# `sewn` that its collar begins where the neck does (`toon_clothes.neckline_of`), however high the old one stood.
# The cloths any garment of Rio may be of: one colour, or a pattern all over it, with the names of its colours.
ALL_OVER = {"plain": (), **{name: about.colours for name, about in toon_patterns.PATTERNS.items()}}

KINDS = {
    "tee": SimpleNamespace(how=TOPS["tee"], cut=tee, laid=True, colours=("cloth",), patterns={
        name: SimpleNamespace(paint=paint_print, colours=names, may=("trim", "sleeves"), rough=0.92, hollow=0.13, back=0.3) for name, names in ALL_OVER.items()}),
    "jersey": SimpleNamespace(how=TOPS["jersey"], cut=tee, laid=True, colours=("cloth",), patterns={
        "plain": SimpleNamespace(paint=paint_plain, colours=(), may=("trim",), rough=0.92, hollow=0.13, back=0.3),
        "palms": SimpleNamespace(paint=paint_palms, colours=("palm",), may=("trim",), rough=0.92, hollow=0.13, back=0.3),
        "stripes": SimpleNamespace(paint=paint_tee, colours=("stripe",), rough=0.92, hollow=0.13, back=0.3),
        "club": SimpleNamespace(paint=paint_club, colours=("second", "line", "trim"), may=("yoke",), rough=0.82, hollow=0.15, back=0.3)}),
    "tank": SimpleNamespace(how=TOPS["tank"], cut=tank, laid=True, colours=("cloth",), patterns={
        "plain": SimpleNamespace(paint=paint_plain, colours=(), may=("trim",), rough=0.94, hollow=0.13, back=0.3)}),
    "sundress": SimpleNamespace(how=TOPS["sundress"], cut=tank, laid=True, colours=("cloth",), patterns={
        "flowers": SimpleNamespace(paint=paint_flowers, colours=("flower", "other", "middle"), may=("trim",), rough=0.88, hollow=0.20, back=0.3),
        "diamonds": SimpleNamespace(paint=paint_diamonds, colours=("diamond", "inner", "line"), may=("trim",), rough=0.88, hollow=0.13, back=0.3)}),
    "shirt": SimpleNamespace(how=TOPS["shirt"], cut=shirt, laid=True, sewn=True, colours=("cloth", "button"), patterns={
        name: SimpleNamespace(paint=paint_shirt, colours=names, may=("collar", "placket", "cuffs", "yoke"), rough=0.88, hollow=0.20, back=0.5) for name, names in ALL_OVER.items()}),
    "camp_shirt": SimpleNamespace(how=TOPS["camp_shirt"], cut=shirt, laid=True, sewn=True, colours=("cloth", "button", "under"), patterns={
        "plain": SimpleNamespace(paint=paint_shirt, colours=(), may=("pen", "sign", "mark"), rough=0.88, hollow=0.20, back=0.5),
        "checks": SimpleNamespace(paint=paint_checks, colours=("dark", "light"), rough=0.88, hollow=0.26, back=0.6),
        "lines": SimpleNamespace(paint=paint_lines, colours=("line",), may=("pen",), rough=0.88, hollow=0.14, back=0.3)}),
}
