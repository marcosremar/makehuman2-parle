"""
    License information: data/licenses/makehuman_license.txt

    The face of a person by measures, a part of the body step (`toon_body`). The heads of the old cast come from a few faces: laid on one another, most of
    them are within two millimetres. So who somebody is cannot come from the file they are made from: it is told here, by measures, and the whole of the
    head goes to them.

    What is measured, always in eye distances from the middle between the eyes (`toon_body.frame`), the two sides of a face as one:

      named   where a place is that everybody has: the tip of the nose, its wings, the corners of the mouth, the edges of the lips, the chin, the corners
              of the eyes (PLACES: ours are told by where they lie on the map of the skin, which is the same for everybody)
      far     how far the skin is along fixed lines, for what is smooth and has no places: brow, forehead, cheeks, skull, neck (`lines`)
      edge    how far the jaw reaches in fixed directions, as a calliper holds it, for its outline (EDGE)
      ear     top, foot, front, back, the side of the head under it, how far it stands off, and that at each height (`ear_of`)

    `to_measures` takes a head there: a smooth rule of space (`Rule`) goes through what is missing at each of these, all of it at a named place and along
    its line only for a length, and is laid again on what came of it until nothing is missing. It is one rule for the skin, the eyes, the teeth and every
    shape key, so lids still shut and lips still meet. The globes stay where they are: they are the measure of all the rest. The ears are drawn anew (`drawn_ear`),
    and the skull is made finer, for its outline is seen where there is no hair (`rounder`).

    The measures of a person stand in `toon_shape_rio.py`, a file by itself that is no part of this repository. Without it a face is drawn as the others
    are (`toon_body.FACE`). `tests/test_toon_face.py` tries this on made-up heads.
"""
import importlib

import numpy as np

# Where the places are on the map of the skin (u, v): on the middle line, or on the left and on the right side of the character. Where two are
# told the place is half way between them.
PLACES = {
    "root of the nose": (((0.83858, 0.48317),),),
    "bridge of the nose": (((0.85931, 0.48317),),),
    "tip of the nose": (((0.87319, 0.48317),),),
    "foot of the tip": (((0.87462, 0.48317),),),
    "under the nose": (((0.88432, 0.48317),),),
    "edge of the upper lip": (((0.89327, 0.48317),),),
    "front of the upper lip": (((0.89607, 0.48317),),),
    "where the lips meet": (((0.89837, 0.48317),),),
    "front of the lower lip": (((0.92144, 0.48316),),),
    "edge of the lower lip": (((0.92721, 0.48316),),),
    "fold under the lip": (((0.93348, 0.48317),),),
    "chin": (((0.94177, 0.48317),),),
    "foot of the chin": (((0.95359, 0.48317),),),
    "inner corner of the eye": (((0.84042, 0.509),), ((0.84043, 0.45734),)),
    "outer corner of the eye": (((0.8394, 0.52451),), ((0.8394, 0.44182),)),
    "top of the eye": (((0.8345, 0.5154), (0.83436, 0.51836)), ((0.8345, 0.45093), (0.83436, 0.44797))),
    "foot of the eye": (((0.84254, 0.51641),), ((0.8427, 0.4498),)),
    "top of the wing": (((0.86978, 0.49812),), ((0.86978, 0.46822),)),
    "wing of the nose": (((0.87316, 0.49817),), ((0.87316, 0.46816),)),
    "foot of the wing": (((0.87887, 0.49957),), ((0.87887, 0.46677),)),
    "corner of the mouth": (((0.90896, 0.50605),), ((0.90892, 0.4603),)),
    "peak of the upper lip": (((0.89303, 0.48655),), ((0.89305, 0.47978),)),
    "side of the upper lip": (((0.89554, 0.49391),), ((0.89632, 0.47267),)),
    "side of the lower lip": (((0.9202, 0.49755),), ((0.9202, 0.46882),)),
    "corner of the chin": (((0.95323, 0.50822),), ((0.95323, 0.45811),)),
    "jaw beside the chin": (((0.94631, 0.53351),), ((0.94631, 0.43282),)),
    "jaw under the cheek": (((0.94430, 0.54840),), ((0.94430, 0.41793),)),
    "jaw before the ear": (((0.93162, 0.56875),), ((0.93162, 0.39758),)),
    "corner of the jaw": (((0.9318, 0.58589),), ((0.9318, 0.38045),)),
    "under the chin": (((0.96881, 0.48317),),),
    "throat": (((0.38053, 0.94599),),),
}
# Those of the edge of the jaw and under it: there is no telling how far along the edge one of them is.
JAWS = "corner of the chin", "jaw beside the chin", "jaw under the cheek", "jaw before the ear", "corner of the jaw", "under the chin", "throat"
# The lips of a woman have a patch of the map to themselves (`parle_lips.patch_uv`), cut out of the skin along their border: there a place is told by how far across it is, from one
# corner (0) to the other (1), and how far up, from the lower border (0) over the line where the lips meet (0.5) to the upper one (1).
LIPS = {
    "edge of the upper lip": ((0.5, 1.0),),
    "front of the upper lip": ((0.5, 0.75),),
    "where the lips meet": ((0.5, 0.53),),
    "front of the lower lip": ((0.5, 0.25),),
    "edge of the lower lip": ((0.5, 0.0),),
    "peak of the upper lip": ((0.65, 1.0), (0.35, 1.0)),
    "side of the upper lip": ((0.79, 1.0), (0.21, 1.0)),
    "side of the lower lip": ((0.81, 0.0), (0.19, 0.0)),
}
# Lines that measure how far the skin is. Straight from the front, `aside` and `up`; on the cheeks `up` is a level: 0 the eyes, 1 under the nose, 2 where the
# lips meet, 3 the foot of the chin.
FRONT = ((0.25, 0.30), (0.50, 0.34), (0.75, 0.26), (0.0, 0.55), (0.40, 0.62), (0.0, 0.90), (0.45, 0.95))
CHEEK = ((0.50, 0.62), (0.72, 0.62), (0.42, 1.0), (0.68, 1.0), (0.14, 1.5), (0.27, 1.45), (0.50, 1.5), (0.70, 1.5), (0.32, 2.3), (0.47, 2.05), (0.20, 2.62), (0.40, 2.6))
# Round the head: at a height over the eyes, or at a level under them, in directions counted in degrees from the front, about ROUND_BACK behind the eyes.
# None of them meets an ear.
ROUND = ((1.05, (50, 100, 130)), (0.70, (50, 75, 130)), (0.38, (50, 72, 150)), (0.05, (54, 72, 135, 155)))
ROUND_LOW = ((0.5, (58, 72, 135, 155)), (1.0, (50, 70, 85)), (1.5, (55, 75)), (2.0, (45, 65, 85, 110)), (2.5, (40, 62, 85, 110)))
ROUND_BACK = 0.75
# From the middle of the skull and from that of the jaw (which is as high as the mouth): degrees round and degrees up.
CROWN = ((0, 50), (0, 90), (180, 65), (180, 35), (180, 5), (90, 65), (135, 45))
UNDER = ((40, -42),)
SKULL, JAW = (0.0, 0.80, 0.45), (0.0, 0.42)
# How wide the nose is on its way from the bridge (0) to the tip (1), so far behind its ridge: near it, for a ridge may be sharp or flat and a tip pointed or round, and further back;
# and how far along that way the ridge itself is measured, from the front.
NOSE = (0.0, 0.07), (0.25, 0.04), (0.25, 0.10), (0.5, 0.03), (0.5, 0.14), (0.75, 0.04), (0.75, 0.10)
RIDGE = 0.25, 0.5, 0.75
# Its wings from the side: at levels between the tip (0) and under the nose (1), so far on the way back from the tip to the foot of a wing: seen from below a nose is round and not a
# tent. Where such a line is off by more than WING_OFF it has met something else, and is left out.
WINGS, WING_OFF = ((0.1, 0.3), (0.1, 0.55), (0.5, 0.6)), 0.10
# The small forms of the nose, for which the rule through all the other lines is too soft: they have lines of their own, and the skin of the nose is taken there as a thin sheet that bends
# as little as it may (`fine`). Its underside, from below: at these shares of the way out to the foot of a wing and of the way back from the tip to the place under the nose, none of them
# in a nostril. One that lies level from the tip to the wing is not seen from the front, and into one that goes down to the back one looks. The round of the tip, from the front: shares of
# the same way out, and how far over the tip. The side of the wing and the crease between it
# and the cheek, from the front: shares of the way out to the wing, how far over it. And the round of the wing, from beside: how far before the place where it is widest, and how far over
# that.
FINE_UNDER = (0.0, 0.75), (0.34, 0.8), (0.55, 0.45), (0.76, 0.55), (0.76, 0.82)
FINE_TIP = (0.2, -0.03), (0.6, -0.04), (0.6, 0.05)
FINE_WING, FINE_SIDE = ((0.9, 0.0), (1.12, 0.0)), ((0.05, 0.04), (0.0, -0.045))
# The piece of skin that gives way: how far it goes beyond the foot of a wing, behind the place under the nose, over the edge of the upper lip, and up to where over the bridge; and how far
# aside at the most where it runs up between the eyes, which begins so far under them. Then how closely
# a measure is kept (in shares of how much a place gives way by itself; a named place more closely), in how many rounds, and how far one goes in each at the most.
FINE_PIECE, FINE_EYES, FINE_KEPT, FINE_ROUNDS, FINE_MOST = (0.35, 0.30, 0.02, 0.06), (0.15, 0.22), (0.03, 0.01, 0.004), 4, 0.04
# The tip of the old cast ends in an edge along its middle, and its wings in a corner. About these places (so far aside, back and up) so much of the bend the skin has of itself is taken out.
FINE_EVEN = ("tip of the nose", 0.75, (0.17, 0.17, 0.20)), ("wing of the nose", 0.6, (0.08, 0.08, 0.09))
# The mouth has small forms as well, and gives way for them to so far beyond its corners, so far behind them, up to so far under the nose and down to so far under the fold of the lower lip.
# What lies on each other there when it is shut, up to so far over and under the line where the lips meet and so far apart, goes as one (so closely), whatever the lips do.
FINE_MOUTH, TOUCHING, TOUCH_KEPT = (0.22, 0.10, 0.03, 0.16), (0.08, 0.02), 0.002
# And the inner side of a lip goes with the front of it, or it comes out there. What lies behind the front, so little and so much at the most, stays so far behind it; and where a lip is
# thinner than the third, from so far over or under the line where they meet to so far, it becomes so thick: when it is pressed on the other one, it moves by itself again. How closely.
BEHIND_LIP, LIP_THICK, THICK_KEPT = (0.004, 0.20), (0.04, 0.03, 0.08), 0.02
# The line one sees between the lips is the lower end of the upper one, and in the meshes of the cast that goes up and down by a whole millimetre from one point to the next: a line that is
# drawn there is stepped. At these shares of the way to the corner it is taken to the even one that MEETS tells; so far over and under that it is looked for, in steps so large; and so
# closely it is kept, for a sheet gives way to a short wave much less than to one long bow.
RIM, RIM_SEEN, RIM_KEPT = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.88, 0.95), (0.05, 0.0025), 0.002
# How far each lip stands out, from the front: at these shares of the way to the corner of the mouth, and so high: 0 the line where the lips meet, 1 the edge of the upper lip, -1 that of the
# lower one, -2 the fold under it, all of them the nearer to that line the further aside (so much of their height is gone at the corner). Next to the line only the thin sheet can go by
# them (`fine`): there the groove between the lips is still to come when the softer rule is at work.
LIP_FORM, LIP_THINS, LIP_NEAR = ((0.25, 0.5), (0.5, 0.5), (0.75, 0.45), (0.9, 0.4), (0.25, -0.35), (0.25, -0.75), (0.5, -0.5), (0.75, -0.5), (0.9, -0.5), (0.5, -2.0)), 0.75, 0.42
# And the skin over the upper lip, at these shares of that way and at a level (as on the cheeks): hollow there, the lip stands out.
OVER_ASIDE = (0.6, 1.15), (0.95, 1.15)
# The line where the lips meet: how high it is at these shares of the way from the middle to the corner. Between its ends it says how a mouth looks: with the middle a small bow and the
# rest level a face is calm, and one single arch with the same corners hangs.
MEETS = 0.0, 0.25, 0.5, 0.7, 0.85
# Such a line is made of these powers of the share of the way.
LINE_POWERS = 0.0, 2.0, 4.0, 6.0
# Round the neck, so far under the foot of the chin.
NECK, NECK_BACK = ((0.12, (180, 140)), (0.34, (0, 60, 90, 130, 180))), 0.72
# The outline of the jaw: degrees round and degrees up of the way it is held in; the skin before JAW_BACK counts, over the foot of the chin.
EDGE, JAW_BACK = ((90, -15), (90, -32), (90, -48), (90, -64), (60, -30), (60, -50), (30, -45), (30, -65)), 0.62
# Only faces that lie on the map this near to a place are looked at for it.
NEAR = 0.06
# An ear is what stands so far off the side of the head; at which heights that is measured, from its foot (0) to its top (1).
EAR_OFF, EAR_LEVELS = 0.04, (0.04, 0.14, 0.3, 0.5, 0.7, 0.82, 0.92, 0.98)
# No line from within a head is longer: under a chin it would go on to the chest.
LONGEST = 1.7
# Where the skin over the upper lip is evened out before the last rounds, for the heads all have a pad there, with an edge on either side and one over the lip: how far to the
# side and to the back, and how many times as high as from the nose to the lip; in how many rounds. And the lips themselves, less, their fullness kept.
OVER_LIP, OVER_ROUNDS = (0.38, 0.40, 0.80), 30
# So is what is beside the mouth, where they have a hollow: how far past the corner its middle is, how far it reaches to the side, back and up, and from which share of the way to the corner to
# which it begins, for the lips themselves have no part in it.
BESIDE_LIPS, BESIDE_REACH, BESIDE_FROM = (0.07, 0.05, -0.02), (0.22, 0.35, 0.30), (0.95, 1.12)
LIPS_SOFT, SOFT_ROUNDS = (0.44, 0.34, 0.30), 14
# The lips of the cast lie flat on each other. A groove along the line where they meet makes each a roll: how deep it is in the middle, how far it reaches up into the upper lip and down
# into the lower one, how far behind the skin it is gone, and what is left of it at these shares of the way to the corner.
GROOVE, GROOVE_REACH, GROOVE_BACK, GROOVE_LEFT = 0.06, (0.022, 0.06), 0.25, ((0.64, 1.0), (0.80, 0.64), (0.91, 0.58), (1.02, 0.0))
# What that lays bare of a lip ends in the first row of points beside the line: up to how far over and under it such a row is looked for, and how far one of its points may go up or down.
ROW_BESIDE, ROW_MOST = (0.045, 0.06), 0.02
# Across the lips the skin is evened out before that, for up and down over them the heads of the cast have folds. Each point goes to a sheet laid through those about it, taken from so far
# to the side and, for the roll of the lip and its border to stay, from much less far over and under it. How that ends: from which share of the way to the corner to which, and so far
# before the nose; and how far under the edge of the lower lip. Only skin that looks to the front takes part (from which share of its normal to which), and no point goes further than
# the last: where a lip rolls in there is more than one depth at a height. And how far behind the first skin that one meets from the front a point still counts as seen. A mouth goes round to
# the cheek in a bow that such a sheet cuts short: what it takes off or puts on over so much to the side (the second number) is the form of the mouth, and is given back.
ACROSS, ACROSS_FORM, ACROSS_ENDS, ACROSS_NOSE, ACROSS_UNDER, ACROSS_FRONT, ACROSS_MOST, ACROSS_SEEN = (0.12, 0.022), 0.10, (0.95, 1.2), (0.0, 0.03), (0.02, 0.10), (0.35, 0.65), 0.04, 0.012
# Where the upper lip rolls in under its front the groove made upright folds of what the meshes have there. Told round a line that runs inside the lip, so far over and behind the one where
# the lips meet, each point goes to the sheet laid through those about it, by how far off that line they are; taken from so far to the side and so far round it (radians). Such a sheet is flatter
# than the lip itself: what it would take off all along the lip (told from so far to the side, but only so little round it) is the lip's own form and is given back. Where round it that
# begins and ends (degrees, 0 is to the front and 90 down: from, whole, whole, to), how near to the line where the lips meet (from, whole), and how far a point goes at the most. The skin
# that is outermost counts, or is so little behind it; what lines the lip goes along with it, less and less down to so far behind.
ROLL_AXIS, ROLL_WIDE, ROLL_FORM, ROLL_TURNS, ROLL_FROM = (0.05, 0.05), (0.10, 0.35), (0.20, 0.08), (-60, -15, 100, 130), (0.006, 0.022)
ROLL_MOST, ROLL_SEEN, ROLL_BEHIND = 0.015, 0.010, (0.10, 0.04)
# The front of a lip, by which the skin that belongs to it is told: so far over or under that line. That is far enough for the line to be some way off, as the deepest hollow may be.
LIP_FRONT = 0.12, 0.24
# How softly a push spreads, and how closely each kind of measure is kept: a length on a smooth part gives way sooner than a place, and so does the place where the lips meet, which is
# somewhere between them, for the line there is measured by itself.
SOFT, KEPT = 0.16, {"named": 2e-3, "meets": 3e-2, "jaw": 1e-2, "far": 2e-2, "neck": 5e-2, "lip": 5e-3, "nose": 5e-3, "wing": 5e-2, "edge": 3e-2, "ear": 5e-3, "eye": 1e-4}
# What share of what is missing each round makes good. In one stroke a mouth that goes far would be drawn over the chin.
ROUNDS = (0.35, 0.5, 0.8, 1.0, 1.0)
# The furthest a named place may go and a length may change (eye distances). Up to there a head holds; made to go on, its skin begins to fold at 0.65 to 0.8.
REACH = {"named": 0.62, "far": 0.62}
# Under the foot of the chin the rule fades out: whole down to the first, nothing from the second on. The neck under it belongs to the figure.
FADE = 0.35, 0.95

# The ear is drawn anew, round and plain, on the points of the one that is there. On the map of the skin an ear lies spread out flat: its hollow in the middle, the rim round that,
# then its back, then the side of the head. So where a point lies on the map says which part of the new ear it is. For each heading there, every 15 degrees (-180 to the face, -90 to
# the foot, 0 to the back, 90 to the top), in reaches of an ear (`toon_body.EAR_REACH`): where its rim is, where its back meets the head, and how much of a rim there is, for towards
# the face it runs out into the cheek.
EAR_RIM = (0.60, 0.60, 0.62, 0.70, 0.95, 1.15, 1.20, 1.08, 0.92, 0.74, 0.64, 0.58, 0.55, 0.56, 0.58, 0.62, 0.70, 0.76, 0.80, 0.78, 0.72, 0.64, 0.60, 0.58)
EAR_MEETS = (0.95, 0.95, 1.00, 1.30, 1.55, 1.72, 1.68, 1.78, 1.80, 1.50, 1.34, 1.28, 1.22, 1.20, 1.18, 1.17, 1.20, 1.28, 1.27, 1.28, 1.15, 1.00, 0.94, 0.95)
EAR_FREE = (0, 0, 0, 0.10, 0.45, 0.85, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.97, 0.88, 0.74, 0.56, 0.36, 0.16, 0.03)
# Its section from the middle of the hollow (0) to the rim (1): at which part of the way on the map, how far along that is seen from the side, and how high it stands there, as a share of
# the rim: hollow, ridge, groove, rim. Beside it the same height at the lobe, a plain pad, and at which heading that is and how far round it reaches.
EAR_SECTION = ((0.0, 0.0, 0.11, 0.12), (0.30, 0.30, 0.09, 0.16), (0.50, 0.47, 0.44, 0.57), (0.66, 0.62, 0.58, 0.82), (0.78, 0.74, 0.61, 0.96), (0.88, 0.88, 1.0, 1.0), (1.0, 1.0, 0.88, 0.84))
EAR_LOBE = -78, 26
# Behind it, from the rim (0) to the head (1): how far out it is seen from the side, of the way to the rim, and what is left of its height.
EAR_BEHIND = ((0.0, 1.0, 1.0), (0.5, 0.93, 0.55), (1.0, 0.74, 0.0))
# How far its top and its foot lie before its middle, and where the middle of the hollow is (back, up), in shares of its width and height. The small hill before the hollow: where, how large, how high.
EAR_LEAN, EAR_HOLLOW, EAR_HILL = (0.05, 0.12), (-0.08, -0.05), ((-0.36, -0.10), (0.17, 0.13), 0.42)
# Over which stretch of the map the new ear passes into the head as it is.
EAR_PASSES = 1.7, 2.0

# The nostrils are drawn anew as well: those of the cast are small dents at the very foot of the nose. On the map of the skin each lies spread out round its middle: how far off its rim
# is there; and for directions on it (degrees from the way to the tip of the nose, over that to the wing) where on the rim they come, from its front end (0) over the side of the wing
# (90) and its back end, and how far off the skin stays as it is: before a nostril that comes further to the front much has to give way.
NOSTRILS, NOSTRIL_RIM = ((0.8793, 0.4918), (0.8793, 0.47454)), 0.003
NOSTRIL_ROUND = (-108, -90, 0.0068), (-62, 0, 0.0092), (30, 90, 0.0058), (150, 180, 0.0052), (252, 270, 0.0068), (298, 360, 0.0092)
# In shares of how far out the foot of the wing is, and of how far the tip stands before the place under the nose: where the middle of a nostril is (aside; to the front), half its width
# and half its length, how much its front end lies further in, and how deep it is.
NOSTRIL_AT, NOSTRIL_SIZE, NOSTRIL_LEAN, NOSTRIL_DEEP = (0.54, 0.20), (0.065, 0.16), 0.12, 0.40
# What is left of its width up its wall, from the middle of the roof (0) to the rim (1), and where the wall ends in the roof.
NOSTRIL_WALL, NOSTRIL_ROOF = ((0.0, 0.0), (0.5, 0.72), (0.8, 0.93), (1.0, 1.0)), 0.55

# The skull is what lies over the first (eye distances over the eyes), or behind the second and over the third: above the brow and behind the cheeks. It begins over so long a stretch,
# and round an ear over so many of its reaches. Its edges that are longer than the last are halved, and then it is evened out, in so many rounds: what the old cast has there of
# dents and of folds along its long faces lay under hair.
ROUND_FROM, ROUND_FADE, ROUND_EAR, ROUND_EDGE, ROUND_SOFT = (0.30, 0.95, -1.5), 0.25, 0.6, 0.09, 12
# The jaw as well: chin and cheeks are outlines, and those of the cast were drawn with corners. It goes along these places, so far over them and under them; on the cheeks, which begin so
# far beside the corner of the mouth, up to that height; and passes into the rest over the last stretch. Its edges are halved where the round of the skin stands at least so far off them.
JAW_LINE = "foot of the chin", "corner of the chin", "jaw beside the chin", "jaw under the cheek", "jaw before the ear", "corner of the jaw"
JAW_NEAR, JAW_CHEEK, JAW_FADE, JAW_OFF = (0.24, 0.18), (0.20, -0.35), 0.10, 0.0025


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def heading(turn, up):
    """A direction: degrees round from the front, to the left of the character, and degrees up."""
    turn, up = np.radians(turn), np.radians(up)
    return np.array([np.sin(turn) * np.cos(up), -np.cos(turn) * np.cos(up), np.sin(up)])


def lines(named):
    """The lines a face with these named places is measured along: (name, from, direction, whether the first of the skin that they meet counts, not the last)."""
    levels = 0, *(named[name][2] for name in ("under the nose", "where the lips meet", "foot of the chin"))
    level, found = (lambda much: float(np.interp(much, (0, 1, 2, 3), levels))), []
    found += [(f"front {aside} {up}", (aside, -3.0, up), (0.0, 1.0, 0.0), True) for aside, up in FRONT]
    found += [(f"cheek {aside} {much}", (aside, -3.0, level(much)), (0.0, 1.0, 0.0), True) for aside, much in CHEEK]
    found += [(f"round {up} {turn}", (0.0, ROUND_BACK, up), heading(turn, 0), False) for up, turns in ROUND for turn in turns]
    found += [(f"round low {much} {turn}", (0.0, ROUND_BACK, level(much)), heading(turn, 0), False) for much, turns in ROUND_LOW for turn in turns]
    found += [(f"crown {turn} {up}", SKULL, heading(turn, up), False) for turn, up in CROWN]
    found += [(f"under {turn} {up}", (*JAW, levels[2]), heading(turn, up), False) for turn, up in UNDER]
    bridge, tip = named["bridge of the nose"], named["tip of the nose"]
    found += [(f"nose {down} {behind}", (0.0, *(bridge + down * (tip - bridge))[1:] + (behind, 0.0)), (1.0, 0.0, 0.0), True) for down, behind in NOSE]
    found += [(f"ridge of the nose {down}", (0.0, -3.0, float((bridge + down * (tip - bridge))[2])), (0.0, 1.0, 0.0), True) for down in RIDGE]
    under, foot = named["under the nose"], named["foot of the wing"]
    back = lambda share: float(tip[1] + share * (foot[1] - tip[1]))
    found += [(f"nose from beside {down} {share}", (1.2, back(share), float(tip[2] + down * (under[2] - tip[2]))), (-1.0, 0.0, 0.0), True) for down, share in WINGS]
    wing, below = named["wing of the nose"], float(under[2] - 0.012)
    found += [(f"fine under {aside} {share}", (aside * float(foot[0]), float(tip[1] + share * (under[1] - tip[1])), below), (0.0, 0.0, 1.0), True) for aside, share in FINE_UNDER]
    found += [(f"fine tip {aside} {up}", (aside * float(foot[0]), -3.0, float(tip[2] + up)), (0.0, 1.0, 0.0), True) for aside, up in FINE_TIP]
    found += [(f"fine wing {aside} {up}", (aside * float(wing[0]), -3.0, float(wing[2] + up)), (0.0, 1.0, 0.0), True) for aside, up in FINE_WING]
    found += [(f"fine side {before} {up}", (1.2, float(wing[1] - before), float(wing[2] + up)), (-1.0, 0.0, 0.0), True) for before, up in FINE_SIDE]
    corner, meet = named["corner of the mouth"], named["where the lips meet"][2]
    rows = [named[name][2] - meet for name in ("fold under the lip", "edge of the lower lip", "where the lips meet", "edge of the upper lip")]
    for aside, up in LIP_FORM:
        high = float(meet + (corner[2] - meet) * aside ** 2 + (1 - LIP_THINS * aside ** 2) * np.interp(up, (-2, -1, 0, 1), rows))
        found.append((("fine " if abs(up) < LIP_NEAR else "") + f"lip {aside} {up}", (aside * float(corner[0]), -3.0, high), (0.0, 1.0, 0.0), True))
    found += [(f"over the lip {share}", (share * float(corner[0]), -3.0, level(much)), (0.0, 1.0, 0.0), True) for share, much in OVER_ASIDE]
    return found + [(f"neck {under} {turn}", (0.0, NECK_BACK, levels[3] - under), heading(turn, 0), False) for under, turns in NECK for turn in turns]


def met(points, faces, starts, ways, outside):
    """How far along each line (from `starts`, in the direction `ways`) the skin is: the first of it that a line from `outside` meets, the last that one from within does;
    nan where there is none."""
    corner, second, third = (points[faces[:, number]] for number in range(3))
    # The box of each triangle, axis by axis: most of them are out of the way of a line by one comparison of one axis.
    low, high = np.minimum(np.minimum(corner, second), third).T.copy() - 1e-6, np.maximum(np.maximum(corner, second), third).T.copy() + 1e-6
    crossed = lambda a, b: np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)
    far = np.full(len(starts), np.nan)
    for index, (start, way) in enumerate(zip(starts, ways)):
        end = start + 6 * way
        hit = np.ones(len(faces), bool)
        for axis in range(3):
            hit &= (high[axis] >= min(start[axis], end[axis])) & (low[axis] <= max(start[axis], end[axis]))
        near = np.flatnonzero(hit)
        one, two = second[near] - corner[near], third[near] - corner[near]
        across = crossed(np.broadcast_to(way, two.shape), two)
        size = (one * across).sum(axis=1)
        flat = np.abs(size) < 1e-12
        size = 1 / np.where(flat, 1.0, size)
        off = start - corner[near]
        first, turned = size * (off * across).sum(axis=1), crossed(off, one)
        beside, along = size * (turned @ way), size * (two * turned).sum(axis=1)
        there = ~flat & (first > -1e-6) & (beside > -1e-6) & (first + beside < 1 + 1e-6) & (along > 1e-6) & (outside[index] | (along < LONGEST))
        if there.any():
            far[index] = along[there].min() if outside[index] else along[there].max()
    return far


def ear_of(ear, ring):
    """The measures of an ear on the left side (top, foot, front, back, the side of the head under its middle, how far it stands off, and how far at each of EAR_LEVELS), from
    its points and those of the skin round it, and None where nothing stands off."""
    import toon_body

    side = toon_body.laid_over(ring[:, 1:], ring[:, 0])
    off = ear[:, 0] - side(ear[:, 1:])
    mine, off = ear[off > EAR_OFF], off[off > EAR_OFF]
    if len(mine) < 12:
        return None
    low, high = mine.min(axis=0), mine.max(axis=0)
    near = np.abs((mine[:, 2] - low[2]) / (high[2] - low[2]) - np.array(EAR_LEVELS)[:, None]) < 0.06
    there = near.any(axis=1)
    out = np.interp(EAR_LEVELS, np.array(EAR_LEVELS)[there], np.where(near, off, 0).max(axis=1)[there])
    return np.array([high[2], low[2], low[1], high[1], side((low + high)[None, 1:] / 2)[0], off.max(), *out])


def on_the_map(spots, triangles, corners):
    """Where places of the map (k x 2) lie on a skin: (numbers of points, how much of each), the mean of them all. `triangles` (t x 3) and where their corners lie on
    the map (t x 3 x 2). A place in a gap of the map is at the nearest corner."""
    numbers, shares = [], []
    one, two = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    size = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    size = np.where(np.abs(size) < 1e-14, np.nan, size)
    for spot in np.asarray(spots, float):
        off = spot - corners[:, 0]
        first, second = (off[:, 0] * two[:, 1] - off[:, 1] * two[:, 0]) / size, (one[:, 0] * off[:, 1] - one[:, 1] * off[:, 0]) / size
        inside = np.nan_to_num(np.min([first, second, 1 - first - second], axis=0), nan=-9.0)
        best = int(inside.argmax())
        if inside[best] > -0.02:
            numbers.extend(triangles[best]), shares.extend(np.clip([1 - first[best] - second[best], first[best], second[best]], 0, 1))
        else:
            numbers.append(triangles.ravel()[int(((corners.reshape(-1, 2) - spot) ** 2).sum(axis=1).argmin())]), shares.append(1.0)
    return np.array(numbers), np.array(shares) / np.sum(shares)


def places_on(triangles, corners):
    """Every named place of a head, as a `Face` asks for them. `corners`: where those of its triangles lie on the map (t x 3 x 2)."""
    import parle_lips

    def on(spots, some):
        return on_the_map(spots, triangles[some], corners[some])

    near = lambda spots: (np.abs(corners - spots[0]) < NEAR).all(axis=(1, 2))
    found = {name: tuple(on(side, near(side)) for side in sides) for name, sides in PLACES.items()}
    first, last = parle_lips.patch_uv(0.0, 0.0), parle_lips.patch_uv(1.0, 1.0)
    patch = ((corners > first - 1e-6) & (corners < last + 1e-6)).all(axis=(1, 2))
    if patch.any():
        found.update({name: tuple(on([parle_lips.patch_uv(*spot)], patch) for spot in sides) for name, sides in LIPS.items()})
    return found


class Face:
    """A head that is measured. `points` (n x 3, eye distances from between the eyes), `faces` its skin without the ears (m x 3), `places`: for each name of
    PLACES where it lies on the left and on the right side (one on the middle line), as (numbers of points, how much of each), `ears`: for the left and the
    right one, its points and those of the skin round it."""

    def __init__(self, points, faces, places, ears):
        self.points, self.faces, self.places, self.ears = np.asarray(points, float), faces, places, ears
        self.skin = np.unique(faces)
        self.read()

    def read(self):
        """Measures it as it is now. By side: 0 the left one, 1 the right one."""
        across = np.array([[1, 1, 1], [-1, 1, 1]])
        self.at = {name: [shares @ self.points[numbers] for numbers, shares in sides] for name, sides in self.places.items()}
        self.named = {name: spots[0] * (0, 1, 1) if len(spots) == 1 else (spots[0] + spots[1] * across[1]) / 2 for name, spots in self.at.items()}
        self.lines = lines(self.named)
        starts, ways = (np.array([line[part] for line in self.lines]) for part in (1, 2))
        outside = np.array([line[3] for line in self.lines])
        self.starts, self.ways = starts * across[:, None], ways * across[:, None]
        self.far = np.stack([met(self.points, self.faces, self.starts[side], self.ways[side], outside) for side in (0, 1)])
        jaw = self.points[self.skin]
        jaw = jaw[(jaw[:, 2] > self.named["foot of the chin"][2] - 0.03) & (jaw[:, 2] < self.named["under the nose"][2]) & (jaw[:, 1] < JAW_BACK)]
        self.held = np.array([heading(turn, up) for turn, up in EDGE]) * across[:, None]
        reach = np.einsum("pc,sec->sep", jaw, self.held)
        self.edge = reach.max(axis=2)
        # Where it is held: not one point, which may be another one after the least change, but the middle of what lies next to the calliper.
        near = reach > self.edge[:, :, None] - 0.012
        self.edge_at = np.einsum("sep,pc->sec", near, jaw) / near.sum(axis=2)[:, :, None]
        self.ear = [ear_of(self.points[ear] * across[side], self.points[ring] * across[side]) for side, (ear, ring) in enumerate(self.ears)]
        shares, heights, depths = meeting(self)
        self.meets = np.stack([np.multiply(MEETS, self.named["corner of the mouth"][0]), np.interp(MEETS, shares, depths), np.interp(MEETS, shares, heights)], axis=1)

    def measures(self):
        """What it measures, both sides as one: {"named": {name: (aside, back, up)}, "far": {line: length}, "meets": [...], "edge": [...], "ear": [...] or None}."""
        with np.errstate(all="ignore"):
            far = np.where(np.isnan(self.far).all(axis=0), np.nan, np.nansum(self.far, axis=0) / np.maximum((~np.isnan(self.far)).sum(axis=0), 1))
        ears = [ear for ear in self.ear if ear is not None]
        return {"named": {name: spot.copy() for name, spot in self.named.items()}, "far": {line[0]: length for line, length in zip(self.lines, far)}, "meets": self.meets[:, 2], "edge": self.edge.mean(axis=0),
                "ear": np.mean(ears, axis=0) if ears else None}


def missing(face, wanted):
    """What is missing for a face to be as it is `wanted` (the `measures` of another): at which places, in which direction, how much, and how closely each is kept."""
    at, way, much, kept = [], [], [], []

    def ask(place, direction, length, kind):
        at.append(place), way.append(direction), much.append(length), kept.append(KEPT[kind])

    across, axes = np.array([[1, 1, 1], [-1, 1, 1]]), np.eye(3)
    for name, spots in face.at.items():
        # A place that is not told goes along with the others.
        if name not in wanted["named"]:
            continue
        for side, spot in enumerate(spots):
            for axis, length in zip(axes, wanted["named"][name] * across[side] - spot):
                ask(spot, axis, length, "jaw" if name in JAWS else "meets" if name == "where the lips meet" else "named")
    for index, (name, *_) in enumerate(face.lines):
        for side in (0, 1):
            length, way_there = face.far[side, index], face.ways[side, index]
            want = wanted["far"].get(name, np.nan)
            # A line on the middle is one for both sides.
            if name.startswith("fine") or np.isnan(length) or np.isnan(want) or (side and abs(way_there[0]) + abs(face.starts[side, index, 0]) < 1e-9):
                continue
            if name.startswith("nose from beside") and abs(want - length) > WING_OFF:
                continue
            ask(face.starts[side, index] + length * way_there, way_there, want - length, "wing" if name.startswith("nose from beside") else next((kind for kind in ("neck", "nose", "lip") if name.startswith(kind)), "lip" if " lip " in name else "far"))
    for spot, want in zip(face.meets, wanted["meets"]):
        for side in (0, 1) if spot[0] else (0,):
            ask(spot * across[side], axes[2], want - spot[2], "lip")
    for side in (0, 1):
        for place, direction, has, want in zip(face.edge_at[side], face.held[side], face.edge[side], wanted["edge"]):
            ask(place, direction, want - has, "edge")
        # An ear goes as one, larger or smaller: its folds are not what is measured.
        if face.ear[side] is not None and wanted["ear"] is not None:
            (top, foot, front, back, under, off), (top_to, foot_to, front_to, back_to, under_to, _) = face.ear[side][:6], wanted["ear"][:6]
            for deep, deep_to in ((front, front_to), (back, back_to), ((front + back) / 2, (front_to + back_to) / 2)):
                for high, high_to in ((top, top_to), (foot, foot_to), ((top + foot) / 2, (top_to + foot_to) / 2)):
                    for out in (0.0, off):
                        spot = np.array([under + out, deep, high]) * across[side]
                        for axis, length in zip(axes, np.array([under_to - under, deep_to - deep, high_to - high]) * across[side]):
                            ask(spot, axis, length, "ear")
        for axis in axes:
            ask(np.array([0.5, 0.0, 0.0]) * across[side], axis, 0.0, "eye")
    return np.array(at), np.array(way), np.array(much), np.array(kept)


def within_reach(has, wanted):
    """What a face that measures `has` goes to if it is `wanted` elsewhere: that, or as far on the way there as a head holds (REACH)."""
    named, far = {}, {}
    for name, spot in wanted["named"].items():
        step = spot - has["named"][name]
        named[name] = has["named"][name] + step * min(1.0, REACH["named"] / max(float(np.linalg.norm(step)), 1e-9))
    for name, length in wanted["far"].items():
        far[name] = float(np.clip(length, has["far"][name] - REACH["far"], has["far"][name] + REACH["far"])) if np.isfinite(has["far"].get(name, np.nan)) else length
    return {**wanted, "named": named, "far": far}


class Rule:
    """A smooth rule of space through pushes: at each place of `at` (n x 3) it goes `much` along `way` (n x 3), as closely as `kept` says (0: exactly), and is free across
    it. Far from all of them it goes on as a plain stretch."""

    def __init__(self, at, way, much, kept):
        count = len(at)
        spread = -np.sqrt(((at[:, None] - at[None]) ** 2).sum(axis=2) + SOFT ** 2) * (way @ way.T)
        plain = np.column_stack([np.ones(count), at])
        plain = np.concatenate([way[:, axis:axis + 1] * plain for axis in range(3)], axis=1)
        system = np.block([[spread + np.diag(kept), plain], [plain.T, -1e-9 * np.eye(12)]])
        found = np.linalg.solve(system, np.concatenate([much, np.zeros(12)]))
        # The three pushes of a named place are one.
        self.at, which = np.unique(at, axis=0, return_inverse=True)
        self.push = np.zeros_like(self.at)
        np.add.at(self.push, which.ravel(), found[:count, None] * way)
        self.plain = found[count:].reshape(3, 4).T

    def __call__(self, places):
        """How far each of `places` (n x 3) goes."""
        steps = np.empty_like(places)
        for start in range(0, len(places), 4000):
            some = places[start:start + 4000]
            spread = -np.sqrt(np.maximum((some ** 2).sum(axis=1)[:, None] + (self.at ** 2).sum(axis=1)[None] - 2 * some @ self.at.T, 0) + SOFT ** 2)
            steps[start:start + 4000] = spread @ self.push + np.column_stack([np.ones(len(some)), some]) @ self.plain
        return steps


def to_measures(face, wanted, rounds=ROUNDS):
    """Takes a face (`Face`, which is changed) to the measures of another. Gives the rule for all that belongs to that head: `rule(places)` are the new places."""
    laid, wanted = [], within_reach(face.measures(), wanted)

    def rule(places, some=None):
        places = np.array(places, float)
        for step, low in laid if some is None else some:
            share = smooth((places[:, 2] - low + FADE[1]) / (FADE[1] - FADE[0]))
            goes = share > 0
            places[goes] += step(places[goes]) * share[goes, None]
        return places

    for share in rounds:
        at, way, much, kept = missing(face, wanted)
        laid.append((Rule(at, way, share * much, kept), min(wanted["named"]["foot of the chin"][2], face.named["foot of the chin"][2])))
        face.points = rule(face.points, laid[-1:])
        face.read()
    return rule


def as_one(points, near=1e-4):
    """The number of the place of each point (n): those that lie as near to each other as the two sides of a seam of the map do are at one place, whatever the last figure of their numbers."""
    place = np.arange(len(points))
    # Grids half a step beside each other, along each axis: what lies on the border between two cells of one of them is well inside a cell of another.
    cells = [np.unique(np.floor(points / (4 * near) + shift).astype(np.int64), axis=0, return_inverse=True)[1].ravel() for shift in np.array(np.meshgrid(*[(0.0, 0.5)] * 3)).reshape(3, -1).T]
    while True:
        before = place
        for cell in cells:
            least = np.full(cell.max() + 1, len(points))
            np.minimum.at(least, cell, place)
            place = least[cell]
        if (place == before).all():
            return np.unique(place, return_inverse=True)[1].ravel()


def holding(spots, corners):
    """Which triangle (`corners`: t x 3 x 3) each place on a skin (k x 3) lies in, and how much of each corner it is (k x 3)."""
    one, two = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normal = np.cross(one, two)
    size = np.maximum((normal ** 2).sum(axis=1), 1e-18)
    found, shares = [], []
    for spot in spots:
        off = spot - corners[:, 0]
        first, second = ((np.cross(*pair) * normal).sum(axis=1) / size for pair in ((off, two), (one, off)))
        much = np.clip(np.stack([1 - first - second, first, second], axis=1), 0, 1)
        much /= much.sum(axis=1, keepdims=True)
        found.append(int(((np.einsum("tc,tcx->tx", much, corners) - spot) ** 2).sum(axis=1).argmin()))
        shares.append(much[found[-1]])
    return np.array(found), np.array(shares)


def bending(points, faces, free):
    """How the slope of a skin changes at each point that is free to go or next to one, as a thin sheet's does: (which points those are, a matrix that tells it for steps of the `free`
    ones (their numbers; all others stay), and what it is as the skin lies, for each axis)."""
    count = len(points)
    pairs = np.sort(np.concatenate([faces[:, pair] for pair in ((0, 1), (1, 2), (2, 0))]), axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    far = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    here, there = np.concatenate([pairs, pairs[:, ::-1]]).T
    pull = np.tile(2 / np.maximum(far, 0.1 * np.median(far)), 2) / np.maximum(np.bincount(pairs.ravel(), minlength=count), 1)[here]
    number = np.full(count, -1)
    number[free] = np.arange(len(free))
    rows, row = np.unique(here[(number[here] >= 0) | (number[there] >= 0)]), np.full(count, -1)
    row[rows] = np.arange(len(rows))
    slope = np.zeros((len(rows), len(free)))
    for end, sign in ((there, 1.0), (here, -1.0)):
        mine = number[end] >= 0
        np.add.at(slope, (row[here[mine]], number[end[mine]]), sign * pull[mine])
    lies = np.stack([np.bincount(here, pull * (points[there, axis] - points[here, axis]), count) for axis in range(3)], axis=1)
    return rows, slope, lies[rows]


def on_the_nose(face, skin):
    """Which points of a skin give way for the small forms of the nose."""
    foot, under, edge, bridge = (face.named[name] for name in ("foot of the wing", "under the nose", "edge of the upper lip", "bridge of the nose"))
    piece = (np.abs(skin[:, 0]) < foot[0] + FINE_PIECE[0]) & (skin[:, 1] < under[1] + FINE_PIECE[1]) & (skin[:, 2] > edge[2] + FINE_PIECE[2]) & (skin[:, 2] < bridge[2] + FINE_PIECE[3])
    return piece & ((np.abs(skin[:, 0]) < FINE_EYES[0]) | (skin[:, 2] < bridge[2] - FINE_EYES[1]))


def about_the_mouth(face, skin):
    """And for those of the mouth."""
    corner, under, fold = (face.named[name] for name in ("corner of the mouth", "under the nose", "fold under the lip"))
    aside, back, over, below = FINE_MOUTH
    return (np.abs(skin[:, 0]) < corner[0] + aside) & (skin[:, 1] < corner[1] + back) & (skin[:, 2] < under[2] - over) & (skin[:, 2] > fold[2] - below)


def lips_touch(face, skin, faces, place):
    """What of the lips lies on each other, or nearly so. `skin`, `faces`: the points and triangles with what lies at one place as one, `place`: which of them each point of the face is.
    Gives the numbers of those points of either lip, of the corners of the triangle of the other one each lies on, how much of each corner that is, and the triangles of both lips."""
    shares, heights, depths = meeting(face)
    share = np.abs(face.points[:, 0]) / face.named["corner of the mouth"][0]
    over, behind = face.points[:, 2] - np.interp(share, shares, heights), face.points[:, 1] - np.interp(share, shares, depths)
    first = np.unique(place, return_index=True)[1]
    lip, near = lip_of(face, over, behind, share, *skin_edges(face))[first], (np.abs(over) < TOUCHING[0])[first] & (share < 1)[first]
    lips, found = [faces[(lip[faces] == side).all(axis=1)] for side in (1, -1)], []
    for side, other in zip((1, -1), lips[::-1]):
        mine = np.flatnonzero((lip == side) & near)
        if len(mine) and len(other):
            triangle, much = holding(skin[mine], skin[other])
            on = np.linalg.norm(np.einsum("pc,pcx->px", much, skin[other[triangle]]) - skin[mine], axis=1) < TOUCHING[1]
            found.append((mine[on], other[triangle[on]], much[on]))
    return *(np.concatenate(some) for some in (zip(*found) if found else (np.zeros(0, int), np.zeros((0, 3), int), np.zeros((0, 3))))), lips


def lined_by(skin, lips, line):
    """What of each lip lies behind its own front as one looks at it: the numbers of those points, the corners of the triangle that is before each, how much of each corner, and how far each is
    to go back for the lip to be LIP_THICK. `lips`: the triangles of the upper and of the lower one, `line`: how high it is where they meet, for places so far aside."""
    found = []
    for side, some in zip((1, -1), lips):
        lying = np.unique(some)
        front = from_the_front(skin, some, skin[lying, 0], skin[lying, 2])
        thick, off = skin[lying, 1] - front, side * (skin[lying, 2] - line(skin[lying, 0]))
        inner = (thick > BEHIND_LIP[0]) & (thick < BEHIND_LIP[1])
        lying, thick, off = lying[inner], thick[inner], off[inner]
        triangle, shares = holding(np.stack([skin[lying, 0], front[inner], skin[lying, 2]], axis=1), skin[some])
        found.append((lying, some[triangle], shares, np.maximum(LIP_THICK[0] - thick, 0) * smooth((off - LIP_THICK[1]) / (LIP_THICK[2] - LIP_THICK[1]))))
    return [np.concatenate(part) for part in zip(*found)]


def from_the_front(points, faces, aside, up):
    """How far back the first skin is that one meets straight from the front at each place (`aside`, `up`), far off where there is none: as `met`, for many places on few triangles."""
    corner, one, two = points[faces[:, 0]], points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    size = one[:, 0] * two[:, 2] - one[:, 2] * two[:, 0]
    some = np.abs(size) > 1e-12
    corner, one, two, size = corner[some], one[some], two[some], size[some]
    x, z = aside[:, None] - corner[:, 0], up[:, None] - corner[:, 2]
    first, second = (x * two[:, 2] - z * two[:, 0]) / size, (z * one[:, 0] - x * one[:, 2]) / size
    inside = (first > -1e-6) & (second > -1e-6) & (first + second < 1 + 1e-6)
    return np.where(inside, corner[:, 1] + first * one[:, 1] + second * two[:, 1], 9.0).min(axis=1, initial=9.0)


def seen_between(skin, lips, spots, high, reach=RIM_SEEN[0]):
    """The lower end of the upper lip as one sees it from the front, at places so far aside (`spots`): the lowest of it that nothing of the lower one stands before (k x 3, nan where that is
    not told). Not the first on the way down where something does: the top of a thin lower lip may come through the upper one. `lips`: the triangles of the upper and of the lower one,
    `high`: about where it is looked for, so far over and under that."""
    down = np.arange(reach, -reach, -RIM_SEEN[1])
    over, under = (from_the_front(skin, some, np.repeat(spots, len(down)), (high[:, None] + down).ravel()).reshape(len(spots), -1) for some in lips)
    shown = over < under
    last = shown.shape[1] - 1 - np.argmax(shown[:, ::-1], axis=1)
    found = np.stack([spots, np.take_along_axis(over, np.maximum(last, 0)[:, None], axis=1)[:, 0], high + down[last]], axis=1)
    return np.where((~shown.any(axis=1) | shown[:, -1])[:, None], np.nan, found)


def meets_at(wanted):
    """How high the line where the lips meet is to be, for shares of the way from the middle to the corner: the smooth one through what is told of it."""
    powers = lambda share: np.stack([share ** power for power in LINE_POWERS], axis=-1)
    line = np.linalg.lstsq(powers(np.append(MEETS, 1.0)), np.append(wanted["meets"], wanted["named"]["corner of the mouth"][2]), rcond=None)[0]
    return lambda share: powers(share) @ line


# What has small forms: which skin gives way for them, which lines tell them, where the bend the skin has of itself is taken out, and whether there are lips to be kept together.
SMALL = {"nose": (on_the_nose, ("fine under", "fine tip", "fine wing", "fine side", "nose", "ridge of the nose"), FINE_EVEN, False),
         "mouth": (about_the_mouth, ("fine lip", "lip", "over the lip"), (), True)}


def fine(face, wanted, what="nose"):
    """Brings the small forms of the nose or the mouth (`SMALL`) to their measures: the lines that are for them alone, and what the softer rule has left of the other lines and places there.
    Gives how far each point goes (n x 3). Of all the ways the skin could go to them it takes the one that bends it least, so that no single point sticks out: a measure that could be met by a
    crease only is not met wholly, however often it is measured again."""
    start = face.points.copy()
    place = as_one(start)
    skin = start[np.unique(place, return_index=True)[1]]
    faces = place[face.faces]
    gives_way, told, evens, lips = SMALL[what]
    free = np.flatnonzero(gives_way(face, skin) & (np.bincount(faces.ravel(), minlength=len(skin)) > 0))
    number = np.full(len(skin), -1)
    number[free] = np.arange(len(free))
    rows, slope, lies = bending(skin, faces, free)
    stiff = slope.T @ slope
    stiff += 1e-9 * np.trace(stiff) / len(free) * np.eye(len(free))
    even = np.zeros((len(free), 3))
    if evens:
        about = np.max([much * smooth(1 - np.linalg.norm((skin[rows] - spot) / reach, axis=1)) for name, much, reach in evens for spot in face.at[name]], axis=0)
        even = -np.linalg.solve(stiff, slope.T @ (about[:, None] * lies))
    ties = np.zeros((0, len(free)))
    if lips:
        lying, on, parts, both = lips_touch(face, skin, faces, place)
        whole = (number[lying] >= 0) & (number[on] >= 0).all(axis=1)
        ties = np.eye(len(free))[number[lying[whole]]]
        np.add.at(ties, (np.arange(len(ties))[:, None], number[on[whole]]), -parts[whole])
        inner, before, parts, thicker = lined_by(skin, both, lambda aside: meets_at(wanted)(np.minimum(np.abs(aside) / wanted["named"]["corner of the mouth"][0], 1.0)))
        whole = (number[inner] >= 0) & (number[before] >= 0).all(axis=1)
        behind = np.eye(len(free))[number[inner[whole]]]
        np.add.at(behind, (np.arange(len(behind))[:, None], number[before[whole]]), -parts[whole])
        thicker = thicker[whole]
        aside = np.multiply([-share for share in RIM[:0:-1]] + list(RIM), wanted["named"]["corner of the mouth"][0])
        high = meets_at(wanted)(np.abs(aside) / wanted["named"]["corner of the mouth"][0])
    near, begin_at, step = faces[np.isin(faces, free).any(axis=1)], skin[free], np.zeros((len(free), 3))
    for _ in range(FINE_ROUNDS):
        rows, way, much, kept = [], [], [], []

        def ask(numbers, shares, direction, length, closely):
            # A place at the border, of which a small share only can move, would have to move a great way for it.
            if (number[numbers] >= 0).all():
                rows.append(np.bincount(number[numbers], shares, len(free))), way.append(direction), much.append(length), kept.append(closely)

        for name, sides in face.places.items():
            # Between lips with a groove that place lies at its foot, and would come out of it again. How high it is there the line tells.
            if name not in wanted["named"] or (lips and name == "where the lips meet"):
                continue
            for side, (numbers, shares) in enumerate(sides):
                for axis, length in zip(np.eye(3), wanted["named"][name] * ((1, 1, 1), (-1, 1, 1))[side] - face.at[name][side]):
                    ask(place[numbers], shares, axis, length, FINE_KEPT[1])
        spots, ways, lengths = [], [], []
        for index, (name, begin, toward, *_) in enumerate(face.lines):
            if not name.startswith(told):
                continue
            # Only a line in the middle of the face is one for both sides.
            for side in (0, 1) if max(abs(begin[0]), abs(toward[0])) > 1e-9 else (0,):
                length, want = face.far[side, index], wanted["far"].get(name, np.nan)
                if np.isfinite(length) and np.isfinite(want):
                    spots.append(face.starts[side, index] + length * face.ways[side, index]), ways.append(face.ways[side, index]), lengths.append(want - length)
        # The skin is taken there upright to itself: where a line meets it aslant a small step of that kind is a long way along the line.
        normals = upright(skin, near)
        for triangle, shares, along, length in zip(*holding(spots, skin[near]), ways, lengths):
            direction = shares @ normals[near[triangle]]
            direction /= max(np.linalg.norm(direction), 1e-9)
            if abs(length * (direction @ along)) < WING_OFF:
                ask(near[triangle], shares, direction, length * (direction @ along), FINE_KEPT[2 if along[2] else 0])
        if lips:
            rim = seen_between(skin, both, aside, high)
            seen = np.isfinite(rim).all(axis=1)
            for triangle, shares, length in zip(*holding(rim[seen], skin[both[0]]), (high - rim[:, 2])[seen]):
                ask(both[0][triangle], shares, np.array([0.0, 0.0, 1.0]), length, RIM_KEPT)
            for tie, more in zip(behind, thicker):
                rows.append(tie), way.append(np.array([0.0, 1.0, 0.0])), much.append(more - float(tie @ step[:, 1])), kept.append(THICK_KEPT)
        for tie in ties:
            for axis in np.eye(3):
                rows.append(tie), way.append(axis), much.append(-float(tie @ step @ axis)), kept.append(TOUCH_KEPT)
        # What is asked is the whole way from where the skin was at first, not one step more: so the bend is that of the whole way too.
        rows, way = np.array(rows), np.array(way)
        much = np.clip(much, -FINE_MOST, FINE_MOST) + ((rows @ (step - even)) * way).sum(axis=1)
        gives = np.linalg.solve(stiff, rows.T)
        held = (rows @ gives) * (way @ way.T)
        step = even + gives @ (np.linalg.solve(held + np.diag(np.array(kept) * np.diag(held)), much)[:, None] * way)
        skin = skin.copy()
        skin[free] = begin_at + step
        face.points = skin[place]
        face.read()
    return face.points - start


def over_the_lip(face):
    """How much each point is evened out (0..1) between the nose and the upper lip, and how much on the lips."""
    bump = lambda middle, reach: smooth(1 - np.linalg.norm((face.points - middle) / reach, axis=1))
    foot, edge, meet = (face.named[name] for name in ("under the nose", "edge of the upper lip", "where the lips meet"))
    aside, back, tall = OVER_LIP
    corner = face.named["corner of the mouth"]
    beside = np.max([bump((corner + BESIDE_LIPS) * (side, 1, 1), np.array(BESIDE_REACH)) for side in (1, -1)], axis=0)
    beside *= smooth((np.abs(face.points[:, 0]) / corner[0] - BESIDE_FROM[0]) / (BESIDE_FROM[1] - BESIDE_FROM[0]))
    return np.maximum(beside, bump((foot + edge) / 2, np.array([aside, back, tall * (foot[2] - edge[2])]))), bump(meet, np.array(LIPS_SOFT))


def meeting(face):
    """How high the line is where the lips meet, and how far back the skin beside it, at shares of the way from the middle to the corner: (shares, heights, depths). It is the lower end of
    the upper lip as one sees it from the front. For a head whose lips cannot be told apart it is where the skin lies deepest between what is a little over it and a little under it; that
    alone will not do, for lips that are made of flat pieces have a second hollow, on the inner side of the upper one, and a groove that is laid there leaves a strip of it over the lower."""
    corner, middle = face.named["corner of the mouth"], face.named["where the lips meet"]
    shares, off, wide = np.linspace(0, 0.94, 12), np.arange(-0.095, 0.0951, 0.005), 8
    levels = middle[2] + (corner[2] - middle[2]) * shares[:, None] ** 2 + off
    starts = np.stack([np.broadcast_to(shares[:, None] * corner[0], levels.shape), np.full(levels.shape, -3.0), levels], axis=-1).reshape(-1, 3)
    way, outside = np.tile([0.0, 1.0, 0.0], (len(starts), 1)), np.ones(len(starts), bool)
    corners = face.points[face.faces]
    faces = face.faces[(corners[:, :, 1].min(axis=1) < corner[1] + 0.3) & (np.abs(corners[:, :, 2] - middle[2]) < 0.4).any(axis=1) & (np.abs(corners[:, :, 0]) < corner[0] + 0.2).any(axis=1)]
    deep = np.mean([met(face.points, faces, starts * (side, 1, 1), way, outside) for side in (1, -1)], axis=0).reshape(levels.shape) - 3.0
    beside = (deep[:, :-2 * wide] + deep[:, 2 * wide:]) / 2
    row = np.arange(len(shares))
    spot = np.nan_to_num(deep[:, wide:-wide] - beside, nan=-1).argmax(axis=1)
    found = levels[row, spot + wide]
    # A smooth line through them that ends in the corner.
    weight, along = np.concatenate([np.ones(len(shares)), [5.0]]), np.append(shares, 1.0)
    powers = lambda share: np.stack([share ** power for power in LINE_POWERS], axis=1)
    smoothly = lambda high: powers(shares) @ np.linalg.lstsq(powers(along) * weight[:, None], np.append(high, corner[2]) * weight, rcond=None)[0]
    line, depths, told = smoothly(found), beside[row, spot], getattr(face, "lips", None)
    if told is None:
        face.lips = told = lips_of(face, shares, line, depths)
    if min(map(len, told)):
        ends = np.array([seen_between(face.points, told, side * shares * corner[0], levels[:, len(off) // 2], off[-1])[:, 2] for side in (1, -1)])
        seen = np.isfinite(ends).any(axis=0)
        found[seen] = np.nansum(ends, axis=0)[seen] / np.isfinite(ends).sum(axis=0)[seen]
        line = smoothly(found)
        depths = beside[row, np.clip(np.abs(levels - line[:, None]).argmin(axis=1) - wide, 0, beside.shape[1] - 1)]
    return shares, line, depths


def lips_of(face, shares, heights, depths):
    """The triangles of the upper and of the lower lip, with the skin that lines each: two lists, of one length nothing where the lips are one skin. The rest is as `meeting` tells it."""
    share = np.abs(face.points[:, 0]) / face.named["corner of the mouth"][0]
    over, behind = face.points[:, 2] - np.interp(share, shares, heights), face.points[:, 1] - np.interp(share, shares, depths)
    lip = lip_of(face, over, behind, share, *skin_edges(face))
    return [face.faces[(lip[face.faces] == side).all(axis=1)] for side in (1, -1)]


def skin_edges(face):
    """Which points of a face lie at one place (the number of the place of each), and the edges between those places."""
    _, place = np.unique(face.points.round(5), axis=0, return_inverse=True)
    place = place.ravel()
    return place, place[np.concatenate([face.faces[:, [0, 1]], face.faces[:, [1, 2]], face.faces[:, [2, 0]]])]


def lip_of(face, over, behind, share, place, ends):
    """The lip each point belongs to: 1 the upper, -1 the lower one, 0 what is not near the mouth. It is the one whose front is nearer over the skin, for the skin of each lip runs on
    into the mouth, past the line where they meet, behind the other. `over` that line, `behind` the skin beside it, `share` of the way to the corner; `place`, `ends`: `skin_edges`."""
    some = (np.abs(over) < 0.25) & (behind < 0.5) & (behind > -0.2) & (share < 1.2)
    spots, count = np.zeros((place.max() + 1, 3)), place.max() + 1
    spots[place] = face.points
    near = np.zeros(count, bool)
    near[place[some]] = True
    ends = ends[near[ends].all(axis=1)]
    long, ways = np.linalg.norm(spots[ends[:, 0]] - spots[ends[:, 1]], axis=1), []
    for side in (1, -1):
        way = np.full(count, np.inf)
        way[place[some & (behind < 0.05) & (side * over > LIP_FRONT[0]) & (side * over < LIP_FRONT[1])]] = 0
        for _ in range(80):
            was = way.copy()
            np.minimum.at(way, ends[:, 0], was[ends[:, 1]] + long)
            np.minimum.at(way, ends[:, 1], was[ends[:, 0]] + long)
            if np.array_equal(was, way):
                break
        ways.append(way[place])
    return np.where(some, np.where(ways[0] < ways[1], 1, -1), 0)


def rows_evened(lip, over, behind, share, place, ends):
    """How far up each point goes for the first row of points of either lip beside the line where they meet to be as even as that line. In the meshes of the cast it goes up and down
    by a millimetre and more from one point to the next, which nobody sees while the lips lie flat; the groove made a torn edge of it. The rest is as for `lip_of`."""
    up, first = np.zeros(place.max() + 1), np.zeros(place.max() + 1, int)
    first[place] = np.arange(len(place))
    lip, over, behind, share = (some[first] for some in (lip, over, behind, share))
    one, other = np.concatenate([ends, ends[:, ::-1]]).T
    for side, reach in zip((1, -1), ROW_BESIDE):
        beside = np.zeros(len(up), bool)
        beside[one[(lip[one] == side) & (lip[other] == side) & (side * over[other] <= 0)]] = True
        row = np.flatnonzero(beside & (side * over > 0) & (side * over < reach) & (behind < 0.03) & (share < 0.97))
        if len(row) > 3:
            shape = np.stack([np.ones(len(row)), share[row] ** 2], axis=1)
            even = shape @ np.linalg.lstsq(shape, over[row], rcond=None)[0]
            up[row] = np.clip(even - over[row], -ROW_MOST, ROW_MOST) * np.clip((1 - share[row]) / 0.2, 0, 1)
    return up[place]


def across(face, lip, over, behind, share, place):
    """How far back each point of the lips goes, and of the skin between them and the nose, for them to be even across (ACROSS): the depth of a sheet through its neighbours, which bends
    to the side and over the roll of the lip, less its own. The rest is as for `lip_of`."""
    count = place.max() + 1
    first = np.zeros(count, int)
    first[place] = np.arange(len(place))
    lip, over, deep, share, points = lip[first], over[first], behind[first], share[first], face.points[first]
    # Whether skin looks to the front is asked without what it looks to the side, for the flanks of a fold are what has to go.
    normals = upright(points, place[face.faces])
    looks = smooth((-normals[:, 1] / np.maximum(np.hypot(normals[:, 1], normals[:, 2]), 1e-9) - ACROSS_FRONT[0]) / (ACROSS_FRONT[1] - ACROSS_FRONT[0]))
    nose, edge, back = face.named["under the nose"][2], face.named["edge of the lower lip"][2], np.zeros(count)
    # Only what is seen from the front takes part: right behind it runs the skin that lines the lip.
    faces = place[face.faces]
    faces = faces[(lip[faces] != 0).any(axis=1)]
    seen = (lip != 0) & (looks > 0) & (points[:, 2] < nose + 0.01) & (points[:, 2] > edge - 0.12)
    asked = np.flatnonzero(seen)
    first_met = met(points, faces, points[asked] * (1, 0, 1) - (0, 3, 0), np.tile([0.0, 1.0, 0.0], (len(asked), 1)), np.ones(len(asked), bool)) - 3
    seen[asked] = points[asked, 1] - np.nan_to_num(first_met, nan=-9) < ACROSS_SEEN
    for side in (1, -1):
        some = np.flatnonzero((lip == side) & (side * over > 0) & seen)
        if len(some) < 12:
            continue
        aside, up = ((axis[some][:, None] - axis[some][None]).T / wide for axis, wide in zip((points[:, 0], over), ACROSS))
        weight = np.exp(-(aside ** 2 + up ** 2) / 2) * looks[some]
        shape = np.stack([np.ones_like(aside), aside, aside ** 2, up, up ** 2], axis=2)
        square = np.einsum("pq,pqa,pqb->pab", weight, shape, shape) + 1e-4 * np.eye(5)
        sheet = np.linalg.solve(square, np.einsum("pq,pqa,q->pa", weight, shape, deep[some])[:, :, None])[:, 0, 0]
        ends = smooth((ACROSS_ENDS[1] - share[some]) / (ACROSS_ENDS[1] - ACROSS_ENDS[0]))
        ends = ends * smooth((nose - ACROSS_NOSE[0] - points[some, 2]) / (ACROSS_NOSE[1] - ACROSS_NOSE[0])) * smooth((points[some, 2] - edge + ACROSS_UNDER[1]) / (ACROSS_UNDER[1] - ACROSS_UNDER[0]))
        form = np.exp(-((aside * ACROSS[0] / ACROSS_FORM) ** 2 + up ** 2) / 2) * looks[some]
        off = sheet - deep[some]
        back[some] = ends * looks[some] * np.clip(off - form @ off / form.sum(axis=1), -ACROSS_MOST, ACROSS_MOST)
    return back[place]


def rolled(points, faces, lip, over, behind, share, place):
    """How far each point of the upper lip goes back and up (n x 3) for its roll to be even across (ROLL_AXIS). `over`, `behind`: how far over and behind the line where the lips meet the
    points are. The rest is as for `lip_of`."""
    count = place.max() + 1
    first = np.zeros(count, int)
    first[place] = np.arange(len(place))
    points, lip, over, share, step = points[first], lip[first], over[first], share[first], np.zeros((count, 3))
    high, deep = over - ROLL_AXIS[0], behind[first] - ROLL_AXIS[1]
    far, turn = np.hypot(high, deep), np.degrees(np.arctan2(-high, -deep))
    some = np.flatnonzero((lip == 1) & (far < 0.17) & (share < 1.15) & (turn > ROLL_TURNS[0] - 10) & (turn < ROLL_TURNS[3] + 10))
    if len(some) < 12:
        return step[place]
    out = np.stack([np.zeros(len(some)), deep[some], high[some]], axis=1) / np.maximum(far[some], 1e-6)[:, None]
    faces = place[faces]
    faces = faces[(lip[faces] == 1).all(axis=1)]
    start = points[some] + out * (0.4 - far[some])[:, None]
    under = np.nan_to_num(0.4 - met(points, faces, start, -out, np.ones(len(some), bool)), nan=0) - far[some]
    skin, lining = some[under < ROLL_SEEN], some[under >= ROLL_SEEN]

    def about(spots, wide):
        aside, round_it = (points[skin, 0][None] - points[spots, 0][:, None]) / wide[0], np.radians(turn[skin][None] - turn[spots][:, None]) / wide[1]
        return np.exp(-(aside ** 2 + round_it ** 2) / 2), np.stack([np.ones_like(aside), aside, aside ** 2, round_it, round_it ** 2], axis=2)
    weight, shape = about(skin, ROLL_WIDE)
    square = np.einsum("pq,pqa,pqb->pab", weight, shape, shape) + 1e-4 * np.eye(5)
    sheet = np.linalg.solve(square, np.einsum("pq,pqa,q->pa", weight, shape, far[skin])[:, :, None])[:, 0, 0]
    start, whole, still, end = ROLL_TURNS
    ends = smooth((turn[skin] - start) / (whole - start)) * smooth((end - turn[skin]) / (end - still)) * smooth((1.05 - share[skin]) / 0.15)
    ends = ends * smooth((over[skin] - ROLL_FROM[0]) / (ROLL_FROM[1] - ROLL_FROM[0]))
    off, form = sheet - far[skin], about(skin, ROLL_FORM)[0]
    goes = np.zeros(count)
    goes[skin] = np.clip(off - form @ off / form.sum(axis=1), -ROLL_MOST, ROLL_MOST) * ends
    near = about(lining, (0.012, 0.08))[0] + 1e-12
    goes[lining] = near @ goes[skin] / near.sum(axis=1) * smooth((ROLL_BEHIND[0] - under[under >= ROLL_SEEN]) / (ROLL_BEHIND[0] - ROLL_BEHIND[1]))
    step[some, 1:] = goes[some][:, None] * out[:, 1:]
    return step[place]


def groove(face):
    """How far each point of a head goes (n x 3) for a groove between its lips: along the line where they meet and past it into the mouth back by the whole of it, less and less on the
    front of each lip; and up or down for the edge of each to be even. The lips are evened out across before (`across`), and the roll of the upper one after it (`rolled`). Points that touch
    go as one, so a mouth that is shut stays shut."""
    shares, heights, depths = meeting(face)
    share = np.abs(face.points[:, 0]) / face.named["corner of the mouth"][0]
    over, behind = face.points[:, 2] - np.interp(share, shares, heights), face.points[:, 1] - np.interp(share, shares, depths)
    skin = skin_edges(face)
    lip = lip_of(face, over, behind, share, *skin)
    even = across(face, lip, over, behind, share, skin[0])
    behind = behind + even
    up = rows_evened(lip, over, behind, share, *skin)
    reach = np.where(lip > 0, np.maximum(over + up, 0) / GROOVE_REACH[0], np.maximum(-over - up, 0) / GROOVE_REACH[1])
    back = GROOVE * np.interp(share, *np.transpose(GROOVE_LEFT)) * np.clip(1 - reach, 0, 1) ** 2 * smooth(1 - np.maximum(behind, 0) / GROOVE_BACK) * (lip != 0)
    step = np.stack([np.zeros_like(up), back + even, up], axis=1)
    return step + rolled(face.points + step, face.faces, lip, over + up, behind + back, share, skin[0])


def through(xs, ys, at):
    """A curve through those places, without a hill or a hollow between two of them."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    gap = np.diff(xs)
    slope = np.diff(ys) / gap
    same = slope[:-1] * slope[1:] > 0
    first, second = 2 * gap[1:] + gap[:-1], gap[1:] + 2 * gap[:-1]
    inner = np.where(same, (first + second) / (first / np.where(same, slope[:-1], 1) + second / np.where(same, slope[1:], 1)), 0.0)
    slopes, at = np.concatenate([slope[:1], inner, slope[-1:]]), np.clip(at, xs[0], xs[-1])
    spot = np.clip(np.searchsorted(xs, at, side="right") - 1, 0, len(gap) - 1)
    part, wide = (at - xs[spot]) / gap[spot], gap[spot]
    return (ys[spot] * (1 + 2 * part) + wide * slopes[spot] * part) * (1 - part) ** 2 + (ys[spot + 1] * (3 - 2 * part) - wide * slopes[spot + 1] * (1 - part)) * part ** 2


def round_about(table, headings):
    """The value at each heading (degrees) of what is told all the way round, from -180 on in even steps."""
    table = np.asarray(table, float)
    spot, part = np.divmod((headings + 180) * len(table) / 360, 1)
    before, first, second, after = (table[(spot.astype(int) + step) % len(table)] for step in (-1, 0, 1, 2))
    return first + part / 2 * (second - before + part * (2 * before - 5 * first + 4 * second - after + part * (3 * (first - second) + after - before)))


def drawn_ear(ear, spots, side, wanted):
    """Where the places of an ear go for it to be round and as large as `wanted` (`ear_of`). `ear` (n x 3): the ear and the skin next to it, on the left, `spots` (n x 2): where each
    lies on the map from the middle of the ear, how far back and how far up, `side`: how far out the side of the head is under places (back and up)."""
    heading, far = np.degrees(np.arctan2(spots[:, 1], spots[:, 0])), np.hypot(*spots.T)
    rim, meets, free = (round_about(table, heading) for table in (EAR_RIM, EAR_MEETS, EAR_FREE))
    free = np.clip(free, 0, 1)
    top, foot, front, back = wanted[:4]
    size, middle = np.array([back - front, top - foot]), np.array([back + front, top + foot]) / 2
    # Its outline from the side, and how high the rim stands over the head there.
    along, over = np.cos(np.radians(heading)), np.sin(np.radians(heading))
    lean = np.where(over > 0, *EAR_LEAN) * np.abs(over) ** 1.5
    outline = np.column_stack([along / 2 - lean, over / 2]) * size
    high = np.interp((over + 1) / 2, EAR_LEVELS, wanted[6:]) * free
    # Up to the rim it is the section, behind it the way back to the head. Where there is no rim it goes on outwards, on the cheek.
    inside, part, behind = far < rim, far / rim, np.clip((far - rim) / (meets - rim), 0, 1)
    way, share, plain, lobe = np.transpose(EAR_SECTION)
    low = np.exp(-((heading - EAR_LOBE[0]) / EAR_LOBE[1]) ** 2)
    down, back_in, left = np.transpose(EAR_BEHIND)
    out = np.where(inside, through(way, share, part), 1 + (through(down, back_in, behind) - 1) * free + (1 - free) * 0.35 * behind)
    height = high * np.where(inside, through(way, plain, part) * (1 - low) + through(way, lobe, part) * low, through(down, left, behind) * (plain[-1] * (1 - low) + lobe[-1] * low))
    hollow = np.array(EAR_HOLLOW) * size
    places = hollow + (outline - hollow) * out[:, None]
    where, large, tall = EAR_HILL
    height += tall * np.interp(0.45, EAR_LEVELS, wanted[6:]) * np.exp(-(((places / size - where) / large) ** 2).sum(axis=1))
    places += middle
    # From where it meets the head it goes on to the skin that stays.
    past, edge = far > meets, (far > 1.8) & (far < 2.4)
    turn = (heading[past, None] - heading[edge][None] + 180) % 360 - 180
    near = np.exp(-(turn / 9) ** 2 - ((far[edge] - 2) / 0.15) ** 2) + 1e-30
    stays, gone = near @ ear[edge, 1:] / near.sum(axis=1)[:, None], np.clip((far - meets) / (2 - meets), 0, 1)[past, None]
    places[past] += (stays - places[past]) * gone
    new = np.column_stack([np.where(past, 0, height) + side(places), places])
    start, end = EAR_PASSES
    return ear + (new - ear) * smooth((end - far) / (end - start))[:, None]


def on_the_ear(count, place, corners, number):
    """Where each of `count` places lies on the map from the middle of an ear (`number`: 0 the left one, 1 the right one): how far back and how far up, in reaches of an ear. `corners`
    (m x 2) are the corners of the faces on the map and `place` (m) whose they are; of those of one place the nearest counts."""
    import toon_body

    away = (corners - np.array(toon_body.EARS[number])) / toon_body.EAR_REACH
    order = np.argsort(-np.hypot(*away.T), kind="stable")
    nearest = np.zeros(count, int)
    nearest[place[order]] = order
    return np.column_stack([away[nearest, 1] * (1 - 2 * number), -away[nearest, 0]])


def new_ears(points, spots, wanted):
    """How far each place of a head goes (n x 3, eye distances) for both ears to be as `wanted`. `points`: from the middle between the eyes, `spots`: `on_the_ear` for each side. And how
    many ears it has: a side without one stays."""
    import toon_body

    step, count = np.zeros_like(points), 0
    for spot in spots:
        far = np.hypot(*spot.T)
        core, mine = far < 1.25, np.flatnonzero(far < 2.45)
        if core.sum() < 40:
            continue
        sign = np.sign(np.median(points[core, 0]))
        local = points * (sign, 1, 1)
        ring = (far > toon_body.EAR_ENDS) & (far < toon_body.EAR_HEAD) & (local[:, 0] > 0.3)
        if ring.sum() < 20 or np.median(local[core, 0]) < 0.6:
            continue
        side = toon_body.laid_over(local[ring, 1:], local[ring, 0])
        step[mine] = (drawn_ear(local[mine], spot[mine], side, wanted) - local[mine]) * (sign, 1, 1)
        count += 1
    return step, count


def nostrils_on(points, spots):
    """The two nostrils of a head by where its points lie on the map (`spots`): for each its side (1: the left one), how far off its middle all points are there, to the tip and to the
    wing, the rim being 1; which points are its own, how far out each of these is, where the skin round it stays as it is, and in which direction round the rim it lies."""
    on_map, on_rim, ends = zip(*NOSTRIL_ROUND)
    first = 1.0 if points[np.hypot(*(spots - NOSTRILS[0]).T) < NOSTRIL_RIM, 0].mean() > 0 else -1.0
    for middle, sign in zip(NOSTRILS, (first, -first)):
        off = (spots - middle) * (-1, 1 if middle[1] > PLACES["tip of the nose"][0][0][1] else -1) / NOSTRIL_RIM
        far, turn = np.hypot(*off.T), np.degrees(np.arctan2(off[:, 1], off[:, 0]))
        turn = np.where(turn < on_map[0], turn + 360, turn)
        end = np.interp(turn, on_map, ends) / NOSTRIL_RIM
        mine = np.flatnonzero(far < end)
        yield sign, off, mine, far[mine], end[mine], np.radians(np.interp(turn[mine], on_map, on_rim))


def new_nostrils(points, spots, named):
    """How far each point of a head goes for its nostrils to lie where NOSTRIL_AT and the rest say, flat and closed as yet: `points` in eye distances, `spots` where they lie on the map,
    `named` the places of the face. The rim lies on the skin under the nose as it is, and round it the skin gives way."""
    step = np.zeros_like(points)
    foot, under, tip = (named[name] for name in ("foot of the wing", "under the nose", "tip of the nose"))
    wide, long = float(foot[0]), float(under[1] - tip[1])
    for sign, off, mine, part, end, turn in nostrils_on(points, spots):
        round_, inner = mine[(part > 1.2) & (part < 1.75)], mine[part < 1.5]
        plane = np.linalg.lstsq(np.column_stack([np.ones(len(round_)), points[round_, :2]]), points[round_, 2], rcond=None)[0]
        was = np.linalg.lstsq(np.column_stack([np.ones(len(inner)), off[inner]]), points[inner], rcond=None)[0]
        now = was[0] + off[mine] / np.maximum(part, 1e-9)[:, None] @ was[1:]
        front, out = (np.array(way) / np.hypot(1.0, NOSTRIL_LEAN) for way in ((-sign * NOSTRIL_LEAN, -1.0), (sign, -NOSTRIL_LEAN)))
        spot = np.array([sign * NOSTRIL_AT[0] * wide, under[1] - NOSTRIL_AT[1] * long])
        rim = np.cos(turn)[:, None] * NOSTRIL_SIZE[1] * long * front + np.sin(turn)[:, None] * NOSTRIL_SIZE[0] * wide * out
        level = lambda places: np.column_stack([places, np.column_stack([np.ones(len(places)), places]) @ plane])
        # At its rim it goes on as the skin about it lies, which is not quite a plane.
        rest = (points[mine] - was[0] - off[mine] @ was[1:]) * smooth((part - 0.7) / 0.3)[:, None]
        flat = level(spot + rim * np.interp(part, *zip(*NOSTRIL_WALL))[:, None]) + rest
        step[mine] = np.where(part[:, None] < 1, flat - points[mine], (level(spot + rim) - now) * smooth((end - part) / np.maximum(end - 1, 1e-9))[:, None])
    return step


def holes(points, spots, named):
    """How far each point goes for the nostrils, which lie flat, to be holes. They are opened last, when all that is under the nose has its form: walls that stand cannot be bent with
    it, and a rim that is laid on the finished skin does not hang down from it."""
    step, long = np.zeros_like(points), float(named["under the nose"][1] - named["tip of the nose"][1])
    for _, _, mine, part, _, _ in nostrils_on(points, spots):
        step[mine, 2] = smooth((1 - part) / (1 - NOSTRIL_ROOF)) * NOSTRIL_DEEP * long
    return step


def upright(points, faces):
    """The normal of the skin at each point (n x 3): the mean of the faces round it, each by the angle it has there."""
    total = np.zeros_like(points)
    for corner in range(3):
        one, two = (points[faces[:, (corner + step) % 3]] - points[faces[:, corner]] for step in (1, 2))
        across = np.cross(one, two)
        size = np.linalg.norm(across, axis=1)
        np.add.at(total, faces[:, corner], across * (np.arctan2(size, (one * two).sum(axis=1)) / np.maximum(size, 1e-15))[:, None])
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-15)


def halved(points, normals, ends):
    """Where the new points in the middle of edges lie (`ends`: m x 2 numbers of points) for the skin to go on as round as it stands at their ends."""
    first, second = (points[ends[:, side]] for side in (0, 1))
    way = second - first
    lift = sum(sign * (way * normals[ends[:, side]]).sum(axis=1, keepdims=True) * normals[ends[:, side]] for side, sign in ((0, 1), (1, -1)))
    return (first + second) / 2 - lift / 8


def sparing(rule):
    """The same rule for who asks it about the shape keys of a mesh one after the other: what lies where it lay in the first of them, as nearly all of a head does in a blink,
    is not worked out again."""
    known = {}

    def ask(places):
        if len(places) not in known:
            known[len(places)] = np.array(places), rule(places)
        first, found = known[len(places)]
        other = np.abs(places - first).max(axis=1) > 1e-7
        found = found.copy()
        if other.any():
            found[other] = rule(places[other])
        return found
    return ask


def left_over(face, wanted):
    """How far a face still is from those measures (eye distances): of the named places and of the lengths, the mean and the most, with its name."""
    named = {name: float(np.linalg.norm(spot - wanted["named"][name])) for name, spot in face.named.items() if name in wanted["named"]}
    has = face.measures()["far"]
    far = {name: abs(has[name] - length) for name, length in wanted["far"].items() if not np.isnan(length) and not np.isnan(has.get(name, np.nan))}
    return {"named": (np.mean(list(named.values())), max(named.values()), max(named, key=named.get)), "far": (np.mean(list(far.values())), max(far.values()), max(far, key=far.get))}


def row(measures):
    """The measures as one row of numbers, to lay faces beside each other."""
    return np.concatenate([np.concatenate([measures["named"][name] for name in sorted(measures["named"])]), [measures["far"][name] for name in sorted(measures["far"])], measures["edge"]])


def apart(rows):
    """How far each face is from each other one: the mean square way between their rows (n x n), over what all of them have."""
    rows = np.asarray(rows, float)
    rows = rows[:, ~np.isnan(rows).any(axis=0)]
    return np.sqrt(((rows[:, None] - rows[None]) ** 2).mean(axis=2))


# ---- in Blender

def table_of(which, person):
    """What a table of measures (`FACES`, `BODIES`) holds of somebody (`rio-ana`), or None where there is no such file or nobody of that name in it. It is loaded by hand: with an
    `import` every number changed in it would be another way to write the body step (`toon_pilot.written_so`), and the bodies of all others would be made again."""
    try:
        return getattr(importlib.import_module("toon_shape_rio"), which, {}).get(person)
    except ImportError:
        return None


def wanted_of(person):
    """The measures of the face of somebody, or None."""
    told = table_of("FACES", person)
    return told and {"named": {name: np.array(spot, float) for name, spot in told["named"].items()}, "far": dict(told["far"]), "meets": np.array(told["meets"], float), "edge": np.array(told["edge"], float),
                     "ear": None if told["ear"] is None else np.array(told["ear"], float), "fold": told.get("fold")}


def head_of(scene):
    """The head of a character in Blender as a `Face`, and the ways from metres to eye distances and back."""
    import toon_body

    there, back = toon_body.frame(scene.marks())
    body, points = scene.body, there(scene.points(scene.body))
    triangles, corners = scene.triangles(body)
    uv, spots = np.empty(2 * len(body.data.loops)), np.full((len(points), 2), np.inf)
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    spots[triangles.ravel()] = uv.reshape(-1, 2)[corners.ravel()]
    places = places_on(triangles, uv.reshape(-1, 2)[corners])
    away = [np.linalg.norm(spots - middle, axis=1) / toon_body.EAR_REACH for middle in toon_body.EARS]
    ears = [(np.flatnonzero(far < 1.25), np.flatnonzero((far > toon_body.EAR_ENDS) & (far < toon_body.EAR_HEAD) & (np.abs(points[:, 0]) > 0.3))) for far in away]
    ears.sort(key=lambda ear: -points[ear[0], 0].mean())
    near = triangles[points[triangles][:, :, 2].min(axis=1) > -3.2]
    return Face(points, near[~(np.min(away, axis=0) < 1.27)[near].any(axis=1)], places, ears), there, back


def given(scene, wanted, rounds=ROUNDS):
    """Gives a character the face of those measures, all that belongs to the head with it but the globes of the eyes, about which it is laid."""
    face, there, back = head_of(scene)
    rule = sparing(to_measures(face, wanted, rounds))
    scene.warp(lambda points: back(rule(there(points))), [obj for obj in scene.meshes if obj is not scene.eyes])
    return face


def grooved(scene):
    """The groove between the lips (`groove`), the same step for every shape key."""
    face, unit = head_of(scene)[0], scene.marks().unit
    step = groove(face)
    scene.move(scene.body, unit * step)
    scene.say(f"a groove between the lips, {1000 * unit * step[:, 1].max():.1f} mm deep, their edges evened out by {1000 * unit * np.abs(step[:, 2]).max():.1f} mm at the most")


def finer(scene, wanted):
    """The small forms of the nose and the mouth (`fine`), the same step for every shape key."""
    for what in SMALL:
        face, unit = head_of(scene)[0], scene.marks().unit
        step = fine(face, wanted, what)
        scene.move(scene.body, unit * step)
        scene.say(f"the small forms of the {what}: up to {1000 * unit * np.linalg.norm(step, axis=1).max():.1f} mm")


def spots_of(body):
    """Where each point of a body lies on the map (n x 2), far off all of it for one that no face has."""
    corner, uv = np.empty(len(body.data.loops), np.int64), np.empty(2 * len(body.data.loops))
    body.data.loops.foreach_get("vertex_index", corner)
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    spots = np.full((len(body.data.vertices), 2), 9.0)
    spots[corner] = uv.reshape(-1, 2)
    return spots


def nostrils(scene):
    """The nostrils laid where they belong (`new_nostrils`), the same step for every shape key."""
    face = head_of(scene)[0]
    scene.move(scene.body, scene.marks().unit * new_nostrils(face.points, spots_of(scene.body), face.named))


def nostrils_opened(scene):
    """And opened (`holes`)."""
    face = head_of(scene)[0]
    scene.move(scene.body, scene.marks().unit * holes(face.points, spots_of(scene.body), face.named))


def ears(scene, wanted):
    """Both ears drawn anew by the measures of a person, with what hangs on them."""
    import toon_body

    body, (there, _) = scene.body, toon_body.frame(scene.marks())
    place, unit = scene.places(body), scene.marks().unit
    points = np.stack([np.bincount(place, column) for column in scene.points(body).T], axis=1) / np.bincount(place)[:, None]
    corner, uv = np.empty(len(body.data.loops), np.int64), np.empty(2 * len(body.data.loops))
    body.data.loops.foreach_get("vertex_index", corner)
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    step, count = new_ears(there(points), [on_the_ear(len(points), place[corner], uv.reshape(-1, 2), number) for number in (0, 1)], wanted)
    scene.move(body, unit * step[place])
    moved = np.abs(step).max(axis=1) > 0
    hung = toon_body.worn_on_ears(scene, points[moved], unit * step[moved], unit) if count else 0
    scene.say(f"{count} ears drawn anew, {1000 * unit * (wanted[0] - wanted[1]):.0f} mm high, {1000 * unit * wanted[5]:.0f} mm off the head; {hung} pieces worn on them went along")


def jaw_share(named, points):
    """How much each point is of the jaw (0..1, JAW_NEAR), of a head with these named places: nothing over the fold under the lip is, but on the cheeks, nor behind the corner of the jaw."""
    line = np.array(sorted((named[name][1], named[name][2]) for name in JAW_LINE))
    aside, behind, up = np.abs(points[:, 0]), points[:, 1], points[:, 2]
    along = np.interp(behind, line[:, 0], line[:, 1])
    over, under = JAW_NEAR
    beside, most = named["corner of the mouth"][0] + JAW_CHEEK[0], JAW_CHEEK[1]
    cheek = np.minimum(aside - beside, most - up) / JAW_FADE
    chin = 1 + np.minimum(along + over - up, named["fold under the lip"][2] - up) / JAW_FADE
    low, far = 1 + (up - along + under) / JAW_FADE, 1 + (line[-1, 0] - behind) / JAW_FADE
    return smooth(np.minimum(np.maximum(cheek, chin), np.minimum(low, far)))


def skull_share(scene, points=None):
    """How much each point of the body is of the skull (0..1, ROUND_FROM; `points`: in eye distances): nothing of the face, of an ear or of the inside of the mouth is."""
    over, behind, down = ROUND_FROM
    points = head_frame(scene) if points is None else points
    share = np.maximum(points[:, 2] - over, np.minimum(points[:, 1] - behind, points[:, 2] - down)) / ROUND_FADE
    return np.minimum(smooth(share), beside_the_ears(scene))


def head_frame(scene):
    """The points of the body in eye distances from between the eyes."""
    import toon_body

    return toon_body.frame(scene.marks())[0](scene.points(scene.body))


def beside_the_ears(scene):
    """How much each point of the body may take part where the skin is made finer (0..1): nothing of an ear or of the inside of the mouth does."""
    import toon_body

    body, count = scene.body, len(scene.body.data.vertices)
    mesh = body.data
    corner, uv = np.empty(len(mesh.loops), np.int64), np.empty(2 * len(mesh.loops))
    mesh.loops.foreach_get("vertex_index", corner)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    ear = np.min([np.hypot(*on_the_ear(count, corner, uv.reshape(-1, 2), number).T) for number in (0, 1)], axis=0)
    return np.where(toon_body.mouth_inside(scene), 0.0, smooth((ear - toon_body.EAR_ENDS) / ROUND_EAR))


def coarse(points, normals, ends, skull, jaw):
    """Which edges (`ends`: m x 2 numbers of points) are to be halved: the long ones of the skull, and those of the jaw that cut a corner off its round. `points` in eye distances, `skull` and
    `jaw`: how much each point is of them. Gives their numbers, and where the middle of each edge goes."""
    middle, way = points[ends].mean(axis=1), points[ends[:, 0]] - points[ends[:, 1]]
    round_ = halved(points, normals, ends)
    long, off = np.linalg.norm(way, axis=1) > ROUND_EDGE, np.linalg.norm(round_ - middle, axis=1) > JAW_OFF
    chosen = np.flatnonzero((skull[ends] > 0).all(axis=1) & long | (jaw[ends] > 0).all(axis=1) & off)
    # Where such a place begins the new points stay between the old ones: beside faces that stay flat they would stand out.
    share = np.maximum(skull, jaw)[ends[chosen]].mean(axis=1)[:, None]
    return chosen, middle[chosen] + share * (round_ - middle)[chosen]


def rounder(scene):
    """The skull and the jaw made finer (`coarse`), each new point as far out as the round of the skin has it there (`halved`), and the skull evened out. What the old cast has under its
    hair is coarse, and on a bald head the outline showed the corners. Map, weights and shape keys go along: a new point takes in every key the step it takes at rest."""
    import bmesh
    import parle_polish
    import toon_body
    from mathutils import Vector
    from mathutils.kdtree import KDTree

    body, (there, back) = scene.body, toon_body.frame(scene.marks())
    points, place, mesh = scene.points(body), scene.places(body), body.data
    normals = upright(np.stack([np.bincount(place, column) for column in points.T], axis=1) / np.bincount(place)[:, None], place[scene.triangles(body)[0]])[place]
    ends, local, inside = np.empty(2 * len(mesh.edges), np.int64), there(points), toon_body.mouth_inside(scene)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)
    skull = skull_share(scene, local)
    chosen, middles = coarse(local, normals, ends, skull, np.minimum(jaw_share(head_of(scene)[0].named, local), beside_the_ears(scene)))
    turn = np.linalg.inv(np.array(body.matrix_world)[:3, :3])
    step = (back(middles) - points[ends[chosen]].mean(axis=1)) @ turn.T
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    keys, count, split = bm.verts.layers.shape.values(), len(bm.verts), [bm.edges[number] for number in chosen.tolist()]
    # Which edge a new point halves is told by where it lies. The two edges on either side of a seam of the map lie at one place and take one step.
    born = KDTree(len(split))
    for number, edge in enumerate(split):
        born.insert((edge.verts[0].co + edge.verts[1].co) / 2, number)
    born.balance()
    bmesh.ops.subdivide_edges(bm, edges=split, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=[face for face in bm.faces if len(face.verts) > 3])
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    # Some faces come out cut along an old edge beside the new point in the middle of it: a sliver that stands on end once the point is moved, and shows as a speck. Those are cut from the
    # new point to the corner across.
    for pair in ends[chosen].tolist():
        old = bm.edges.get([bm.verts[number] for number in pair])
        if old is not None and len(old.link_faces) == 2:
            bmesh.utils.edge_rotate(old)
    for vertex in bm.verts[count:]:
        more = Vector(step[born.find(vertex.co)[1]])
        for key in keys:
            vertex[key] = vertex[key] + more
        vertex.co += more
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    # None of the new points is of the mouth.
    scene._mouth_inside = np.concatenate([inside, np.zeros(len(mesh.vertices) - len(inside), bool)])
    points = scene.points(body)
    even = scene.smoothed(body, points, skull_share(scene), ROUND_SOFT) - points
    scene.move(body, even)
    parle_polish.drop_custom_normals(body)
    parle_polish.seamless_normals(body)
    scene.say(f"skull and jaw made finer: {len(chosen)} edges halved, {int((skull[ends[chosen]] > 0).all(axis=1).sum())} of them on the skull, the new points up to {1000 * np.linalg.norm(step, axis=1).max(initial=0):.1f} mm out; evened out by {1000 * np.linalg.norm(even, axis=1).max():.1f} mm at the most")


def softened(scene):
    """The pad over the upper lip evened out, and the edges of the lips with less of an edge (`over_the_lip`)."""
    import toon_body

    body, points, inside = scene.body, scene.points(scene.body), toon_body.mouth_inside(scene)
    over, lips = (np.where(inside, 0.0, weight) for weight in over_the_lip(head_of(scene)[0]))
    soft = scene.smoothed(body, points, over, OVER_ROUNDS, keep_volume=False)
    scene.move(body, scene.smoothed(body, soft, lips, SOFT_ROUNDS) - points)


# How high over the edge of the upper lid its fold may lie (eye distances): the lid is laid anew hardly further up than that.
FOLD_MOST = 0.075


def eyes_of(scene, look):
    """The look of the eyes (`toon_eyes.look_of`) with the opening of who has a face by measures: where its corners are, how far it goes up and down, and how high over it the fold of the lid is."""
    wanted = wanted_of(getattr(scene, "person", scene.name))
    if wanted is None:
        return look
    spot = lambda name: wanted["named"][name]
    inner, outer = ((round(float(spot(name)[0] - 0.5), 4), round(float(spot(name)[2]), 4)) for name in ("inner corner of the eye", "outer corner of the eye"))
    more = {} if wanted["fold"] is None else {"fold": (min(wanted["fold"], FOLD_MOST), *look["fold"][1:])}
    return {**look, **more, "inner": inner, "outer": outer, "top": (float(spot("top of the eye")[2]), *look["top"][1:]), "foot": (float(spot("foot of the eye")[2]), *look["foot"][1:])}
