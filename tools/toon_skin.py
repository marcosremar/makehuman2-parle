"""
    License information: data/licenses/makehuman_license.txt

    The skin step of the pilot (`toon_pilot`): the whole skin of a finished character painted anew on its own map, as a cartoon is
    painted, and not a filter over the old photograph. What was wrong with the old map: yellow (a hue of 26 and 23 degrees on Lúcia and
    Carlos), one flat tone with the face as a patch of another, no form of its own, the hair painted over the top of the ears; and the
    fork's own paint (`parle_face.paint_face`) laid a blush that made Carlos look drunk.

    The tone is the person's own, moved in CIELAB, where lightness, strength and hue are apart, and by how light the skin is (`drawn_tone`): as light as it
    was, and most of the way from the grey and olive of the old maps to a clear, warm colour. On that one tone, the same from the scalp to the toes, four things are laid, each a
    share (0..1) of every point of the mesh, so a seam of the map cannot show: the shade of the hollows (`openness`: how much of the sky a point sees), a
    blush, a light on what stands out, and the lips. Everything on the face goes by its own marks (the eyes, the tip of the nose, the
    mouth, the chin) and by the edge of its lids, so it follows a face the steps before this one changed.

    What makes a person that person stays: a beard or a head of hair painted on the old map is drawn anew inside its own outline (`painted_hair`), and an
    old face has lines of age (`age_share`). The finished cast has none on its maps, nor any stubble (looked for on all 42, 2026-12-22): the lines are laid
    here, near where `parle_paint.age_lines` of the fork lays them. A beard, a flat grey mask with a cut edge on the old maps, is drawn in strokes the way it
    grows, in the colour of the hair the person will wear (`worn_hair`), and stands a little off the skin (`lifted`).

    The teeth are painted here too, and only painted: the first ones light, those behind them in the dark (`lit_teeth`).

    No pores, no relief: the normal map goes. It held no drawing, only the form of a denser mesh on the ears, the lids, the jaw and the nape, baked for the
    shape the character came in (with and without it a photograph differs by 0.7 of 255), and the steps before this one change that shape. Roughness gets
    a small map of its own (the lips, the nails and the tip of the nose a little less rough). The lips are told by their place in space
    (`parle_lips.lip_place`), not by the patch of the map where the fork put those of the women (`parle_lips.LIP_PATCH_PX`): of five of the twelve a part had
    stayed behind on the face, and Helena had squares of skin on her lower lip; those of a man, cut to it, ended in a step once the face had another shape.
    The faces round the mouth, whole, get room of their own on the map (`mouth_room`), four times finer, for where they lay a lip is five texels tall. What a
    shut mouth hides of the lips gets a patch beside it (`mouth_pocket`) and is painted like the lining of the mouth, a dark red: it is seen when it opens.

    The first half has no bpy: `tests/test_toon_skin.py` tries it on made-up heads.
"""
from types import SimpleNamespace

import numpy as np

import parle_lips
import parle_mouth
import toon_hair

# Where a drawn skin lies by how light it is: lightness, angle and strength in CIELAB. The old maps are grey and olive (half of the cast has an angle of 60
# and more, some a strength under 30): kept so, people looked lifeless beside drawn ones. A person goes most of the way to this line and keeps the rest of
# what is their own. The same rosy tone for everybody was good on Lúcia, but the lightest, Dona Rosa and Tião, had the pink of a doll: over lightness 79 the
# line turns back to the paler yellow a very light skin has of its own. A brown one is held at 47.5 and 37, for in the light of the game, ten points darker and
# as strong, Carlos was orange at more. A fair man is drawn less rosy than a woman: as pink, he looked burnt.
DRAWN = {"female": ((35.0, 48.0, 32.0), (55.0, 48.0, 33.0), (60.0, 43.5, 37.0), (79.0, 43.5, 37.0), (82.0, 49.5, 31.0)),
         "male": ((35.0, 48.0, 32.0), (55.0, 48.0, 33.0), (60.0, 47.5, 37.0), (79.0, 47.5, 37.0), (82.0, 49.5, 31.0))}
OWN_HUE, OWN_STRENGTH = 0.2, 0.3
# How dark somebody is, is not the style's to change: the forehead, the flat of the cheek and the front of the neck stay within KEPT points of the lightness
# they had on the old map. Where the first two are: across, and up by the marks of the face (as in FACE), from and to. The neck: so far to the side and so far
# under the chin (eye distances).
KEPT, FOREHEAD_AT, CHEEK_AT, NECK_AT = 2.0, ((0.0, 0.32), (0.42, 0.80)), ((0.54, 0.82), (-1.37, -0.73)), (0.5, 0.9)
ROUGH = 0.67
SIZE, ROUGH_SIZE = 1024, 256

# What a whole share of each thing does to the tone: lightness, strength of the colour, angle of the colour (CIELAB; a smaller angle is
# redder). Lightness goes by the share of the person's own, so a dark skin is not blackened, and the strength by the person's own too.
SHADE = (-13.0, 3.0, -7.0)
DEEP = (-30.0, 0.0, -12.0)
BLUSH = (-6.5, 13.0, -13.0)
GLOW = (4.0, -1.5, 2.5)
PALE = (5.0, -5.0, -4.0)

# Where the blush, the shade and the light sit: (middle, reach, how much on a woman, on a man), each across (to the side; both sides get it), back (the front
# is less than 0) and up. Across and back are eye distances from the middle between the eyes. Up goes by the marks of the face itself (`by_marks`), for the
# chin of one is where the lip of another is: 0 the eyes, -1 the tip of the nose, -2 the mouth, -3 the chin, and over the eyes eye distances again.
FACE = {
    "blush": (("apple of the cheek", (0.67, -0.20, -0.93), (0.41, 0.60, 0.46), 0.18, 0.20), ("cheek, towards the ear", (0.92, 0.30, -0.70), (0.36, 0.60, 0.40), 0.08, 0.10),
              ("chin", (0.0, -0.36, -2.85), (0.22, 0.30, 0.28), 0.05, 0.0)),
    "shade": (("side of the cheek", (0.90, 0.30, -1.63), (0.33, 0.75, 0.95), 0.30, 0.30), ("temple", (1.0, 0.35, 0.22), (0.26, 0.60, 0.41), 0.20, 0.28),
              ("side of the nose", (0.22, -0.34, -0.42), (0.10, 0.22, 0.47), 0.20, 0.14), ("under the lip", (0.0, -0.40, -2.36), (0.20, 0.25, 0.13), 0.15, 0.16)),
    "glow": (("forehead", (0.0, -0.20, 0.75), (0.64, 0.60, 0.35), 0.55, 0.45), ("bridge of the nose", (0.0, -0.45, -0.30), (0.08, 0.30, 0.47), 0.55, 0.50),
             ("cheekbone", (0.62, -0.30, -0.44), (0.25, 0.40, 0.18), 0.40, 0.40), ("over the lip", (0.0, -0.45, -1.45), (0.16, 0.30, 0.12), 0.25, 0.0),
             ("chin", (0.0, -0.36, -2.72), (0.19, 0.30, 0.24), 0.35, 0.35))}
# The neck was darker than the face on every old map, by four points on the women and two on the men: a soft shade under the chin, gone on the chest. Its middle
# (across, back, and up from the chin, in eye distances), its reach, how much.
NECK = ((0.0, 0.55, -0.60), (1.00, 1.40, 0.62), {"female": 0.32, "male": 0.20})
# Under the chin itself the shade of the hollows is thinned by this share (middle and reach as in NECK): some have a dent there, and it came out as a red patch.
UNDER_CHIN = (0.0, 0.22, 0.0), (0.50, 0.50, 0.32), 0.85
# The tip of the nose, about the mark itself: reach and blush.
NOSE = ((0.18, 0.23, 0.26), {"female": 0.18, "male": 0.20})
# About the mouth the shade of the hollows is thinned by this share: over the lip of a man it came out as a moustache.
MOUTH_CLEAR = ((0.46, 0.60, 0.62), 0.65)
# The lids: a soft shade and a trace of warmth from the edge of the opening out (the lashes are the eyes step's). How far it goes over the opening and under
# it (eye distances), how much shade and blush the upper lid takes at its edge, how much of that the lower one, and the inner corner beside the outer one.
# In the game a shut lid at twice this was a dark smudge with an edge: the skin at the edge of the opening is what is drawn down over the globe.
LID_UP, LID_DOWN, LIDS, LOWER_LID, INNER_LID = 0.30, 0.14, {"female": (0.20, 0.07), "male": (0.17, 0.03)}, 0.40, 0.70
# The fold over an open eye is a hollow and took the shade of one, which went down with the lid as well: so much less of it there.
LID_HOLLOW = 0.75
# Where the lining of the eye sockets lies on the map of the whole cast (u, v, from and to): the edge of a lid is where the face meets it.
SOCKETS = ((0.0, 0.16), (0.54, 0.64))
# The nails on the map, of the fingers and of the toes: what the places of one on the left and the same on the right add up to across the map, and the left
# ones (u, v, radius). NAIL is what a nail adds to the skin round it.
NAILS = ((1.1248, ((0.4082, 0.0817, 0.0034), (0.4142, 0.0457, 0.0044), (0.4455, 0.0162, 0.0044), (0.5007, 0.0187, 0.0044), (0.5372, 0.0575, 0.0046))),
         (0.3893, ((0.2806, 0.0206, 0.0042), (0.3129, 0.0126, 0.0026), (0.3362, 0.0212, 0.0024), (0.3544, 0.0374, 0.0024), (0.3638, 0.0575, 0.0022))))
NAIL = (6.0, -4.0, -9.0)
# The ears are thin and full of blood; the places of the skin of all the cast are the same on the map: two ovals (u, v, reach across, reach up).
EARS, EAR_BLUSH = ((0.8468, 0.6244, 0.021, 0.021), (0.8468, 0.3420, 0.021, 0.021)), {"female": 0.30, "male": 0.26}
# No hair is painted on an ear. The ovals reach over the skin in front of it, where a sideburn runs down: towards the middle of the face (this v on the map)
# only so much of them counts for that.
FACE_MIDDLE, EAR_FRONT = 0.4832, 0.70
# The knuckles, the elbows, the knees: a blush about a joint of the skeleton (metres, how much), on the side the joint bends away from.
JOINTS = {"Hand{0}1": (0.013, 0.30), "Hand{0}2": (0.010, 0.26), "Hand{0}3": (0.008, 0.16)}
FINGERS = ("Index", "Middle", "Ring", "Pinky")
LIMBS = {"ForeArm": (0.045, 0.22), "Leg": (0.055, 0.22)}
TIP_REACH, TIP_BLUSH = 0.012, 0.22

# The lips over the person's own tone: lightness, strength, angle; how much darker the upper one is and lighter the middle of the lower
# one; how dark the line where they meet is; and how much of the height of a lip its colour takes to come in from the border.
LIPS = {"female": {"tone": (-15.0, 10.0, -16.0), "upper": -3.5, "lower": 2.5, "line": -21.0, "soft": 0.20}, "male": {"tone": (-11.0, 3.0, -8.5), "upper": -3.5, "lower": 2.5, "line": -23.0, "soft": 0.15}}
LINE_WIDE = {"female": 0.075, "male": 0.085}
# Where the line where they meet ends to the side (of half the width of the lips: is gone, begins to go). A woman's fades before the corner of the opening,
# .89 of the way: drawn to its end it was a whisker there.
LINE_ENDS = {"female": (0.88, 0.60), "male": (1.0, 0.86)}
# How far the lips go under the line where they meet and over it, in eye distances, how fast they narrow to the corners (`parle_lips.LIP_TAPER`), and how far
# they go to the side: past the end of the opening between them, by this much of it, runs the crease of the corner. A woman's are as tall and as full as the
# mesh has them (measured on the six whose lips are whole on the patch); narrowed as a man's, their ends were left the colour of the skin.
LIPS_TALL, LIP_CORNER = {"female": (0.124, 0.108, 1.15), "male": (0.095, 0.068, 2.0)}, 1.12
# The room of the mouth on the map, which no face of the cast's body uses: left, bottom, width and height as shares of the map, and its rim in texels. What
# goes there: so far to each side of the middle (times half the opening of the mouth), under the line of the lips and over it (eye distances). The upper lip
# rolls in over the lower one: at the middle it is laid so much higher (eye distances), or both would lie on the same texels.
ROOM, ROOM_RIM, ROOM_HOLDS, ROOM_GAP = (0.735, 0.882, 0.210, 0.105), 8, (1.27, 0.21, 0.125), 0.09

# The inside of the mouth: its tone behind the lips and down the throat, and how far behind the lips the one begins and the other is reached (eye distances).
# With the mouth open it was a black hole, and the back of Lúcia's lower lip, which no patch of lips reaches, a strip of plain skin. What is seen through an
# open mouth, behind the tongue, is a wall some two eye distances in: in our photographs no light gets there, whatever its colour, but in the game it does.
# The whole is made darker, to the median lightness the old one had and to INSIDE_MOST at the most. The game's own test holds each of the cast to a limit
# behind the teeth, and there many an old lining was darker than in front: by its own median alone, eight of the forty-two were too light.
INSIDE, INSIDE_MOST, THROAT = ((38.0, 36.0, 28.0), (22.0, 30.0, 27.0)), 26.0, (0.35, 2.2)
# The teeth: how light a tooth of the front is at least, and its gum, up to where behind the first ones (is whole, is gone; eye distances); and how light any of
# them may be, by how far behind the first ones it is. A row as light at its end as in front was a strip of paper in the cheek; the game holds its back teeth dark.
TEETH_LIGHT, TEETH_FRONT, TEETH_DARK = (93.0, 62.0), (0.12, 0.45), ((0.17, 96.0), (0.28, 80.0), (0.38, 58.0), (0.47, 34.0), (0.58, 25.0), (0.75, 21.0))
# The skin a shut mouth hides goes to a patch of its own, beside ROOM on the map, and is coloured there by two things only: how far in it is (across the patch)
# and how far from the middle of the mouth (along the patch, times half the opening, up to the first of POCKET_HOLDS). Where it lay it had a texel or two, and
# those in the corner of the mouth, slivers until it opens, opened as a hatch. A face goes there if less than the second of POCKET_HOLDS of it is seen. How
# far in: up to POCKET_LINE it goes from the middle of a lip to the line where the lips meet, so that it begins with the tone the lip has where it goes under;
# from there to 1 by how deep it lies behind what is seen (WET: from where to where, in eye distances). Each lip has half the patch, for its own tone: with
# one for both, a face of the upper lip began as light as the lower one is, and was a light speck in the middle of Tião's.
POCKET, POCKET_RIM, POCKET_HOLDS, POCKET_LINE, WET = (0.9475, 0.882, 0.0375, 0.105), 4, (1.25, 0.30), 0.4, (0.0, 0.045)

# How much less rough than the rest: the lips, the tip of the nose, the light parts of the face, the nails. On a man's lips the 0.17 of a woman's was a
# cold white spot in the middle.
SMOOTH = {"lips": {"female": 0.16, "male": 0.05}, "nose": 0.10, "glow": 0.05, "nails": 0.20}

# The shade: rays a point sends to the sky, how far one that hits still counts (in head heights), the rounds the answer is evened over the mesh, and the share of
# the sky below which it begins.
RAYS, RAY_REACH, EVEN_ROUNDS, OPEN_FROM = 48, 0.45, 3, 0.86
# The hair painted on a map (a beard, a moustache, a shaved head) is what is darker than this share of the lightness of the skin. Of the 42 of the cast five
# have a beard: two thirds of the front of their lower face is, and on the others not a hundredth, so the share that makes a beard has room.
HAIR_DARK, BEARD_LEAST = 0.79, 0.03
# Its outline is drawn anew on a ball round the head (`on_ball`), not on the map: a line that is smooth there comes out with a corner at each edge of the mesh.
# BALL is where the middle of the ball is, behind and over the one between the eyes (eye distances), and how many texels of it a radian has: about a
# millimetre each. In such texels: gaps and notches narrower than twice the first closed (the lips in a beard, its ragged teeth), what is thinner than twice
# the second gone, and the line evened over the third; OUTLINE is how wide its soft edge is. Under the jaw and in front of the ear a beard is whole (JAW_CLOSE:
# one had a bald patch under the chin, and most a gap before the hair begins). It ends on a slanting line behind the chin: so far back from it, rising so much
# for each step back (eye distances). There the old ones ended in a light seam and dark rags, where the piece of the head ends on the map.
BALL = (0.8, -0.35), 100
BEARD_LINE, SCALP_LINE, OUTLINE, JAW_CLOSE, NECK_LINE = (28, 4, 6.0), (20, 5, 5.0), 3.0, 45, (0.36, 1.05)
# The colour of a painted head of hair that stays: the old one, in these bounds of lightness, no stronger than this and of an angle between these (the old
# paints had a green one and a red one), and so much of the light and dark of its strands. So far over and under the lips a beard leaves them free.
HAIR_LIGHT, HAIR_STRONG, HAIR_TURN, STRANDS, LIP_FREE = (18.0, 62.0), 16.0, (46.0, 66.0), 0.30, (0.001, -0.008)
# A beard is drawn in strokes along the way it grows (`growth`), the tufts and the strands in them: how wide they are and how long, in texels of the ball, and
# how much lighter or darker they make it (lightness). The map has a texel for a millimetre there: nothing finer than two of them shows. At its edge the
# strands reach out over the line and leave gaps within it: how far, as the evened outline counts, and how soft each of them is. In front of the ear it thins
# out upwards (WHISKERS: from where to where, eye distances over the eyes), or its cut end showed in front of the hair.
TUFTS, STRAND, EDGE, WHISKERS = (5.5, 24, 5.0), (2.8, 17, 5.0), (0.15, 0.20), (0.42, 0.02)
# The moustache is a form of its own over the beard: the line of its middle from under the nose to where it ends (across in eye distances, up by the marks of
# the face), half its height along that line (eye distances), and how much darker the beard is along its edge.
MOUSTACHE = ((0.0, -1.55), (0.12, -1.51), (0.25, -1.62), (0.36, -1.90), (0.45, -2.25), (0.50, -2.58))
MOUSTACHE_HALF, SEAM = (0.055, 0.068, 0.070, 0.060, 0.042, 0.010), 9.0
# How far a beard stands off the skin where it is thickest (metres): the skin under it is lifted, by nothing at its edge and on the lips, and from the border of
# the lips outwards so (eye distances: from where it begins to where it is whole).
THICK, LIPS_THIN = 0.0026, (0.01, 0.10)
# The scalp under hair that hangs free of the neck is painted in the colour of that hair, so that no light skin shows between its locks: only behind the ears
# (from where to where it comes in, back) and down to the line over the nape (at each place back, from where to where it comes in, up by the marks), which
# climbs towards the ears as a hairline does: level, it showed below the ears of Dona Rosa, whose hair is tucked behind them. In front the hair closes on the
# skin. In the middle of the nape (from where to where aside) it comes in from further down by NAPE_LONG, over some three centimetres: the game's own test
# takes a face there that is much darker than those beside it for a fault. Further aside so long a fade showed on the neck of Dona Rosa.
BEHIND, NAPE = (1.5, 1.95), ((1.45, -0.35, 0.0), (2.2, -1.15, -0.80))
NAPE_LONG, NAPE_MIDDLE = 0.6, (0.35, 0.8)

# The lines of age, where the fork's own lie (`parle_paint.age_lines`, without the crow's feet its judges took for scars): how much on a woman and on a man,
# how far the shade reaches on the upper or outer side of the line and on the other (eye distances: a fold is sharp where it hangs over and soft under it, and
# one as soft on both sides was a scratch), and its points: how far across, up by the marks of the face as in FACE. The fold beside the mouth is told by the
# face's own nose and mouth: its first number is the share of the way from the wing of the nose to the corner of the mouth, its second goes on top of that.
AGED = (-19.0, 4.0, -8.0)
FOLD = (0.46, 0.50), (0.020, 0.060), ((0.0, -0.01, -0.72), (0.30, 0.075, -1.10), (0.75, 0.145, -1.52), (1.0, 0.175, -1.86), (1.0, 0.180, -2.08))
FOREHEAD = (((0.14, 0.32), (0.017, 0.034), ((-0.47, 0.585), (-0.24, 0.635), (0.0, 0.605), (0.22, 0.640), (0.45, 0.595))),
            ((0.18, 0.36), (0.017, 0.036), ((-0.50, 0.755), (-0.27, 0.815), (0.0, 0.785), (0.25, 0.810), (0.52, 0.765))),
            ((0.0, 0.22), (0.016, 0.032), ((-0.36, 0.950), (-0.18, 0.980), (0.03, 0.955), (0.21, 0.975), (0.40, 0.940))))
# The fold under an eye: how much, its two sides, how far under the edge of the lower lid, and how far it goes from the inner corner to the outer (a share).
UNDER_EYE = (0.32, 0.38), (0.022, 0.050), 0.150, 0.85


# ---- colour

def linear(srgb):
    srgb = np.asarray(srgb, float)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((np.maximum(srgb, 0) + 0.055) / 1.055) ** 2.4)


def encoded(light):
    light = np.asarray(light, float)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055)


TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE = TO_XYZ.sum(axis=1)


def lch(srgb):
    """Lightness (0..100), strength and angle in degrees of sRGB colours (... x 3, 0..1): CIELAB, in its round form."""
    ratio = linear(srgb) @ TO_XYZ.T / WHITE
    f = np.where(ratio > 216 / 24389, np.cbrt(np.maximum(ratio, 1e-12)), (24389 / 27 * ratio + 16) / 116)
    a, b = 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])
    return np.stack([116 * f[..., 1] - 16, np.hypot(a, b), np.degrees(np.arctan2(b, a))], axis=-1)


def rgb(tone):
    """The sRGB colour (0..1) of lightness, strength and angle."""
    tone = np.asarray(tone, float)
    turn, y = np.radians(tone[..., 2]), (tone[..., 0] + 16) / 116
    f = np.stack([y + tone[..., 1] * np.cos(turn) / 500, y, y - tone[..., 1] * np.sin(turn) / 200], axis=-1)
    ratio = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) * 27 / 24389)
    return np.clip(encoded(ratio * WHITE @ np.linalg.inv(TO_XYZ).T), 0, 1)


def hue(srgb):
    """The hue of a warm colour in degrees, as `toon_bench.hue` counts it: 0 red, 30 orange, 60 yellow."""
    r, g, b = (float(value) for value in srgb)
    return 60 * (g - b) / max(r - b, 1e-9) if g >= b else -60 * (b - g) / max(r - g, 1e-9)


def drawn_tone(colour, sex):
    """The tone (lightness, strength, angle) the skin of this colour of a woman or a man is drawn in: as light as it was, near the line of `DRAWN` for that
    lightness, never yellower than it was."""
    light, strength, angle = lch(colour)
    line = np.array(DRAWN[sex])
    there, strong = (np.interp(light, line[:, 0], line[:, column]) for column in (1, 2))
    return np.array([light, strong + OWN_STRENGTH * (strength - strong), min(angle, there + OWN_HUE * (angle - there))])


def laid(tone, shares):
    """The tone of each place with each thing laid on it by its share: `shares` is a list of ((lightness, strength, angle), share n)."""
    out = np.broadcast_to(np.asarray(tone, float), (len(shares[0][1]), 3)).copy()
    for (light, strength, turn), share in shares:
        out += np.asarray(share, float)[:, None] * (light * tone[0] / 75, strength * tone[1] / 32, turn)
    out[:, 1] = np.maximum(out[:, 1], 0)
    out[:, 0] = np.clip(out[:, 0], 3, 98)
    return out


# ---- shares of the points of the mesh

def smooth(low, high, value):
    t = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def on_face(points, right, left):
    """Points in the measure of a face: across (from the middle, to either side), back (the front is less than 0) and up, in eye distances from the
    middle between the eyes."""
    middle, unit = (np.asarray(right, float) + np.asarray(left, float)) / 2, float(np.linalg.norm(np.asarray(left, float) - np.asarray(right, float)))
    off = (np.asarray(points, float) - middle) / unit
    return np.stack([np.abs(off[:, 0]), off[:, 1], off[:, 2]], axis=1)


def by_marks(places, nose, mouth, chin):
    """Places of `on_face` with their height told by the marks of the face (heights in eye distances, all under 0): -1 at the tip of the nose, -2 at the
    mouth, -3 at the chin. Over the eyes and under the chin a step is what it was."""
    up, out = places[:, 2], places.copy()
    out[:, 2] = np.where(up > 0, up, np.where(up < chin, -3 + (up - chin) / (mouth - chin), np.interp(up, (chin, mouth, nose, 0.0), (-3.0, -2.0, -1.0, 0.0))))
    return out


def spot(places, middle, reach):
    return np.exp(-(((places - middle) / reach) ** 2).sum(axis=1))


def ear_shares(look, head):
    """How much of each point is ear (0..1), and how much of it no hair is painted on."""
    ear, bare = np.zeros(len(look.at)), np.zeros(len(look.at))
    for u, v, reach, rise in EARS:
        across, up = (look.at[:, 0] - u) / reach, (look.at[:, 1] - v) / rise
        ear = np.maximum(ear, smooth(1.25, 0.8, np.hypot(across, up)))
        in_front = up * np.sign(FACE_MIDDLE - v) > 0
        bare = np.maximum(bare, smooth(1.15, 0.85, np.hypot(across, np.where(in_front, up / EAR_FRONT, up))))
    return tuple(evened(share[look.first], look.edges, rounds)[look.place] * (head > 0.5) for share, rounds in ((ear, 2), (bare, 1)))


def spots(places, table, sex):
    """How much of a table of spots each place takes: the strongest of them there, so two that meet do not add to a stain."""
    return np.maximum.reduce([(woman if sex == "female" else man) * spot(places, middle, reach) for _, middle, reach, woman, man in table])


def openings(points, first, place, triangles, at, balls, unit):
    """The edge of the lids of each eye: a closed line of points (k x 3), in turn round the opening as it is seen from the front. An edge is where the
    mesh ends, or where the face meets the lining of the socket (`SOCKETS`); of what lies one behind the other, what is in front."""
    corner = place[triangles]
    sides, count = np.unique(np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
    ends = np.zeros(len(first), bool)
    ends[sides[count == 1].ravel()] = True
    (left, right), (low, high) = SOCKETS
    socket = (at[:, 0] > left) & (at[:, 0] < right) & (at[:, 1] > low) & (at[:, 1] < high)
    inside, outside = np.zeros(len(first), bool), np.zeros(len(first), bool)
    inside[place[socket]], outside[place[~socket]] = True, True
    spots = np.asarray(points, float)[first[ends | (inside & outside)]]
    rims = []
    for centre, _ in balls:
        centre = np.asarray(centre, float)
        near = spots[(np.linalg.norm(spots - centre, axis=1) < 0.5 * unit) & (spots[:, 1] < centre[1])]
        turn = np.round(np.arctan2(near[:, 2] - centre[2], near[:, 0] - centre[0]) / (2 * np.pi) * 40)
        rims.append(np.array([min(near[turn == one], key=lambda spot: spot[1]) for one in np.unique(turn)]).reshape(-1, 3))
    return rims


def lid_share(points, rims, unit):
    """The lids of each eye (0..1): whole at the edge of the upper one (`rims`, as `openings` finds them) and gone LID_UP over it, more towards the outer
    corner than the inner one, and less on the lower lid."""
    points, share = np.asarray(points, float), np.zeros(len(points))
    rims = [rim for rim in rims if len(rim) >= 5]  # fewer points are no opening
    middle = sum(rim[:, 0].mean() for rim in rims) / max(len(rims), 1)
    for rim in rims:
        seen, line = points[:, [0, 2]] / unit, rim[:, [0, 2]] / unit
        outwards = np.sign(rim[:, 0].mean() - middle) or 1.0
        inner, outer = line[np.argmin(line[:, 0] * outwards)], line[np.argmax(line[:, 0] * outwards)]
        near = np.flatnonzero((np.abs(seen - line.mean(axis=0)).max(axis=1) < 0.7) & (points[:, 1] < rim[:, 1].max() + 0.25 * unit))
        start, way = line, np.roll(line, -1, axis=0) - line
        off = seen[near][:, None] - start[None]
        along = np.clip((off * way).sum(axis=2) / np.maximum((way ** 2).sum(axis=1), 1e-12), 0, 1)
        far = np.linalg.norm(off - along[..., None] * way, axis=2).min(axis=1)
        across = (seen[near, 0] - inner[0]) / (outer[0] - inner[0])
        over = seen[near, 1] - (inner[1] + (outer[1] - inner[1]) * np.clip(across, 0, 1))
        upper = smooth(-0.02, 0.05, over)
        ring = upper * smooth(LID_UP, 0, far) + (1 - upper) * LOWER_LID * smooth(LID_DOWN, 0, far)
        share[near] = np.maximum(share[near], ring * (INNER_LID + (1 - INNER_LID) * smooth(0.1, 0.9, across)))
    return share


def stroke(spots, line, sides):
    """How much of a drawn line (k x 2: across, up) each spot of a flat face takes (n x 2): whole on the line, which is rounded off, and fading towards its
    ends. `sides` is how far it reaches to the left of the way it runs and to the right."""
    line = np.asarray(line, float)
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    line = np.stack([np.interp(np.linspace(0, along[-1], 25), along, line[:, axis]) for axis in (0, 1)], axis=1)
    for _ in range(6):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    share, way, room = np.zeros(len(spots)), np.diff(line, axis=0), 3 * max(sides)
    close = np.flatnonzero(((spots > line.min(axis=0) - room) & (spots < line.max(axis=0) + room)).all(axis=1))
    off = spots[close][:, None] - line[None, :-1]
    part = np.clip((off * way).sum(axis=2) / np.maximum((way ** 2).sum(axis=1), 1e-12), 0, 1)
    far = np.linalg.norm(off - part[..., None] * way, axis=2)
    best, each = far.argmin(axis=1), np.arange(len(close))
    left = way[best, 0] * off[each, best, 1] - way[best, 1] * off[each, best, 0] > 0
    gone = (best + part[each, best]) / len(way)
    share[close] = np.exp(-(far[each, best] / np.where(left, *sides)) ** 2) * smooth(0, 0.3, gone) * smooth(1, 0.65, gone)
    return share


def age_share(places, marks, nose_half, mouth_half, rims, sex):
    """The lines of an old face (0..1) at places of it (`on_face`, but with the side told by the sign of across). `marks` are the places of the nose, the
    mouth and the chin, the halves how wide nose and mouth are to either side, `rims` the edges of the lids in the same measure (across, up)."""
    spots, share, who = places[:, [0, 2]], np.zeros(len(places)), 0 if sex == "female" else 1
    nose, mouth, chin = marks[:, 2]
    most, sides, line = FOLD
    line = np.array([(nose_half + (mouth_half - nose_half) * part + more, np.interp(up, (-3.0, -2.0, -1.0, 0.0), (chin, mouth, nose, 0.0))) for part, more, up in line])
    share = most[who] * stroke(np.abs(spots) * (1, 0) + spots * (0, 1), line, sides)
    for most, sides, line in FOREHEAD:
        share = np.maximum(share, most[who] * stroke(spots, line, sides))
    most, sides, under, reach = UNDER_EYE
    for rim in (rim for rim in rims if len(rim) >= 5):
        side = np.sign(rim[:, 0].mean()) or 1.0
        rim = rim * (side, 1)
        inner, outer = rim[:, 0].min(), rim[:, 0].max()
        part = np.linspace(0.02, reach, 9)
        across = inner + (outer - inner) * part
        low = np.array([rim[np.argsort(np.abs(rim[:, 0] - one))[:3], 1].min() for one in across])
        share = np.maximum(share, most[who] * stroke(spots * (side, 1), np.stack([across, low - under * (0.45 + 0.55 * np.sin(np.pi * np.minimum(part * 0.9, 1)))], axis=1), sides))
    return share * smooth(0.75, 0.35, places[:, 1])


def nail_share(uv):
    """How much nail each place of the map is (0..1), its edge soft."""
    share = np.zeros(len(uv))
    for both, nails in NAILS:
        for u, v, radius in nails:
            for middle in (u, both - u):
                share = np.maximum(share, smooth(1.15, 0.75, np.hypot(uv[:, 0] - middle, uv[:, 1] - v) / radius))
    return share


def sky(count=RAYS):
    """Directions spread evenly over a whole ball (count x 3)."""
    number = np.arange(count) + 0.5
    height, turn = 1 - 2 * number / count, np.pi * (1 + 5 ** 0.5) * number
    flat = np.sqrt(1 - height ** 2)
    return np.stack([flat * np.cos(turn), flat * np.sin(turn), height], axis=1)


def openness(points, normals, hit, reach, rays=RAYS):
    """How much of the sky over its own skin each point sees (0..1): `hit(point, way, reach)` is how far the first thing that way is, or None. What is
    near shuts more than what is far."""
    ways = sky(rays)
    out = np.ones(len(points))
    for number, (point, normal) in enumerate(zip(np.asarray(points, float), np.asarray(normals, float))):
        slope = ways @ normal
        seen = total = 0.0
        start = point + normal * 0.0008
        for way in np.flatnonzero(slope > 0.08):
            total += slope[way]
            far = hit(start.tolist(), ways[way].tolist(), reach)
            seen += slope[way] * (1.0 if far is None else (far / reach) ** 0.5)
        out[number] = seen / total if total else 1.0
    return out


def evened(values, edges, rounds):
    """A value of each place evened along the edges of the mesh (m x 2 numbers of places)."""
    values = np.asarray(values, float).copy()
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(values)), 1)
    for _ in range(rounds):
        near = (np.bincount(edges[:, 0], values[edges[:, 1]], len(values)) + np.bincount(edges[:, 1], values[edges[:, 0]], len(values))) / count
        values = (values + near) / 2
    return values


# ---- the map

def texels(uv, size, depth=None):
    """Which face of the mesh lies on each texel of a map: (number of the texel, of the triangle, its three shares), one row for each texel a triangle
    covers. `uv` is t x 3 x 2; the first row of the map is v = 0. Where two lie on one texel, the one that holds it better, or with the `depth` of the
    corners (t x 3) the one of less depth there: the one a viewer sees."""
    corner = np.asarray(uv, float) * size
    second, third = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    area = second[:, 0] * third[:, 1] - second[:, 1] * third[:, 0]
    low = np.clip(np.floor(corner.min(axis=1) - 0.5).astype(int), 0, size)
    high = np.clip(np.ceil(corner.max(axis=1) + 0.5).astype(int), 0, size)
    wide = np.maximum(high - low, 0) * (np.abs(area) > 1e-9)[:, None]
    count = wide[:, 0] * wide[:, 1]
    each = lambda values: np.repeat(values, count)
    face = each(np.arange(len(corner)))
    step = np.arange(len(face)) - each(np.cumsum(count) - count)
    rows, columns = np.divmod(step, each(np.maximum(wide[:, 0], 1)))
    columns, rows = columns + each(low[:, 0]), rows + each(low[:, 1])
    x, y = columns + 0.5 - each(corner[:, 0, 0]), rows + 0.5 - each(corner[:, 0, 1])
    area = np.where(np.abs(area) > 1e-9, area, 1.0)[:, None]
    (b_x, b_y), (c_x, c_y) = (third[:, ::-1] / area * (1, -1)).T, (second[:, ::-1] / area * (-1, 1)).T
    b, c = x * each(b_x) + y * each(b_y), x * each(c_x) + y * each(c_y)
    a = 1 - b - c
    worst = np.minimum(np.minimum(a, b), c)
    keep = np.flatnonzero(worst > -0.02)
    rank = worst[keep] if depth is None else -(a[keep] * depth[face[keep], 0] + b[keep] * depth[face[keep], 1] + c[keep] * depth[face[keep], 2])
    keep = keep[np.argsort(rank, kind="stable")]
    best = np.full(size * size, -1)
    best[rows[keep] * size + columns[keep]] = keep
    held = np.flatnonzero(best >= 0)
    keep = best[held]
    shares = np.clip(np.stack([a[keep], b[keep], c[keep]], axis=1), 0, 1)
    return held, face[keep], shares / shares.sum(axis=1, keepdims=True)


def filled(image, covered, plain, reach=5):
    """The empty part of a map (`covered` rows x columns of bool: the part that is not) filled with the colours round it, up to 2 ** `reach` texels off, and
    with the `plain` colour of the skin beyond: what a smaller copy of the map, or a texel read across the edge of an island, then mixes in is skin."""
    levels = [(np.asarray(image, float) * covered[:, :, None], covered.astype(float)[:, :, None])]
    for _ in range(reach):
        colour, weight = levels[-1]
        halves = lambda grid: (grid[0::2, 0::2] + grid[1::2, 0::2] + grid[0::2, 1::2] + grid[1::2, 1::2]) / 4
        levels.append((halves(colour), halves(weight)))
    colour, weight = levels[-1]
    out = np.where(weight > 0, colour / np.maximum(weight, 1e-9), plain)
    for colour, weight in reversed(levels[:-1]):
        out = out.repeat(2, axis=0).repeat(2, axis=1)
        whole = np.clip(weight, 0, 1)
        out = np.where(weight > 0, colour / np.maximum(weight, 1e-9), out) * np.minimum(1, whole * 4) + out * (1 - np.minimum(1, whole * 4))
    return out


def spread(values, brush):
    """A map (rows x columns) with each texel spread as the brush is (odd rows x odd columns): their convolution, with nothing beyond the edges."""
    shape = tuple(2 ** int(np.ceil(np.log2(wide + side))) for wide, side in zip(values.shape, brush.shape))
    out = np.fft.irfft2(np.fft.rfft2(np.asarray(values, np.float64), shape) * np.fft.rfft2(brush, shape), shape)
    rows, columns = (side // 2 for side in brush.shape)
    return out[rows:rows + values.shape[0], columns:columns + values.shape[1]]


def near(mask, radius):
    """Which texels (rows x columns of bool) are within `radius` texels of one of the mask."""
    step = np.arange(-int(np.ceil(radius)), int(np.ceil(radius)) + 1)
    return spread(mask, (step[:, None] ** 2 + step ** 2 <= radius ** 2 + 0.5).astype(float)) > 0.5


def blurred(values, weights, reach):
    """A map evened over `reach` texels (one standard deviation), each texel counting by its weight: what lies beyond a cut counts nothing."""
    curve = np.exp(-(np.arange(-int(3 * reach), int(3 * reach) + 1) / reach) ** 2 / 2)
    brush = curve[:, None] * curve / curve.sum() ** 2
    return spread(values * weights, brush) / np.maximum(spread(weights, brush), 1e-6)


def how_far_back(uv, back, size):
    """A map (size x size) of how far back what lies on each texel is, from the triangles on the map (t x 3 x 2) and the values of their corners (t x 3). Where
    two lie on one texel, as pieces of the gum do, the one further back is told: it is the one that must not come out light."""
    texel, face, share = texels(uv, size, -back)
    out = np.full(size * size, np.nan)
    out[texel] = (back[face] * share).sum(axis=1)
    return parle_mouth.grow(out.reshape(size, size), fill=1.0)


def lit_teeth(colours, back):
    """The map of the teeth (rows x columns x 3, sRGB) with the first ones light and those behind them in the dark. `back` is how far behind the first ones
    each texel lies (eye distances)."""
    tone = lch(colours)
    tooth = smooth(40, 62, tone[..., 2])
    light = tone[..., 0].copy()
    for share, least in zip((tooth, 1 - tooth), TEETH_LIGHT):
        first = tone[..., 0][(back < TEETH_FRONT[0]) & (share > 0.5)]
        if first.size:
            light += max(least - np.median(first), 0) * share * smooth(*TEETH_FRONT[::-1], back)
    light = np.minimum(light, np.interp(back, *np.transpose(TEETH_DARK)))
    # What is that light is nearly white: with all its strength an old ivory came out yellow.
    tone[..., 1] = np.minimum(tone[..., 1] * np.minimum(light / np.maximum(tone[..., 0], 1), 1) ** 0.5, 1.6 * (100 - light))
    tone[..., 0] = light
    return rgb(tone)


def under_hair(look, places):
    """How much of each point is scalp that is painted under the hair (0..1; `places` as `by_marks` gives them): what lies behind the ears and over the nape,
    if the new hair hangs free of it (`toon_hair.paint_left`), and nothing under one that closes on the skin."""
    back, low, high = np.transpose(NAPE)
    line = [np.interp(places[:, 1], back, height) for height in (low, high)]
    line[0] = line[0] - NAPE_LONG * (1 - smooth(*NAPE_MIDDLE, np.abs(places[:, 0])))
    return smooth(*BEHIND, places[:, 1]) * smooth(*line, places[:, 2]) * (look.old_hair == "behind")


def closed(mask, skin, radius):
    """A shape on the skin (both rows x columns of bool) with its gaps and notches narrower than twice `radius` filled."""
    return ~near(~near(mask, radius) & skin, radius) & skin


def redrawn(mask, skin, line, within=True):
    """The outline of a painted shape drawn anew (`BEARD_LINE`), as how far inside it each texel is: 0.5 on the line, 1 well within, 0 well outside. Nothing
    of it goes past `within`."""
    close, thin, even = line
    mask = closed(mask, skin, close) & within
    mask = near(~near(~mask & skin, thin) & skin, thin) & skin
    return blurred(mask, skin, even) * skin


def outlined(mask, skin, line):
    """How much of a painted shape each texel is (0..1), its outline drawn anew and softly."""
    edge = OUTLINE / 2 / (line[2] * (2 * np.pi) ** 0.5)  # an edge evened over so many texels rises by this in half its width
    return smooth(0.5 - edge, 0.5 + edge, redrawn(mask, skin, line))


def sampled(grid, uv):
    """A map (rows x columns) read between its texels at places of it (n x 2)."""
    rows, columns = grid.shape
    x, y = uv[:, 0] * columns - 0.5, uv[:, 1] * rows - 0.5
    left, low = np.floor(x + 1e-6).astype(int), np.floor(y + 1e-6).astype(int)
    x, y = np.clip(x - left, 0, 1), np.clip(y - low, 0, 1)
    at = lambda row, column: grid[np.clip(row, 0, rows - 1), np.clip(column, 0, columns - 1)]
    return (at(low, left) * (1 - x) + at(low, left + 1) * x) * (1 - y) + (at(low + 1, left) * (1 - x) + at(low + 1, left + 1) * x) * y


def on_ball(points, look):
    """Where points (n x 3) lie on the map of a ball round the head, as places of a square map (n x 2, 0..1): the front of the face in the middle, the back of
    the head at both ends."""
    (back, up), fine = BALL
    unit = np.linalg.norm(look.left - look.right)
    off = (points - (look.right + look.left) / 2) / unit - (0, back, up)
    around, rise = np.arctan2(off[:, 0], -off[:, 1]), np.arctan2(off[:, 2], np.hypot(off[:, 0], off[:, 1]))
    return np.stack([0.5 + around * fine / SIZE, 0.5 + rise * fine / SIZE], axis=1)


def growth(places, side):
    """Which way a beard grows at places of the face (... x 3, `by_marks`; `side` is -1 or 1 for each): one step to the character's left and up. Down the
    cheeks and a little forward, straight down on the chin, and on the lip out from the middle and round the corner of the mouth."""
    across, back, up = np.moveaxis(places, -1, 0)
    lip = smooth(-1.0, -1.15, up) * smooth(-2.45, -2.10, up) * smooth(0.62, 0.45, across) * smooth(0.5, 0.2, back)
    lean = 0.55 * smooth(0.25, 0.85, across) * smooth(-0.5, -1.4, up)
    way = np.stack([side * (smooth(0.0, 0.09, across) * lip - lean * (1 - lip)), -(1 - lip) - (0.30 + 1.6 * smooth(0.18, 0.40, across)) * lip], axis=-1)
    return way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)


def strokes(way, wide, long, random, some):
    """Soft strokes (rows x columns, spread about 1 round 0) along a flow (rows x columns x 2, one step to the right and up): noise `wide` texels across, drawn
    out over `long` texels of the way. Only on `some` of the texels (rows x columns of bool): the way is followed from each, and that takes its time."""
    rows, columns = way.shape[:2]
    noise = blurred(random.normal(size=(rows, columns)), np.ones((rows, columns)), wide / 2.4)
    total, (low, left) = noise[some], np.nonzero(some)
    for sign in (1, -1):
        x, y = left.astype(float), low.astype(float)
        for step in range(1, long // 2 + 1):
            turn = way[np.clip(np.rint(y).astype(int), 0, rows - 1), np.clip(np.rint(x).astype(int), 0, columns - 1)]
            x, y = x + sign * turn[..., 0], y + sign * turn[..., 1]
            total += np.cos(np.pi * step / (long + 2)) ** 2 * sampled(noise, np.stack([(x + 0.5) / columns, (y + 0.5) / rows], axis=1))
    out = np.zeros((rows, columns))
    out[some] = (total - total.mean()) / max(total.std(), 1e-9)
    return out


def on_moustache(places, marks):
    """How far inside a moustache places of the face lie (n x 3, `by_marks`; `marks` are the nose, the mouth and the chin as `on_face` gives them): 1 on the
    line of its middle and from there down to the lip, 0 at its edge, less than 0 outside."""
    height = lambda up: np.interp(up, (-3.0, -2.0, -1.0), marks[::-1, 2])
    line, along = np.array([(across, height(up)) for across, up in MOUSTACHE]), np.linspace(0, len(MOUSTACHE) - 1, 41)
    line = np.stack([np.interp(along, np.arange(len(line)), line[:, axis]) for axis in (0, 1)], axis=1)
    half = np.interp(along, np.arange(len(MOUSTACHE)), MOUSTACHE_HALF)
    for _ in range(6):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    out = np.full(len(places), -9.0)
    close = np.flatnonzero((places[:, 0] < 0.8) & (places[:, 1] < 0.45) & (places[:, 2] < -0.9) & (places[:, 2] > -3.0))
    spots = np.stack([places[close, 0], height(places[close, 2])], axis=1)
    out[close] = (1 - np.linalg.norm(spots[:, None] - line, axis=2) / half).max(axis=1)
    over_lip = (spots[:, 1] < np.interp(spots[:, 0], *line.T)) & (spots[:, 0] < MOUSTACHE[3][0]) & (places[close, 2] > -2.0)
    out[close[over_lip]] = 1
    return out


def drawn_beard(mask, jaw, skin, places, side, marks):
    """A beard drawn anew in its old shape, all rows x columns of the ball (`mask` where the old one was, `jaw` where one may be, `places` as `by_marks` gives
    them): how much of each texel it is (0..1), how much lighter or darker than its tone, and how thick it stands there (0..1)."""
    # The old moustache goes: the lip gets a drawn one. And whiskers in front of the ear go on up to the hair: one of the old beards ended half way.
    lip = (places[..., 0] < 0.62) & (places[..., 1] < 0.4) & (places[..., 2] > -1.85)
    beside = skin & (places[..., 1] > 0.4) & (places[..., 1] < 1.1) & (places[..., 2] > -0.55)
    foot = places[..., 1][mask & beside & (places[..., 2] < -0.25)]
    if len(foot) > 20:
        mask = mask | beside & (places[..., 1] > np.percentile(foot, 5)) & (places[..., 1] < np.percentile(foot, 95)) & (places[..., 2] < WHISKERS[0])
    line = redrawn(mask & ~lip, skin, BEARD_LINE, jaw) * smooth(*WHISKERS, places[..., 2])
    moustache = on_moustache(places.reshape(-1, 3), marks).reshape(mask.shape)
    way, random, whole = growth(places, side), np.random.default_rng(5), np.maximum(line, 0.5 + 0.9 * moustache)
    tufts, strands = (strokes(way, wide, long, random, whole > 0.08) for wide, long, _ in (TUFTS, STRAND))
    reach, soft = EDGE
    ragged = strands * smooth(0.08, 0.30, whole) * np.where(strands < 0, smooth(0.85, 0.65, whole), 1)
    cover = smooth(0.5 - soft, 0.5 + soft, whole + reach * ragged) * skin
    tufts = tufts * (1 - 0.5 * smooth(-0.2, 0.2, moustache))
    seam = np.exp(-((moustache + 0.18) / 0.16) ** 2) * smooth(0.12, 0.30, places[..., 0])
    # Whiskers lie flat: as thick as on the chin, they stood up like a step in front of the ear.
    thick = np.maximum(smooth(0.60, 0.97, line), smooth(0.05, 0.75, moustache)) * skin * (1 - 0.7 * smooth(-1.1, -0.3, places[..., 2]))
    return cover, TUFTS[2] * tufts + STRAND[2] * strands - SEAM * seam, thick


def painted_hair(look, read, own, marks, bare):
    """The hair painted on the old map of a head, drawn anew on a ball round it (`on_ball`): four maps of the ball (SIZE x SIZE), how much beard and how much
    other hair there is (0..1), how much lighter or darker than their tone, and how thick the beard is (0..1); and the median colours of the old paint of the
    two, None for one that is not there."""
    whole = 2 * np.pi * BALL[1] / SIZE  # once round the head
    middle = (look.right + look.left) / 2 + np.linalg.norm(look.left - look.right) * np.array([0, *BALL[0]])
    good = (look.share_head > 0.5) & ~look.lining & (bare < 0.5) & (((look.points - middle) * look.normals).sum(axis=1) > 0)
    faces = np.flatnonzero(good[look.triangles].all(axis=1))
    corner = on_ball(look.points, look)[look.triangles[faces]]
    corner[:, :, 0] += whole * ((np.ptp(corner[:, :, 0], axis=1) > whole / 2)[:, None] & (corner[:, :, 0] < 0.5))
    # What lies behind the head stands at both ends, so that an outline runs on over the back of it.
    far = corner[:, :, 0].mean(axis=1)
    again = [np.flatnonzero(far < 0.5 - whole / 2 + 0.07), np.flatnonzero(far > 0.5 + whole / 2 - 0.07)]
    corner = np.concatenate([corner, corner[again[0]] + (whole, 0), corner[again[1]] - (whole, 0)])
    faces = np.concatenate([faces, faces[again[0]], faces[again[1]]])
    texel, face, share = texels(corner, SIZE)
    face = faces[face]
    of = lambda values: (np.asarray(values, float)[look.triangles[face]] * share).sum(axis=1)
    places = on_face((look.points[look.triangles[face]] * share[..., None]).sum(axis=1), look.right, look.left)
    places_by_marks = by_marks(places, *marks[:, 2])
    across, back, up = places_by_marks.T
    colours = read((look.came[look.loops[face]] * share[..., None]).sum(axis=1))
    light = lch(colours)[:, 0]
    dark = light < HAIR_DARK * lch(own)[0]
    out, medians = [np.zeros((SIZE, SIZE)) for _ in range(4)], [None, None]
    chin = (up < -1.2) & (up > -2.95) & (back < 0.3) & ((across > 0.55) | (np.abs(up + 2) > 0.42))
    # The shade round the mouth of a woman drawn from nothing (`toon_start`) is as dark as an old beard: in the colour of her hair it was two black rags beside her lips.
    bearded = look.may_beard and chin.any() and dark[chin].mean() > BEARD_LEAST
    off = places - marks[2]
    jaw = off[:, 2] > (off[:, 1] - NECK_LINE[0]) * NECK_LINE[1]
    beard = dark & bearded & jaw & (up < 0.3) & (back < 1.15) & ((up < -0.75) | (back > 0.25))
    # Of a head whose hair is grown anew nothing of the old paint stays: its hairline showed under the new one, a grey strip with steps in it. And on a cheek or
    # under a chin of a person with no beard what is dark is a shadow of the photograph the old map was.
    low = 0.0 if bearded else -1.0
    other = dark & ((up > 0.45) | ((back > 0.25) & (up > low)) | (back > 1.15)) & (look.old_hair == "all")
    if not (beard | other).any():
        return out, medians
    row, column, room = texel // SIZE, texel % SIZE, JAW_CLOSE + 8
    window = np.s_[max(row[beard | other].min() - room, 0):row[beard | other].max() + room, max(column[beard | other].min() - room, 0):column[beard | other].max() + room]

    def grid(values):
        values = np.asarray(values)
        full = np.zeros((SIZE * SIZE,) + values.shape[1:], values.dtype)
        full[texel] = values
        return full.reshape((SIZE, SIZE) + values.shape[1:])[window]

    skin = grid(np.ones(len(texel), bool))
    if other.sum() > 50:
        mask = grid(other)
        medians[1] = np.median(colours[other], axis=0)
        out[1][window] = outlined(mask, skin, SCALP_LINE)
        out[2][window] = STRANDS * np.clip(grid(light) - blurred(grid(light), mask, 5.0), -8, 8) * near(mask, 8)
    if beard.sum() > 50:
        medians[0] = np.median(colours[beard], axis=0)
        under = grid(jaw & ((of(look.normals[:, 2]) < -0.3) | (back > 0.65)) & (up > -4) & (up < 0.4))
        mask = grid(beard)
        sides = np.where(np.arange(SIZE)[window[1]] < SIZE / 2, -1.0, 1.0)
        cover, light, thick = drawn_beard(mask | (closed(mask, skin, JAW_CLOSE) & under), grid(jaw), skin, grid(places_by_marks), np.broadcast_to(sides, skin.shape), marks)
        out[0][window], out[2][window], out[3][window] = cover, np.where(cover > out[1][window], light, out[2][window]), thick
    return out, medians


def hair_tone(*colours):
    """The tone (lightness, strength, angle) painted hair is drawn in: halfway between the colours given, without the reds and greens of the old paints."""
    tones = np.array([lch(colour) for colour in colours])
    turn = np.radians(tones[:, 2])
    across, up = (tones[:, 1] * np.cos(turn)).mean(), (tones[:, 1] * np.sin(turn)).mean()
    return np.array([np.clip(tones[:, 0].mean(), *HAIR_LIGHT), min(np.hypot(across, up), HAIR_STRONG), np.clip(np.degrees(np.arctan2(up, across)), *HAIR_TURN)])


def lip_tone(across, up, sex):
    """What the lips add to the tone of the skin (n x 3: lightness, strength, angle) at places on them (as `lips_in_place` tells them), and how much lip each
    place is (0..1)."""
    look = LIPS[sex]
    aside = np.abs(across - 0.5) * 2
    whole = smooth(0, look["soft"], up) * smooth(1, 1 - look["soft"], up) * smooth(1.0, 0.72, aside)
    upper = smooth(0.46, 0.56, up)
    line = np.exp(-(((up - 0.5) / LINE_WIDE[sex]) ** 2)) * smooth(*LINE_ENDS[sex], aside)
    light = look["tone"][0] * whole + look["upper"] * upper * whole + look["lower"] * np.exp(-(((up - 0.24) / 0.13) ** 2)) * (1 - aside ** 2) * whole + look["line"] * line
    return np.stack([light, look["tone"][1] * whole, look["tone"][2] * whole - 6 * line], axis=1), np.maximum(whole, line)


def where_they_meet(points, triangles, sex):
    """The line where the lips of a mesh meet (`parle_lips.mouth_line`) and how `tall` those of somebody of this sex are drawn, or None if there is no opening
    between them."""
    if len(parle_lips.slit_points({"tri": triangles}, points)) <= 12:
        return None
    return {**parle_lips.mouth_line({"tri": triangles}, points), "tall": LIPS_TALL[sex]}


def lips_in_place(line, points, unit):
    """Whether each point (n x 3, in the world) is near the lips that meet at `line` (`where_they_meet`), how far across them it is (0..1) and how far up (0
    the lower border, 0.5 where they meet, 1 the upper border)."""
    (low, high), taper = (share * unit for share in line["tall"][:2]), line["tall"][2]
    height = points[:, 2] - np.polyval(line["curve"], np.clip(points[:, 0], line["centres"][0], line["centres"][-1]) - line["middle"])
    front = np.polyval(line["depth"], np.clip(points[:, 0], line["centres"][0], line["centres"][-1]) - line["middle"])
    there = (np.abs(points[:, 0] - line["middle"]) < line["half"]) & (height > -1.5 * low) & (height < 2.5 * high) & (points[:, 1] < front + parle_lips.FRONT_M)
    across, up = np.full(len(points), 0.5), np.zeros(len(points))
    _, across[there], up[there] = parle_lips.lip_place(line, points[there], low, high, taper)
    return there, across, up


def in_lips(look, points, unit):
    """How far inside the border of its lips the points (n x 3) of a face are (eye distances, less than 0 outside) and which lie behind them, in the mouth."""
    line, (over, under) = look.lip_line, LIP_FREE
    low, high, taper = line["tall"]
    inside = parle_lips.lip_place(line, points, (low + under) * unit, (high + over) * unit, taper)[0] / unit
    x = np.clip(points[:, 0], line["centres"][0], line["centres"][-1]) - line["middle"]
    behind = points[:, 1] > np.polyval(line["depth"], x) + parle_lips.FRONT_M
    behind &= (np.abs(points[:, 0] - line["middle"]) < line["half"]) & (np.abs(points[:, 2] - np.polyval(line["curve"], x)) < 0.12 * unit)
    return inside, behind


def half_mouth(look, middle, height):
    """How far the opening between the lips goes to either side of its `middle` (metres), about this `height`: the edge of the mesh there, or None without one.
    `parle_lips.mouth_line` asks for it so far under the nose, and of a mouth whose corners a step has raised it took three quarters."""
    unit = float(np.linalg.norm(look.left - look.right))
    corner = look.place[look.triangles[~look.lining[look.triangles].any(axis=1)]]
    sides, count = np.unique(np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
    edge = look.points[look.first[np.unique(sides[count == 1])]]
    aside = np.abs(edge[:, 0] - middle)
    beside = (np.abs(edge[:, 2] - height) < 0.25 * unit) & (edge[:, 1] < look.mouth[1] + 0.5 * unit) & (aside < 0.6 * unit)
    return float(aside[beside].max()) if beside.any() else None


def hidden_lips(look):
    """What a shut mouth hides of the skin round it: how deep each point lies behind what is seen from the front (n, eye distances), and which faces are
    hidden, or so squeezed that they are as good as that (t of bool)."""
    unit, fine = float(np.linalg.norm(look.left - look.right)), 512
    off = (look.points - look.mouth) / unit
    near_by = (np.abs(off[:, 0]) < 0.48) & (np.abs(off[:, 2]) < 0.30) & (off[:, 1] < 0.45) & ~look.lining
    faces, seat = np.flatnonzero(near_by[look.triangles].all(axis=1)), off[:, [0, 2]] + 0.5
    corner = look.triangles[faces]
    texel, face, share = texels(seat[corner], fine, off[:, 1][corner])
    front = np.full(fine * fine, np.inf)
    front[texel] = (off[:, 1][corner[face]] * share).sum(axis=1)
    cell, deep = np.clip((seat[near_by] * fine).astype(int), 0, fine - 1), np.zeros(len(off))
    deep[near_by] = np.maximum(off[near_by, 1] - front[cell[:, 1] * fine + cell[:, 0]], 0)
    whole = np.linalg.norm(np.cross(off[corner[:, 1]] - off[corner[:, 0]], off[corner[:, 2]] - off[corner[:, 0]]), axis=1) / 2
    seen = np.bincount(face, minlength=len(faces)) / fine ** 2
    hidden = np.zeros(len(look.triangles), bool)
    hidden[faces[(seen < POCKET_HOLDS[1] * whole) & (deep[corner].max(axis=1) > 0.012)]] = True
    return deep, hidden


def mouth_pocket(look, deep, hidden):
    """The places on the map of the corners of all faces (as `look.uv`) with the `hidden` ones round the mouth on their patch (`POCKET`), or None if something
    lies there already."""
    (left, bottom, wide, tall), uv = POCKET, look.uv.copy()
    rest, unit = uv[look.loops[~hidden]], float(np.linalg.norm(look.left - look.right))
    if ((rest.max(axis=1) > (left, bottom)) & (rest.min(axis=1) < (left + wide, bottom + tall))).all(axis=1).any():
        return None
    there, _, up = held(look.lip_side, *lips_in_place(look.lip_line, look.points, unit))
    shown = np.zeros(len(look.first), bool)
    shown[look.place[look.triangles[~hidden]]] = True
    shown = shown[look.place] & there
    inward = np.where(shown, POCKET_LINE * np.clip(1 - np.abs(up - 0.5) / 0.25, 0, 1), POCKET_LINE + (1 - POCKET_LINE) * smooth(*WET, deep))
    aside, corner = np.abs(look.points[:, 0] - look.mouth[0]) / look.mouth_half / unit, look.triangles[hidden]
    uv[look.loops[hidden]] = pocket_uv(inward[corner], aside[corner], look.lip_side[corner].sum(axis=1, keepdims=True) > 0)
    return uv


def pocket_uv(inward, aside, upper):
    """Where on the patch of what a shut mouth hides a place lies that is so far in and so far aside (as `in_pocket` tells them), and `upper` of the upper lip.
    The halves of the two lips mirror one another, so that they meet in what is the same on both, the skin past the corner of the mouth."""
    (left, bottom, wide, tall), rim = POCKET, POCKET_RIM / SIZE
    along = rim + np.clip(aside / POCKET_HOLDS[0], 0, 1) * (tall / 2 - rim)
    return np.stack([left + rim + inward * (wide - 2 * rim), bottom + np.where(upper, tall - along, along)], axis=-1)


def held(side, there, across, up):
    """A place on the lips (as `lips_in_place` tells it) with neither lip going past the line where they meet, `side` being 1 on the upper one and
    -1 on the lower one: what of one is under the other stays as dark as the line, and is seen when the mouth opens."""
    return there, across, np.where(side > 0.5, np.maximum(up, 0.5), np.where(side < -0.5, np.minimum(up, 0.5), up))


def in_pocket(uv, look=None):
    """Which places of the map (n x 2) are on the patch of what a shut mouth hides, how far in each is (0..1), how far aside (times half the opening), and which
    are of the upper lip. None are for a `look` whose map had something else there (`with_mouth`): that was the cheek of the people of `toon_start`, who got a
    red streak beside the mouth."""
    (left, bottom, wide, tall), rim = POCKET, POCKET_RIM / SIZE
    upper, along = uv[:, 1] > bottom + tall / 2, np.minimum(uv[:, 1] - bottom, bottom + tall - uv[:, 1])
    x, y = (uv[:, 0] - left - rim) / (wide - 2 * rim), (along - rim) / (tall / 2 - rim)
    there = (uv[:, 0] > left) & (uv[:, 1] > bottom) & (uv[:, 1] < bottom + tall) & getattr(look, "has_pocket", True)
    return there, np.clip(x, 0, 1), np.clip(y, 0, 1) * POCKET_HOLDS[0], upper


def lip_pieces(look, middle, height, half):
    """Which faces of the skin are round the mouth (t of bool), and of which lip each point is (n: 1 the upper one, -1 the lower one, 0 neither). The two hang
    together only past the corners of the mouth, so without the faces there each is a piece of its own; a mouth a little to one side (Dona Marta's, by half
    a millimetre) needs more of its corner left out. `middle`, `height`, `half`: of the opening."""
    unit = float(np.linalg.norm(look.left - look.right))
    x, z = np.abs(look.points[:, 0] - middle) / half, (look.points[:, 2] - height) / unit
    near_by = (x < ROOM_HOLDS[0]) & (z > -ROOM_HOLDS[1]) & (z < ROOM_HOLDS[2]) & (look.points[:, 1] < look.mouth[1] + 0.3 * unit) & ~look.lining
    for reach in (0.97, 0.92, 0.86, 0.78, 0.68):
        between = look.place[look.triangles[(near_by & (x < reach))[look.triangles].all(axis=1)]]
        piece, side = np.arange(len(look.first)), np.zeros(len(look.first))
        for _ in range(len(between)):
            before = piece.copy()
            np.minimum.at(piece, between.ravel(), np.repeat(piece[between].min(axis=1), 3))
            if (piece == before).all():
                break
        for one in np.unique(piece[between]):
            among = np.unique(between[piece[between[:, 0]] == one])
            side[among] = 1 if z[look.first[among]].mean() > 0 else -1
        if (side > 0).any() and (side < 0).any():
            return near_by[look.triangles].all(axis=1), side[look.place]
    return near_by[look.triangles].all(axis=1), np.zeros(len(look.points))


def to_the_front(look):
    """Which faces a viewer in front of the character can see, if nothing is before them (t of bool)."""
    corner = look.points[look.triangles]
    way = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    return way[:, 1] < -0.15 * np.linalg.norm(way, axis=1)


def where_lips_meet(look, seen):
    """The line of the mouth (`where_they_meet`) with its height where the two lips are seen to meet from the front: the edge of the mesh between
    them, which that goes by, is rolled in, and the line drawn there ran over the middle of the lower lip."""
    line, unit, fine = look.lip_line, float(np.linalg.norm(look.left - look.right)), 512
    half = look.mouth_half * unit
    line = {**line, "half": half * LIP_CORNER}
    flat = np.stack([(look.points[:, 0] - line["middle"]) / half / 2 + 0.5, (look.points[:, 2] - np.polyval(line["curve"], 0)) / unit + 0.5], axis=1)
    whose = (look.lip_side[look.triangles] > 0).all(axis=1)
    near_by = np.full((2, fine * fine), np.inf)
    for number, some in enumerate((np.flatnonzero(seen & whose), np.flatnonzero(seen & ~whose))):
        texel, face, share = texels(flat[look.triangles[some]], fine)
        near_by[number][texel] = (look.points[look.triangles[some[face]], 1] * share).sum(axis=1)
    over = (near_by[0] < near_by[1]).reshape(fine, fine)
    columns = np.flatnonzero(over.any(axis=0) & (np.abs(np.arange(fine) / fine - 0.5) < 0.485))
    if len(columns) < 40:
        return line
    across = ((columns + 0.5) / fine - 0.5) * 2 * half
    row = over[:, columns].argmax(axis=0)
    height = (row / fine - 0.5) * unit + np.polyval(line["curve"], 0)
    # How far back the lips may lie: as the deeper of the two is there, for the lower one shows some of the way it goes in under the upper.
    under = near_by[1].reshape(fine, fine)[np.maximum(row - 1, 0), columns]
    deep = np.where(np.isfinite(under), under, near_by[0].reshape(fine, fine)[row, columns])
    return {**line, "centres": across[[0, -1]] + line["middle"], "curve": parle_lips.steady_fit(across, height), "depth": parle_lips.steady_fit(across, np.maximum(deep, np.polyval(line["depth"], across)))}


def mouth_room(look, seen):
    """The places on the map of the corners of all faces (as `look.uv`) with those round the mouth on room of their own (`ROOM`), as they are seen from the
    front, or None if something lies there already. `seen`: which faces those are (t of bool)."""
    line, unit = look.lip_line, float(np.linalg.norm(look.left - look.right))
    x, z = (look.points[:, 0] - line["middle"]) / look.mouth_half / unit, (look.points[:, 2] - look.mouth_height) / unit
    z = z + ROOM_GAP * np.clip(1 - np.abs(x / 0.97) ** 6, 0, 1) * (look.lip_side > 0)
    (left, bottom, wide, tall), (side, low, high) = ROOM, ROOM_HOLDS
    rim, uv = ROOM_RIM / SIZE, look.uv.copy()
    rest = uv[look.loops[~seen]]
    if ((rest.max(axis=1) > (left, bottom)) & (rest.min(axis=1) < (left + wide, bottom + tall))).all(axis=1).any():
        return None
    at = np.stack([left + rim + (x / side + 1) / 2 * (wide - 2 * rim), bottom + rim + (z + low) / (low + high + ROOM_GAP) * (tall - 2 * rim)], axis=1)
    uv[look.loops[seen]] = at[look.triangles[seen]]
    return uv


def with_mouth(look):
    """Puts into what `gathered` read which lip is which, where they are seen to meet, the faces round them on room of their own on the map, and the faces a
    shut mouth hides on their patch. Gives back what it could not do, in words, or None."""
    said, unit, line = [], float(np.linalg.norm(look.left - look.right)), look.lip_line
    middle, height = (look.mouth[0], look.mouth[2]) if line is None else (line["middle"], float(np.polyval(line["curve"], 0)))
    half = None if line is None else half_mouth(look, middle, height)
    if half is None:
        look.lip_line, look.lip_side = None, np.zeros(len(look.points))
        return "skin: no opening found between the lips: they are left the colour of the skin, and what is inside them too"
    near_by, look.lip_side = lip_pieces(look, middle, height, half)
    deep, hidden = hidden_lips(look)
    look.mouth_height, look.mouth_half = height, half / unit
    seen = near_by & to_the_front(look)
    look.lip_line = where_lips_meet(look, seen)
    roomy = mouth_room(look, seen)
    said += ["something lies where the mouth would get room of its own on the map: the lips are painted on the face"] if roomy is None else []
    look.uv = look.uv if roomy is None else roomy
    pocket = mouth_pocket(look, deep, hidden)
    said += ["something lies where the inside of the lips would get its patch on the map: it stays as it was"] if pocket is None else []
    look.uv, look.has_pocket = (look.uv, False) if pocket is None else (pocket, True)
    return "skin: " + "; ".join(said) if said else None


def shown_colour(look, some, read, uv=None):
    """The colour a viewer in front sees on some of the faces (t of bool): the median of each part of it, every face counting by the area it shows. `read`
    gives a map at places of it, `uv` is where the corners of the faces lie on that one, if not where they do now."""
    corner = look.points[look.triangles[some]]
    shown = np.maximum(-np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])[:, 1], 0)
    out = []
    for column in read((look.uv if uv is None else uv)[look.loops[some]].mean(axis=1)).T:
        order = np.argsort(column)
        share = np.cumsum(shown[order])
        out.append(column[order][np.searchsorted(share, share[-1] / 2)])
    return np.array(out)


def own_colour(look, places, read, uv=None):
    """The colour of the front of a face (`shown_colour`) without its edges, as `toon_bench.skin_look` counts it: the lips, the lids and the shadows are
    outvoted."""
    middle, facing = places[look.triangles].mean(axis=1), -look.normals[look.triangles].mean(axis=1)[:, 1]
    front = (facing > 0.35) & (middle[:, 0] < 0.95) & (middle[:, 2] < 0.8) & (middle[:, 2] > on_face([look.chin], look.right, look.left)[0, 2] + 0.1) & (middle[:, 1] < 0.25)
    return shown_colour(look, front & ~look.lining[look.triangles].any(axis=1), read, uv)


def face_spots(look, places, read=None, own=None):
    """The faces of the forehead and those of the flat of the cheeks (`FOREHEAD_AT`, `CHEEK_AT`): two rows of t bools. With the old map (`read`) and the
    `own` colour of the skin only those that were skin on it, and none where most were not: a fringe or a beard painted there says nothing of the skin."""
    marks = on_face([look.nose, look.mouth, look.chin], look.right, look.left)
    middle, facing = by_marks(places, *marks[:, 2])[look.triangles].mean(axis=1), -look.normals[look.triangles].mean(axis=1)[:, 1]
    head = (look.share_head[look.triangles].mean(axis=1) > 0.5) & (facing > 0.35)
    found = [head & (middle[:, 0] >= side[0]) & (middle[:, 0] < side[1]) & (middle[:, 2] > up[0]) & (middle[:, 2] < up[1]) for side, up in (FOREHEAD_AT, CHEEK_AT)]
    if read is None:
        return found
    skin = lch(read(look.came[look.loops].mean(axis=1)))[:, 0] > HAIR_DARK * lch(own)[0]
    return [some & skin & ((some & skin).sum() > some.sum() / 2) for some in found]


def neck_spot(look, places, read=None, own=None):
    """The faces of the front of the neck (`NECK_AT`, t bools), as `face_spots` tells those of the face."""
    chin, middle = on_face([look.chin], look.right, look.left)[0, 2], places[look.triangles].mean(axis=1)
    found = (look.share_head[look.triangles].mean(axis=1) < 0.5) & (middle[:, 0] < NECK_AT[0]) & (middle[:, 2] > chin - NECK_AT[1]) & (look.normals[look.triangles].mean(axis=1)[:, 1] < -0.5)
    if read is None:
        return found
    skin = lch(read(look.came[look.loops].mean(axis=1)))[:, 0] > HAIR_DARK * lch(own)[0]
    return found & skin & ((found & skin).sum() > found.sum() / 2)


def light_to_keep(off):
    """How much lighter all of a face has to be for places of it that are now `off` points lighter than they were (less than 0: darker) to be within KEPT of
    that: no more than it takes, and if they lie too far apart, so that the two worst are as far off."""
    low, high = max(-KEPT - one for one in off), min(KEPT - one for one in off)
    return (low + high) / 2 if low > high else min(max(0.0, low), high)


def painted(look):
    """The colour map (SIZE x SIZE x 3, rows from the bottom) and the roughness map (ROUGH_SIZE squared) of a skin, from what `gathered` read off a
    body, and the tone it was painted on. Leaves in `look.thick` how thick a beard stands at each point (0..1)."""
    sex = look.sex
    texel, face, share = texels(look.uv[look.loops], SIZE)
    of = lambda values: (np.asarray(values, float)[look.triangles[face]] * share).sum(axis=1)
    where = np.stack([(texel % SIZE + 0.5) / SIZE, (texel // SIZE + 0.5) / SIZE], axis=1)
    here = (look.points[look.triangles[face]] * share[..., None]).sum(axis=1)
    unit = float(np.linalg.norm(look.left - look.right))
    places = on_face(look.points, look.right, look.left)
    old = np.asarray(look.map, float)[:, :, :3]
    tall, wide = old.shape[:2]
    read = lambda uv: old[np.clip((uv[:, 1] * tall).astype(int), 0, tall - 1), np.clip((uv[:, 0] * wide).astype(int), 0, wide - 1)]

    own = own_colour(look, places, read, look.came)

    head = look.share_head
    in_front = smooth(1.1, 0.5, places[:, 1]) * head
    marks = on_face([look.nose, look.mouth, look.chin], look.right, look.left)
    face_of = by_marks(places, *marks[:, 2])
    nose = spot(face_of, (0.0, marks[0, 1], -1.0), NOSE[0]) * in_front
    ear, bare = ear_shares(look, head)
    lids = lid_share(look.points, look.rims, unit) * head
    blush = np.maximum.reduce([spots(face_of, FACE["blush"], sex) * in_front, nose * NOSE[1][sex], ear * EAR_BLUSH[sex], look.joint_blush, lids * LIDS[sex][1]])
    glow = spots(face_of, FACE["glow"], sex) * in_front
    shut = np.clip((OPEN_FROM - look.open) / OPEN_FROM, 0, 1) * (1 - LID_HOLLOW * smooth(0, 0.5, lids))
    shut *= 1 - MOUTH_CLEAR[1] * spot(face_of, (0.0, marks[1, 1], -2.0), MOUTH_CLEAR[0]) * in_front
    shut *= 1 - UNDER_CHIN[2] * spot(places - (0, 0, marks[2, 2]), *UNDER_CHIN[:2])
    # What a table shades and what the hollows shade do not add up: a hollow under a shaded cheek would come out a stain.
    neck, face_shade, deep = spot(places - (0, 0, marks[2, 2]), *NECK[:2]), np.maximum(spots(face_of, FACE["shade"], sex) * head * (ear < 0.5), lids * LIDS[sex][0]), smooth(0.55, 0.95, shut)
    shade = lambda much: np.maximum.reduce([smooth(0, 0.62, shut), face_shade, much * neck])

    # The hair painted on the old map, drawn anew where it was; a beard ends on a line under the jaw and leaves the lips and the inside of the mouth free.
    (beard, other, strands, thick), (of_beard, of_other) = painted_hair(look, read, own, marks, bare)
    look.thick = np.zeros(len(look.points))
    ball, clear = on_ball(here, look), smooth(0.7, 0.4, of(bare))
    beard, other, strands = sampled(beard, ball), sampled(other, ball) * clear, sampled(strands, ball)
    of_other = None if of_other is None else hair_tone(of_other)
    if look.old_hair == "behind" and look.hair is not None:
        other, of_other = of(under_hair(look, face_of)) * clear, look.hair
    if of_beard is not None:
        beard = beard * clear
        look.thick = sampled(thick, on_ball(look.points, look)) * smooth(0.7, 0.4, bare) * (head > 0.5) * ~look.lining
        if look.lip_line is not None:
            inside, behind = in_lips(look, here, unit)
            beard = beard * smooth(0.018, 0.002, inside) * ~behind
            inside, behind = in_lips(look, look.points, unit)
            look.thick = look.thick * smooth(*LIPS_THIN, -inside) * ~behind
        of_beard = look.hair if look.hair is not None else hair_tone(of_beard)
        pocket, _, aside, _ = in_pocket(where, look)
        beard = np.where(pocket, smooth(0.95, 1.10, aside), beard)
    cover, over_it = np.maximum(beard, other), other * (1 - beard)
    hair = sum(much[:, None] * tone for much, tone in ((beard, of_beard), (over_it, of_other)) if tone is not None)
    hair = hair / np.maximum(beard + over_it, 1e-6)[:, None]

    # The lips have a line and a shade of their own: that of the slit between them would come out as teeth along it.
    lip, across, up = np.zeros(len(here), bool), np.full(len(here), 0.5), np.zeros(len(here))
    if look.lip_line is not None:
        lip, across, up = held(of(look.lip_side), *lips_in_place(look.lip_line, here, unit))
    pocket, inward, aside, upper = in_pocket(where, look)
    across[pocket], lip[pocket] = 0.5 + np.clip(aside[pocket], 0, 1) / 2, True
    up[pocket] = 0.5 + np.where(upper, 0.25, -0.25)[pocket] * (1 - np.clip(inward[pocket] / POCKET_LINE, 0, 1))
    under = np.clip((inward - POCKET_LINE) / (1 - POCKET_LINE), 0, 1)
    # Out at the corner of the mouth the patch of what is hidden turns into skin, a little shaded, and what lies deep last: there an opening mouth spreads
    # slivers of it between the faces of the cheek, and dark ones were claws.
    corner = smooth(0.90 + 0.05 * under, 1.04 + 0.14 * under, aside)
    added, lipness = lip_tone(across, up, sex)
    added[~lip], lipness[~lip] = 0, 0
    skin = (1 - lipness) * ~pocket
    nails = nail_share(where)
    under_chin, shaded = NECK[2][sex], lambda much: np.where(pocket, 0.3 * corner, of(shade(much)) * skin)
    shares = [(SHADE, shaded(under_chin)), (DEEP, of(deep) * skin), (BLUSH, of(blush) * skin), (GLOW, of(glow) * skin), (PALE, of(look.palm) * ~pocket), (NAIL, nails)]
    if look.old:
        middle = (look.right + look.left) / 2
        rims = [(rim[:, [0, 2]] - middle[[0, 2]]) / unit for rim in look.rims]
        shares.append((AGED, age_share((here - middle) / unit, marks, look.nose_half, look.mouth_half, rims, sex) * (of(head) > 0.5) * skin))
    inside = of(look.lining.astype(float)) > 0.5
    down = smooth(*THROAT, (here[:, 1] - look.mouth[1]) / unit) * inside
    within = np.array(INSIDE[0]) + (np.array(INSIDE[1]) - INSIDE[0]) * down[:, None]
    faces = np.flatnonzero(look.lining[look.triangles].all(axis=1))
    if len(faces):
        had = np.median(lch(read(look.came[look.loops[faces]].mean(axis=1)))[:, 0])
        gets = np.median(INSIDE[0][0] + (INSIDE[1][0] - INSIDE[0][0]) * smooth(*THROAT, (look.points[look.triangles[faces], 1].mean(axis=1) - look.mouth[1]) / unit))
        within[:, :2] *= min(had / gets, INSIDE_MOST / gets, 1)
    wet = np.where(inside, 1.0, smooth(0, 1, under) * pocket * (1 - corner))
    covered = np.zeros(SIZE * SIZE, bool)
    covered[texel] = True

    # The face as a viewer sees it, blush and shade and all, is what has to be as light as the person's own: so the tone under it is found by looking.
    aim = drawn_tone(own, sex)

    def shown(rows, tone):
        """The colours of some of the texels on this tone."""
        toned = laid(tone, [(thing, much[rows]) for thing, much in shares]) + added[rows] * (tone[0] / 75, tone[1] / 32, 1)
        toned += (within[rows] - toned) * wet[rows, None]
        colour = rgb(toned)
        if cover.any():
            # The hair takes half of the shade and the light of the skin under it, and a trace of the strands it had.
            tuft = hair[rows].copy()
            tuft[:, 0] += strands[rows] + tuft[:, 0] * (toned[:, 0] / tone[0] - 1) / 2
            colour = colour * (1 - cover[rows, None]) + rgb(np.maximum(tuft, (3, 0, -360))) * cover[rows, None]
        return colour

    number = np.zeros(SIZE * SIZE, int)
    number[texel] = np.arange(len(texel))
    row_at = lambda uv: number[np.clip((uv[:, 1] * SIZE).astype(int), 0, SIZE - 1) * SIZE + np.clip((uv[:, 0] * SIZE).astype(int), 0, SIZE - 1)]
    tone, image = aim.copy(), np.zeros((SIZE * SIZE, 3))
    seen = lambda uv: shown(row_at(uv), tone)
    for turn in range(5):
        tone += aim - lch(own_colour(look, places, seen))
        if turn == 2:
            off = [(lch(shown_colour(look, some, seen)) - lch(shown_colour(look, some, read, look.came)))[0] for some in face_spots(look, places, read, own) if some.any()]
            aim[0] += light_to_keep(off) if off else 0
    # A neck that was darker than this shade makes it gets more of it, one that was lighter less.
    throat = neck_spot(look, places, read, own)
    for turn in range(3 if throat.any() else 0):
        off = lch(shown_colour(look, throat, seen))[0] - lch(shown_colour(look, throat, read, look.came))[0]
        under_chin = np.clip(under_chin + (off - np.clip(off, -KEPT, KEPT)) / (-SHADE[0] * tone[0] / 75), 0, 1)
        shares[0] = SHADE, shaded(under_chin)
    image[texel] = shown(np.arange(len(texel)), tone)
    image = filled(image.reshape(SIZE, SIZE, 3), covered.reshape(SIZE, SIZE), rgb(tone))

    smoother = SMOOTH["glow"] * of(glow) + SMOOTH["nose"] * of(nose)
    smoother = np.maximum.reduce([smoother * (1 - cover), SMOOTH["lips"][sex] * lipness, SMOOTH["nails"] * nails])
    rough = np.zeros((SIZE * SIZE, 1))
    rough[texel, 0] = ROUGH - smoother
    rough = filled(rough.reshape(SIZE, SIZE, 1), covered.reshape(SIZE, SIZE), ROUGH)
    step = SIZE // ROUGH_SIZE
    rough = rough.reshape(ROUGH_SIZE, step, ROUGH_SIZE, step).mean(axis=(1, 3))[:, :, None]
    return image, rough, tone


# ---- what the paint reads off a body

def hand_side(joints, side):
    """Which way the back of a hand looks: away from where the fingers curl to (the middle joint of a finger that rests a little bent stands out on it)."""
    root, bend, end = (np.asarray(joints[f"{side}Hand{finger}{number}"], float) for finger, number in (("Middle", 1), ("Middle", 2), ("Middle", 4)))
    along = (end - root) / max(np.linalg.norm(end - root), 1e-9)
    out = (bend - root) - along * float((bend - root) @ along)
    return out / max(np.linalg.norm(out), 1e-9)


def joint_shares(points, normals, joints, hands):
    """The blush of the knuckles, finger tips, elbows and knees, and how much of each point is palm (both n, 0..1). `hands` is how much of each point
    follows either hand, by side."""
    blush, palm = np.zeros(len(points)), np.zeros(len(points))
    for side in ("Left", "Right"):
        if f"{side}HandMiddle4" in joints:
            back = hand_side(joints, side)
            facing = normals @ back
            for finger in FINGERS:
                for name, (reach, most) in JOINTS.items():
                    far = np.linalg.norm(points - (joints[f"{side}{name.format(finger)}"] + back * reach * 0.5), axis=1) / reach
                    blush = np.maximum(blush, most * np.exp(-far ** 2) * smooth(-0.1, 0.5, facing) * hands[side])
            for finger in FINGERS + ("Thumb",):
                far = np.linalg.norm(points - joints[f"{side}Hand{finger}4"], axis=1) / TIP_REACH
                blush = np.maximum(blush, TIP_BLUSH * np.exp(-far ** 2) * hands[side])
            palm = np.maximum(palm, smooth(0.1, 0.7, -facing) * hands[side])
        for name, (reach, most) in LIMBS.items():
            if f"{side}{name}" in joints:
                away = 1.0 if name == "ForeArm" else -1.0
                far = np.linalg.norm(points - joints[f"{side}{name}"], axis=1) / (reach * 1.4)
                blush = np.maximum(blush, most * np.exp(-far ** 2) * smooth(-0.1, 0.7, away * normals[:, 1]))
    return blush, palm


def brow_colour(pixels):
    """The colour of the eyebrows from their map (rows x columns x 3 or 4): the median of what is not see-through."""
    pixels = np.asarray(pixels, float)
    solid = pixels[:, :, 3] > 0.5 if pixels.shape[2] == 4 else np.ones(pixels.shape[:2], bool)
    return np.median(pixels[solid][:, :3], axis=0) if solid.any() else None


def worn_hair(scene):
    """The tone (lightness, strength, angle) of the hair a person will wear: of the palette of its style, or with none of the map of the hair they came with.
    None for a head without hair."""
    colour = toon_hair.colour_of(scene.name, scene.who)
    if colour is None:
        maps = [brow_colour(scene.read_map(obj)) for obj in scene.hair if scene.image(obj)]
        colour = next((one for one in maps if one is not None), None)
    return None if colour is None else lch(colour)


def half_nose(places, normals, sides, nose):
    """How far the wings of a nose stand to either side (eye distances): what looks sideways at the height of its tip. `sides` is -1 or 1 for each point."""
    wing = places[(np.abs(places[:, 2] - nose[2]) < 0.12) & (places[:, 1] < -0.05) & (normals[:, 0] * sides > 0.75) & (places[:, 0] < 0.45), 0]
    return float(wing.max()) if len(wing) else 0.27


def gathered(scene):
    """Everything `painted` needs of the body of a character, as arrays."""
    body = scene.body
    triangles, loops = scene.triangles(body)
    uv = np.empty(2 * len(body.data.loops))
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    points, normals, place = scene.points(body), scene.normals(body), scene.places(body)
    first = np.full(place.max() + 1, -1)
    first[place[::-1]] = np.arange(len(place))[::-1]
    at = np.zeros((len(points), 2))
    at[triangles.ravel()] = uv[loops.ravel()]
    marks, edges, joints = scene.marks(), scene.edges(body), scene.joints()
    tree, balls = scene.tree(body), scene.balls()
    ray = lambda start, way, reach: tree.ray_cast(start, way, reach)[3]
    seen = openness(points[first], normals[first], ray, RAY_REACH * marks.head)
    seen = evened(seen, edges, EVEN_ROUNDS)[place]
    lip, line = np.array([(np.asarray(marks.nose) + marks.chin) / 2]), where_they_meet(points, triangles, scene.sex)
    if line is not None:
        lip = points[(np.abs(points[:, 0] - line["middle"]) < 0.1 * marks.unit) & (np.abs(points[:, 2] - np.polyval(line["curve"], 0)) < 0.06 * marks.unit)]
    mouth = np.array([marks.nose[0], lip[:, 1].min(), (lip[:, 2].min() + lip[:, 2].max()) / 2])
    hands = {side: scene.share(body, f"{side}Hand") for side in ("Left", "Right")}
    blush, palm = joint_shares(points, normals, joints, hands)
    places, tip = (on_face(some, marks.right, marks.left) for some in (points, [marks.nose]))
    sides = np.sign(points[:, 0] - (marks.right[0] + marks.left[0]) / 2)
    look = SimpleNamespace(sex=scene.sex, old=scene.old, points=points, normals=normals, triangles=triangles, loops=loops, uv=uv, came=uv, at=at, place=place, first=first, edges=edges,
                           right=marks.right, left=marks.left, nose=marks.nose, mouth=mouth, chin=marks.chin, nose_half=half_nose(places, normals, sides, tip[0]), mouth_half=0.33,
                           lip_line=line, rims=openings(points, first, place, triangles, at, balls, marks.unit), share_head=scene.share(body, "Head"), lining=scene.lining(), open=seen,
                           joint_blush=blush, palm=palm, map=scene.read_map(body), brow=brow_colour(scene.read_map(scene.brows)) if scene.image(scene.brows) else None,
                           old_hair=toon_hair.paint_left(scene.name, scene.who), hair=worn_hair(scene),
                           may_beard=scene.sex != "female" or bool((scene.who or {}).get("beard")))
    said = with_mouth(look)
    if said:
        scene.say(said)
    return look


def lifted(look):
    """The step (n x 3, metres) of each point of the skin under a beard: out along its normal, one step for all the points of a place."""
    return THICK * (look.thick[:, None] * look.normals)[look.first][look.place]


def stand_off(scene, look):
    """Lifts the skin under a beard, at rest and in every shape key alike, so that each expression carries it."""
    if look.thick.any():
        scene.move(scene.body, lifted(look))


def apply(scene):
    look = gathered(scene)
    image, rough, tone = painted(look)
    body, shader = scene.body, scene.shader(scene.body)
    body.data.uv_layers.active.data.foreach_set("uv", look.uv.astype(np.float32).ravel())
    stand_off(scene, look)
    for link in [link for link in shader.id_data.links if link.to_socket == shader.inputs["Normal"]]:
        shader.id_data.links.remove(link)
    scene.write_map(body, image)
    shader.inputs["Roughness"].default_value = ROUGH
    scene.write_map(body, np.repeat(rough, 3, axis=2), "Roughness", name=f"toon-rough-{scene.name}")
    shader.inputs["Specular IOR Level"].default_value = 0.5
    if scene.teeth is not None and scene.image(scene.teeth):
        teeth, back, (triangles, loops), uv = scene.read_map(scene.teeth)[:, :, :3], scene.points(scene.teeth)[:, 1], scene.triangles(scene.teeth), np.empty(2 * len(scene.teeth.data.loops))
        scene.teeth.data.uv_layers.active.data.foreach_get("uv", uv)
        scene.write_map(scene.teeth, lit_teeth(teeth, how_far_back(uv.reshape(-1, 2)[loops], ((back - back.min()) / scene.marks().unit)[triangles], len(teeth))))
    scene.say("skin painted on lightness", round(float(tone[0]), 1), "strength", round(float(tone[1]), 1), "angle", round(float(tone[2]), 1), "hue", round(hue(rgb(tone)), 1))
