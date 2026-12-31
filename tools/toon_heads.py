"""
    License information: data/licenses/makehuman_license.txt

    The cartoon style of our two standard heads, a woman and a man (`toon_start` asks for them). All of it is ours: MakeHuman's own free targets in the shares of `STYLE`, and a few rules
    of space on top of them, each with a number that was chosen BY EYE, in December 2026. `FORM` and `TARGETS` were set by hand, in round numbers of our own handles, with the characters of the game beside them that these are to resemble: alike, not
    copied. None of the points, surfaces, pictures or measures of those stands here.

        points = styled(points, sex)          # the plain young person of MakeHuman, helpers and all (metres, y up, the face to +z) -> the same points with the head of the style
        STYLE[sex]                            # what this one is like: the numbers of its rules, in eye distances (the distance between the two eyes)
        LOOK[sex]                             # the eyes, lids, lashes and eyebrows, as `toon_eyes` lays them

    What the style wants (told in words by the manager, shaped here by eye on our own heads): stylised grown-ups, friendly at a glance. The woman has a large round head with a short lower face, full
    cheeks and a small round chin on a slim neck, large eyes rather wide apart with a light iris, a small button of a nose, a calm mouth in a natural rose and thin high brows. The man has planes
    instead: flat cheeks, a corner in the jaw, a firm chin, a neck narrower than the jaw, smaller eyes with a straight upper lid under thick low brows, a straight nose and a thin broad mouth in
    the colour of his skin. Both have the ear near the middle of the depth of the head and matt skin with a warm blush. `PEOPLE` are six who keep to it and have little else in common.

    How it goes, step by step, each rule told in the measures of the head as the step before left it (`shape.measured`):
      1. the targets; 2. the ears, whose net is coarse, are made round (`round_ears`); 3. small folds of a real face go (`smoothed`); 4. `RULES`: what the sliders can do (`more`), ears and jaw,
      the heights of nose, mouth and chin, the breadth of nose and mouth, the cheeks, and last the outline of the lower face as one curve (`outline`); 5. what is left of folds and holes beside
      the nose, round the eyes and under the lip is evened out; 6. the head as a whole larger on its neck; 7. the lips meet (`lips_shut`), and the teeth stay behind them.
"""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_glb  # noqa: E402
from core.toon import shape  # noqa: E402
from core.toon.shape import bump, hill, line, rise  # noqa: E402

BOTH = lambda name, much: {f"{side}-{name}": much for side in "lr"}
IN = lambda folder, mix: {f"{folder}/{name}": much for name, much in mix.items()}
SKIN = 13380

# ---- the numbers of the style

STYLE = {
    "female": {
        "targets": {**IN("eyes", BOTH("eye-trans-out", 0.35)), "nose/nose-scale-horiz-decr": 0.5, "nose/nose-width2-decr": 0.3, "nose/nose-point-up": 0.2, "nose/nose-hump-decr": 0.6, "head/head-oval": 0.5},
        "more": {"nose_bridge": -0.8, "nose_root": -0.5, "nose_tip_big": 0.7, "nose_tip_up": 0.35, "nostrils": 0.3, "nose_wings": 0.4, "forehead_out": 0.5, "face_round": 0.4, "lip_upper": 0.4, "lip_lower": 0.5, "mouth_bow": 0.6},
        # How far under the eyes the tip of the nose, the line of the mouth and the foot of the chin are.
        "nose": 0.45, "mouth": 0.80, "chin": 1.32,
        # Half the breadth of the wings of the nose, how far its tip stands out before the eyes, half the breadth of the mouth.
        "wing": 0.195, "tip": 0.57, "corner": 0.310,
        # How much fuller the upper and the lower lip are drawn (up or down, and out).
        "upper": 0.0, "lower": 0.0, "pout": 0.0, "smile": 0.062, "mouth_out": -0.180, "chin_out": 0.185,
        # Breadth of the jaw at its corner and of the chin, against what they were; how far the cheeks come out; how much the face is smoothed (rounds).
        "jaw": 1.0, "chin_wide": 1.0, "cheek": 0.060, "smooth": 14, "under_lip": 0.8, "nostril": 2, "nose_soft": 1, "teeth": 0.74, "even": 24, "brow_bone": -0.050, "jaw_up": 0.17, "ears_ahead": 0.0,
        "outline": (0.42, 0.63, 0.81, 0.96, 1.06, 1.14, 1.19, 1.20),
        "relief": {}, "ears": 0.88, "ears_up": 0.06, "corner_out": 0.0, "head": 1.16, "neck": 0.82, "neck_long": 0.05, "skull": 0.08},
    "male": {
        "targets": {"nose/nose-scale-horiz-decr": 0.50, "nose/nose-width2-decr": 0.4, "nose/nose-point-width-decr": 0.4},
        "more": {"nose_tip_big": 0.1, "nose_tip_up": 0.25, "jaw_corner": 0.3, "cheeks_full": -0.7, "nose_bridge": 0.45, "nose_bridge_wide": 0.3, "nose_wings": -0.4, "lip_upper": -0.9, "lip_lower": -0.9, "cheekbones_out": 1.0, "brow_bone": 0.1, "under_chin": -0.4},
        "nose": 0.50, "mouth": 0.86, "chin": 1.32,
        "wing": 0.185, "tip": 0.66, "corner": 0.420,
        "upper": 0.0, "lower": 0.0, "pout": 0.0, "smile": 0.038, "mouth_out": -0.080, "chin_out": 0.135,
        "jaw": 1.00, "chin_wide": 1.12, "cheek": -0.030, "smooth": 8, "under_lip": 1.0, "nostril": 3, "nose_soft": 0, "teeth": 0.95, "even": 9, "brow_bone": 0.0, "jaw_up": 0.13, "ears_ahead": 0.0,
        "outline": (0.55, 0.79, 0.94, 1.01, 1.07, 1.12, 1.16, 1.17),
        "relief": {"ridge": (0.064, 0.58), "root": (0.0, 0.026), "hollow": 0.98, "root_soft": 0.02, "nose_soft": 0.070, "wing_soft": 0.042, "wing_top": 0.030, "flank": (0.046, -0.022),
                   "lips_flat": 0.72, "bow_dip": 0.06, "bow_peak": 0.04, "line_deep": 0.62, "corner_up": 0.014,
                   "cheek_plain": 40, "eye_plain": 45, "cheek_ball": (0.66, 0.70, 0.0), "chin_ball": (0.26, 0.015), "chin_size": (0.30, 0.30, 0.17), "chin_soft": 0.07, "jaw_line": (0.030, 0.06, 0.14), "jaw_under": 0.08}, "ears": 0.83, "ears_large": 0.98, "ears_top": 0.17, "ears_soft": 4, "ears_up": 0.0, "corner_out": 0.0, "head": 1.12, "neck": 0.75, "neck_long": 0.14, "skull": 0.03}}

# What each is about, for who changes one: `targets` in shares; "nose", "mouth", "chin", how far under the eyes these lie; "wing", "tip", "corner", half the breadth of the wings of the nose, how
# far its tip stands out before the eyes, half the breadth of the mouth; "upper", "lower", "pout", how much fuller the lips are (up, down, out); "smile", how far the corners go up at rest;
# "mouth_out", "chin_out", how far mouth and chin go ahead, "corner_out" how far the corner of the jaw goes aside, "ears_up" how much higher the ears sit; "jaw", "chin_wide", "ears", "head", "neck", sizes against what they were;
# "more", what sliders of the face do, by their names; "outline", half the breadth of the face at each of `LEVELS`; "ears_ahead", how much nearer the ears are; "jaw_up", how far the line of the jaw
# rises to the ear; "even", "nostril", "nose_soft", rounds of evening out the sides of the face, the holes of the nose and the nose; "teeth", the breadth of the rows of teeth.
# The eyes as `toon_eyes.LOOK` tells them, in numbers of our own. `lights`: how many of its two lights are painted into the map of an eye. They are painted because the game lays a light of its own only on
# eyes whose material is named as `toon_eyes.EYE_NAMES` says, which these are not: with both, a second and larger one would lie over the pupil.
LOOK = {
    "female": {"ball": 0.352, "ahead": 0.0, "inner": (-0.272, -0.034), "outer": (0.284, 0.036), "top": (0.158, 0.56, 0.62), "foot": (-0.156, 0.64, 0.60), "thick": (0.030, 0.016),
               "fold": (0.044, 0.018, 0.046, 0.0008), "iris": 0.162, "gaze": 0.022, "pupil": 0.46, "lash": (0.004, 0.014, 0.012),
               "brow": ((0.215, 0.372), (0.34, 0.408), (0.50, 0.428), (0.66, 0.412), (0.80, 0.352)), "brow_tall": (0.044, 0.058, 0.052, 0.036, 0.004), "brow_off": 0.010, "ring": (0.85, 0.82), "lights": 2, "glow": 0.10, "pupil_soft": 0.03, "wall": 0.08, "roll": (0.006, 0.0), "socket": 0.034, "reach": 0.165, "lashes": (7, 0.055, 0.009, 4, 0.024, 0.005)},
    "male": {"ball": 0.310, "ahead": 0.0, "inner": (-0.235, -0.014), "outer": (0.235, 0.004), "top": (0.098, 0.50, 0.50), "foot": (-0.098, 0.66, 0.60), "thick": (0.036, 0.016),
             "fold": (0.030, 0.006, 0.044, 0.0015), "iris": 0.124, "gaze": 0.006, "pupil": 0.50, "lash": (0.002, 0.004, 0.0),
             "brow": ((0.165, 0.214), (0.33, 0.236), (0.53, 0.268), (0.72, 0.288), (0.88, 0.240)), "brow_tall": (0.100, 0.128, 0.120, 0.086, 0.010), "lights": 2, "glow": 0.10, "pupil_soft": 0.03, "wall": 0.08, "roll": (0.005, 0.0), "socket": 0.024, "straight": 0.76, "reach": 0.140}}
# What is painted, by sex (sRGB; iris, brow and lash 0 to 1): the iris, the brow, the skin, the lips, the blush and how much of it there is, and how tall the lips are drawn over and under the line
# where they meet (eye distances).
PAINT = {
    "female": {"lip_way": {"form": ((0.150, 0.82, 1.5, 0.12), (0.172, 0.74, 2.2, 0.0, 0.80)), "soft": (0.040, 0.035), "fades": 0.50, "much": (0.85, 1.0), "line": (0.45, 1.0), "corner": 0.06}, "shade": {"hollow": 0.40, "hollow_at": 0.13, "hollow_wide": 0.52, "inner": 0.0, "lid": 0.12, "lid_tall": 0.28, "lid_edge": 0.25, "low_rim": 0.15, "side": 0.13, "nose": 0.32, "under": 0.05, "under_lip": 0.15, "under_lip_at": 0.185, "jaw": 0.30,
              "touch": (("tip", (0.0, 0.08), (0.17, 0.20), -0.05, 0.03), ("eyes", (0.24, -0.28), (0.46, 0.24), -0.04, 0.015)), "light": 0.3, "side_wide": 0.165, "bridge": 0.5, "neck": 0.98, "neck_tone": (0.86, 0.73, 0.73)}, "iris": (0.33, 0.37, 0.27), "brow": (0.27, 0.17, 0.12), "tone": (228, 183, 156), "lip": (212, 144, 127), "blush": (224, 140, 118), "much": 0.22, "lips": (0.092, 0.142)},
    "male": {"lip_way": {"form": ((0.125, 0.80, 1.6, 0.20), (0.155, 0.71, 2.2, 0.0, 0.80)), "soft": (0.020, 0.018), "fades": 0.35, "much": (0.80, 0.92), "line": (0.45, 0.98), "corner": 0.06}, "shade": {"hollow": 0.22, "under_lip": 0.0, "under_lip_at": 0.165, "jaw": 0.30, "bridge": 0.5, "inner": 0.0, "lid": 0.12, "lid_tall": 0.24, "lid_edge": 0.25, "low_rim": 0.15,
              "touch": (("tip", (0.0, 0.10), (0.20, 0.22), -0.06, 0.03), ("eyes", (0.0, 0.14), (0.26, 0.15), 0.05, -0.02), ("mouth", (0.0, -0.24), (0.28, 0.13), 0.05, -0.02), ("eyes", (0.24, -0.28), (0.46, 0.24), -0.01, 0.01)), "side": 0.16, "side_wide": 0.205, "side_at": (1.02, 0.98, 1.02), "nose": 0.16, "under": 0.05, "light": 0.2, "neck": 0.98, "neck_tone": (0.84, 0.72, 0.72)}, "iris": (0.25, 0.20, 0.14), "brow": (0.19, 0.13, 0.11), "tone": (214, 166, 137), "lip": (192, 134, 114), "blush": (212, 134, 112), "much": 0.15, "lips": (0.048, 0.070)}}


# The other two that were tried for each, by what they change (`python tools/toon_start.py <folder> --variant redonda`). Looked at from the front, three quarters and the side beside the one that
# was chosen.
VARIANTS = {
    "redonda": {"female": ({"nose": 0.38, "mouth": 0.72, "chin": 1.16, "wing": 0.185, "tip": 0.56, "corner": 0.250, "outline": (0.52, 0.78, 1.00, 1.16, 1.23, 1.25, 1.24, 1.22), "cheek": 0.13, "teeth": 0.60,
                            "head": 1.20, "more": {"nose_tip_big": 0.5, "lip_lower": 0.3}},
                           {"ball": 0.365, "top": (0.196, 0.54, 0.56), "foot": (-0.174, 0.60, 0.58), "iris": 0.182, "brow": ((0.225, 0.415), (0.34, 0.445), (0.49, 0.455), (0.63, 0.435), (0.75, 0.385)),
                            "brow_tall": (0.040, 0.052, 0.046, 0.030, 0.004)}),
                "male": ({"nose": 0.45, "mouth": 0.78, "chin": 1.22, "wing": 0.235, "tip": 0.64, "corner": 0.360, "outline": (0.60, 0.89, 1.08, 1.19, 1.22, 1.21, 1.20, 1.19), "cheek": 0.10, "corner_out": 0.0,
                          "even": 20, "neck": 0.86, "smile": 0.065, "more": {"jaw_corner": -0.9, "cheeks_full": 1.0, "cheekbones_out": -0.5, "nose_tip_big": 1.2, "brow_bone": -0.6, "nose_bridge": -0.5}},
                         {"ball": 0.325, "top": (0.128, 0.54, 0.56), "foot": (-0.120, 0.66, 0.60), "iris": 0.142, "brow": ((0.180, 0.290), (0.33, 0.325), (0.52, 0.340), (0.69, 0.318), (0.83, 0.255))})},
    "marcada": {"female": ({"nose": 0.46, "mouth": 0.88, "chin": 1.46, "wing": 0.160, "tip": 0.62, "corner": 0.345, "outline": (0.36, 0.55, 0.74, 0.92, 1.04, 1.10, 1.13, 1.15), "cheek": 0.0, "teeth": 0.76, "head": 1.10,
                            "more": {"nose_bridge": 0.0, "nose_root": -0.2, "nose_tip_up": 0.2, "cheekbones_high": 0.8, "cheekbones_out": 0.6, "lip_upper": 0.9, "lip_lower": 0.7}},
                           {"ball": 0.330, "inner": (-0.258, -0.042), "outer": (0.280, 0.048), "top": (0.130, 0.60, 0.66), "foot": (-0.118, 0.70, 0.62), "iris": 0.144, "gaze": 0.012, "lash": (0.005, 0.018, 0.026),
                            "brow": ((0.200, 0.285), (0.34, 0.338), (0.52, 0.392), (0.69, 0.396), (0.84, 0.325)), "brow_tall": (0.054, 0.066, 0.056, 0.036, 0.004)}),
                "male": ({"nose": 0.56, "mouth": 0.97, "chin": 1.56, "wing": 0.195, "tip": 0.72, "corner": 0.430, "outline": (0.46, 0.66, 0.82, 0.93, 0.99, 1.04, 1.08, 1.11), "chin_out": 0.160, "cheek": -0.06, "head": 1.07,
                          "more": {"nose_bridge": 0.6, "nose_tip_up": 0.0, "cheeks_full": -0.7, "cheekbones_out": 0.5, "skull_high": 0.3}},
                         {"top": (0.084, 0.50, 0.50), "foot": (-0.088, 0.66, 0.60), "iris": 0.116, "brow": ((0.165, 0.200), (0.34, 0.250), (0.56, 0.310), (0.74, 0.312), (0.88, 0.235)),
                          "brow_tall": (0.078, 0.094, 0.084, 0.056, 0.008)})}}


# Six people of our own in the same style, three women and three men, to see that it holds for faces that have little in common. Each is told by what it
# changes of the standard head of its sex: `head` as in `STYLE` ("more" and "targets" are added to those of the standard head), `eyes` as in `LOOK`, `paint` as in `PAINT`; `age`, how far the skin goes from
# MakeHuman's young person to its old one; `hair` (a head of hair of `toon_hair`, by the name it has there, and its colour at root and tip) and `shirt` are for the photograph alone. None is meant to be anybody.
PEOPLE = {
    "bia": {"sex": "female", "age": 0.0,          # about twenty: a round face, large dark eyes, a broad little nose, full lips, brown skin
            "head": {"targets": IN("eyes", BOTH("eye-trans-out", 0.55)), "relief": {"cheek_ball": (0.66, 0.70, 0.0)}, "nose": 0.40, "mouth": 0.77, "chin": 1.24, "wing": 0.225, "tip": 0.58, "corner": 0.325, "teeth": 0.72, "outline": (0.46, 0.70, 0.93, 1.11, 1.20, 1.23, 1.23, 1.21), "cheek": 0.11,
                     "more": {"lip_upper": 0.9, "lip_lower": 0.9, "nose_tip_big": 0.5, "face_round": 0.3}},
            "eyes": {"iris": 0.172, "top": (0.176, 0.54, 0.58), "brow": ((0.200, 0.345), (0.33, 0.390), (0.50, 0.418), (0.68, 0.402), (0.84, 0.335)), "brow_tall": (0.056, 0.070, 0.062, 0.042, 0.004)},
            "paint": {"iris": (0.30, 0.17, 0.09), "brow": (0.13, 0.08, 0.06), "tone": (158, 104, 74), "lip": (150, 78, 70), "blush": (168, 84, 62), "much": 0.45, "lips": (0.118, 0.140)},
            "hair": "claudia", "hair_tone": ((0.10, 0.07, 0.055), (0.36, 0.25, 0.19)), "shirt": (214, 148, 52)},
    "helena": {"sex": "female", "age": 0.55,          # past sixty: a longer face, hooded light eyes, a longer nose, thin lips, grey hair
               "head": {"targets": IN("eyes", BOTH("eye-trans-in", 0.30)), "relief": {"cheek_ball": (0.66, 0.70, 0.0)}, "nose": 0.53, "mouth": 0.89, "chin": 1.36, "neck_long": -0.04, "wing": 0.190, "tip": 0.70, "corner": 0.315, "outline": (0.38, 0.60, 0.82, 0.98, 1.05, 1.08, 1.12, 1.15), "cheek": 0.03, "teeth": 0.70,
                        "smooth": 6, "even": 8, "nostril": 5, "neck": 0.82, "smile": 0.060, "head": 1.12,
                        "more": {"nose_tip_up": -0.7, "nose_bridge": 0.9, "nose_root": 0.4, "lip_upper": -0.4, "cheekbones_out": 0.5, "under_chin": 0.3, "ears_big": 0.4, "forehead_out": -0.3}},
               "eyes": {"ball": 0.325, "inner": (-0.250, -0.012), "outer": (0.262, -0.024), "top": (0.118, 0.54, 0.56), "foot": (-0.128, 0.66, 0.60), "iris": 0.142, "gaze": 0.010, "lash": (0.003, 0.009, 0.0),
                        "fold": (0.034, 0.010, 0.050, 0.006), "brow": ((0.205, 0.318), (0.34, 0.362), (0.50, 0.375), (0.67, 0.345), (0.82, 0.270)), "brow_tall": (0.040, 0.052, 0.046, 0.032, 0.004)},
               "paint": {"iris": (0.42, 0.55, 0.66), "brow": (0.52, 0.48, 0.45), "tone": (234, 196, 174), "lip": (202, 136, 126), "much": 0.42, "lips": (0.056, 0.080), "lines": 0.75},
               "hair": "helena", "hair_tone": ((0.46, 0.45, 0.45), (0.86, 0.85, 0.84)), "shirt": (122, 86, 126)},
    "mei": {"sex": "female", "age": 0.12,          # about thirty-five: a broad face with high cheekbones and a pointed chin, narrow slanted dark eyes, straight brows, a flat nose
            "head": {"targets": IN("eyes", BOTH("eye-trans-out", 0.75)), "relief": {"cheek_ball": (0.66, 0.70, 0.0)}, "nose": 0.44, "mouth": 0.80, "chin": 1.26, "wing": 0.195, "tip": 0.52, "corner": 0.280, "smile": 0.065, "outline": (0.31, 0.51, 0.75, 1.01, 1.18, 1.25, 1.24, 1.21), "cheek": 0.07,
                     "more": {"nose_root": -0.6, "nose_tip_up": 0.0, "cheekbones_high": 0.6, "cheekbones_out": 0.5, "lip_upper": 0.3, "lip_lower": 0.4, "face_round": -0.5}},
            "eyes": {"ball": 0.330, "inner": (-0.270, -0.050), "outer": (0.285, 0.048), "top": (0.112, 0.64, 0.56), "foot": (-0.112, 0.62, 0.70), "iris": 0.150, "gaze": 0.010, "fold": (0.026, 0.002, 0.044, 0.0008),
                     "lash": (0.005, 0.017, 0.022), "brow": ((0.210, 0.325), (0.34, 0.350), (0.50, 0.365), (0.67, 0.360), (0.82, 0.318)), "brow_tall": (0.050, 0.058, 0.054, 0.040, 0.004)},
            "paint": {"iris": (0.19, 0.12, 0.09), "brow": (0.12, 0.09, 0.09), "tone": (232, 192, 154), "lip": (204, 108, 104), "blush": (226, 146, 122), "much": 0.36, "lips": (0.092, 0.112)},
            "hair": "lucia", "hair_tone": ((0.05, 0.045, 0.06), (0.22, 0.20, 0.24)), "shirt": (196, 74, 70)},
    "davi": {"sex": "male", "age": 0.0,          # about twenty: a long narrow face, dark skin, open eyes, a broad nose, full lips, cropped hair
             "head": {"targets": IN("eyes", BOTH("eye-trans-out", 0.30)), "nose": 0.52, "mouth": 0.92, "chin": 1.44, "wing": 0.262, "tip": 0.60, "corner": 0.395, "teeth": 0.90, "outline": (0.44, 0.65, 0.82, 0.92, 0.98, 1.03, 1.07, 1.10), "neck": 0.80, "even": 16, "smile": 0.055, "chin_wide": 1.2,
                      "more": {"lip_upper": 1.7, "lip_lower": 1.7, "nose_bridge": -0.7, "nose_tip_big": 0.9, "nose_wings": 0.6, "jaw_corner": -0.7, "brow_bone": -0.5, "cheeks_full": 0.3, "skull_high": 0.4}},
             "eyes": {"ball": 0.330, "inner": (-0.250, -0.020), "outer": (0.258, 0.012), "top": (0.134, 0.54, 0.56), "foot": (-0.122, 0.66, 0.60), "iris": 0.146, "gaze": 0.012,
                      "brow": ((0.170, 0.255), (0.33, 0.300), (0.53, 0.325), (0.71, 0.312), (0.86, 0.245)), "brow_tall": (0.076, 0.090, 0.080, 0.058, 0.008)},
             "paint": {"iris": (0.20, 0.12, 0.08), "brow": (0.07, 0.05, 0.05), "tone": (112, 72, 52), "lip": (148, 84, 76), "blush": (128, 62, 46), "much": 0.25, "lips": (0.112, 0.140)},
             "hair": "heitor", "hair_tone": ((0.05, 0.042, 0.04), (0.22, 0.18, 0.16)), "shirt": (226, 226, 218)},
    "otto": {"sex": "male", "age": 0.22,          # past forty: a very broad square jaw, small deep eyes, a strong nose, thick reddish brows, a shadow of beard
             "head": {"targets": IN("eyes", BOTH("eye-trans-in", 0.45)), "nose": 0.57, "mouth": 0.93, "chin": 1.36, "wing": 0.235, "tip": 0.78, "corner": 0.450, "outline": (0.58, 0.83, 1.00, 1.08, 1.11, 1.15, 1.18, 1.19), "neck": 1.02, "chin_out": 0.110, "chin_wide": 1.15,
                      "more": {"nose_bridge": 0.7, "nose_bridge_wide": 0.5, "nose_tip_big": 0.5, "eyes_deep": 0.5, "brow_bone": 0.5, "cheekbones_out": 0.3, "skull_high": -0.5}},
             "eyes": {"ball": 0.300, "inner": (-0.215, -0.006), "outer": (0.222, -0.012), "top": (0.080, 0.50, 0.50), "foot": (-0.088, 0.66, 0.60), "iris": 0.112,
                      "brow": ((0.150, 0.168), (0.33, 0.196), (0.53, 0.222), (0.73, 0.232), (0.92, 0.180)), "brow_tall": (0.128, 0.158, 0.148, 0.112, 0.014)},
             "paint": {"iris": (0.36, 0.46, 0.52), "brow": (0.44, 0.23, 0.12), "tone": (230, 178, 152), "lip": (200, 134, 116), "blush": (226, 122, 100), "much": 0.50, "lines": 0.35, "beard": 0.42, "beard_tone": (150, 92, 62)},
             "hair": "vendedor-mate", "hair_tone": ((0.34, 0.15, 0.07), (0.76, 0.41, 0.21)), "shirt": (64, 78, 104)},
    "joaquim": {"sex": "male", "age": 0.70,          # about seventy: a soft pear of a face, tired eyes that fall outwards, a large round nose, grey brows, bald on top
                "head": {"targets": IN("eyes", BOTH("eye-trans-in", 0.35)), "nose": 0.60, "mouth": 0.97, "chin": 1.44, "wing": 0.290, "tip": 0.80, "corner": 0.400, "outline": (0.56, 0.86, 1.09, 1.21, 1.21, 1.15, 1.11, 1.12), "neck": 0.96, "smooth": 5, "cheek": 0.10,
                         "chin_out": 0.050, "corner_out": 0.0, "ears_ahead": 0.08, "skull": -0.06, "ears": 1.05, "smile": 0.050, "even": 14,
                         "more": {"nose_tip_big": 1.4, "nose_tip_up": -0.5, "nose_bridge": 0.2, "jaw_corner": -1.4, "cheeks_full": 1.3, "cheekbones_out": -0.6, "under_chin": 1.1, "brow_bone": -0.7, "nose_wings": 0.6, "skull_high": -0.8}},
                "eyes": {"ball": 0.315, "inner": (-0.232, 0.010), "outer": (0.245, -0.044), "top": (0.096, 0.54, 0.60), "foot": (-0.112, 0.66, 0.56), "iris": 0.126, "fold": (0.028, 0.012, 0.052, 0.008),
                         "brow": ((0.180, 0.292), (0.33, 0.322), (0.52, 0.318), (0.71, 0.276), (0.88, 0.190)), "brow_tall": (0.092, 0.122, 0.124, 0.100, 0.014)},
                "paint": {"iris": (0.30, 0.20, 0.12), "brow": (0.66, 0.64, 0.62), "tone": (206, 152, 120), "lip": (178, 116, 98), "blush": (204, 112, 88), "much": 0.55, "lines": 0.95},
                "hair": "banhista", "hair_tone": ((0.52, 0.51, 0.50), (0.90, 0.89, 0.87)), "shirt": (112, 88, 62)}}


# The form a head begins from, by sex, for everybody told in words (`toon_words.FAMILY`) and by hand (`TARGETS`): the dome of the skull, the ears on it, the neck, the egg of the face, how deep the eyes lie, and what
# noses, lips and lids have in common. What somebody tells is laid over it (`on_form`). All numbers by hand and round, on our own heads, bald and grey, from the front, from the side and from three quarters, beside those they are to resemble (none of whose points or measures stand here), in December 2026.
FORM = {
    "female": {
        "head": {
            "targets": IN("eyes", BOTH("eye-trans-out", 1.10)), "eyes_still": 1.0, "nose_soft": 0, "nostril": 5, "jaw_up": 0.45, "under_lip": 0.4, "neck": 1.0, "neck_long": -0.05, "skull": 0.0,
            "ears": 1.0, "ears_up": 0.09, "ears_ahead": 0.04, "ears_lean": 0.0, "eyes_in": 0.11, "root_in": 0.055, "head": 1.065, "head_back": -0.10,
            "pulls": (((0.92, 0.10, 0.20), (0.55, 0.70, 0.75), (0.05, -0.08, 0.0)),),
            "skull_dome": {"high": 1.55, "wide": 1.07, "front": 0.49, "back": 2.08, "square": 2.4, "dome": 2.15, "brow": 2.45, "lean": 0.09},
            "ear": {"back": 0.51, "high": -0.22, "tall": 0.69, "side": (0.98, 0.18), "follows": (0.825, 0.46), "open": 0.17, "lobe": 0.45, "thick": 0.90, "broad": 1.25, "up": 0.18, "egg": (0.97, 0.55, 0.54, 0.57), "fat": 0.03},
            "neck_tube": {"middle": (1.05, 1.05, 1.07, 1.06), "wide": (0.35, 0.36, 0.41, 0.54), "deep": (0.49, 0.48, 0.48, 0.50), "usual": 0.84, "ends": (-1.30, -0.95), "even": 8, "drop": 0.18},
            "more": {"mouth_bow": 0.4, "nostrils": -0.3, "forehead_out": 0.6},
            "relief": {
                "nose": {"wing": 0.172, "tip_size": (0.125, 0.128, 0.106), "wing_size": (0.082, 0.112, 0.063), "wing_back": 0.165, "ridge": (0.045, 0.34), "flank": (0.060, -0.005), "web": 0.030, "web_hang": 0.050, "web_low": 0.140, "notch": (0.082, 0.050, 0.075, 0.12, 0.20),
                         "bell": ((0.0, 0.035, 0.165, 0.15), (0.35, 0.015, 0.205, 0.22), (0.70, 0.040, 0.205, 0.30), (1.0, 0.030, 0.175, 0.60), (1.2, 0.010, 0.170, 0.72)), "bell_soft": (0.058, 0.074),
                         "nostril": (0.034, 0.060, 0.034), "nostril_at": (0.082, 0.170, 0.104), "nostril_rim": (0.086, 0.160, 0.018, 0.034, 10, 0.012)},
                "underside": (0.96, 0.27), "under_soft": 0.070, "underside_arch": (0.018, 0.04, 0.10), "wing_up": -0.020, "wing_soft": 0.058, "wing_top": 0.035, "nose_soft": 0.050, "ridge_flat": (0.022, 0.018), "ridge_soft": 0.150, "root_soft": 0.060, "root": (-0.06, -0.025), "ridge_end": (0.40, 0.08), "soft_from": (-0.03, 0.18), "calm": (((0, 0.2, -0.6), (1.25, 1.1, 1.5), 0.04), ((0, 0.2, 0.55), (1.4, 1.3, 0.62), 0.05), ((0.86, 0.35, 0.1), (0.26, 0.6, 0.3), 0.05)), "calm_lids": 1.0, "calm_beside": (), "calm_nose": 0.010, "calm_lips": 0.022, "calm_from": (0.010, 0.035), "calm_jaw": (0, 0, 0), "root_at": (0.03, 0.155), "hollow": 1.00,
                "upper": (0.077, 0.069), "lower": (0.084, 0.090), "upper_ahead": 0.006, "upper_lean": 0.024, "lean_wide": (0.45, 1.0), "crease_up": 0.10, "upper_out": 1.6, "lower_ahead": -0.075, "lower_wide": 0.76, "lower_edge": (0.30, 0.0), "lip_soft": 0.075,
                "full": 0.80, "full_low": 0.69, "bow_dip": 0.08, "bow_peak": 0.04, "bow": -0.029, "bow_wide": 0.75, "corner_up": 0.0, "corner_soft": 0.43, "dimple": 0.026, "pit": (0.040, 0.94, 0.23, 0.20, 0.01), "line": 0.004, "line_deep": 0.7,
                "ground": (0.74, 0.70, 0.565), "ground_back": 0.040, "cheek_ball": (0.60, 0.20, 0.0), "cheek_plain": 0, "mouth_plain": 14, "brow_plain": 12, "jaw_plain": 14, "plain_spots": (((1.00, 0.45, 0.04), (0.24, 0.60, 0.34), 40), ((0.55, 0.20, 0.52), (0.70, 0.90, 0.24), 40), ((0.75, 0.95, -0.95), (0.60, 0.36, 0.26), 30)), "round_spots": (((0.0, 0.05, 0.29), (0.60, 0.55, 0.18), 10),), "chin_strokes": (((0.5, 0.38), (0.5, 0.42), (0, -0.006, 0)), ((0.46, 0.22), (0.32, 0.3), (0, 0.012, 0)), ((0, 0.08), (0.4, 0.24), (0, 0.028, 0)), ((0, 0.26), (0.4, 0.22), (0, 0.006, 0)), ((0.34, 0.08), (0.3, 0.24), (0.004, 0, 0)), ((0.34, 0.05), (0.3, 0.24), (0, 0, 0.014)), ((0.64, 0.3), (0.34, 0.28), (-0.008, 0, 0))),
                "cheek_strokes": (((0.71, -0.09), (0.32, 0.39), (0.026, 0.074, 0)), ((0.46, -0.22), (0.32, 0.3), (0, -0.048, 0)), ((0.36, 0), (0.15, 0.16), (0, -0.024, 0))), "apple_strokes": (((0.75, 0.25), (0.38, 0.34), (0.023, 0.076, 0)),), "jowl_strokes": (((0.45, -0.25), (0.26, 0.28), (0, -0.064, 0)),), "chin_ball": (0.24, 0.0), "jaw_line": (0.0, 0.14, 0.20), "jaw_under": 0.0, "jaw_hang": (0.0, 0.52), "eye_plain": 6,
                "brow": ((0.18, 0.02), (0.30, 0.24), (0.50, 0.40), (0.72, 0.41), (0.95, 0.30)), "brow_ahead": (0.025, 0.16), "orbit": (0.10, 0.020, 0.10),
                "side_strokes": (((1.0, 0.20), (0.36, 0.56), (0.034, 0, 0), (0.55, 0.45)),),
                "strokes": (((0.5, -0.86), (0.5, 0.42), (0, 0.044, 0)), ((0.21, -0.15), (0.17, 0.26), (0, -0.056, 0)), ((1, 0.12), (0.35, 0.36), (0.04, 0, 0), (0.28, 0.4))),
                "strokes_last": (((0.90, 0.02), (0.22, 0.34), (0, -0.100, 0)), ((0.0, 0.16), (0.34, 0.17), (0, -0.038, 0)), ((0.24, 0.06), (0.20, 0.24), (0, -0.054, 0)), ((0.22, -0.16), (0.16, 0.14), (0, -0.025, 0)), ((0.31, 0.27), (0.18, 0.15), (0, -0.036, 0)), ((0.57, 0.22), (0.20, 0.11), (0, 0.030, 0)), ((0.92, 0.60), (0.26, 0.30), (-0.02, 0.03, 0)), ((0.64, 0.47), (0.32, 0.20), (0, 0.020, 0)),
                                 ((0.0, 0.66), (0.45, 0.30), (0, 0.020, 0)), ((0.50, 0.66), (0.36, 0.30), (0, 0.020, 0)), ((0.25, 0.95), (0.60, 0.30), (0, 0.010, 0)), ((0.0, 0.42), (0.30, 0.16), (0, 0.006, 0)), ((0.32, 0.48), (0.16, 0.20), (0, 0.012, 0)), ((0.95, 0.45), (0.26, 0.34), (0.006, 0, 0)),
                                 # (Fuller under the eye, no ledge below its outer end and no edge behind the end of the brow; the underside of the chin a little higher behind.)
                                 ((0.52, -0.31), (0.26, 0.12), (0, 0.030, 0)), ((0.82, -0.24), (0.18, 0.16), (0, -0.026, 0)), ((1.0, -0.22), (0.36, 0.40), (0.012, 0, 0), (0.60, 0.35)),
                                 ((0.98, 0.32), (0.30, 0.22), (-0.026, 0, 0), (0.33, 0.20)), ((0.25, -1.24), (0.75, 0.24), (0, 0, 0.05), (0.60, 0.42))),
                "round": (((0.86, 0.42, -0.42), (0.60, 0.62, 0.66), 0.20), ((0.70, 0.60, 0.92), (1.10, 1.30, 0.72), 0.16)),
                "egg": {"wide": 1.01, "ahead": (0.34, 0.335), "behind": (0.62, 0.44), "lower": 0.13, "square": (2.3, 2.55), "bow": (1.88, 4.7, 0.7), "front": (0.27, 0.01), "jaw": (0.34, 0.59, 0.805), "bow_back": (2.85, 0.37, 0.81), "throat_wide": (0.50, 0.30), "eyes": (0.50, 0.44, 0.93),
                        "last": (1.05, 1.40), "throat": (0.45, 0.85), "even": 16, "as": (0.50, 0.70, 0.80, 0.85, 0.87, 0.88, 0.89, 0.94)}}},
        "eyes": {"ball": 0.309, "ahead": -0.180, "inner": (-0.257, -0.080), "outer": (0.299, 0.044), "top": (0.150, 0.72, 0.60), "foot": (-0.150, 0.74, 0.62), "thick": (0.037, 0.018), "thick_out": 0.019, "lash": (0.0004, 0.0012, 0.0), "wall": 0.0, "reach": 0.28, "reach_in": 0.082,
                 "socket": 0.0, "roll": (0.006, 0.0), "fold": (0.113, 0.0, 0.030, 0.0), "fold_from": 0.56, "fold_wide": 1.2, "fold_in": 0.07, "corner_off": (0.036, 0.010), "corner_moved": (0.0, 9.0), "thick_in": 0.030, "wall_in": 0.70, "low_moved": 0.20, "end_flat": 1.0, "plate": 1.0, "plate_wide": 1.5, "low_flat": 1.0, "seam_clear": 0.030,
                 "lash_line": False, "card": ((0.030, 0.052, 0.120, 0.03, 0.995), ()), "brow_soft": 0.30, "brow_round": 0.05, "brow_head": 0.16, "iris": 0.137, "gaze": 0.008, "gaze_in": -0.25, "pupil": 0.48, "ring": (0.80, 0.70, 1.02), "glow": 0.40, "fibres": 0.10, "white_round": 0.04, "lid_shade": 0.10}},
    "male": {
        "head": {
            "targets": IN("eyes", BOTH("eye-trans-out", 0.64)), "eyes_still": 1.0, "nose_soft": 0, "nostril": 5, "jaw_up": 0.40, "under_lip": 0.5, "head": 1.10, "neck": 1.0,
            "ears": 1.0, "ears_up": 0.05, "ears_ahead": 0.0, "ears_lean": 0.0, "eyes_in": 0.16, "root_in": 0.155, "head_back": 0.30,
            "skull_dome": {"high": 1.47, "wide": 1.045, "front": 0.50, "back": 2.03, "square": 2.5, "dome": 2.15, "brow": 2.15, "lean": 0.10, "nape": 1.05},
            "ear": {"back": 0.52, "high": -0.30, "tall": 0.74, "side": (0.99, 0.15), "follows": (0.853, 0.55), "open": 0.17, "lobe": 0.45, "thick": 0.90, "broad": 1.3, "up": 0.18, "egg": (1.0, 0.55, 0.54, 0.57), "fat": 0.03},
            "neck_tube": {"middle": (0.92, 0.92, 0.95, 0.98), "wide": (0.73, 0.74, 0.83, 0.96), "deep": (0.71, 0.71, 0.73, 0.75), "begins": (0.20, 0.55), "usual": 0.87, "even": 4},
            "more": {"nose_bridge": 0.0, "nose_root": -0.3, "nose_tip_big": 0.5, "nose_tip_up": 0.0, "mouth_bow": 0.4, "brow_bone": 0.3, "cheekbones_out": 0.3},
            "relief": {
                "nose": {"wing": 0.226, "tip_size": (0.130, 0.128, 0.100), "wing_size": (0.090, 0.128, 0.068), "wing_back": 0.215, "ridge": (0.048, 0.22), "flank": (0.085, 0.0), "web": 0.035, "web_low": 0.160, "web_hang": 0.068, "notch": (0.104, 0.044, 0.060, 0.12, 0.20),
                         "bell": ((0.0, 0.042, 0.170, 0.16), (0.35, 0.020, 0.230, 0.30), (0.70, 0.040, 0.235, 0.40), (1.0, 0.030, 0.210, 0.58), (1.2, 0.012, 0.210, 0.84)), "bell_soft": (0.040, 0.080),
                         "nostril": (0.042, 0.080, 0.045), "nostril_at": (0.110, 0.200, 0.122), "nostril_rim": (0.105, 0.205, 0.024, 0.052, 8, 0.012)},
                "underside": (0.96, 0.23), "under_soft": 0.070, "underside_arch": (0.025, 0.05, 0.12), "ridge_end": (0.50, 0.145), "wing_up": -0.020, "wing_soft": 0.080, "wing_top": 0.060, "nose_soft": 0.050, "ridge_flat": (0.010, 0.008), "ridge_soft": 0.080, "root_soft": 0.060, "soft_from": (0.0, 0.20), "calm": (((0, 0.2, -0.6), (1.25, 1.1, 1.5), 0.04), ((0, 0.2, 0.55), (1.4, 1.3, 0.62), 0.05), ((0.86, 0.35, 0.1), (0.26, 0.6, 0.3), 0.05)), "calm_lids": 1.0, "calm_beside": (), "calm_nose": 0.010, "calm_lips": 0.022, "calm_from": (0.010, 0.035), "calm_jaw": (0, 0, 0), "root": (0.0, 0.025), "root_at": (0.02, 0.145), "hollow": 1.03,
                "upper": (0.057, 0.047), "lower": (0.063, 0.062), "upper_ahead": -0.004, "upper_lean": 0.026, "lean_wide": (0.45, 1.0), "crease_up": 0.10, "upper_out": 2.0, "lower_ahead": -0.072, "lower_wide": 0.81, "lower_edge": (0.24, 0.0), "lip_soft": 0.10,
                "full": 0.69, "full_low": 0.73, "bow_dip": 0.10, "bow_peak": 0.04, "bow": -0.020, "bow_wide": 0.72, "corner_up": 0.0, "corner_soft": 0.42, "dimple": 0.027, "pit": (0.030, 0.92, 0.30, 0.25, -0.02),
                "ground": (0.62, 0.57, 0.475), "ground_back": 0.036, "cheek_ball": (0.54, -0.70, 0.0), "cheek_plain": 0, "mouth_plain": 14, "brow_plain": 30, "jaw_plain": 20, "plain_spots": (((1.00, 0.45, 0.04), (0.24, 0.60, 0.34), 30), ((0.55, 0.20, 0.52), (0.70, 0.90, 0.24), 30), ((0.10, 0.10, 0.34), (0.50, 0.60, 0.17), 30), ((0.85, 0.95, -0.90), (0.60, 0.40, 0.30), 60)), "round_spots": (((0.0, 0.05, 0.29), (0.70, 0.55, 0.20), 24), ((0.42, 0.10, 0.41), (0.26, 0.50, 0.15), 18), ((0.80, 0.30, 0.45), (0.40, 0.60, 0.45), 5)), "chin_strokes": (((0.5, 0.38), (0.5, 0.42), (0, -0.004, 0)), ((0.46, 0.22), (0.32, 0.3), (0, 0.008, 0)), ((0, 0.08), (0.4, 0.24), (0, 0.006, 0)), ((0, 0.26), (0.4, 0.22), (0, -0.012, 0)), ((0.34, 0.08), (0.3, 0.24), (-0.008, 0, 0)), ((0.34, 0.05), (0.3, 0.24), (0, 0, -0.032)), ((0.64, 0.3), (0.34, 0.28), (-0.026, 0, 0))),
                "cheek_strokes": (((0.77, 0.01), (0.36, 0.46), (0.024, 0.094, 0)), ((0.42, -0.22), (0.2, 0.2), (0, -0.016, 0))), "apple_strokes": (((0.73, 0.255), (0.39, 0.35), (0.023, 0.079, 0)),), "jowl_strokes": (((0.475, -0.26), (0.26, 0.26), (0, -0.060, 0)),), "chin_ball": (0.12, 0.055), "chin_size": (0.31, 0.27, 0.21), "chin_soft": 0.08, "jaw_line": (0.0, 0.14, 0.20), "jaw_under": 0.0, "jaw_hang": (0.0, 0.52),
                "eye_plain": 6, "brow": ((0.0, 0.29), (0.20, 0.30), (0.52, 0.33), (0.92, 0.27)), "brow_ahead": (0.057, 0.22), "orbit": (0.13, 0.023, 0.13),
                "side_strokes": (((1.0, 0.10), (0.36, 0.62), (0.046, 0, 0), (0.55, 0.45)),),
                "strokes": (((0.88, -0.78), (0.42, 0.4), (-0.03, 0, 0)), ((0.45, -0.62), (0.6, 0.36), (0, 0.036, 0)), ((0.14, -0.16), (0.12, 0.26), (0, -0.016, 0)), ((1, 0.18), (0.35, 0.42), (0.06, 0, 0), (0.22, 0.42)), ((0, 0.16), (0.18, 0.13), (0, 0.044, 0)), ((0, 0.43), (0.34, 0.15), (0, -0.018, 0)), ((0.62, -1.36), (0.34, 0.26), (0.06, 0, 0), (0.5, 0.24)), ((0.85, -0.86), (0.45, 0.17), (0.034, 0, 0), (0.4, 0.3))),
                "strokes_last": (((0.0, 0.14), (0.30, 0.14), (0, -0.032, 0)), ((0.24, 0.0), (0.17, 0.24), (0, -0.075, 0)), ((0.25, -0.18), (0.16, 0.12), (0, -0.022, 0)), ((0.54, 0.20), (0.54, 0.25), (0, -0.060, 0)), ((0.90, 0.03), (0.22, 0.32), (0, -0.135, 0)), ((0.78, 0.42), (0.18, 0.18), (0, 0.012, 0)), ((0.35, 0.23), (0.18, 0.15), (0, -0.044, 0)), ((0.57, 0.14), (0.20, 0.10), (0, 0.045, 0)), ((0.05, 0.20), (0.18, 0.16), (0, 0.040, 0)),
                                 ((0.0, 0.66), (0.45, 0.30), (0, -0.020, 0)), ((0.50, 0.66), (0.36, 0.30), (0, -0.020, 0)), ((0.25, 0.95), (0.60, 0.30), (0, -0.014, 0)), ((0.0, 0.42), (0.30, 0.16), (0, -0.010, 0)), ((0.28, 0.52), (0.16, 0.18), (0, -0.010, 0)), ((0.95, 0.45), (0.26, 0.34), (0.020, 0.006, 0)),
                                 # (As a woman's: fuller under the eye, less over the corner of the mouth, fuller beside the jaw and behind the cheekbone.)
                                 ((0.55, -0.34), (0.24, 0.12), (0, 0.016, 0)), ((0.64, -0.52), (0.34, 0.16), (0, -0.020, 0)), ((0.85, -0.76), (0.22, 0.18), (0, 0.030, 0)),
                                 ((1.0, -0.38), (0.36, 0.20), (0.020, 0, 0), (0.70, 0.30)), ((0.98, 0.32), (0.30, 0.22), (-0.014, 0, 0), (0.36, 0.20))),
                "round": (((0.86, 0.42, -0.42), (0.60, 0.62, 0.66), 0.20), ((0.70, 0.60, 0.92), (1.10, 1.30, 0.72), 0.16)),
                "egg": {"wide": 1.013, "ahead": (0.19, 0.24), "behind": (0.78, 1.53), "lower": 0.165, "square": (2.8, 1.5), "bow": (1.94, 6.1, 0.98), "front": (0.67, 0.02), "jaw": (0.505, 0.77, 1.275), "bow_back": (2.7, 0.37, 0.81), "throat_wide": (0.60, 0.40), "hinge": (0.95, -0.80, 0.34, 0.26, 30), "eyes": (0.50, 0.45, 0.80),
                        "last": (1.05, 1.40), "throat": (0.45, 0.85), "even": 16, "as": (0.52, 0.72, 0.825, 0.885, 0.87, 0.86, 0.875, 0.93)}}},
        "eyes": {"ball": 0.309, "ahead": -0.245, "inner": (-0.257, -0.063), "outer": (0.300, -0.030), "top": (0.152, 0.75, 0.64), "foot": (-0.150, 0.72, 0.60), "reach_low": 0.17, "thick": (0.028, 0.018), "thick_out": 0.006, "lash": (0.0004, 0.0012, 0.0), "wall": 0.0, "reach": 0.265, "reach_in": 0.082,
                 "socket": 0.010, "roll": (0.0045, 0.0), "fold": (0.058, 0.0, 0.030, 0.0), "fold_from": 0.64, "fold_wide": 1.3, "fold_in": 0.20, "corner_off": (0.036, 0.021), "corner_moved": (0.0, 9.0), "thick_in": 0.030, "wall_in": 0.70, "low_moved": 0.20, "end_flat": 1.0, "plate": 0.70, "plate_wide": 1.5, "low_flat": 1.0, "seam_clear": 0.030,
                 "lash_line": False, "card": ((0.045, 0.082, 0.128, 0.03, 0.995), (0.028, 0.052, 0.110, 0.14, 0.995)), "brow_soft": 0.30, "brow_round": 0.05, "brow_head": 0.16, "iris": 0.135, "gaze": 0.010, "gaze_in": -1.2, "pupil": 0.48, "ring": (0.80, 0.70, 1.02), "glow": 0.40, "fibres": 0.10, "white_round": 0.04, "lid_shade": 0.08, "brow_off": 0.006}}}


def on_form(sex, head=None, eyes=None):
    """(head, eyes) of somebody laid over the form of their sex: "more", "targets", "relief" and what these hold word by word, all else in place of it."""
    def over(first, second):
        return {**first, **{word: over(first[word], value) if isinstance(value, dict) and isinstance(first.get(word), dict) else value for word, value in second.items()}}

    return over(FORM[sex]["head"], head or {}), over(FORM[sex]["eyes"], eyes or {})


# People of the game as targets, told in words: heads only. Hair, tone, brows and what they wear stand in `toon_people` (`as`) and are put on by the steps of `toon_pilot`.
TARGETS = {
    "larissa": {"sex": "female", "age": 0.0, "as": "parle-larissa-trabalho", "form": True,
                "head": {"bridge": 0.02, "beside_eyes": 1.7, "beside_chin": 0.0, "apples": 0.25, "chin_ahead": 0.015, "nose": 0.440, "mouth": 0.785, "chin": 1.345, "wing": 0.172, "tip": 0.551, "corner": 0.343, "outline": (0.41, 0.595, 0.705, 0.745, 0.79, 0.885, 0.885, 0.95), "low_cheeks": 1.1,
                         "cheek": 0.08, "smile": 0.05, "chin_out": 0.14, "mouth_out": -0.185, "teeth": 0.74,
                         "more": {"nose_bridge": -0.7, "nose_root": -0.4, "nose_tip_big": 1.3, "nose_wings": 0.6, "lip_upper": 0.4, "lip_lower": 1.4, "skull_wide": 0.2}, "relief": {"egg": {"lower": 0.07}}},
                "eyes": {"brow": ((0.190, 0.360), (0.32, 0.433), (0.49, 0.482), (0.66, 0.462), (0.81, 0.394)), "brow_tall": (0.100, 0.096, 0.070, 0.040, 0.006)},
                "paint": {"iris": (0.30, 0.17, 0.07), "brow": (0.23, 0.155, 0.115), "eye_rough": 1.0, "lash": (0.19, 0.12, 0.09), "tone": (203, 137, 114), "lip": (240, 146, 136), "lip_up": (182, 98, 84), "blush": (201, 107, 91),
                          "much": 0.28, "lips": (0.084, 0.142), "lip_way": {**PAINT["female"]["lip_way"], "form": ((0.135, 0.82, 1.5, 0.12), (0.180, 0.74, 2.2, 0.0, 0.80))}, "shades": 1.0}},
    "rafael": {"sex": "male", "age": 0.05, "as": "parle-rafael-trabalho", "form": True,
               "head": {"beside_chin": 0.45, "chin_square": 0.5, "chin_ahead": 0.02, "low_cheeks": -0.2, "bridge": 0.01, "apples": 0.25, "nose": 0.592, "mouth": 0.980, "chin": 1.575, "wing": 0.226, "tip": 0.55, "corner": 0.325, "outline": (0.65, 0.745, 0.90, 0.845, 0.80, 0.81, 0.89, 0.95),
                        "chin_out": -0.05, "chin_wide": 1.25, "mouth_out": -0.12, "smile": 0.030, "teeth": 0.86,
                        "more": {"lip_upper": -0.2, "lip_lower": 0.3, "jaw_corner": 0.0, "forehead_out": -0.3, "cheeks_full": -0.3, "ears_up": -0.7, "skull_wide": -0.7},
                        # (His cheeks are hollow.)
                        "relief": {"chin_ball": (0.27, 0.035), "chin_size": (0.27, 0.27, 0.20), "strokes": (((0.88, -0.78), (0.42, 0.4), (-0.056, 0, 0)), ((0.14, -0.16), (0.12, 0.26), (0, -0.016, 0)), ((1, 0.18), (0.35, 0.42), (0.06, 0, 0), (0.22, 0.42)), ((0, 0.16), (0.18, 0.13), (0, 0.044, 0)), ((0, 0.43), (0.34, 0.15), (0, -0.018, 0)), ((0.62, -1.36), (0.34, 0.26), (0.06, 0, 0), (0.5, 0.24)))}},
               "eyes": {"brow": ((0.188, 0.346), (0.36, 0.397), (0.55, 0.440), (0.71, 0.436), (0.86, 0.368)), "brow_tall": (0.130, 0.130, 0.110, 0.059, 0.009)},
               "paint": {"iris": (0.40, 0.215, 0.10), "brow": (0.19, 0.125, 0.09), "eye_rough": 0.8, "lash": (0.19, 0.12, 0.09), "tone": (208, 141, 115), "lip": (244, 148, 126), "lip_up": (204, 116, 92), "lip_way": {"form": ((0.100, 0.72, 1.5, 0.24), (0.155, 0.69, 2.1, 0.0)), "fades": 0.0, "much": (1.0, 1.0)},
                         "blush": (212, 122, 92), "much": 0.45, "lips": (0.098, 0.128), "whiskers": {"kind": "full", "strength": 0.94, "colour": (76, 53, 41)}, "shades": 0.9}}}
for one in TARGETS.values():
    if one.get("form"):
        one["head"], one["eyes"] = on_form(one["sex"], one["head"], one["eyes"])
PEOPLE_AND_TARGETS = {**PEOPLE, **TARGETS}


IRIS_MOST = 0.28


def told(sex, variant=None):
    """(the numbers of the head, those of the eyes) of a sex, of one of its variants, of one of `PEOPLE` or of `TARGETS`."""
    if variant in PEOPLE_AND_TARGETS:
        head, eyes = PEOPLE_AND_TARGETS[variant]["head"], PEOPLE_AND_TARGETS[variant]["eyes"]
    else:
        head, eyes = VARIANTS[variant][sex] if variant else ({}, {})
    both = {word: {**STYLE[sex].get(word, {}), **head.get(word, {})} for word in ("more", "targets", "relief") if word in STYLE[sex] or word in head}
    look = {**LOOK[sex], **eyes}
    # The iris fills less than half of the open eye, whoever it is: larger it was a dark disc with no white beside it.
    if "relief" in STYLE[sex]:
        # No line is drawn over a lid: the hollow under the brow tells it.
        look["fold"] = (look["fold"][0], 0.0, look["fold"][2], 0.0)
    if "straight" in look:
        # The upper lid of a man runs nearly level and falls off late (1: as `top` tells it).
        high, inner, outer = look["top"]
        look["top"] = (0.94 * high, look["straight"] * inner, look["straight"] * outer)
    look["iris"] = min(look["iris"], IRIS_MOST * (look["outer"][0] - look["inner"][0]))
    return {**STYLE[sex], **head, **both}, look


# How much of MakeHuman's smile these faces take: nose and mouth lie close together, and all of it pushed the lip into the nose.
SMILE = 0.62


def painted_as(sex, variant=None):
    return {"lines": 0.0, "beard": 0.0, "beard_tone": (90, 70, 60), "shades": 0.85, "freckles": 0.0, **PAINT[sex], **(PEOPLE_AND_TARGETS[variant]["paint"] if variant in PEOPLE_AND_TARGETS else {})}


def age_of(variant):
    return PEOPLE_AND_TARGETS[variant]["age"] if variant in PEOPLE_AND_TARGETS else 0.0


# How far the eyes turn aside and up at the most, against what the keys of the game mean (thirty degrees): so much less that the iris reaches the corner of the lids and does not go behind it.
GAZE = 0.72


# ---- from the axes of `toon_start` to those of the sliders and back

def turned(points):
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def back(points):
    return np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)


def marks_of(points, joints=None):
    """The landmarks of a head on the points of the base mesh (Blender's axes), as `core/toon/figure.py` has them of a finished file."""
    import toon_start as start
    faces, corners = start.triangles_of("body")
    skin, eyes = points[:SKIN], np.concatenate([points[first:last] for first, last in start.GLOBES.values()])
    found = toon_glb.marks(skin, eyes, down=1.25)
    found.radius = float(np.ptp(points[slice(*start.GLOBES["Left"])][:, 0]) / 2)
    if joints:
        found.joints = joints
    opened = skin + turned(start.target("jawOpen", "parle_faceunits"))[:SKIN] / 10
    return shape.measured(found, skin, faces, eyes, uv=(start.base().flat * (1, -1) + (0, 1))[corners], opened=opened)


# ---- the ears and the small folds

@functools.lru_cache(maxsize=1)
def neighbours():
    """The net of the skin as pairs of points (the same for all; nobody writes into it)."""
    import toon_start as start
    faces = start.base().faces["body"][..., 0]
    pairs = np.concatenate([faces[:, [one, (one + 1) % 4]] for one in range(4)])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    pairs.flags.writeable = False
    return pairs


def eased(points, share, rounds, back_again=0.0):
    """Each point drawn to the middle of those beside it, `share` (0 to 1, one a point) of the way, `rounds` times; `back_again` gives back a part after each, so that nothing shrinks."""
    pairs, out = neighbours(), points.copy()
    many = np.bincount(pairs.ravel(), minlength=SKIN)[:, None]

    def middle(some):
        total = np.stack([np.bincount(pairs[:, 0], some[pairs[:, 1], axis], SKIN) + np.bincount(pairs[:, 1], some[pairs[:, 0], axis], SKIN) for axis in range(3)], axis=1)
        return total / np.maximum(many, 1)

    share = share[:, None]
    for _ in range(rounds):
        out[:SKIN] += 0.5 * share * (middle(out[:SKIN]) - out[:SKIN])
        if back_again:
            out[:SKIN] -= 0.5 * back_again * share * (middle(out[:SKIN]) - out[:SKIN])
    return out


def round_ears(spot, points, style):
    """The net of an ear is coarse: a lobe cut off square, a notch before the hole, a rim in straight pieces. Seen dark against the light that read as something cut out. It is drawn round,
    keeps its size by that (`back_again`), and is then made smaller about its root, for a cartoon has small ears."""
    known = spot.known
    off = (spot.local[:, 1:] - known.ear[1:]) / (known.ear_half + 0.03)
    share = rise(np.linalg.norm(off, axis=1), 1.35, 1.0) * rise(spot.x, known.side - 0.16, known.side - 0.02)
    out = eased(points, share[:SKIN], style.get("ears_soft", 7), 0.55)
    root = np.array([known.side - 0.03, known.ear[1] - 0.35 * known.ear_half[0], known.ear[2]])
    local = (out - spot.marks.middle) / spot.marks.unit
    aside = np.where(local[:, :1] < 0, -1.0, 1.0)
    away = local * np.concatenate([aside, np.ones((len(local), 2))], axis=1) - root
    large = style["ears"] * style.get("ears_large", 1.0)
    grow = (large - 1) * away * shape.of_ear(spot)[:, None]
    grow[:, 0] *= 0.5 if large > 1 else 1.0                         # a larger ear is taller and deeper, it does not stand off further
    # `ears_top`: how high the top of the ear comes, whatever its size (without it `ears_up` moves it from where it was; with it that is what one ear has more than others).
    up = style["ears_up"] + (style["ears_top"] - known.ear[2] - large * known.ear_half[1] if "ears_top" in style else 0.0)
    # Its top stands out from the head and its lobe lies close to it.
    grow[:, 0] += style.get("ears_lean", 0.0) * away[:, 2] * shape.of_ear(spot)
    grow[:, :1] *= aside
    grow[:, 2] += up * rise(np.linalg.norm(off, axis=1), 2.2, 1.1) * rise(spot.x, known.side - 0.35, known.side)
    return out + grow * spot.marks.unit


def smoothed(spot, points, style):
    """The folds beside nose and mouth, under the eyes and on the forehead go. Not the lips, the nose and the ears, which are their edges."""
    known = spot.known
    lips = rise(np.hypot(spot.x / (1.25 * known.corner[0]), (spot.z - known.mouth) / 0.30), 1.35, 1.0)
    nose = shape.of_nose(spot, 1.05, 1.5) * rise(spot.z, known.under - 0.16, known.under) * rise(spot.z, 0.15, -0.1)
    share = rise(spot.y, 1.3, 0.7) * spot.of_head * (1 - lips) * (1 - nose) * (1 - shape.of_ear(spot)) * rise(spot.x, known.side + 0.1, known.side - 0.05)
    return eased(points, share[:SKIN], style["smooth"], 0.4)


# ---- the rules of space: each a step in eye distances, for the left side

def heights(spot, style):
    """Nose, mouth and chin come up, and the jaw with them; the back of the head and the eyes stay."""
    known = spot.known
    places = (known.foot[2] - 1.15, known.foot[2] - 0.25, known.foot[2], known.mouth, known.tip[2], -0.16)
    goes = (0.0, 0.8 * (-style["chin"] - known.foot[2]), -style["chin"] - known.foot[2], -style["mouth"] - known.mouth, -style["nose"] - known.tip[2], 0.0)
    return shape.vector(len(spot), z=line(spot.z, places, goes) * rise(spot.y - 0.35 * np.clip(known.chin[2] - spot.z, 0, 1), 1.7, 0.4))


def nose(spot, style):
    """Narrower at the wings, less far out at the tip."""
    known = spot.known
    here = line(spot.z, (known.under - 0.16, known.under + 0.02, known.tip[2] + 0.12, 0.0), (0, 1.0, 1.0, 0.0)) * shape.of_nose(spot, 1.0, 1.9)
    out = rise(spot.y, known.wing[1] + 0.12, known.tip[1] + 0.02) * line(spot.z, (known.under - 0.12, known.under + 0.02, known.tip[2], 0.0), (0, 0.9, 1.0, 0.15)) * shape.of_nose(spot, 1.0, 2.0)
    return shape.vector(len(spot), (style["wing"] / known.wing[0] - 1) * spot.x * here, -(style["tip"] + known.tip[1]) * out)


def mouth(spot, style):
    """As broad as told, fuller, its corners a touch up."""
    known = spot.known
    over, corner = spot.over_mouth, known.corner[0]
    step = shape.vector(len(spot), x=(style["corner"] / corner - 1) * spot.x * shape.of_mouth(spot) * line(over, (-0.50, -0.16, 0.12, 0.36), (0, 1.0, 1.0, 0)))
    step += shape.lip(spot, 0.10, style["upper"], -style["pout"]) + shape.lip(spot, -0.15, -style["lower"], -style["pout"])
    share = rise(spot.x / corner, 0.25, 1.0) * rise(spot.x / corner, 1.9, 1.05) * line(over, (-0.40, -0.03, 0.03, 0.34), (0, 1.0, 1.0, 0)) * rise(spot.y, 0.9, 0.2)
    step[:, 2] += style["smile"] * share
    # The whole mouth further out or back, the skin over and under it with it.
    here = line(spot.z, (known.chin[2] + 0.02, known.mouth - 0.13, known.mouth + 0.10, known.under + 0.02), (0, 1.0, 1.0, 0.15)) * rise(spot.z, known.tip[2] + 0.05, known.under)
    step[:, 1] -= style["mouth_out"] * here * rise(spot.x / corner, 2.1, 0.3) * rise(spot.y, 0.95, 0.3)
    return step


def jaw(spot, style):
    """The breadth of the lower face, and of the chin."""
    known = spot.known
    foot, corner = known.foot, known.jaw
    share = line(spot.z, (foot[2] - 0.55, foot[2], corner[2], corner[2] + 0.80), (0, 1.0, 1.0, 0)) * rise(spot.y, corner[1] + 0.9, corner[1])
    chin = line(spot.z, (foot[2] - 0.50, foot[2], known.chin[2] + 0.05, known.mouth + 0.02), (0, 1.0, 1.0, 0)) * rise(spot.y, 0.85, 0.05) * rise(spot.x, 1.1, 0.35)
    ahead = line(spot.z, (foot[2] - 0.60, foot[2], known.chin[2] + 0.04, known.mouth - 0.06), (0, 0.9, 1.0, 0)) * rise(spot.x, 0.85, 0.08) * rise(spot.y, 0.85, 0.05)
    return shape.vector(len(spot), x=spot.x * ((style["jaw"] - 1) * share + (style["chin_wide"] - 1) * chin), y=-style["chin_out"] * ahead) + shape.stroke(
        spot, (corner[0] + 0.05, corner[1] - 0.15, corner[2] + 0.16), (0.50, 0.75, 0.46), (style["corner_out"], 0, 0))


def cheeks(spot, style):
    """Soft and a little full, beside the mouth and under the eye."""
    return (shape.stroke(spot, (0.66, 0.0, spot.known.mouth + 0.36), (0.60, 0.75, 0.62), (0.8 * style["cheek"], -style["cheek"], 0.0))
            + shape.vector(len(spot), y=-style["brow_bone"] * hill(spot.z, 0.0, 0.26, 0.72) * rise(spot.x, 1.05, 0.55) * rise(spot.y, 0.7, 0.1)))


def skull(spot, style):
    """A rounder head over the brows."""
    return shape.vector(len(spot), x=style["skull"] * spot.x * rise(spot.z, -0.2, 0.9) * spot.of_head)


# The skull under the hair: one smooth dome for everybody of a sex, told outright and not pushed about by what the face is told, or it came out crooked: high on one, narrow on another, its top far behind.
# In eye distances from the middle between the eyes, as they stand in the end (`eyes_go`): `high` how high it is, `wide` half its breadth, at the level `level`; `front`, `back` how far it reaches before and behind
# the eyes; `square` how boxy it is seen from above, `dome` seen from the front and `brow` seen from the side over the face (2: an ellipse); `lean` how far the crown lies behind the middle; `nape` how far under the
# eyes the back of the head has become the neck. `skull_size`: one person's own share of it (1: the family's).
SKULL = {"high": 1.50, "wide": 1.05, "level": 0.28, "front": 0.52, "back": 2.05, "square": 2.5, "dome": 2.1, "brow": 2.1, "lean": 0.10, "nape": 1.15}


def dome(local, told, neck, eyes=0.0):
    """How far each place is from the middle of that dome, as a share of the way to its surface; and the middle. Under its level each cut goes over from the dome's to that of the `neck` (middle, half its breadth and
    depth), in one curve. `eyes`: how far back the eyes stand from where all is counted from."""
    up = np.clip((local[:, 2] - told["level"]) / (told["high"] - told["level"]), 0, None)
    gone = np.clip((told["level"] - local[:, 2]) / (told["level"] + told["nape"]), 0, 1) ** 1.25
    gone = gone * gone * (3 - 2 * gone)
    of = lambda word, there: told[word] + (there - told[word]) * gone
    told = {**told, "long": 0.5 * (told["back"] + told["front"]), "middle": 0.5 * (told["back"] - told["front"])}
    wide, long, middle_ = of("wide", neck[1]), of("long", neck[2]), of("middle", neck[0])
    middle = np.stack([0 * up, eyes + middle_ + told["lean"] * np.minimum(up, 1.3) ** 2, np.minimum(local[:, 2], told["level"])], axis=1)
    off = local - middle
    ring = (np.abs(off[:, 0] / wide) ** told["square"] + np.abs(off[:, 1] / long) ** told["square"]) ** (1 / told["square"])
    bow = told["dome"] + (told["brow"] - told["dome"]) * rise(-off[:, 1] / long, 0.0, 0.8)
    return (ring ** bow + up ** bow) ** (1 / bow), middle


def skull_laid(spot, style):
    """The head over brows, temples and nape laid on that dome; the face, the neck and what is under the ears stay, and an ear goes with the place it stands on, as it is."""
    if not style.get("skull_dome"):
        return np.zeros((len(spot), 3))
    known, size = spot.known, style.get("skull_size", 1.0)
    told = {**SKULL, **style["skull_dome"]}
    told = {word: value * size if word in ("high", "wide", "back") else value for word, value in told.items()}
    # What a word says of a skull (sliders of the face elsewhere) is said of the dome.
    for word, most in (("high", 0.06), ("wide", 0.04), ("back", 0.06)):
        told[word] += most * float(np.clip(style.get("more", {}).get("skull_" + word, 0.0), -1.5, 1.5))
    tube = {**NECK, **style.get("neck_tube", {})}
    neck = tuple(tube[word][0] for word in ("middle", "wide", "deep"))

    def way(local):
        far, middle = dome(local, told, neck, style.get("eyes_go", 0.0))
        # In front from the brows on, at the temples from the eyes on, behind the ears down to the nape.
        # (Between the brows lower than over the eyes: there it ran out over the root of the nose and left a crease, as of one who frowns.)
        low = line(local[:, 1], (0.10, 0.62, 1.40), (0.16, -0.30, -1.15)) - 0.16 * rise(np.abs(local[:, 0]), 0.30, 0.12) * rise(local[:, 1], 0.40, 0.20)
        share = rise(local[:, 2], low, low + line(local[:, 1], (0.10, 0.62, 1.40), (0.32, 0.36, 0.60)))
        return (share * (1 / np.maximum(far, 0.2) - 1))[:, None] * (local - middle)

    if "ear" in style:
        # (`ears_set` puts them on it, whole.)
        return way(spot.local)
    of_ear = shape.of_ear(spot)[:, None]
    root = way(np.array([[known.side, known.ear[1], known.ear[2] + 0.3 * known.ear_half[1]]]))[0]
    return way(spot.local) * (1 - of_ear) + root * of_ear


@functools.lru_cache(maxsize=1)
def ear_points():
    """How much each point of the base mesh belongs to an ear, as MakeHuman's own target has it that moves one: wholly the ear, less and less the skin round its root."""
    import toon_start as start
    one = start.target("ears/l-ear-trans-backward")
    far = np.linalg.norm(one + start.mirrored(one), axis=1)
    return far / far.max()


def ear_kept(spot, style):
    """The ear before any rule moves what is round it: its form, from its root out, about its middle; and its half breadth and height."""
    whole = ear_points()[:len(spot)] > 0.97
    low, high = spot.local[whole].min(axis=0), spot.local[whole].max(axis=0)
    form = spot.local - (0, *((low[1:] + high[1:]) / 2))
    # Its root: the plane through the points where it meets the skin of the head.
    pairs = neighbours()
    rim = np.zeros(len(spot), bool)
    rim[pairs[whole[pairs].sum(axis=1) == 1].ravel()] = True
    rim &= whole
    plane = np.linalg.lstsq(np.c_[np.ones(rim.sum()), form[rim, 1:]], form[rim, 0], rcond=None)[0]
    form[:, 0] -= plane[0] + form[:, 1:] @ plane[1:]
    return form, (high[1:] - low[1:]) / 2


# Which share of the breadth of an ear lies before its hollow, in the cheek.
HIDDEN = 0.38


def looks_of(form, own):
    """Which way the skin of the ears looks at each point, both ears laid over each other (each turned so that what stands furthest off the head looks out)."""
    import toon_start as start
    faces = start.base().faces["body"][..., 0]
    faces = faces[(ear_points()[faces] > 0.5).all(axis=1)]
    one, two, three, four = (form[faces[:, k]] for k in range(4))
    across, looks = np.cross(three - one, four - two), np.zeros_like(form)
    for k in range(4):
        np.add.at(looks, faces[:, k], across)
    looks /= np.maximum(np.linalg.norm(looks, axis=1), 1e-12)[:, None]
    # (One ear is mirrored on the other: its net turns the other way round.)
    left = start.base().points[:len(form), 0] < 0
    for side in (left, ~left):
        far = side & (ear_points()[:len(form)] > 0.97) & (own > 0.10)
        if far.any() and looks[far, 0].sum() < 0:
            looks[side] *= -1
    return looks


def ears_set(spot, style, kept):
    """The ears put on the finished head as they are, whole: pushed about with the skin beside them they came out flat on one head and sunk into another. `ear`: how far behind the eyes their front edge is,
    how high their middle, how tall they are, `side` how far out the side of the head is there and how much further for each step up, `open` how far their rim stands off it, `lobe` which share
    of that the lobe has, `root` which share of their breadth stands free of the head behind, `thick` how deep their form is, `broad` how broad against how tall and `up` how much their top rises as it goes out; what `ears_out` says for one person comes to that."""
    told, (form, half), much = style["ear"], kept, ear_points()[:len(spot)]
    size = told["tall"] * style["ears"] * style.get("ears_large", 1.0) / (2 * half[1])
    form = form * size
    # (Its root stays on the head and its front edge with it: only what stands off goes out, the more the further back it is, as a door does, and the more the higher it is: the lobe lies close.)
    along, high = np.clip((form[:, 1] / (half[0] * size) + 1) / 2, 0, 1.1), np.clip((form[:, 2] / (half[1] * size) + 1) / 2, 0, 1.1)
    close = told.get("lobe", 0.45) + (1 - told.get("lobe", 0.45)) * rise(high, 0.0, 0.8)
    # (Broad is the shell of it, over the lobe, and it grows backwards: the front edge stays.)
    wide = told.get("broad", 1.0) * (0.80 + 0.28 * rise(high, 0.05, 0.70))
    # (What is its shell and what its root is told by its own depth, before it is laid flatter: else the whole lobe counted as root and was drawn ahead.)
    own = form[:, 0].copy()
    form[:, 0] *= told.get("thick", 0.75) * close
    form[:, 1] = (form[:, 1] + half[0] * size) * wide - half[0] * size
    more_ = told["open"] + 0.30 * style["more"].get("ears_out", 0.0) - np.percentile(form[much > 0.97, 0], 97)
    out = more_ * along * rise(high, -0.1, 0.75) * rise(form[:, 0], 0.0, 0.06)
    placed = form + np.stack([out, -0.30 * out, 0 * out], axis=1)
    # Behind it is a groove: it is grown on by its front half alone, and its rim hangs over (`root`: how much of its breadth is free).
    held = (1 - rise(own, 0.0, 0.085)) * rise(along, 0.35, 1.0)
    placed[:, 1] -= told.get("root", 0.30) * 2 * half[0] * size * held
    if "egg" in told:
        # Its outline is an egg: `egg` how broad against its height, at which height broadest, and how far the round reaches up and down from there (a little more than the ear itself: so top and lobe
        # are blunt). What is laid flat and close loses its breadth, the lobe most of all: each height is drawn out from the front edge to where the egg ends (`HIDDEN` of its breadth lies in the cheek
        # before the hollow of the ear and is no part of the egg).
        breadth, at, above, below = told["egg"]
        shell, front, rows_ = much > 0.97, -half[0] * size, np.linspace(0.0, 1.0, 21)
        ends = np.array([np.percentile((placed[shell, 1] - front)[np.abs(high[shell] - row) < 0.06], 97) for row in rows_])
        told_ends = breadth * 2 * half[1] * size * (HIDDEN + (1 - HIDDEN) * np.sqrt(np.clip(1 - ((rows_ - at) / np.where(rows_ > at, above, below)) ** 2, 0.05, 1)))
        much_ = np.convolve(np.pad(np.clip(told_ends / np.maximum(ends, 1e-3), 0.6, 2.8), 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, "valid")
        placed[:, 1] = front + (placed[:, 1] - front) * np.interp(high, rows_, much_)
    if told.get("fat"):
        # Its rim is a roll and no leaf: what stands free is thicker, on both faces.
        placed = placed + told["fat"] * rise(own, 0.05, 0.12)[:, None] * looks_of(placed, own)
    # Its top stands up from the head, not straight out of it.
    placed[:, 2] += told.get("up", 0.5) * np.clip(placed[:, 0], 0, None) * rise(high, 0.25, 1.0)
    # (Of one person: `ears_back`, `ears_up`, a tenth of an eye distance each.)
    y, z = style.get("eyes_go", 0.0) + told["back"] + 0.10 * style["more"].get("ears_back", 0.0) + half[0] * size, told["high"] + 0.10 * style["more"].get("ears_up", 0.0)
    placed[:, 0] += told["side"][0] * style.get("skull_size", 1.0) + told["side"][1] * placed[:, 2]
    placed[:, 1:] += (y, z)
    if "follows" in told and "outline" in style:
        # It goes with the cheek before it, from the height of the eyes down to its lobe: on a narrow face it lies closer, on a broad one farther out. `follows`: the half breadth of the cheek for which
        # `side` is told, and which share of what this one is broader the ear goes out. Else a slim cheek went on widening before the lobe, and a full one fell in there.
        cheek, along_ = told["follows"]
        placed[:, 0] += along_ * (np.interp(0.66, LEVELS, style["outline"]) - cheek) * rise(-placed[:, 2], -0.15, 0.35)
    step = np.zeros((len(spot), 3))
    whole, skirt = much > 0.97, (much > 0.02) & (much <= 0.97)
    step[whole] = (placed - spot.local)[whole]
    # The skin round its root is drawn along, less and less: each point between goes nearly as far as those beside it in the mean (as far as they, and a web of skin stood between lobe and jaw).
    pairs = neighbours()
    pairs = pairs[(much[pairs] > 0.02).any(axis=1)]
    many = np.maximum(np.bincount(pairs.ravel(), minlength=len(spot)), 1)[:, None]
    for _ in range(80):
        mean = np.stack([np.bincount(pairs[:, 0], step[pairs[:, 1], axis], len(spot)) + np.bincount(pairs[:, 1], step[pairs[:, 0], axis], len(spot)) for axis in range(3)], axis=1) / many
        step[skirt] = 0.90 * mean[skirt]
    return step


def sockets(spot, style):
    """The eyes lie in the face: the skin round them goes back (`eyes_in`), and the root of the nose between them (`root_in`)."""
    much, root = style.get("eyes_in", 0.0), style.get("root_in", 0.0)
    if not much and not root:
        return np.zeros((len(spot), 3))
    ahead = rise(spot.y, 0.95, 0.45)
    eye = bump(np.hypot((spot.x - 0.53) / 0.60, (spot.z - 0.02) / np.where(spot.z > 0.02, 0.40, 0.44))) ** 0.6
    between = bump(np.hypot(spot.x / 0.42, (spot.z + 0.02) / 0.36)) ** 0.7
    step = shape.vector(len(spot), y=ahead * np.maximum(much * eye, root * between))
    # (Not the globes: where they lie the look tells, `ahead`, and all heights and depths of the face are counted from them.)
    step[SKIN:] = 0
    return step


def ears_ahead(spot, style):
    """The ears nearer to the eyes, and the side of the head with them: what lies between is drawn together, what lies behind drawn out. The face before the temples and the nape stay."""
    known = spot.known
    front, back = known.ear[1] - known.ear_half[0] - 0.05, known.ear[1] + known.ear_half[0] + 0.05
    share = line(spot.y, (0.10, front, back, back + 1.25), (0, 1.0, 1.0, 0)) * rise(spot.z, known.foot[2] - 0.75, known.foot[2] + 0.35) * rise(spot.x, 0.0, 0.45)
    return shape.vector(len(spot), y=-style["ears_ahead"] * share)


def jaw_up(spot, style):
    """The line from the chin to the ear rises, instead of running level and then up at a corner."""
    known = spot.known
    foot, corner = known.foot, known.jaw
    share = line(spot.y, (foot[1] + 0.10, corner[1] + 0.15, corner[1] + 1.0), (0, 1.0, 0)) * line(spot.z, (foot[2] - 0.75, foot[2] - 0.05, corner[2] + 0.10, corner[2] + 0.95), (0, 1.0, 1.0, 0))
    return shape.vector(len(spot), z=style["jaw_up"] * share)


# Where the outline of the lower face is told: shares of the way from the foot of the chin (0) up to the eyes (1).
LEVELS = (0.04, 0.12, 0.22, 0.34, 0.48, 0.64, 0.82, 1.0)


def outline_of(spot, before_ear=False):
    """Half the breadth of the face, seen from the front, at each of `LEVELS`: of what lies over the line of the jaw and is no ear (`before_ear`: nor the root of one, however it stands)."""
    known = spot.known
    foot, back = known.foot, known.lobe[1] if before_ear else known.ear[1] + 0.25
    share = (spot.z - foot[2]) / -foot[2]
    slant = foot[1] + 0.42 + (back - foot[1]) * np.clip(share / 0.40, 0, 1)
    face = np.flatnonzero((np.arange(len(spot)) < SKIN) & (spot.y < np.minimum(slant, back)) & (share > -0.06) & (share < 1.1) & (shape.of_ear(spot) < 0.3))
    return np.array([spot.x[face][np.abs(share[face] - level) < 0.055].max() for level in LEVELS])


def outline(spot, style):
    """The outline of the lower face as one curve: at each height the face is made as broad as `style["outline"]` tells (eye distances), more and more from beside the mouth to the side."""
    known, still = spot.known, style.get("eyes_still", 0.0)
    foot, was = known.foot, outline_of(spot, still > 0)
    share = (spot.z - foot[2]) / -foot[2]
    grow = line(share, (-0.55, *LEVELS, 1.45), (0, *(np.array(style["outline"]) / was - 1), 0))
    here = line(spot.x / np.interp(share, LEVELS, was), (0.15, 0.85), (0.0, 1.0)) * rise(spot.y, known.ear[1] + 1.0, known.ear[1])
    # (`eyes_still`: the eyes stay where they are. Their distance is what all else is counted in, and a broader temple drew them apart and nose and mouth larger with them.)
    here = here * (1 - still * rise(np.hypot((spot.x - 0.5) / 0.58, spot.z / 0.50), 1.75, 0.55))
    here = here * (1 - shape.of_ear(spot))
    ear = (np.array(style["outline"])[-1] / was[-1] - 1) * was[-1] * shape.of_ear(spot)
    return shape.vector(len(spot), x=grow * spot.x * here + ear)


def sides_even(spot, points, style):
    """What the rules pushed together between eye, ear and jaw is evened out once more, but for the ear."""
    known = spot.known
    lips = rise(np.hypot(spot.x / (1.25 * known.corner[0]), (spot.z - known.mouth) / 0.25), 1.5, 1.05)
    nose = shape.of_nose(spot, 1.05, 1.7) * rise(spot.z, known.under - 0.12, known.under)
    share = rise(spot.y, 2.1, 1.6) * hill(spot.z, known.foot[2] - 0.5, known.foot[2] + 0.4, 0.9) * (1 - shape.of_ear(spot)) * (1 - spot.round_eye(2.0)) * (1 - lips) * (1 - nose)
    return eased(points, share[:SKIN], style["even"], 0.45)


def lids_laid(spot, points):
    """The folds of the old lids are drawn flat: the new lids are laid on that skin, and what is left of a fold showed over them as a scratch."""
    share = rise(spot.off_lids, 3.0, 2.1) * rise(spot.off_lids, 0.9, 1.3) * rise(spot.y, 0.7, 0.4) * rise(spot.x, 0.16, 0.26)
    return eased(points, share[:SKIN], 14, 0.3)


def wings_soft(spot, points, style):
    """The groove between the wing of the nose and the cheek is drawn soft: narrow and short as the face is it was a crease with a dark shadow."""
    known = spot.known
    share = line(spot.x / known.wing[0], (0.45, 0.85, 1.7, 2.4), (0, 1.0, 1.0, 0)) * line(spot.z, (known.under - 0.14, known.under - 0.04, known.tip[2] + 0.12, known.tip[2] + 0.30), (0, 1.0, 1.0, 0)) * rise(spot.y, 0.4, 0.2)
    out = eased(points, share[:SKIN], 9, 0.2)
    # And a button of a nose has no edges at all.
    whole = shape.of_nose(spot, 1.0, 1.8) * line(spot.z, (known.under - 0.10, known.under, -0.20, -0.05), (0, 1.0, 1.0, 0))
    return eased(out, whole[:SKIN], style["nose_soft"], 0.45)


def nostrils_filled(spot, points, style):
    """The holes of the nose shallower (`nostril`, rounds): in so small a nose they are two black slits."""
    known = spot.known
    share = line(spot.z, (known.under - 0.10, known.under - 0.02, known.tip[2] - 0.02, known.tip[2] + 0.06), (0, 1.0, 1.0, 0)) * rise(spot.x, 1.0 * known.wing[0], 0.7 * known.wing[0]) * rise(spot.y, known.tip[1] + 0.06, known.tip[1] + 0.14)
    return eased(points, share[:SKIN], style["nostril"])


def lips_laid(spot, points, style):
    """The skin right under the lower lip and over the upper one is one even slope: the net has a groove there that showed as a dark notch from the side."""
    known, over = spot.known, spot.over_mouth
    under = style["under_lip"] * line(over, (-0.46, -0.32, -0.13, -0.09), (0, 1.0, 1.0, 0)) + 0.6 * style["under_lip"] * line(over, (0.07, 0.11, 0.20, 0.26), (0, 1.0, 1.0, 0))
    share = under * rise(spot.x, 0.75, 0.35) * rise(spot.y, known.front + 0.35, known.front + 0.20)
    return eased(points, share[:SKIN], 12)


def more(spot, style):
    """What the sliders of the face do, by their own rules: what is nothing more than a slider needs no rule of its own here."""
    step = np.zeros((len(spot), 3))
    for name, much in style["more"].items():
        # (Ears that are put on whole are told there, `ears_set`.)
        if name not in OF_LIPS and not (name in OF_EARS and "ear" in style):
            step += much * shape.SLIDERS[name].rule(spot)
    return step


OF_LIPS = ("lip_upper", "lip_lower", "mouth_bow")
OF_EARS = ("ears_out", "ears_big", "ears_up", "ears_back")


def lips(spot, style):
    """The same for the lips, once the chin stands where it belongs: a full lower lip over a chin that still lay back was taken for the chin, and all that is told from there went wrong."""
    return sum((style["more"].get(name, 0.0) * shape.SLIDERS[name].rule(spot) for name in OF_LIPS), np.zeros((len(spot), 3)))


def pulls(spot, style):
    """Strokes of a soft brush, the last touch on a head: `pulls`, each (place, how far round it, step) in eye distances, on the left side (the right one follows). The ears stay."""
    step = np.zeros((len(spot), 3))
    for place, reach, push in style.get("pulls", ()):
        step += shape.stroke(spot, place, np.asarray(reach, float), push)
    return step * (1 - shape.of_ear(spot))[:, None]


RULES = (more, ears_ahead, jaw_up, heights, nose, mouth, jaw, lips, cheeks, skull, outline, outline, skull_laid, skull_laid, sockets, pulls)


def larger(spot, style):
    """The whole head larger on its neck, and the neck thinner or thicker (metres)."""
    marks, neck = spot.marks, spot.of_head[:, None]
    root = np.array([0.0, marks.middle[1] + 0.9 * marks.unit, marks.chin[2]])
    step = (style["head"] - 1) * (spot.points - root) * neck
    axis = np.array([0.0, marks.middle[1] + 1.35 * marks.unit, 0.0])
    ring = hill(spot.neck_level, -1.35, -0.55, 0.12) * rise(spot.x, 1.9, 1.3)
    up = style["neck_long"] * marks.unit * rise(spot.neck_level, -1.05 + 0.45 * rise(spot.x, 0.5, 1.3), -0.02)
    # `neck_deep`: thicker from the throat to the nape alone; `neck_ahead`: nearer under the chin, so that it stands upright under the head and does not reach forward to it (eye distances).
    size = np.array([style["neck"], style["neck"] * style.get("neck_deep", 1.0), 1.0]) - (1, 1, 1)
    return step + size * ((spot.points - axis) * (1, 1, 0)) * ring[:, None] + np.outer(up, (0, 0, 1)) - np.outer(style.get("neck_ahead", 0.0) * marks.unit * ring, (0, 1, 0))


# The neck under the head: a round tube, told level by level along a slant that rises from the foot of the chin (0) to the nape: how far behind the eyes its middle is, half its breadth, half its depth.
NECK = {"levels": (0.0, -0.15, -0.45, -0.75), "middle": (0.98, 0.97, 0.98, 0.97), "wide": (0.72, 0.71, 0.74, 0.86), "deep": (0.72, 0.72, 0.73, 0.77), "usual": 0.80, "own": 0.6, "ends": (-1.15, -0.78), "begins": (0.35, 0.80)}


def neck_back(spot, style):
    """The head carried further back (or forward) on the body, so that the neck stands upright under it (metres)."""
    return np.outer(style.get("head_back", 0.0) * spot.marks.unit * rise(spot.neck_level, -1.10, -0.10), (0, 1, 0))


def neck_laid(spot, style):
    """The skin of the neck laid on that tube, under the jaw and the nape and over the shoulders; a thick neck stays thicker than a thin one by a part (`own`) of what it was (metres)."""
    told, known = {**NECK, **style["neck_tube"]}, spot.known
    foot, local = known.foot, spot.local
    level = local[:, 2] - foot[2] - 0.22 * np.clip(local[:, 1] - foot[1], -0.2, 1.6)
    levels = told["levels"][::-1]
    of = lambda word: line(level, levels, told[word][::-1])
    here = (np.arange(len(spot)) < SKIN) & (level < 0.20) & (level > -1.45)
    broad = np.percentile(spot.x[here & (np.abs(level + 0.30) < 0.12)], 97) / told["usual"]
    # (How far aside the tube takes the skin along: further on a stout body, whose own neck stood beside the tube like a bag.)
    aside = np.clip(broad, 1.0, 1.6)
    size = np.clip(broad, 0.7, 1.5) ** told["own"] * style.get("neck_size", 1.0)
    y = style.get("eyes_go", 0.0) + of("middle")
    # (`neck_size` is told for its breadth: from front to back a neck goes along with that by a third, or a slim one on a stout body had a pit under the ear.)
    deep = size * (1 + 0.33 * (style.get("neck_size", 1.0) - 1)) / style.get("neck_size", 1.0)
    off = np.stack([local[:, 0] / (of("wide") * size), (local[:, 1] - y) / (of("deep") * deep)], axis=1)
    far = (np.abs(off) ** 2.25).sum(axis=1) ** (1 / 2.25)
    # (Not the chin: the tube `begins` so far behind it.)
    share = rise(level, *told["ends"]) * rise(level, 0.08, -0.12) * rise(spot.x, 1.25 * aside, 0.95 * aside) * rise(local[:, 1] - foot[1], *told["begins"]) * here
    step = np.zeros((len(spot), 3))
    step[:, :2] = (share * (1 / np.maximum(far, 0.35) - 1))[:, None] * np.stack([local[:, 0], local[:, 1] - y], axis=1)
    # The shoulders beside it lower by `drop`: a neck looks long and slim by the line that leaves it.
    step[:, 2] -= told.get("drop", 0.0) * here_wide(spot, level) * rise(spot.x, 0.30, 0.95) * rise(spot.x, 2.1, 1.3)
    step[:, 0] *= np.where(spot.points[:, 0] < spot.marks.middle[0], -1.0, 1.0)
    return step * spot.marks.unit


def here_wide(spot, level):
    """The skin of neck and shoulders, softly from under the ears down to the collar bones and the shoulder blades."""
    return (np.arange(len(spot)) < SKIN) * rise(level, -0.10, -0.40) * rise(level, -1.60, -0.95)


def nape_even(spot, points, style):
    """Where head and neck meet behind the ears the skin is evened out: three curves end there."""
    known = spot.known
    level = spot.z - known.foot[2] - 0.22 * np.clip(spot.y - known.foot[1], -0.2, 1.6)
    back = spot.y - style.get("eyes_go", 0.0)
    share = hill(level, -0.60, 0.05, 0.75) * rise(back, 0.80, 1.25) * (1 - rise(ear_points()[:len(spot)], 0.02, 0.20))
    return eased(points, share[:SKIN], 26, 0.5)


def lips_shut(points, marks, over=0.022):
    """The lips meet at rest: from the middle to the corner the lower one comes up to the upper one and a hair's breadth (`over`, eye distances) behind its edge."""
    import toon_start as start
    local = (points[:SKIN] - marks.middle) / marks.unit
    falls = -turned(start.target("jawOpen", "parle_faceunits"))[:SKIN, 2] / 10 / marks.unit
    known = shape.known(marks)
    x, corner = np.abs(local[:, 0]) / known.corner[0], known.corner[0]
    # What the open jaw takes along is the lower lip: by the middle all of it, at the corner half.
    part = np.interp(x, (0, 0.35, 0.75, 1.0), (0.30, 0.27, 0.215, 0.215)) * falls.max() / 0.6
    near = (np.abs(local[:, 2] - known.mouth) < 0.16) & (x < 1.02) & (local[:, 1] < known.corner[1] + 0.05)
    bins, low, high = [], [], []
    for middle in np.linspace(0, 0.95, 11):
        some = near & (np.abs(x - middle) < 0.09)
        # Where the two are nearest: the lowest of the upper lip and the highest of the lower one, not far behind their fronts.
        up, down = local[some & (falls < part)], local[some & (falls >= part)]
        if not len(up) or not len(down):
            continue
        front = min(up[:, 1].min(), down[:, 1].min()) + 0.17
        up, down = up[up[:, 1] < front], down[down[:, 1] < front]
        if len(up) and len(down):
            bins.append(middle)
            low.append(up[:, 2].min())
            high.append(down[:, 2].max())
    gap = np.clip(np.array(low) - np.array(high) + over, 0, 0.08)
    lower = near & (falls >= part)
    step = np.interp(x[lower], bins, gap) * rise(local[lower, 2], np.interp(x[lower], bins, high) - 0.10, np.interp(x[lower], bins, high) - 0.01) * rise(x[lower], 1.02, 0.93)
    out = points.copy()
    out[np.flatnonzero(lower), 2] += step * marks.unit
    return out


def styled(points, sex, variant=None):
    """The plain person (metres, y up, the face to +z) with a head of the style."""
    import toon_start as start
    style = told(sex, variant)[0]
    points = points + sum(much * start.target(name) for name, much in style["targets"].items()) / 10
    points = plain = turned(points)
    spot = lambda: shape.Spot(points, marks_of(points), "any")
    points = round_ears(spot(), points, style)
    points = smoothed(spot(), points, style)
    # How far back the globes will stand in the end (`toon_eyes.Eye`): what is told of the skull and the ears is counted from there.
    first, look = spot(), told(sex, variant)[1]
    style["eyes_go"] = 0.5 * (look["ball"] - first.marks.radius / first.marks.unit) - look["ahead"] if "skull_dome" in style else 0.0
    kept = ear_kept(first, style) if "ear" in style else None
    for rule in RULES + ((lambda one, style: ears_set(one, style, kept)),) * ("ear" in style):
        one = spot()
        step = rule(one, style) * one.marks.unit
        step[:, 0] *= np.where(points[:, 0] < one.marks.middle[0], -1.0, 1.0)
        points = points + step
    points = sides_even(spot(), points, style)
    points = lids_laid(spot(), points)
    points = wings_soft(spot(), points, style)
    points = nostrils_filled(spot(), points, style)
    points = lips_laid(spot(), points, style)
    points = points + larger(spot(), style)
    if "neck_tube" in style:
        points = points + neck_back(spot(), style)
        points = points + neck_laid(spot(), style)
        points = nape_even(spot(), points, style)
    marks = marks_of(points)
    if "relief" in style:
        # Nose and mouth built of round bodies, the last word on the form there: nothing smooths it after this.
        import toon_relief
        local, laid = toon_relief.shaped((points[:SKIN] - marks.middle) / marks.unit, style, shape.known(marks), painted_as(sex, variant)["lips"])
        points = np.concatenate([marks.middle + marks.unit * local, points[SKIN:]])
        LAID[sex, variant] = laid, marks.middle, marks.unit
        if kept:
            # The ears once more, whole: what was laid round them since drew their lower half into the side of the head.
            one = shape.Spot(points, marks, "any")
            step = ears_set(one, style, kept) * marks.unit
            step[:, 0] *= np.where(points[:, 0] < marks.middle[0], -1.0, 1.0)
            points = points + step
        marks = marks_of(points)
    else:
        # Twice: a wide gap is not made good at one go.
        points = lips_shut(points, marks)
        points = lips_shut(points, marks_of(points))
    # The block the upper teeth are built in keeps its form and only grows with the head: the rules that shorten a face would press it flat. The lower one goes with the jaw as it is, or its
    # gum would come out under the chin of a wide open mouth. Both stand where the face took them, their edges
    # `TEETH` under the line of the closed lips: so an open mouth shows the upper ones, and the lower ones not down to their gums.
    # (Where the lips are built their line is told, and not looked for.)
    mouth = marks.middle[2] + (-style["mouth"] if "relief" in style else shape.known(marks).mouth) * marks.unit
    for (first, last), under, way in ((start.UPPER, TEETH[0], 1), (start.LOWER, 0.045 if "relief" in style else TEETH[1], -1)):
        block = points[first:last].copy() if way < 0 else (plain[first:last] - plain[first:last].mean(axis=0)) * style["head"] + points[first:last].mean(axis=0)
        # In a narrow mouth the row is narrower, or it comes out beside the lips when they part.
        block[:, 0] *= style["teeth"]
        if way < 0:
            # The lower row stands a little behind the upper one, and clear of the lip that goes down before it.
            block[:, 1] += 0.09 * marks.unit
        # Never so near behind the lips that they come through them: an old mouth lies further back over the same teeth.
        block[:, 1] += max(marks.middle[1] + (shape.known(marks).front + 0.17) * marks.unit - block[:, 1].min(), 0)
        ahead = start.block_front(block, -block[:, 1])
        block[:, 2] += mouth - under * marks.unit - way * (way * block[ahead, 2]).min()
        points[first:last] = block
    return back(points)


TEETH = (0.08, 0.10)
LAID = {}                                                          # what `toon_relief` laid on each head that was made, for the finer net of `toon_start`


def jaw_share(points, plain):
    """How far a jaw opens against MakeHuman's: as much less as the face is shorter from the eyes to the chin (`points` of the style, `plain` without it, both as `toon_start` has them)."""
    long = [abs((marks.chin[2] - marks.middle[2])) for marks in (marks_of(turned(some)) for some in (points, plain))]
    return long[0] / long[1]


def jaw_evened(points, step):
    """The move of a jaw that opens, evened out over chin, jaw and throat, but not on the lips and round them. MakeHuman tells it point by point, and on these heads the points under the chin lie closer together than on
    its own: the jaw went further back than there was room before the next row stood still, and beside the chin and down the throat the skin lay over itself, two dark cuts in a beard."""
    spot = shape.Spot(turned(points), marks_of(turned(points)), "any")
    far = np.hypot(spot.x / spot.known.corner[0], (spot.z - spot.known.mouth) / 0.30)
    low = (rise(far, 1.2, 2.2) * rise(spot.z, spot.known.mouth + 0.35, spot.known.mouth - 0.05))[:SKIN]
    step = eased(step, low, 80)
    # Where that is not enough what still turns over is evened out by itself: under the chin of the stout, each time over a wider place (over a small one the step only moved to its rim), and then right under a lower lip
    # that falls further than the chin does, a little and close by, all but the lips and the first rows round them.
    import toon_relief
    import toon_start as start
    faces, hidden = start.triangles_of("body")[0], toon_relief.inside()
    across = lambda place: np.cross(place[faces[:, 1]] - place[faces[:, 0]], place[faces[:, 2]] - place[faces[:, 0]])
    rest = across(points)
    front = rise(spot.z, spot.known.mouth + 0.10, spot.known.mouth - 0.05)[:SKIN] * ~hidden
    front[toon_relief.rings()[2:toon_relief.CONTACT - toon_relief.FIRST + 1]] = 0
    for free, turns, wider, rounds in ((np.minimum(4 * low, 1), 12, 1, 5), (front, 8, 0, 0)):
        for number in range(turns):
            over = ((rest * across(points + step)).sum(axis=1) < 0.05 * (rest ** 2).sum(axis=1)) & (free[faces] > 0).all(axis=1) & ~hidden[faces].any(axis=1)
            if not over.any():
                break
            much = np.zeros(SKIN)
            much[faces[over].ravel()] = 1
            for _ in range(3 + wider * number if wider else 1):
                much[faces[(much[faces] > 0).any(axis=1)].ravel()] = 1
            step = eased(step, much * free, 10 + rounds * number if wider else 4)
    return lining_behind(spot, step)


def lining_behind(spot, step):
    """The same move, the pocket behind the lips going with the skin it lies close behind: by MakeHuman's own it went back less than cheek and chin before it, and its lowest fold came out through them: two dark cuts
    beside the chin of an open mouth. (Not the first rows inside of the lips, which are the lips' own.)"""
    import toon_relief
    from scipy.spatial import cKDTree
    place, hidden, own = spot.local[:SKIN], toon_relief.inside(), np.zeros(SKIN, bool)
    own[toon_relief.rings()[toon_relief.CONTACT - toon_relief.FIRST:toon_relief.CONTACT - toon_relief.FIRST + 4]] = True
    skin, lining = np.flatnonzero(~hidden & (place[:, 1] < 0.9)), np.flatnonzero(hidden & ~own)
    far, near = cKDTree(place[skin]).query(place[lining], 6)
    share = 1 / np.maximum(far, 1e-3) ** 2
    before = (step[skin[near]] * (share / share.sum(axis=1)[:, None])[..., None]).sum(axis=1)
    out = step.copy()
    out[lining] += rise(far[:, 0], 0.45, 0.22)[:, None] * (before - step[lining])
    return out


def lip_rounded(points, step):
    """The move of a jaw that opens, the lower lip in one round line: MakeHuman's falls less and less in a straight line from the middle to the corner, and the wide open mouth was a "V"."""
    spot = shape.Spot(turned(points), marks_of(turned(points)), "any")
    known, falls = spot.known, -step[:, 1] / spot.marks.unit
    x, places = spot.x / known.corner[0], np.linspace(0, 1, 5)
    lip = (np.abs(spot.z - known.mouth) < 0.10) & (spot.y < known.corner[1] + 0.05) & (np.arange(len(spot)) < SKIN)
    was = np.array([falls[lip & (np.abs(x - place) < 0.14)].max() for place in places])
    most, corner = was[0], was[-1]
    ratio = np.interp(x, places, (corner + (most - corner) * (1 - places ** 2.6) ** 0.62) / was)
    here = rise(falls / np.interp(x, places, was), 0.35, 0.85) * rise(x, 1.02, 0.96) * rise(spot.z, known.foot[2] + 0.05, known.mouth - 0.16) * rise(spot.y, known.corner[1] + 0.45, known.corner[1] + 0.10)
    here[SKIN:] = 0
    return step * (1 + (ratio - 1) * here)[:, None]


def mouth_share(points, plain):
    """How far the lips go in a smile, a kiss and all else they do, against MakeHuman's: as much less as the mouth is narrower (no more for one that is broader)."""
    wide = [marks_of(turned(some)) for some in (points, plain)]
    return min(1.0, wide[0].told["corner"][0] * wide[0].unit / (wide[1].told["corner"][0] * wide[1].unit))


def softened(points, step):
    """The move of a smile without the small dents beside the corners of the mouth, where the net is coarse and turns: evened out with its neighbours, but on the lips."""
    spot = shape.Spot(turned(points), marks_of(turned(points)), "any")
    known = spot.known
    far = np.hypot(spot.x / known.corner[0], (spot.z - known.mouth) / 0.20)
    return eased(step, (rise(far, 0.95, 1.35) * rise(spot.y, 1.3, 0.8))[:SKIN], 14)


def calmed(points, step):
    """The move of a brow evened out round the eye: there the old lid lies in a fold, whose two sides went different ways and showed as a scratch over the new one."""
    spot = shape.Spot(turned(points), marks_of(turned(points)), "any")
    return eased(step, (rise(spot.off_lids, 3.0, 2.2) * rise(spot.y, 0.9, 0.5))[:SKIN], 6)


# ---- what is painted on the skin, by the place of each point of it

def lip_share(local, known, lips):
    """How much a place of the skin is lip (0 to 1): an even outline with a soft bow, whatever the net under it is like. `local` in eye distances."""
    x = np.abs(local[:, 0]) / known.corner[0]
    over = local[:, 2] - known.mouth - (known.corner[2] - known.mouth) * np.clip(x, 0, 1.2) ** 2
    round_ = np.sqrt(np.clip(1 - (x / 0.99) ** 2, 0, 1))
    top = lips[0] * round_ ** 1.1 * (1 - 0.20 * bump(x / 0.24) + 0.10 * bump((x - 0.28) / 0.25))
    foot = lips[1] * round_ ** 0.95
    soft = 0.012
    return rise(over, top + soft, top - soft) * rise(over, -foot - soft, -foot + soft) * rise(local[:, 1], known.corner[1] + 0.30, known.corner[1] + 0.15) * (x < 1.0)


def blush(local, known):
    """A little warmth on the cheeks, the tip of the nose and the ears (0 to 1)."""
    x = np.abs(local[:, 0])
    # (Over the whole cheek, from under the eye to the height of the mouth: a spot under the eye looked like a doll's.)
    cheek = bump(np.hypot((x - 0.60) / 0.66, (local[:, 2] + 0.38) / 0.50)) * rise(local[:, 1], 0.8, 0.3)
    tip = bump(np.linalg.norm((local - known.tip) / (0.26, 0.4, 0.22), axis=1))
    # (No lower than an ear: a broad jaw and the shoulders of a stout man lie as far out, and had red patches.)
    ear = rise(x, known.side - 0.02, known.side + 0.10) * rise(local[:, 1], 0.5, 0.8) * rise(local[:, 2], known.mouth - 0.05, known.mouth + 0.20)
    return np.clip(0.9 * cheek + 0.5 * tip + 0.6 * ear, 0, 1)


def lined(local, known):
    """The folds of an older face, drawn soft into its skin (0 to 1): beside nose and mouth, under the eyes, at their outer corners and on the forehead."""
    x, z, ahead = np.abs(local[:, 0]), local[:, 2], rise(local[:, 1], 0.9, 0.5)
    wing, corner, ball = known.wing, known.corner, known.ball

    def along(places, wide, much):
        """A stroke through some places (aside, up), thin at both ends."""
        places, best = np.array(places, float), np.zeros(len(x))
        steps = len(places) - 1
        for number, (a, b) in enumerate(zip(places[:-1], places[1:])):
            share = np.clip(((x - a[0]) * (b - a)[0] + (z - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1)
            far = np.hypot(x - a[0] - share * (b - a)[0], z - a[1] - share * (b - a)[1])
            best = np.maximum(best, bump(far / wide) * np.sin(np.pi * np.clip((number + share) / steps, 0.04, 0.96)) ** 0.6)
        return much * best

    side, under = wing[0] + 0.07, known.foot[2]
    out = along([(side, wing[2] + 0.06), (0.5 * (side + corner[0]) + 0.06, 0.5 * (wing[2] + corner[2])), (corner[0] + 0.10, corner[2] - 0.02), (corner[0] + 0.09, corner[2] - 0.14)], 0.046, 0.32)
    out += along([(corner[0] + 0.02, corner[2] - 0.03), (corner[0] + 0.05, 0.6 * corner[2] + 0.4 * under)], 0.032, 0.10)
    out += along([(ball[0] - 0.25, -0.17), (ball[0], -0.245), (ball[0] + 0.24, -0.18)], 0.030, 0.28)
    for turn in (0.10, 0.0, -0.10):
        out += along([(ball[0] + 0.33, 0.02 + 0.6 * turn), (ball[0] + 0.50, 0.02 + 1.6 * turn)], 0.018, 0.20)
    for high in (0.62, 0.78, 0.93):
        out += along([(0.0, high - 0.015), (0.30, high + 0.015), (0.62, high - 0.03)], 0.020, 0.16) * rise(x, -0.01, 0.0)
    return np.clip(out, 0, 1) * ahead


# The shades of a face whose nose and mouth are built (`shaded`): how much of each there is and its tone, a factor on the skin's. A person tells what is other in `paint["shade"]`.
SHADE = {"hollow": 0.80, "hollow_at": 0.150, "hollow_wide": 0.45, "hollow_tone": (0.80, 0.71, 0.67), "inner": 0.36, "inner_tone": (0.74, 0.65, 0.61), "side": 0.16, "side_at": (0.92, 0.72, 0.55), "side_wide": 1.0, "side_tone": (0.80, 0.72, 0.68), "under": 0.34, "under_lip": 0.40,
         "under_lip_at": 0.215, "nose": 0.0, "nose_tone": (0.76, 0.64, 0.60), "jaw": 0.85, "neck": 0.0, "neck_tone": (0.88, 0.80, 0.80), "neck_from": (0.20, -0.16), "light": 1.0, "bridge": 0.0, "red": 1.0, "lid": 0.0, "lid_tall": 0.16, "lid_tone": (0.78, 0.66, 0.60), "lid_edge": 0.0, "lid_edge_tone": (0.62, 0.48, 0.42),
         # The rim of the lower lid from its middle on and round the outer corner, where the lashes are; and what else a painter touches up: (from which mark, (aside, up), (how far aside, how far up), how much lighter, how much redder).
         "low_rim": 0.0, "low_rim_tone": (0.74, 0.60, 0.53), "touch": ()}


def shaded(local, known, eyes, lips, built=False, shade=None, nose=None):
    """What makes a painted face live, as factors on its colour (n x 3): a soft red-brown shade over the upper lid as far as the bone of the brow and a breath of it under the eye, shade beside the
    root of the nose, along and under it and under the lower lip, redder ears and tip of the nose, and light on forehead, bridge, cheekbone and the middle of the lower lip. `nose`: how much each
    place is on the nose itself (0 to 1)."""
    x, y, z = np.abs(local[:, 0]), local[:, 1], local[:, 2]
    ball, front, red, dark = known.ball[0], rise(y, 0.75, 0.35), np.array([0.90, 0.70, 0.64]), np.array([0.80, 0.70, 0.66])
    out, light = np.ones((len(x), 3)), np.zeros(len(x))

    def lay(share, colour):
        out[:] *= 1 + np.clip(share, 0, 1)[:, None] * (np.asarray(colour) - 1)

    spot = lambda aside, up, wide, tall: bump(np.hypot((x - aside) / wide, (z - up) / tall)) * front
    top, foot, wing, under = eyes["top"][0], eyes["foot"][0], known.wing, known.under
    if built:
        # Nose and mouth have a form of their own (`toon_relief`), and that makes most of their shade; the rest stands in `SHADE`, one word for each.
        told = {**SHADE, **(shade or {})}
        wing, tip = known.wing, known.tip
        # Between lid and brow, a wide soft band that follows the lid; darkest over the inner corner of the eye.
        ring = bump((np.hypot((x - ball) / 0.42, (z + 0.02) / (top + told["hollow_at"] + 0.02)) - 0.98) / told["hollow_wide"]) * rise(z, -0.02, 0.12) * rise(x, 0.03, 0.19) * front
        lay(told["hollow"] * ring * (0.75 + 0.25 * rise(ball - x, -0.2, 0.2)), told["hollow_tone"])
        lay(told["inner"] * spot(ball + eyes["inner"][0] - 0.02, top - 0.045, 0.16, 0.21), told["inner_tone"])
        # And right over the lashes, along the rim of the upper lid, lost on the way up: there an eye of this style is darkest.
        import toon_eyes
        way = np.linspace(0, 1, 200)
        edge = toon_eyes.edge(eyes, 1.0, way, True)
        rim, share = np.interp(x - ball, edge[:, 0], edge[:, 1]), np.interp(x - ball, edge[:, 0], way)
        lay(told["lid"] * rise(z, rim - 0.02, rim + 0.02) * rise(z, rim + told["lid_tall"], rim) * rise((x - ball - 0.03) ** 2 + (0.6 * z) ** 2, 0.110, 0.045) * front, told["lid_tone"])
        # The edge of the upper lid itself, whose wall faces ahead and was a light line between the lashes and the white.
        # (Along its own line, and lost before the corners: by straight pieces a wedge of it stood over the lashes, and past the inner corner it was a dark dash in the skin.)
        lay(told["lid_edge"] * rise(z, rim - 0.055, rim - 0.030) * rise(z, rim + 0.026, rim + 0.004) * rise(share, 0.02, 0.16) * rise(share, 0.99, 0.88) * front, told["lid_edge_tone"])
        low = toon_eyes.edge(eyes, 1.0, way, False)
        foot_rim, share = np.interp(x - ball, low[:, 0], low[:, 1]), (x - ball - low[0, 0]) / (low[-1, 0] - low[0, 0])
        beside = np.hypot((x - ball - low[-1, 0]) / 0.075, (z - low[-1, 1]) / 0.085)
        lay(told["low_rim"] * np.maximum(rise(z, foot_rim - 0.055, foot_rim - 0.012) * rise(z, foot_rim + 0.045, foot_rim + 0.020) * rise(share, 0.30, 0.70) * rise(share, 1.03, 0.97), rise(beside, 1.0, 0.45) * rise(share, 0.92, 1.0)) * front, told["low_rim_tone"])
        for mark, (aside, up), (wide, tall), lighter, redder in told["touch"]:
            at = {"tip": tip[2], "mouth": known.mouth, "eyes": 0.0, "chin": known.foot[2]}[mark]
            out *= np.exp(spot(aside, at + up, wide, tall)[:, None] * (lighter + redder * np.array((0.5, -0.5, -0.5))))
        # Close beside the nose, from the inner corner down to the wing, lost in the cheek; under it; under the lower lip; on the lower jaw.
        # (`side_wide`: with broader wings than that the bridge is no broader: the shade ran straight up from them to the eyes and made a box of a broad nose.)
        along = np.interp(z, (tip[2] - 0.05, tip[2] + 0.12, -0.05), np.minimum(wing[0], (1.0, told["side_wide"], told["side_wide"])) * told["side_at"])
        lay(told["side"] * bump((x - along) / 0.12) * rise(z, tip[2] - 0.12, tip[2] + 0.04) * rise(z, 0.12, -0.10) * front, told["side_tone"])
        lay(told["under"] * spot(0.0, tip[2] - 0.125, 1.1 * wing[0], 0.070), (0.76, 0.66, 0.63))
        # The ball of the nose itself: darker close to the outer edge of the wings and along its foot, light in the middle.
        if nose is not None:
            edge_, foot_ = rise(x / wing[0], 0.72, 1.04) * rise(z, tip[2] + 0.07, tip[2] - 0.03), rise(z, tip[2] + 0.02, tip[2] - 0.075)
            lay(told["nose"] * nose * (1 - (1 - 0.8 * edge_) * (1 - foot_)), told["nose_tone"])
        lay(told["under_lip"] * spot(0.0, known.mouth - told["under_lip_at"], 0.24, 0.075), (0.82, 0.73, 0.69))
        # (From a little over the mouth on down, for the light comes from above.)
        lay(told["jaw"] * rise(z, known.mouth + 0.15, known.mouth - 0.25) * rise(y, 1.5, 1.0) * rise(z, known.foot[2] - 0.19, known.foot[2] - 0.03), (0.84, 0.77, 0.76))
        # The neck lies in the shade of the head, all of it alike, and the shade begins softly on the cheek over the line of the jaw, from the foot of the chin up to the lobe: a jaw ended hard on a dark neck, like a mask.
        line = np.interp(y, (known.foot[1], known.jaw[1], known.lobe[1], known.lobe[1] + 0.6), (known.foot[2] - 0.02, known.jaw[2] - 0.07, known.lobe[2] - 0.16, known.lobe[2] + 0.02))
        lay(told["neck"] * rise(z - line, *told["neck_from"]), told["neck_tone"])
        # Redder ears and tip of the nose; light on forehead, bridge and cheekbone.
        lay(told["red"] * (0.26 * bump(np.linalg.norm((local - tip) / (0.24, 0.35, 0.20), axis=1)) + 0.32 * rise(x, known.side - 0.02, known.side + 0.08) * rise(y, known.lobe[1] - 0.10, known.lobe[1] + 0.12) * rise(z, known.mouth - 0.05, known.mouth + 0.20)), (1.02, 0.82, 0.76))
        lay(told["light"] * (0.7 * spot(0.0, 0.70, 0.62, 0.32) + 0.35 * spot(0.0, 0.45 * tip[2], 0.07, 0.24) + 0.5 * spot(0.80, -0.36, 0.30, 0.16)), (1.09, 1.09, 1.08))
        # The bridge of the nose is thin skin over bone: a little redder.
        lay(told["bridge"] * spot(0.0, 0.45 * tip[2], 0.13, 0.30), (0.98, 0.88, 0.86))
        return out
    lay(0.95 * spot(ball + 0.02, top + 0.02, 0.46, 0.19), red)
    lay(0.14 * spot(ball, foot - 0.04, 0.42, 0.12), red)
    lay(0.40 * spot(0.21, -0.02, 0.13, 0.24), dark)
    lay(0.22 * spot(wing[0] + 0.05, wing[2] + 0.02, 0.09, 0.15) + 0.12 * spot(0.0, under - 0.035, 0.26, 0.07), dark)
    lay(0.35 * spot(0.0, known.mouth - lips[1] - 0.055, 0.17, 0.055), dark)
    lay(0.30 * bump(np.linalg.norm((local - known.tip) / (0.24, 0.35, 0.20), axis=1)) + 0.32 * rise(x, known.side - 0.02, known.side + 0.08) * rise(y, 0.4, 0.7), (1.02, 0.80, 0.74))
    light += 0.7 * spot(0.0, 0.70, 0.62, 0.32) + 0.6 * spot(0.0, 0.45 * known.tip[2], 0.09, 0.24) + 0.5 * spot(0.80, -0.36, 0.30, 0.16) + 0.6 * spot(0.0, known.mouth - 0.55 * lips[1], 0.20, 0.05)
    lay(light, (1.09, 1.09, 1.08))
    return out


def freckled(local, known):
    """Freckles over the nose and under the eyes (0 to 1), each where chance put it once and for all."""
    x, z = local[:, 0], local[:, 2]
    chance, out = np.random.default_rng(12), np.zeros(len(x))
    for _ in range(58):
        aside, up, large = chance.normal(0, 0.42), 0.62 * known.tip[2] + chance.normal(0, 0.085), chance.uniform(0.009, 0.017)
        # (Longer than broad, each lying its own way, and hardly two equally dark: round dots of one tone looked like a rash.)
        lies, much = chance.uniform(-0.9, 0.9), chance.uniform(0.22, 0.65)
        along, across = (x - aside) * np.cos(lies) + (z - up) * np.sin(lies), (z - up) * np.cos(lies) - (x - aside) * np.sin(lies)
        out = np.maximum(out, much * bump(np.hypot(along / (1.7 * large), across / (0.8 * large))))
    return out * rise(local[:, 1], 0.6, 0.3)


def bearded(local, known):
    """Where a man is shaved (0 to 1): over the lip, on the chin and along the jaw up to the ears."""
    x, z = np.abs(local[:, 0]), local[:, 2]
    edge = np.interp(x, (0, known.corner[0], known.corner[0] + 0.22, 0.95, known.side), (known.under - 0.02, known.under - 0.05, known.mouth + 0.02, known.mouth + 0.16, -0.10))
    throat = z - known.foot[2] - 0.30 * np.clip(local[:, 1] - known.foot[1], 0, 1.6)
    return rise(z, edge + 0.16, edge - 0.16) * rise(throat, -0.30, 0.02) * rise(local[:, 1], known.ear[1] + 0.05, known.ear[1] - 0.15)


# ---- the eyes, the lids, the lashes and the brows

def eyes_of(points, sex, variant=None):
    """The two eyes (`toon_eyes.Eye`) laid into the skin `points` (the base mesh, metres, Blender's axes): right and left."""
    import toon_eyes
    import toon_start as start
    look = told(sex, variant)[1]
    faces, _ = start.triangles_of("body")
    balls = [shape.ball_of(points[slice(*start.GLOBES[side])]) for side in ("Right", "Left")]
    unit = float(np.linalg.norm(balls[0][0] - balls[1][0]))
    out, skin, off, soft = [], points[:SKIN].copy(), 0.022 * unit, 0.03 * unit
    # The skin round the opening lies clear of the ball: its triangles are large there, and the white of the eye came through at the temple.
    for middle, was in balls:
        away = skin - (middle - (0.0, 0.5 * (was - look["ball"] * unit) + look["ahead"] * unit, 0.0))
        far, least = np.linalg.norm(away, axis=1), look["ball"] * unit + off
        out_to = np.where(far < least - soft, least, np.where(far > least + soft, far, far + (least + soft - far) ** 2 / (4 * soft)))
        skin += away * ((out_to / far - 1) * rise(away[:, 1], 0.35 * least, -0.1 * least) * (far < least + soft))[:, None]
    for side, ball in zip((-1, 1), balls):
        globe, sides, _ = start.globe(ball[0], ball[1])
        out.append(toon_eyes.Eye(look, unit, side, ball, skin, faces, np.arange(SKIN), globe, sides))
    return SimpleNamespace(both=out, look=look, unit=unit, skin=skin)
