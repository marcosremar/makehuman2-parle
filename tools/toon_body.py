"""
    License information: data/licenses/makehuman_license.txt

    The body step of the pilot (`toon_pilot`): it makes a cartoon of the shape of a finished character, of the face, the neck, the figure and
    the proportions, and leaves everybody their own face, age and build. In this order:

      1. the face and the neck, by one smooth rule of space (`face_field`, `neck_field`): the skin, the eyes, the teeth, the hair, the
         glasses and every shape key go by it together, so a lid still shuts and a mouth still speaks. Each sex has a table (FACE), of which
         a person goes part of the way, and on top of it comes what is their own (`who_is`) and what the years do (AGE): with the table alone
         everybody drifts to one person of one age. The ears, a plate each, become a wedge that ends in the cheek (`ears`). Who has a
         table of measures (`toon_face`) gets the whole of the head from there instead;
      2. the proportions, with the fork's own steps, the bones, the clothes and the clips following: a woman's legs longer, the head bigger
         and the shoulders narrower for the stature, the arms to their length (`proportions`);
      3. the figure (`figure`): what each person has at each level of the trunk, of a leg and of an arm is read off their mesh
         (`read_figure`) and drawn towards a table (FIGURE, `drawn_figure`), with how they stand from the side, how the shoulders fall and
         the size of the hands and the feet. Skin, clothes and joints go by one rule, and the body under a neck is the same whatever the
         face over it does (`head_times`). Only the flesh of the head goes back alone, on to its joint, and the chest of a man without a
         shirt is drawn flatter (`bare_chest`). Where there is a table of builds (`shape_of`: `toon_shape.py`, a file by itself that is no
         part of this repository), the body is drawn from there all of the way to the build of its person, as it stands in the first
         instant of `idle`, and taken back to the rest by the way its bones carry it (`to_shape`): the joints, how wide and deep each level
         of a limb is and where, and the outline of the trunk with neck and shoulders, on which the skin is laid (`shaped`);
      4. what the base has open or lets fall in: the slit across the back of every neck (`closed`, before all the rest), the trousers over
         the shoe (`hems`), the skin between thumb and finger (`webs`);
      5. the clips, which were made on another body: the legs nearer to each other, the pelvis leaning for the one that is too long then
         (`legs_in`), with room between the thighs (`thighs_clear`), and the feet as high over the floor as they were (`on_the_floor`), the
         arms opened till the hands are off the hips (`parle_clips.clear_arms`) and nearly straight down where a character only stands
         (`arms_hang`), and a hand that a clip lays inside the body taken out to its skin (`hands_out`).

    Everything on a face is counted in eye distances from the middle between the eyes, and on a body in thousandths of the stature, never in
    metres, so the same table serves a person of any size. The numbers they go to (BUILD, FIGURE, the levels of FACE) were chosen by eye
    near the proportions measured on another set of cartoon characters, medians of twelve women and twenty men; no point, line or map of
    theirs is read, here or anywhere in the pilot. A table of builds goes further than that: it holds, level by level, what such characters
    measure. That is why it stays out of here, and why nothing of it may stand in this file or its tests.

    The first half has no bpy: `tests/test_toon_body.py` tries it on made-up heads and bodies.
"""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from functools import cache
from types import SimpleNamespace

import numpy as np

import toon_barelegs
import toon_face

# What a body goes to: how many heads tall, how many times as long the legs, the shoulders joint to joint over the height of the head, the arm
# (shoulder to wrist) over the stature. `arm_parts` is how the fork splits an arm between its two bones (parle_polish.ARM_UPPER_SHARE,
# ARM_FORE_SHARE). How wide and how deep a body is stands in FIGURE.
BUILD = {
    "female": {"heads": 6.55, "neck": (0.0685, 0.0740), "legs": 1.03, "shoulders": 0.86, "arm": 0.234, "arm_parts": (0.157, 0.142)},
    "male": {"heads": 7.22, "neck": (0.0688, 0.0693), "legs": 1.0, "shoulders": 1.32, "arm": 0.291, "arm_parts": (0.162, 0.148)},
}
# How much of the way to those shoulders is gone, and how much an arm may change.
SHOULDERS_WAY, ARM_LIMITS = 0.6, (0.75, 1.25)

# The face, in eye distances from the middle between the eyes. `levels`: where the tip of the nose, the line the lips meet on and the chin go
# to, below the eyes, and `had`: where the one the table was made on had them; None leaves them. `strokes`: what a thumb would do on clay:
# (middle, reach, push), each across (to the side), back (front is less than 0) and up; one off the middle line is done on both sides.
# `nose`: see `nose_shape`, `lips`: see `lips_shape`. `neck`: how many times its width the neck keeps. `even`: where the skin is evened out
# after the rest, how much, and how near to the lids (middle, reach, 0..1, times the size of LIDS): the crease a cheekbone leaves under an
# eye once the cheek is full, the one from the corner of the eye to the ear, which begins right at the edge of the lids, and the one that
# runs under a jaw. The man's lids are left more room: evened up to them, the skin sank under the edge of the lower lid, and that is a bag
# under each eye.
#
# The man is to look 25 to 30. The first tables gave him fifteen years more: a mouth and a chin pushed out in one lump, with the cheek
# hollow beside them, and a long upper lip. What makes a jaw strong here is its corner and the chin itself, never the mouth.
FACE = {
    "female": {
        "had": {"nose": -0.532, "mouth": -0.909, "chin": -1.370}, "levels": {"nose": -0.48, "mouth": None, "chin": -1.33},
        "strokes": (
            ("cheek", (0.60, -0.06, -0.60), (0.70, 0.85, 0.56), (0.02, -0.07, 0.0)),
            ("under the eye", (0.50, -0.25, -0.34), (0.55, 0.45, 0.26), (0.0, -0.035, 0.0)),
            ("side of the cheek", (0.85, 0.45, -0.66), (0.70, 0.95, 0.70), (0.05, 0.0, 0.0)),
            ("temple", (0.95, 0.60, 0.25), (0.70, 0.95, 0.90), (0.07, 0.0, 0.0)),
            ("forehead", (0.0, -0.10, 0.80), (1.15, 0.80, 0.80), (0.0, -0.12, 0.02)),
            ("side of the forehead", (0.70, 0.15, 0.80), (0.60, 0.80, 0.70), (0.06, -0.05, 0.0)),
            ("mouth", (0.0, -0.30, -0.80), (0.90, 0.90, 0.95), (0.0, -0.08, 0.0)),
            ("lips", (0.0, -0.35, -0.80), (0.36, 0.40, 0.20), (0.0, 0.035, 0.0)),
            ("corner of the mouth", (0.30, -0.20, -0.80), (0.30, 0.45, 0.22), (0.0, 0.0, 0.02)),
            ("chin", (0.0, -0.28, -1.14), (0.42, 0.50, 0.30), (0.0, -0.03, 0.0)),
            ("side of the chin", (0.50, 0.10, -1.10), (0.50, 0.80, 0.42), (-0.09, 0.0, 0.0)),
        ),
        "skull": (1.05, 1.09, 1.03),
        "nose": {"wide": 0.92, "tall": 0.95, "out": 1.05, "bridge": 0.03, "ridge": 0.0, "blunt": 0.03},
        "lips": {"half": 0.31, "wide": 1.0, "full": 1.3, "out": 0.0, "corner": 0.02},
        "neck": 0.69,
        "even": (("under the eye", (0.62, -0.10, -0.32), (0.62, 0.70, 0.34), 0.35, 1.12), ("cheek", (0.70, 0.20, -0.70), (0.55, 0.80, 0.50), 0.35, 1.12),
                 ("beside the eye", (0.96, 0.20, -0.12), (0.46, 0.80, 0.40), 1.0, 1.12),
                 ("edge of the jaw", (0.60, 0.40, -0.98), (0.45, 0.75, 0.26), 0.18, 1.12)),
    },
    "male": {
        "had": {"nose": -0.620, "mouth": -1.037, "chin": -1.680}, "levels": {"nose": -0.585, "mouth": -0.975, "chin": -1.60},
        "strokes": (
            ("chin", (0.0, -0.10, -1.46), (0.66, 0.75, 0.42), (0.0, -0.11, -0.03)),
            ("corner of the chin", (0.42, 0.0, -1.38), (0.50, 0.65, 0.44), (0.09, -0.03, 0.0)),
            ("corner of the jaw", (0.86, 0.70, -1.10), (0.52, 0.80, 0.46), (0.05, 0.0, -0.01)),
            ("under the jaw", (0.62, 0.75, -1.72), (0.55, 0.90, 0.36), (-0.10, 0.0, 0.06)),
            ("cheekbone", (0.80, 0.05, -0.46), (0.55, 0.70, 0.42), (0.03, -0.03, 0.0)),
            ("cheek", (0.66, 0.05, -0.90), (0.58, 0.80, 0.62), (-0.05, -0.05, 0.0)),
            ("beside the mouth", (0.32, -0.20, -0.80), (0.30, 0.50, 0.34), (0.0, 0.05, 0.0)),
            ("brow", (0.45, -0.25, 0.42), (0.80, 0.50, 0.40), (0.0, -0.05, 0.0)),
        ),
        "skull": (1.0, 1.0, 1.0),
        "nose": {"wide": 1.0, "tall": 1.0, "out": 1.08, "bridge": -0.01, "ridge": -0.04, "blunt": 0.0},
        "lips": {"half": 0.41, "wide": 1.0, "full": 1.25, "out": 0.015, "corner": 0.045},
        "neck": 0.97,
        "even": (("under the eye", (0.62, -0.10, -0.32), (0.62, 0.70, 0.34), 0.35, 2.1), ("cheek", (0.66, 0.15, -0.90), (0.55, 0.80, 0.66), 0.6, 2.1),
                 # The source has folds there, from the corner of the jaw to beside the chin: all of them have to melt.
                 ("edge of the jaw", (0.50, 0.45, -1.32), (0.75, 1.10, 0.52), 1.0, 2.1)),
    },
}
# What the years do to a face, as strokes: a fold from the wing of the nose to the corner of the mouth with the cheek over it (a shallow one: the
# skin step paints its line), cheeks that hang beside the chin, a mouth that turns down a little, hollow temples, more under the chin.
AGE = {
    "female": (
        ("fold", (0.33, -0.24, -0.72), (0.16, 0.30, 0.20), (0.0, 0.022, 0.0)),
        ("cheek over the fold", (0.50, -0.12, -0.70), (0.26, 0.45, 0.26), (0.0, -0.03, -0.02)),
        ("jowl", (0.50, 0.08, -1.13), (0.36, 0.62, 0.28), (0.06, -0.02, -0.05)),
        ("corner of the mouth", (0.30, -0.20, -0.93), (0.22, 0.40, 0.16), (0.0, 0.0, -0.01)),
        ("temple", (0.95, 0.45, 0.30), (0.50, 0.70, 0.60), (-0.05, 0.0, 0.0)),
        ("under the chin", (0.0, 0.30, -1.52), (0.60, 0.70, 0.34), (0.0, -0.07, -0.05))),
    "male": (
        ("fold", (0.36, -0.20, -0.86), (0.17, 0.30, 0.22), (0.0, 0.022, 0.0)),
        ("cheek over the fold", (0.54, -0.10, -0.84), (0.28, 0.45, 0.28), (0.0, -0.03, -0.02)),
        ("jowl", (0.56, 0.22, -1.37), (0.42, 0.72, 0.34), (0.06, -0.01, -0.05)),
        ("corner of the mouth", (0.36, -0.20, -1.06), (0.24, 0.40, 0.16), (0.0, 0.0, -0.015)),
        ("temple", (0.95, 0.45, 0.30), (0.50, 0.70, 0.60), (-0.05, 0.0, 0.0)),
        ("under the chin", (0.0, 0.25, -1.82), (0.65, 0.70, 0.34), (0.0, -0.07, -0.05))),
}
# What sets faces apart most, as strokes one eye distance far.
FEATURES = {
    "female": {
        "cheekbone": ((0.74, 0.0, -0.44), (0.46, 0.62, 0.34), (1.0, -0.6, 0.1)),
        "cheek": ((0.68, 0.10, -0.78), (0.54, 0.76, 0.46), (1.0, -0.4, 0.0)),
        "jaw": ((0.64, 0.35, -1.04), (0.45, 0.76, 0.40), (1.0, 0.0, 0.0)),
        "chin": ((0.30, -0.08, -1.22), (0.40, 0.52, 0.32), (0.8, -0.6, 0.0))},
    "male": {
        "cheekbone": ((0.80, 0.02, -0.46), (0.48, 0.64, 0.34), (1.0, -0.5, 0.0)),
        "cheek": ((0.74, 0.12, -0.92), (0.55, 0.80, 0.50), (1.0, -0.4, 0.0)),
        "jaw": ((0.78, 0.45, -1.22), (0.48, 0.80, 0.46), (1.0, 0.0, 0.0)),
        "chin": ((0.32, -0.07, -1.48), (0.40, 0.52, 0.34), (0.8, -0.7, 0.0))},
}
# Who somebody is. The faces of the base are all but one and the same for each sex, chin and nose and cheek within 2 % of an eye distance, so one
# table for all makes one person of them, of one age. `way`: how much of the way to FACE (1 for the two it was made on; all of it made a girl of
# Dona Rosa). The rest goes on top of that, whole: `age`: how much of AGE, `levels` lower (less than 0) or higher, `strokes` as in FACE, `nose`
# and `lips` times the size where it is a size, and as much more where it is a push, `neck` times as wide, `features` as strokes at the places
# of FEATURES, each so many eye distances far (less than 0: the other way). And of the body `keep`: how much of their own girth
# stays (`drawn_figure`): the table draws who is stout or thin nearer to everybody, and Dona Marta lost a sixth of her ribs. `limbs`: how many
# times as thick as the table has them arms and legs get, for the strong and the slight: the men of the cast all have the same forearm.
WHO = {
    "lucia": {"way": 1.0}, "carlos": {"way": 1.0},
    # About 55, round and warm.
    "dona-marta": {"way": 0.4, "keep": 0.5, "age": 0.7, "neck": 1.12, "nose": {"wide": 1.10, "blunt": 0.01}, "lips": {"full": 1.05, "corner": 0.035}, "strokes": (
        ("full cheek", (0.70, 0.12, -0.80), (0.58, 0.80, 0.48), (0.10, -0.05, -0.01)),
        ("chin", (0.32, -0.08, -1.20), (0.42, 0.55, 0.32), (0.05, -0.01, 0.0)))},
    # About 50, a long face with a jaw.
    "dona-rosa": {"way": 0.35, "keep": 0.3, "limbs": 1.06, "age": 1.5, "levels": {"chin": -0.07}, "nose": {"tall": 1.04, "ridge": -0.015}, "lips": {"full": 0.84, "corner": 0.0}, "strokes": (
        ("jaw", (0.70, 0.45, -1.02), (0.45, 0.80, 0.42), (0.06, 0.0, 0.0)),
        ("flat cheek", (0.55, -0.15, -0.62), (0.50, 0.60, 0.40), (0.0, 0.04, 0.0)))},
    # About 35, high cheekbones over a narrow jaw.
    "sandra": {"way": 0.55, "keep": 0.1, "age": 0.15, "levels": {"chin": -0.06}, "nose": {"wide": 0.90, "ridge": -0.025}, "strokes": (
        ("cheekbone", (0.74, 0.0, -0.42), (0.45, 0.60, 0.32), (0.06, -0.04, 0.02)),
        ("narrow jaw", (0.62, 0.25, -1.02), (0.45, 0.70, 0.40), (-0.06, 0.0, 0.0)))},
    # About 22, broad cheekbones, a broad nose, full lips.
    "bia": {"way": 0.6, "levels": {"chin": -0.02}, "nose": {"wide": 1.12, "tall": 0.96, "ridge": 0.02}, "lips": {"full": 1.18, "wide": 1.05}, "strokes": (
        ("cheekbone", (0.74, 0.0, -0.46), (0.48, 0.70, 0.36), (0.07, -0.04, 0.01)),)},
    # About 65, heavy.
    "seu-jorge": {"way": 0.4, "keep": 0.6, "age": 1.0, "neck": 1.04, "nose": {"wide": 1.08, "tall": 1.05, "blunt": 0.01}, "lips": {"full": 0.85}, "strokes": (
        ("full cheek", (0.70, 0.15, -1.00), (0.55, 0.80, 0.50), (0.06, -0.03, 0.0)),)},
    # About 60, lean.
    "seu-nelson": {"way": 0.3, "keep": 0.4, "age": 0.7, "levels": {"chin": -0.04}, "nose": {"tall": 1.06, "out": 1.10, "ridge": -0.04}, "lips": {"full": 0.85}, "strokes": (
        ("cheekbone", (0.78, 0.02, -0.46), (0.45, 0.60, 0.30), (0.04, -0.03, 0.0)),
        ("hollow cheek", (0.64, 0.02, -0.94), (0.45, 0.65, 0.42), (-0.07, 0.05, 0.0)))},
    # About 45, a broad jaw on a strong neck.
    "roberto": {"way": 0.5, "keep": 0.3, "limbs": 1.06, "age": 0.65, "neck": 1.08, "nose": {"tall": 1.05, "ridge": -0.03}, "lips": {"full": 0.95}, "strokes": (
        ("jaw", (0.80, 0.55, -1.22), (0.50, 0.80, 0.46), (0.08, 0.0, 0.0)),
        ("chin", (0.30, -0.05, -1.46), (0.42, 0.55, 0.40), (0.06, -0.03, 0.0)),
        ("brow", (0.45, -0.25, 0.34), (0.70, 0.40, 0.26), (0.0, -0.04, -0.01)))},
    # About 45, a broad nose between broad cheekbones.
    "tiao": {"way": 0.55, "keep": 0.3, "limbs": 1.06, "age": 0.35, "nose": {"wide": 1.12, "blunt": 0.01}, "lips": {"full": 1.08, "corner": 0.015}, "strokes": (
        ("cheekbone", (0.78, 0.05, -0.50), (0.50, 0.65, 0.36), (0.06, -0.03, 0.0)),)},
    # About 48, lean, with high cheekbones and full lips.
    "ivone": {"way": 0.45, "keep": 0.4, "age": 0.95, "levels": {"chin": -0.05}, "nose": {"wide": 1.10, "ridge": -0.01}, "lips": {"full": 1.05, "corner": 0.0}, "strokes": (
        ("cheekbone", (0.76, 0.0, -0.42), (0.46, 0.60, 0.32), (0.07, -0.04, 0.01)),
        ("lean cheek", (0.60, 0.0, -0.84), (0.42, 0.60, 0.34), (-0.03, 0.03, 0.0)),
        ("jaw", (0.62, 0.35, -1.06), (0.42, 0.70, 0.36), (0.03, 0.0, 0.0)))},
    # About 32, a long narrow face with a thin nose.
    "paulo": {"way": 0.6, "keep": 0.4, "limbs": 0.92, "age": 0.05, "levels": {"chin": -0.10}, "nose": {"wide": 0.88, "tall": 1.06, "ridge": -0.03}, "lips": {"full": 0.92, "corner": 0.02}, "strokes": (
        ("narrow cheek", (0.78, 0.05, -0.62), (0.50, 0.75, 0.46), (-0.05, 0.0, 0.0)),
        ("narrow jaw", (0.70, 0.35, -1.22), (0.46, 0.80, 0.46), (-0.05, 0.0, 0.0)))},
    # About 27, high cheekbones over a small pointed chin, full lips.
    "heitor": {"way": 0.7, "keep": 0.4, "limbs": 0.94, "levels": {"chin": -0.02}, "nose": {"wide": 1.04, "tall": 0.96, "blunt": 0.01}, "lips": {"full": 1.16, "wide": 1.02}, "strokes": (
        ("cheekbone", (0.78, 0.0, -0.46), (0.46, 0.60, 0.32), (0.05, -0.03, 0.01)),
        ("narrow jaw", (0.70, 0.30, -1.22), (0.46, 0.80, 0.44), (-0.07, 0.0, 0.0)),
        ("pointed chin", (0.32, -0.08, -1.48), (0.34, 0.50, 0.30), (-0.05, -0.01, 0.0)))},
    # About 33, full cheeks under a short nose, a wide mouth that likes to smile.
    "andre": {"way": 0.7, "age": 0.1, "levels": {"chin": 0.02}, "nose": {"wide": 0.96, "tall": 0.93, "ridge": -0.01}, "lips": {"wide": 1.14, "full": 1.05, "corner": 0.035}, "strokes": (
        ("apple of the cheek", (0.58, -0.12, -0.66), (0.40, 0.45, 0.32), (0.07, -0.07, 0.03)),
        ("jaw", (0.80, 0.50, -1.24), (0.48, 0.80, 0.44), (0.04, 0.0, 0.0)))},
    # About 48, a square face, a hard brow over a thin mouth, a chin that stands out.
    "marcelo": {"way": 0.45, "keep": 0.4, "limbs": 1.08, "age": 0.5, "neck": 1.08, "levels": {"chin": -0.05}, "nose": {"wide": 0.94, "tall": 1.05, "out": 1.06, "ridge": -0.04}, "lips": {"full": 0.78, "corner": -0.01}, "strokes": (
        ("jaw", (0.82, 0.50, -1.20), (0.50, 0.85, 0.46), (0.10, 0.0, -0.01)),
        ("chin", (0.32, -0.08, -1.48), (0.40, 0.50, 0.34), (0.05, -0.06, 0.0)),
        ("brow", (0.45, -0.25, 0.34), (0.70, 0.40, 0.26), (0.0, -0.05, -0.02)))},
    # About 38, weathered: broad cheekbones, a strong nose, a wide mouth in the beard.
    "vendedor-mate": {"way": 0.55, "keep": 0.3, "limbs": 1.05, "age": 0.4, "levels": {"chin": -0.05}, "nose": {"wide": 1.06, "tall": 1.04, "out": 1.10, "ridge": -0.05}, "lips": {"full": 1.10, "wide": 1.14}, "strokes": (
        ("cheekbone", (0.82, 0.02, -0.46), (0.48, 0.65, 0.32), (0.10, -0.04, 0.0)),
        ("chin", (0.32, -0.08, -1.48), (0.40, 0.50, 0.34), (0.03, -0.05, 0.0)))},
    # About 42, a long face, high cheekbones, a broad nose, full lips.
    "artista": {"way": 0.5, "keep": 0.4, "age": 0.3, "levels": {"chin": -0.08}, "nose": {"wide": 1.16, "tall": 0.98, "blunt": 0.01}, "lips": {"full": 1.24, "wide": 1.06}, "strokes": (
        ("cheekbone", (0.80, 0.02, -0.44), (0.48, 0.62, 0.32), (0.07, -0.04, 0.01)),
        ("narrow jaw", (0.70, 0.35, -1.20), (0.46, 0.80, 0.44), (-0.05, 0.0, 0.0)))},
    # About 45, a short round face.
    "guia": {"way": 0.5, "keep": 0.4, "age": 0.3, "neck": 1.08, "levels": {"chin": 0.06}, "nose": {"wide": 1.08, "tall": 0.93, "blunt": 0.01}, "lips": {"full": 0.95, "corner": 0.025}, "strokes": (
        ("round cheek", (0.76, 0.05, -0.86), (0.55, 0.75, 0.55), (0.10, -0.05, 0.0)),)},
    # The bookseller, about 50: a long fine face.
    "helena": {"way": 0.45, "keep": 0.4, "age": 0.45, "levels": {"chin": -0.06}, "nose": {"wide": 0.94, "tall": 1.06, "ridge": -0.03}, "lips": {"full": 0.92, "corner": 0.02}, "features": {"cheek": -0.05}},
    # At the counter of the metro, about 40.
    "claudia": {"way": 0.5, "keep": 0.3, "age": 0.3, "levels": {"chin": 0.02}, "nose": {"wide": 1.18, "blunt": 0.01}, "lips": {"full": 1.20, "wide": 1.06}, "features": {"cheek": 0.04, "jaw": 0.09}},
    # Owner of the paper shop, about 38: a jaw and a thin nose.
    "mariana": {"way": 0.5, "age": 0.2, "levels": {"chin": -0.02, "nose": 0.05}, "nose": {"wide": 0.86, "ridge": -0.03}, "lips": {"full": 0.86, "wide": 1.06}, "features": {"jaw": 0.08}},
    # The vet, about 32: a soft full face.
    "juliana": {"way": 0.6, "age": 0.05, "levels": {"chin": 0.05}, "nose": {"tall": 0.95, "wide": 1.06}, "lips": {"corner": 0.025}, "features": {"cheek": 0.10}},
    # She sells clothes, about 28: a heart.
    "renata": {"way": 0.65, "levels": {"chin": 0.03}, "nose": {"tall": 0.92, "ridge": 0.01}, "lips": {"full": 1.20, "corner": 0.03}, "features": {"cheekbone": 0.07, "jaw": -0.09}},
    # Young, about 20, and grown up.
    "lia": {"way": 0.65, "levels": {"chin": -0.03}, "nose": {"wide": 1.06, "tall": 0.92, "ridge": 0.02}, "lips": {"full": 1.12, "wide": 0.96}, "features": {"cheek": 0.04, "chin": -0.05}},
    # Thirty years behind his counter, about 62, stout.
    "seu-manoel": {"way": 0.4, "keep": 0.6, "age": 0.8, "neck": 1.10, "levels": {"chin": 0.07}, "nose": {"wide": 1.12, "tall": 1.12, "blunt": 0.01}, "lips": {"full": 0.78, "corner": 0.02}, "features": {"cheek": 0.14}},
    # The newsstand, about 60, lean.
    "seu-ze": {"way": 0.4, "keep": 0.4, "age": 0.75, "levels": {"chin": -0.06, "nose": -0.04}, "nose": {"wide": 1.20, "blunt": 0.01}, "lips": {"full": 1.12}, "features": {"cheekbone": 0.05, "cheek": -0.07, "jaw": 0.06}},
    # He trains people, about 32: neck and jaw.
    "fabio": {"way": 0.7, "limbs": 1.08, "age": 0.05, "neck": 1.12, "levels": {"chin": 0.05}, "nose": {"wide": 1.14, "tall": 0.96}, "lips": {"full": 1.18}, "features": {"cheekbone": 0.06, "jaw": 0.04, "chin": 0.09}},
    # Footvolley on the beach, about 38, stocky.
    "banhista": {"way": 0.55, "keep": 0.3, "limbs": 1.06, "age": 0.3, "neck": 1.10, "levels": {"chin": 0.04}, "nose": {"wide": 1.04, "out": 1.08, "ridge": -0.03}, "features": {"jaw": 0.09, "cheek": 0.03}},
    # The bar on the roof, about 27, at his ease.
    "leo": {"way": 0.7, "keep": 0.4, "limbs": 0.94, "levels": {"chin": -0.05}, "nose": {"wide": 0.94, "tall": 0.96, "ridge": -0.01}, "lips": {"wide": 1.14, "corner": 0.03}, "features": {"cheekbone": 0.06, "cheek": -0.07, "chin": 0.07}},
    # Football in the street, about 24.
    "peladeiro": {"way": 0.7, "levels": {"chin": 0.05, "nose": 0.04}, "nose": {"tall": 0.92, "wide": 1.08, "blunt": 0.01}, "lips": {"full": 1.12}, "features": {"cheekbone": 0.07, "jaw": 0.02}},
    # About 25, lean from the sea.
    "surfista": {"way": 0.75, "keep": 0.3, "limbs": 0.95, "levels": {"chin": -0.03}, "nose": {"wide": 0.86, "tall": 0.95, "ridge": 0.01}, "lips": {"corner": 0.02}, "features": {"cheek": -0.08, "jaw": 0.03, "chin": 0.05}},
}
# Which of the draws of a face from a name (`who_is`): the one that keeps the cast of 2026-12 furthest apart.
DRAW = 65
# The opening of an eye and the edges of its lids stay as they are: wholly within this ellipse about the middle of the globe, seen from
# the front, and not at all from `LIDS_END` times its size on. The eyes are the work of the step after this one.
LIDS, LIDS_END = (0.33, 0.19), 2.1
# How far under the chin the throat takes back what the chin went up or down, and how far behind the eyes the face ends.
THROAT, FACE_BACK = 1.15, (0.55, 1.55)
# How far back the lips go in the middle, from where they are wholly lips to where the teeth stand, and how much further they and the teeth
# are back to the sides (times the square of how far aside).
LIPS_BACK, LIPS_ROUND = (-0.28, -0.12), 0.6
# The skull grows about this place, wholly from the back of it on, not at all on the face nor on the neck.
SKULL = (0.0, 0.85, 0.45)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def bump(t):
    """1 at 0, nothing from 1 on, with no corner anywhere: the weight of a stroke by its distance."""
    return np.clip(1 - np.asarray(t, float) ** 2, 0, None) ** 3


def spline(xs, ys):
    """A curve through those places, level beyond the first and the last, bending as little as it can between them."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    gaps, count = np.diff(xs), len(xs)
    system, right = np.zeros((count, count)), np.zeros(count)
    system[0, 0] = system[-1, -1] = 1.0
    for index in range(1, count - 1):
        system[index, index - 1:index + 2] = gaps[index - 1], 2 * (gaps[index - 1] + gaps[index]), gaps[index]
        right[index] = 3 * ((ys[index + 1] - ys[index]) / gaps[index] - (ys[index] - ys[index - 1]) / gaps[index - 1])
    # The slope is nothing at both ends, so the curve meets the level parts without a corner.
    system[0, :2], right[0] = (2 * gaps[0], gaps[0]), 3 * (ys[1] - ys[0]) / gaps[0]
    system[-1, -2:], right[-1] = (gaps[-1], 2 * gaps[-1]), -3 * (ys[-1] - ys[-2]) / gaps[-1]
    second = np.linalg.solve(system, right)

    def at(x):
        x = np.clip(np.asarray(x, float), xs[0], xs[-1])
        spot = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, count - 2)
        away, gap = x - xs[spot], gaps[spot]
        slope = (ys[spot + 1] - ys[spot]) / gap - gap * (2 * second[spot] + second[spot + 1]) / 3
        return ys[spot] + away * (slope + away * (second[spot] + away * (second[spot + 1] - second[spot]) / (3 * gap)))

    return at


def frame(at):
    """To eye distances from the middle between the eyes, and back: the axes stay, x to the character's left, y to the back, z up."""
    middle, unit = np.asarray(at.middle, float), float(at.unit)
    return lambda points: (np.asarray(points, float) - middle) / unit, lambda local: np.asarray(local, float) * unit + middle


def lids(local, end=None):
    """How much each place belongs to an eye (0..1): its opening, the edges of the lids and what lies behind them."""
    end = end or LIDS_END
    far = np.min([np.hypot((local[:, 0] - side) / LIDS[0], local[:, 2] / LIDS[1]) for side in (-0.5, 0.5)], axis=0)
    return smooth((end - far) / (end - 1))


def stroke(local, middle, reach, push):
    """One push of the thumb, on both sides when it is off the middle line."""
    middle, reach, push = (np.asarray(value, float) for value in (middle, reach, push))
    out = np.zeros_like(local)
    for side in ((1.0,) if middle[0] == 0 else (1.0, -1.0)):
        turn = np.array([side, 1.0, 1.0])
        out += bump(np.linalg.norm((local - middle * turn) / reach, axis=1))[:, None] * push * turn
    return out


def levels_shift(local, nose, chin, to, mouth=None):
    """How far up each place goes for the tip of the nose, the mouth and the chin to come to their levels: all that is between them goes
    along, the eyes stay, and the throat takes it back. `nose`, `chin` and `mouth` are the levels they have; a mouth without a level to go
    to, or not known, goes along with the chin."""
    up = lambda name, now: 0.0 if to.get(name) is None else to[name] - now
    at_nose, at_chin = up("nose", nose), up("chin", chin)
    if mouth is None or to.get("mouth") is None:
        between = nose + 0.62 * (chin - nose), at_nose + 0.72 * (at_chin - at_nose)
    else:
        between = mouth, to["mouth"] - mouth
    # The nose goes whole, from its wings to a little over its tip, so it does not get shorter on the way.
    way = spline((chin - THROAT, chin, between[0], nose - 0.07, nose + 0.03, -0.08), (0.0, at_chin, between[1], at_nose, at_nose, 0.0))
    share = smooth((FACE_BACK[1] - local[:, 1]) / (FACE_BACK[1] - FACE_BACK[0]))
    return way(local[:, 2]) * share


def skull_shape(local, times):
    """The skull made `times` its size about its middle: whole at the crown and the back, nothing on the face, the ears and the neck."""
    off = local - SKULL
    share = smooth((off[:, 2] + 0.35 + 0.35 * np.clip(off[:, 1], 0, None)) / 0.9) * smooth((off[:, 1] + 0.75) / 0.9)
    return share[:, None] * off * (np.asarray(times, float) - 1)


def nose_shape(local, tip, wide, tall, out, bridge, ridge, blunt):
    """The nose, `tip` its tip: made `wide` and `tall` times its size about its root on the face and `out` times as far out. Then what a
    thumb does along the middle of it, back (more than 0) or out (less than 0): `bridge` most between the eyes and the tip, `ridge` more
    and more down to the tip and gone right under it, which makes a wedge of it; `blunt` presses its point round."""
    off = local - tip
    # Taller above the tip, where the bridge is, than under it, where the lip begins.
    high = np.where(off[:, 2] > 0, off[:, 2] / 0.42, off[:, 2] / 0.20)
    share = bump(np.sqrt((off[:, 0] / 0.42) ** 2 + (off[:, 1] / 0.42) ** 2 + high ** 2))[:, None]
    root = tip + (0.0, 0.26, 0.10)
    move = share * (local - root) * (np.array([wide, out, tall]) - 1)
    # 0 at the level of the eyes, 1 at the tip.
    way = np.clip(local[:, 2] / tip[2], -0.5, 2)
    front = smooth((tip[1] + 0.75 - local[:, 1]) / 0.35)
    between = np.where(way < 0.62, smooth((way + 0.05) / 0.67), smooth((1.15 - way) / 0.53))
    # More than in a straight line: the bridge of a nose is steep under the eyes and level over the tip, and this evens the two.
    down = np.where(way < 1, np.clip((way + 0.05) / 1.05, 0, 1) ** 1.5, smooth((1.24 - way) / 0.24))
    move[:, 1] += front * (bridge * between * bump(np.abs(local[:, 0]) / 0.36) + ridge * down * bump(np.abs(local[:, 0]) / (0.26 + 0.12 * np.clip(way, 0, 1))))
    return move + stroke(local, tip, (0.17, 0.20, 0.16), (0.0, blunt, 0.0))


def mouth_line(rest, opened):
    """The level where the lips meet, on the middle line of a face: between what goes down with the jaw and what stays. `rest` and `opened` are
    the points of the skin with the mouth shut and open, in eye distances (`frame`); None when nothing opens."""
    near = (np.abs(rest[:, 0]) < 0.08) & (rest[:, 2] < -0.55) & (rest[:, 2] > -1.6)
    if not near.any():
        return None
    down, level, back = (rest - opened)[near, 2], rest[near, 2], rest[near, 1]
    most = down.max()
    if most < 0.03:
        return None
    # Only the edges of the two lips: the lining behind them goes down with the jaw as well.
    lips = back < back[down > 0.5 * most].min() + 0.15
    lower, upper = lips & (down > 0.7 * most), lips & (down < 0.15 * most)
    return float((level[lower].max() + level[upper][level[upper] > level[lower].max() - 0.05].min()) / 2)


def lips_shape(local, line, half, wide, full, out, corner):
    """The mouth about `line`, the level its lips meet on, and `half` as wide as it is: `wide` times as wide, each lip `full` times as tall and
    `out` to the front, the corners `corner` higher, and all of its line with them along one bow. It is one rule of space for both lips: where
    they touch they go as one, so a shut mouth stays shut. The teeth, behind them, only go along to the sides."""
    side, over = np.abs(local[:, 0]), local[:, 2] - line
    front = smooth((LIPS_BACK[1] + LIPS_ROUND * np.minimum(side, 0.6) ** 2 - local[:, 1]) / (LIPS_BACK[1] - LIPS_BACK[0]))
    near, bow = front * bump(local[:, 0] / 0.48), smooth(side / half) * bump(np.maximum(side / half - 1, 0) / 0.6)
    return np.column_stack([(wide - 1) * local[:, 0] * bump(side / 0.80) * bump(over / 0.40), -out * near * bump(over / 0.18),
                            (full - 1) * over * near * bump(over / 0.24) + corner * front * bow * bump(over / 0.26)])


def own_face(table, at, mouth, way):
    """The table of a face (FACE) for someone who goes `way` of the way to it. `at` and `mouth` as for `face_field`. A level goes as far as it went
    on the one the table was made on ("had"), and FIGURE_WAY of what sets the two apart, so a long face stays longer than others."""
    there, had = frame(at)[0], table["had"]
    has = {"nose": there(at.nose)[2], "mouth": mouth, "chin": there(at.chin)[2]}
    nearer = lambda times: 1 + way * (times - 1)
    level = lambda name, to: None if to is None or has[name] is None else has[name] + way * (to - had[name] + FIGURE_WAY * (had[name] - has[name]))
    part = lambda how, times: how and {name: value if name == "half" else nearer(value) if name in times else way * value for name, value in how.items()}
    return {**table, "levels": {name: level(name, to) for name, to in table["levels"].items()},
            "strokes": [(name, middle, reach, way * np.array(push)) for name, middle, reach, push in table["strokes"]],
            "skull": tuple(nearer(times) for times in table["skull"]), "nose": part(table["nose"], ("wide", "tall", "out")),
            "lips": part(table["lips"], ("wide", "full")), "neck": nearer(table["neck"])}


def who_is(name, old=False):
    """Who somebody is (WHO). Of whom nothing is known there it is drawn from the name: always the same, and another for everybody."""
    if name in WHO:
        return WHO[name]
    lot = [byte / 127.5 - 1 for byte in hashlib.sha256(f"{DRAW} {name}".encode("utf-8")).digest()]
    return {"way": 0.4 if old else 0.6, "age": 0.7 + 0.1 * lot[0] if old else 0.15 + 0.15 * lot[0], "neck": 1.02 + 0.06 * lot[1], "keep": 0.3 + 0.3 * lot[14],
            "levels": {"chin": -0.02 + 0.08 * lot[2], "nose": 0.04 * lot[3]},
            "nose": {"wide": 1.02 + 0.14 * lot[4], "tall": 1 + 0.08 * lot[5], "ridge": -0.02 + 0.03 * lot[6]},
            "lips": {"full": 1.02 + 0.16 * lot[7], "wide": 1.02 + 0.08 * lot[8], "corner": 0.01 + 0.015 * lot[9]},
            "features": {"cheekbone": 0.02 + 0.07 * lot[10], "cheek": 0.08 * lot[11], "jaw": 0.09 * lot[12], "chin": 0.07 * lot[13]}}


def with_own(table, own, age, features):
    """The table of a face with what is somebody's own (`who_is`) on top of it. `age`: the strokes of AGE, `features`: those of FEATURES."""
    def on(part, sizes):
        more = own.get(part, {})
        return table[part] and {name: value * more.get(name, 1) if name in sizes else value + more.get(name, 0) for name, value in table[part].items()}

    levels = {name: value and value + own.get("levels", {}).get(name, 0) for name, value in table["levels"].items()}
    years = [(name, middle, reach, own.get("age", 0) * np.array(push)) for name, middle, reach, push in age]
    marked = [(name, *features[name][:2], size * np.array(features[name][2])) for name, size in own.get("features", {}).items()]
    return {**table, "levels": levels, "strokes": [*table["strokes"], *years, *marked, *own.get("strokes", ())], "nose": on("nose", ("wide", "tall", "out")),
            "lips": on("lips", ("wide", "full")), "neck": table["neck"] * own.get("neck", 1)}


def face_field(at, kind, table=None, mouth=None):
    """`field(points)`: the face, by the table of its kind. `at` holds the landmarks (`Scene.marks`) and `mouth` is the level where the lips
    meet (`mouth_line`): without it neither its level nor its lips are touched."""
    table = table or FACE[kind.split("-")[0]]
    there, back = frame(at)
    nose, chin = there(at.nose), there(at.chin)

    def field(points):
        local = there(points)
        free = 1 - lids(local)[:, None]
        local = local + free * nose_shape(local, nose, **table["nose"])
        local[:, 2] += free[:, 0] * levels_shift(local, nose[2], chin[2], table["levels"], mouth)
        if mouth is not None and table["lips"]:
            local = local + lips_shape(local, mouth if table["levels"]["mouth"] is None else table["levels"]["mouth"], **table["lips"])
        return back(local + free * sum(stroke(local, *how) for _, *how in table["strokes"]) + skull_shape(local, table["skull"]))

    return field


# ---- the neck

# How far under the chin its rings are read, and where on it the slimming comes in and goes out: under a slant that runs from the chin up to
# the back of the skull, and over the shoulders.
RINGS, SLANT, SLANT_FADE, NECK_LOW = (0.08, 0.20, 0.32, 0.44), 0.32, 0.38, (0.30, 0.85)


def neck_rings(local, chin):
    """The middle of the neck by its height (`height -> back`), and half its width and half its depth under the chin, from the points of
    the skin; None when a collar hides it."""
    rings = []
    for under in RINGS:
        ring = local[(np.abs(local[:, 2] - (chin[2] - under)) < 0.07) & (np.abs(local[:, 0]) < 1.1) & (local[:, 1] > chin[1] + 0.35)]
        if len(ring) >= 8:
            rings.append((chin[2] - under, (ring[:, 1].min() + ring[:, 1].max()) / 2, np.abs(ring[:, 0]).max(), np.ptp(ring[:, 1]) / 2))
    if len(rings) < 2:
        return None
    rings = np.array(rings)
    slope, start = np.polyfit(rings[:, 0], rings[:, 1], 1)
    return (lambda height: start + slope * height), float(rings[:, 2].min()), float(rings[:, 3].min())


def neck_field(at, skin, times):
    """`field(points)`: the neck `times` as thick, about its own middle, between the jaw and the shoulders. `skin` are the points of it."""
    there, back = frame(at)
    chin = there(at.chin)
    found = neck_rings(there(skin), chin)
    if found is None or times == 1:
        return lambda points: np.asarray(points, float)
    middle, wide, deep = found

    def field(points):
        local = there(points)
        off = np.column_stack([local[:, 0], local[:, 1] - middle(local[:, 2])])
        near = smooth((2.2 - np.hypot(off[:, 0] / wide, off[:, 1] / deep)) / 1.0)
        under = smooth((chin[2] + SLANT * (local[:, 1] - chin[1]) - local[:, 2]) / SLANT_FADE)
        over = smooth((local[:, 2] - (chin[2] - NECK_LOW[1])) / (NECK_LOW[1] - NECK_LOW[0]))
        local[:, :2] += (times - 1) * (near * under * over)[:, None] * off
        return back(local)

    return field


# ---- the figure

# What a figure is drawn to, by sex, in thousandths of the stature. Each row of "trunk", "leg", "trousers" and "arm" is a level, how wide it was
# and how wide it gets, how deep it was and how deep it gets: what the two of the pilot had, Lúcia and Carlos (a man's bare leg was read on
# Tião), and what they get. Another person goes the same way from what they have themselves (`gone`), so thin and heavy stay so.
# A trunk goes from the joints of the hips (0) to the base of the neck (1), a leg from the hip (0) by the knee (1) to the ankle (2), an arm
# from the shoulder (0) by the elbow (1) to the wrist (2).
#
# "shoulders" is the same for the two joints of the arms, and "cap" how much more than its first level the top of an arm gets thinner: in a
# sleeve that cannot be read. "slope" is how much the muscle beside the neck goes up and the end of the shoulder down. "hand" and "foot" are how
# many times as long and as wide they get, about the wrist and the ankle.
#
# How they stand, from the side: "lean" is how far each level of the trunk goes to the back, the last one with the whole head. The joints go
# with it but for "seat" at the hips, which is the flesh's alone and less and less of it up to the neck. The arms go "back" further than the
# trunk beside them, and the knee goes back by "knee" while hip and ankle stay. The cast stood with trunk and shoulders fallen forward over
# bent knees. That was in the pose at rest, which every clip only turns: so it is mended there, and no clip is touched for it. "skull" is how
# much further back the flesh of the head goes than its joint, on which it hung forward: the middle of the skull comes to stand over it.
#
# The woman: small ribs over a slim high waist, the hips round and high, a thigh that runs down to a narrow knee, a calf that sits high and
# an ankle that is thin; long slim hands. The man: a chest and a back much wider than the waist, shoulders that fall off a strong neck, an
# arm that swells under the shoulder and under the elbow and is narrow at both joints, trousers that follow the leg down to big shoes. Both
# stand on legs that run together from the hips to the feet.
FIGURE = {
    "female": {
        "trunk": ((-0.12, 208, 188, 120, 120), (0.0, 201, 189, 134, 134), (0.10, 181, 182, 141, 140), (0.20, 162, 162, 117, 116), (0.28, 137, 136, 89, 89), (0.34, 130, 121, 84, 81),
                  (0.41, 144, 111, 91, 79), (0.48, 156, 108, 105, 86), (0.56, 164, 114, 120, 99), (0.64, 163, 126, 135, 115), (0.72, 144, 131, 133, 120), (0.80, 156, 143, 119, 111)),
        "shoulders": (143, 138), "slope": (3, -5),
        "lean": ((-0.2, 0), (0.0, 0), (0.10, 1), (0.30, 7), (0.50, 10), (0.70, 9), (0.82, 6.5), (1.0, 11), (1.25, 10)), "seat": 0, "back": 0, "skull": 24, "knee": 9,
        "leg": ((0.20, 105, 95, 112, 106), (0.35, 98, 84, 109, 96), (0.50, 79, 69, 76, 73), (0.70, 67, 61, 70, 65), (0.88, 57, 46, 66, 54), (1.0, 59, 45, 63, 53),
                (1.10, 58, 46, 60, 52), (1.30, 49, 47, 56, 56), (1.50, 41, 35, 49, 43), (1.70, 32, 25, 38, 31), (1.88, 26, 25, 32, 31)),
        "trousers": ((0.20, 105, 95, 112, 106), (0.35, 98, 84, 109, 98), (0.50, 90, 74, 95, 85), (0.70, 76, 64, 80, 71), (0.88, 68, 54, 72, 60), (1.0, 64, 52, 68, 58),
                     (1.10, 62, 52, 66, 57), (1.30, 63, 54, 66, 60), (1.50, 55, 45, 60, 51), (1.70, 46, 37, 52, 44), (1.88, 36, 34, 44, 40)),
        "arm": ((0.35, 44, 41, 46, 43), (0.55, 40, 36, 44, 39), (0.80, 38, 32, 42, 35), (1.02, 36, 29, 40, 33), (1.30, 37, 32, 37, 33), (1.60, 30, 25, 33, 28), (1.90, 22, 18, 28, 22)), "cap": 0.92,
        "hand": (1.075, 0.93), "foot": (1.0, 0.95),
    },
    "male": {
        "trunk": ((-0.12, 187, 182, 119, 122), (0.0, 173, 172, 125, 129), (0.10, 176, 171, 129, 131), (0.20, 160, 160, 117, 123), (0.28, 158, 153, 113, 121), (0.34, 169, 148, 113, 124),
                  (0.41, 184, 149, 116, 129), (0.48, 187, 163, 121, 134), (0.56, 178, 184, 126, 139), (0.64, 165, 202, 128, 142), (0.72, 154, 192, 128, 136), (0.80, 164, 186, 117, 119)),
        # Without a shirt, which hangs down straight from the chest and is as wide over the waist, there is a waist already, and a flat belly.
        "bare": ((0.20, 146, 155, 91, 112), (0.28, 141, 148, 92, 111), (0.34, 143, 146, 95, 112), (0.41, 149, 149, 105, 117), (0.48, 171, 163, 119, 125), (0.56, 190, 178, 132, 132),
                 (0.64, 195, 186, 143, 138), (0.72, 188, 184, 144, 138), (0.80, 190, 187, 129, 124)),
        "shoulders": (186, 198), "slope": (0, -13),
        "lean": ((-0.2, 9), (0.0, 13), (0.10, 13), (0.30, 15), (0.50, 17.5), (0.70, 18.5), (0.82, 20), (1.0, 32), (1.25, 28)), "seat": 13, "back": 9.5, "skull": 19, "knee": 9,
        "leg": ((0.20, 109, 106, 116, 112), (0.35, 105, 98, 112, 104), (0.50, 102, 85, 109, 91), (0.70, 80, 63, 84, 69), (0.88, 57, 49, 58, 56), (1.0, 55, 46, 57, 54),
                (1.10, 54, 45, 58, 53), (1.30, 62, 51, 63, 59), (1.50, 58, 41, 59, 49), (1.70, 38, 29, 46, 37), (1.88, 27, 26, 41, 39)),
        "trousers": ((0.20, 98, 98, 101, 103), (0.35, 94, 89, 93, 95), (0.50, 90, 79, 93, 86), (0.70, 80, 65, 86, 71), (0.88, 74, 52, 78, 60), (1.0, 71, 50, 81, 58),
                     (1.10, 72, 50, 83, 58), (1.30, 72, 53, 84, 61), (1.50, 69, 45, 83, 53), (1.70, 67, 41, 81, 49), (1.88, 61, 44, 78, 54)),
        "arm": ((0.35, 49, 48, 55, 54), (0.55, 47, 44, 54, 51), (0.80, 45, 36, 50, 43), (1.02, 37, 31, 49, 42), (1.30, 40, 37, 44, 39), (1.60, 34, 28, 37, 31), (1.90, 26, 20, 32, 24)), "cap": 0.90,
        "hand": (1.09, 1.06), "foot": (1.055, 1.08),
    },
}
# How much of what sets a person apart from those two is gone after it, how much of the whole way an old one goes, and how much a level may
# change at the most (as a logarithm: a half wider, a third narrower).
FIGURE_WAY, OLD_WAY, FIGURE_MOST = 0.6, 0.6, 0.40
# How far under its joint a neck begins (thousandths of the stature) to go over to a skull that goes back, all of the way at the joint of the
# head; how much less of that way an old one goes than of the rest; and how near behind a neck a collar may be to it (metres), before it has to
# go along, and how far behind the bone that is (thousandths).
NECK_ROOT, SKULL_OLD, COLLAR_M, COLLAR_BEHIND = 40, 0.625, 0.004, 30
# The root of a neck is not level: it rises from the pit of the throat to the bone that stands out in the nape. By how much, for a place behind
# the bone of the neck, and up to how far behind it (thousandths). From a level root the top of the back went along with the nape, and stood out
# over the shoulder blades as a shelf.
NECK_RISE, NECK_BEHIND = 1.1, 45
# How much of the way of the knee a level of the leg goes to the back.
KNEE_BEND = ((0.0, 0.0), (0.5, 0.54), (1.0, 1.0), (1.5, 0.54), (2.0, 0.0))
# About what a level of the leg gets thinner: 0 about its middle, 1 about its inner side (-1: its outer one) and about its back. A thigh gives
# on the inside, where the other one is; the calf of the cast swells all round the bone, and that of a leg behind it, over a shin that is
# straight.
LEG_SIDE = ((0.15, -0.8), (0.55, -0.8), (0.75, -0.2), (0.95, 0.5), (1.15, 0.6), (1.45, 0.6), (1.75, 0.2), (1.9, 0.0))
LEG_BACK = ((0.8, 0.0), (1.0, 0.5), (1.15, 0.85), (1.45, 0.85), (1.75, 0.2), (1.9, 0.0))
# The level of the trunk where hips are the widest.
HIPS_AT = 0.10
SIDES = ("Left", "Right")


class Levels:
    """The joints a figure is measured by, and the level of a place along a trunk, a leg and an arm."""

    def __init__(self, joints, stature):
        self.joints, self.stature = {name: np.asarray(place, float) for name, place in joints.items()}, stature
        thighs = [self.joints[side + "UpLeg"] for side in SIDES]
        self.middle, self.hip, self.neck = (thighs[0][0] + thighs[1][0]) / 2, (thighs[0][2] + thighs[1][2]) / 2, self.joints["Neck"][2]
        self.sign = {side: 1.0 if self.joints[side + "UpLeg"][0] > self.middle else -1.0 for side in SIDES}

    def trunk(self, height):
        return (height - self.hip) / (self.neck - self.hip)

    def leg(self, side, height):
        hip, knee, ankle = (self.joints[side + name][2] for name in ("UpLeg", "Leg", "Foot"))
        return np.where(height > knee, (hip - height) / (hip - knee), 1 + (knee - height) / (knee - ankle))

    def leg_place(self, side, level):
        """The place of the bone at a level of the leg."""
        hip, knee, ankle = (self.joints[side + name] for name in ("UpLeg", "Leg", "Foot"))
        return np.stack([np.interp(level, (0, 1, 2), (hip[axis], knee[axis], ankle[axis])) for axis in range(3)], axis=-1)

    def limb(self, side, fore):
        """The upper arm or the forearm: where it starts, its axes as rows (across, deep, along) and its length. Deep is as near to front
        and back as the limb allows."""
        start, end = (self.joints[side + name] for name in (("ForeArm", "Hand") if fore else ("Arm", "ForeArm")))
        along = (end - start) / np.linalg.norm(end - start)
        deep = np.array([0.0, 1.0, 0.0]) - along * along[1]
        deep /= np.linalg.norm(deep)
        return start, np.stack([np.cross(deep, along), deep, along]), np.linalg.norm(end - start)


def section(triangles, level):
    """The places (m x 2) where a level plane cuts the edges of those triangles (n x 3 x 3)."""
    over, found = triangles[:, :, 2] - level, []
    for one, two in ((0, 1), (1, 2), (2, 0)):
        cut = (over[:, one] < 0) != (over[:, two] < 0)
        part = (over[cut, one] / (over[cut, one] - over[cut, two]))[:, None]
        found.append(triangles[cut, one, :2] + part * (triangles[cut, two, :2] - triangles[cut, one, :2]))
    return np.concatenate(found)


def box(places):
    """The middle of what a plane cut and half its size, (across, deep, half across, half deep), or None where it cut next to nothing."""
    if len(places) < 8:
        return None
    low, high = places.min(axis=0), places.max(axis=0)
    return np.array([*(low + high) / 2, *(high - low) / 2])


def is_skirt(points, faces, levels):
    """Whether a garment goes on from one leg to the other near its hem, and that hem hangs lower than where the legs part."""
    knee = np.mean([levels.joints[side + "Leg"][2] for side in SIDES])
    hem = points[:, 2].min() if len(points) else levels.hip
    if hem > levels.hip - 0.25 * (levels.hip - knee):
        return False
    return bool((np.abs(section(points[faces], hem + 0.15 * (levels.hip - hem))[:, 0] - levels.middle) < 0.008 * levels.stature).any())


def read_figure(points, faces, bare, arms, head, levels, skirt=None):
    """The figure of a person at rest: {"trunk", "leg", "arm": {level: (middle across, middle deep, half across, half deep, whether it is skin)}},
    in metres, a leg and an arm from the line of their bones and as the means of the two. `bare` says which points are skin and not
    clothes, `arms` ({side: 0..1}) and `head` how much each follows them, and `skirt` (n bool) what is no measure under the hips. Read off the
    skin where it shows and else off the clothes: the cast has no skin under them."""
    triangles, bare = points[faces], bare[faces].all(axis=1)
    hangs = np.zeros(len(faces), bool) if skirt is None else skirt[faces].all(axis=1)
    trunk = (sum(arms.values())[faces] < 0.5).all(axis=1) & (head[faces] < 0.5).all(axis=1)
    out, table = {"trunk": {}, "leg": {}, "arm": {}}, FIGURE["female"]

    def seen(which, places, level, near=lambda cut: np.ones(len(cut), bool)):
        """What shows at a level: of the skin first, then of the clothes, each as (its box, whether it is skin)."""
        cuts = [(section(places[which & (bare == skin)], level), skin) for skin in (True, False)]
        return [(box(cut[near(cut)]), skin) for cut, skin in cuts if box(cut[near(cut)]) is not None]

    for level, *_ in table["trunk"]:
        found = seen(trunk & ~(hangs & (level < 0.05)), triangles, levels.hip + level * (levels.neck - levels.hip))
        if found:
            low, high = np.min([cut[:2] - cut[2:] for cut, _ in found], axis=0), np.max([cut[:2] + cut[2:] for cut, _ in found], axis=0)
            # A strap over it is no garment: it is the skin that shows where that is about as wide and as deep as the whole.
            out["trunk"][level] = (0.0, (low + high)[1] / 2, *(high - low) / 2, any(skin and (cut[2:] > 0.42 * (high - low)).all() for cut, skin in found))
    for level, *_ in table["leg"]:
        both = []
        for side in SIDES:
            line = levels.leg_place(side, level)
            mine = trunk & ~hangs & ((triangles[:, :, 0].mean(axis=1) - levels.middle) * levels.sign[side] > 0)
            found = seen(mine, triangles, line[2], lambda cut: np.linalg.norm(cut - line[:2], axis=1) < (0.10 if level < 0.4 else 0.075) * levels.stature)
            # Under clothes only scraps of the skin are left, and they are no measure.
            found = [cut for cut in found if not cut[1] or all((cut[0][2:] > 0.6 * other[0][2:]).all() for other in found)]
            if found:
                both.append(((found[0][0] - (*line[:2], 0, 0)) * (levels.sign[side], 1, 1, 1), found[0][1]))
        if both:
            out["leg"][level] = (*np.mean([cut for cut, _ in both], axis=0), both[0][1])
    for level, *_ in table["arm"]:
        both = []
        for side in SIDES:
            start, axes, long = levels.limb(side, level > 1)
            mine = (arms[side][faces] > 0.5).all(axis=1)
            found = seen(mine, (triangles - start) @ axes.T, (level - (level > 1)) * long, lambda cut: np.linalg.norm(cut, axis=1) < 0.06 * levels.stature)
            both += found[:1]
        if both:
            out["arm"][level] = (*np.mean([cut for cut, _ in both], axis=0), both[0][1])
    return out


def gone(own, had, gets, way=1.0):
    """How many times its size a level gets: what makes `gets` of `had`, and draws who has more or less than `had` nearer to it, FIGURE_WAY of
    what sets them apart. `way`: how much of all that is done."""
    return np.exp(np.clip(way * (np.log(gets / had) + FIGURE_WAY * np.log(had / own)), -FIGURE_MOST, FIGURE_MOST))


def drawn_figure(own, levels, table, way=1.0, lift=0.0, keep=0.0, stand=None, limbs=1.0):
    """The rule that draws a figure, from what a person has (`read_figure`): `move(points, arms, head, skirt, room)` gives the points where they
    go, `arms` and `head` how much each follows them, `room` how far those of a garment are from the skin (metres), and with it the places of the
    joints ({bone: place}), by the same rule. The head goes up by `lift` (metres), and the neck with it as far as it follows the head. `keep`:
    how much of their own girth trunk and limbs keep (1: all of it), less and less from elbow and knee on and none at wrist and ankle. `limbs`:
    how many times as thick as in the table they get. `stand`: how much of the way they stand up straight (as much as `way`, when it is not
    said). A `skirt` hangs from the hips and takes the change of their widest level (HIPS_AT) all the way down: drawn by the legs in it, it went
    in at the knees and out under them, and by the top of the thighs it had a step at the hips."""
    joints, unit = levels.joints, levels.stature / 1000
    upright = (way if stand is None else stand) * unit
    rows = lambda name, seen, skin=None: [(row, seen[row[0]]) for row in table[name] if row[0] in seen and skin in (None, seen[row[0]][4])]
    # Where somebody is strong or slight: all of an arm, and of a leg what is not beside the other one.
    all_of, low = lambda level: 1.0, lambda level: smooth((level - 0.45) / 0.35)
    times = lambda found, had, half, limb=None: [gone(2 * seen[half] / unit, row[had], row[had + 1] * (limbs ** limb(row[0]) if limb else 1), way) ** (1 - keep * (smooth(1.9 - row[0]) if limb else 1)) for row, seen in found]
    along = lambda found, values: spline([row[0] for row, _ in found], values)

    trunk = sorted(rows("trunk", own["trunk"], False if "bare" in table else None) + (rows("bare", own["trunk"], True) if "bare" in table else []))
    at = [row[0] for row, _ in trunk]
    shoulder, across = levels.trunk((joints["LeftArm"][2] + joints["RightArm"][2]) / 2), np.linalg.norm(joints["LeftArm"] - joints["RightArm"])
    trunk_wide = spline(at + [shoulder, 1.02, 1.2], times(trunk, 1, 2) + [gone(across / unit, *table["shoulders"], way), 1.0, 1.0])
    trunk_deep, trunk_axis = spline(at + [0.95, 1.1], times(trunk, 3, 3) + [1.0, 1.0]), along(trunk, [seen[1] for _, seen in trunk])
    lean, bend, (up, down) = spline(*zip(*table["lean"])), spline(*zip(*KNEE_BEND)), table["slope"]
    legs = rows("leg", own["leg"], True) + rows("trousers", own["leg"], False)
    arm = rows("arm", own["arm"])
    side_of, back_of = spline(*zip(*LEG_SIDE)), spline(*zip(*LEG_BACK))
    leg_shape = (along(legs, times(legs, 1, 2, low)), along(legs, times(legs, 3, 3, low)), along(legs, [seen[0] - side_of(row[0]) * seen[2] for row, seen in legs]),
                 along(legs, [seen[1] + back_of(row[0]) * seen[3] for row, seen in legs])) if len(legs) > 3 else None
    # The top of an arm, over the first level that is read.
    cap = lambda sizes: spline([0.12] + [row[0] for row, _ in arm], [sizes[0] * table["cap"] ** (way * (1 - keep))] + sizes)
    arm_shape = cap(times(arm, 1, 2, all_of)), cap(times(arm, 3, 3, all_of)), along(arm, [seen[0] for _, seen in arm]), along(arm, [seen[1] for _, seen in arm])
    (foot_long, foot_wide), (hand_long, hand_wide) = ([1 + way * (value - 1) for value in table[name]] for name in ("foot", "hand"))

    def on_trunk(points, skirt=False):
        level, side, out = levels.trunk(points[:, 2]), np.abs(points[:, 0] - levels.middle) / (across / 2), np.zeros_like(points)
        out[:, 0] = (points[:, 0] - levels.middle) * (trunk_wide(np.maximum(level, HIPS_AT) if skirt else level) - 1)
        out[:, 1] = (points[:, 1] - trunk_axis(level)) * (trunk_deep(level) - 1) + upright * lean(level)
        if skirt:
            out[:, 1] += upright * table["knee"] * bend(levels.leg("Left", points[:, 2]))
        out[:, 2] = way * unit * smooth((level - 0.48) / 0.44) * smooth((1.30 - level) / 0.25) * (up * bump((side - 0.5) / 0.5) + down * smooth((side - 0.5) / 0.5))
        return out

    def foot_step(rel, side):
        """How far a place of a foot goes, from where it is of the ankle: along the foot and across it, never up."""
        ahead = joints[side + "ToeBase"] - joints[side + "Foot"] if side + "ToeBase" in joints else np.array([0.0, -1.0, 0.0])
        ahead = np.array([ahead[0], ahead[1], 0]) / np.hypot(ahead[0], ahead[1])
        aside = np.array([-ahead[1], ahead[0], 0])
        return (foot_long - 1) * (rel @ ahead)[:, None] * ahead + (foot_wide - 1) * (rel @ aside)[:, None] * aside

    def on_leg(points, side):
        ankle, level, out = joints[side + "Foot"], np.clip(levels.leg(side, points[:, 2]), 0, 2.4), np.zeros_like(points)
        wide, deep, off, back = (curve(level) for curve in leg_shape)
        line = levels.leg_place(side, level)
        out[:, 0] = (points[:, 0] - line[:, 0] - levels.sign[side] * off) * (wide - 1)
        out[:, 1] = (points[:, 1] - line[:, 1] - back) * (deep - 1) + upright * (table["knee"] * bend(level) + lean(-9.0) * (1 - smooth(level)))
        foot = smooth((ankle[2] + 10 * unit - points[:, 2]) / (30 * unit))[:, None]
        return (1 - foot) * out + foot * foot_step(points - ankle, side)

    def hand_step(rel, side):
        tip = joints[side + "HandMiddle1"] - joints[side + "Hand"] if side + "HandMiddle1" in joints else levels.limb(side, True)[1][2]
        on = (rel @ tip)[:, None] * tip / (tip @ tip)
        return (hand_long - 1) * on + (hand_wide - 1) * (rel - on)

    def ride(side):
        """How far an arm goes with the shoulder it hangs from."""
        return on_trunk(joints[side + "Arm"][None])[0] + (0, upright * table["back"], 0)

    def on_arm(points, side):
        upper, fore = levels.limb(side, False), levels.limb(side, True)
        # Which side of the elbow, over some two centimetres.
        past = smooth(0.5 + (points - fore[0]) @ (upper[1][2] + fore[1][2]) / (50 * unit))
        far = 1 + np.clip((points - fore[0]) @ fore[1][2] / fore[2], 0, None)
        level = (1 - past) * np.clip((points - upper[0]) @ upper[1][2] / upper[2], 0, 1) + past * far
        wide, deep, off, back = (curve(level) for curve in arm_shape)
        out = np.tile(ride(side), (len(points), 1))
        for (start, axes, _), share in ((upper, 1 - past), (fore, past)):
            rel = points - start
            out += (share * (rel @ axes[0] - off) * (wide - 1))[:, None] * axes[0] + (share * (rel @ axes[1] - back) * (deep - 1))[:, None] * axes[1]
        hand = smooth((past * far - 1.94) / 0.12)[:, None]
        return (1 - hand) * out + hand * (ride(side) + hand_step(points - joints[side + "Hand"], side))

    head_step = np.array([0.0, upright * float(lean(9.0)), lift])
    root, base = joints["Neck"][2] - NECK_ROOT * unit, joints["Head"]
    skull = table["skull"] * unit * (1 - SKULL_OLD * (1 - upright / unit))

    def with_skull(points, head, room):
        """How far places go back with the flesh of the head, on top of the way its joint goes."""
        behind = points[:, 1] - np.interp(points[:, 2], (joints["Neck"][2], base[2]), (joints["Neck"][1], base[1]))
        over = smooth((points[:, 2] - root - NECK_RISE * np.clip(behind, 0, NECK_BEHIND * unit)) / (base[2] - root))
        out = skull * (1 - (1 - over) * (1 - head))
        if room is not None:
            out = out - smooth(behind / (COLLAR_BEHIND * unit)) * np.clip(room - COLLAR_M, 0, out)
        return out

    def move(points, arms, head, skirt=False, room=None):
        points = np.asarray(points, float)
        out = on_trunk(points, skirt)
        if leg_shape and not skirt:
            # A leg begins a fifth of the way to the knee, where the clothes of the cast part, and the left one is not the right one.
            knee = (joints["LeftLeg"][2] + joints["RightLeg"][2]) / 2
            low = smooth((levels.hip - 0.2 * (levels.hip - knee) + 30 * unit - points[:, 2]) / (60 * unit))[:, None]
            left = smooth(0.5 + levels.sign["Left"] * (points[:, 0] - levels.middle) / (40 * unit))[:, None]
            out = (1 - low) * out + low * (left * on_leg(points, "Left") + (1 - left) * on_leg(points, "Right"))
        for side in SIDES:
            share = arms[side][:, None]
            out = (1 - share) * out + share * on_arm(points, side)
        out = points + (1 - head[:, None]) * out + head[:, None] * head_step
        out[:, 1] += with_skull(points, head, room)
        return out

    def joint(name, place):
        side = next((side for side in SIDES if name.startswith(side)), "")
        part, one = name[len(side):], place[None]
        if name.startswith("Head"):
            return head_step
        if not side:
            level = levels.trunk(place[2])
            return np.array([0.0, upright * float(lean(level) - table["seat"] * np.clip(1 - level, 0, 1)), 0.0])
        if part.startswith("Toe"):
            return foot_step(one - joints[side + "Foot"], side)[0]
        if part in ("UpLeg", "Leg", "Foot"):
            return np.array([0.0, upright * table["knee"] if part == "Leg" else 0.0, 0.0])
        if part == "Shoulder":
            return ride(side) * (0, 1, 0)
        return ride(side) + (hand_step(one - joints[side + "Hand"], side)[0] if part.startswith("Hand") else 0)

    return move, {name: place + joint(name, place) for name, place in joints.items()}


# ---- the shape of a build

# toon_shape holds the measures of a few builds, and only measures. Where it is there, a body is drawn all of the way to the build of its
# person, from the figure drawn so far; where it is not, that figure stays. They were read as people stand in `idle`, and a body is drawn to
# them in that pose and taken back to the rest by the way its bones carry it: so the lean of a trunk and the hang of an arm come out right.
#
# How much more a level measures in clothes (thousandths, half across and half deep), above the knee and under it, for the loose leg there.
SHAPE_CLOTH, SHAPE_TROUSERS = (4.5, 4.5), (7.0, 8.0)
# How many times its size a level may become at the least and at the most.
SHAPE_TIMES = 0.5, 1.8
# Seen from its middle a section of skin has no wider gap than this where it goes all the way round (radians): a limb by itself, and both legs.
SHAPE_GAP, SHAPE_GAP_BOTH = 1.05, 1.4
# From the hips down to this level of a leg, and up to this one of the trunk, how much skin is widened changes slowly by level, in so many rounds of
# evening: there is the fold under the seat, which only a part of a level has.
SHAPE_SEAT, SHAPE_SEAT_ROUNDS = (0.45, 0.12), 12
# How often it is drawn, and how many heads tall somebody is by `Scene.marks` for one by the chin and the crown of the tables.
SHAPE_PASSES, SHAPE_HEADS = 2, 1.033
SHAPE_TRUNK, SHAPE_LEG, SHAPE_ARM = (np.round(np.arange(*ends, 0.05), 2) for ends in ((-0.25, 1.11), (0.10, 1.96), (0.15, 1.96)))


def shape_of(name, sex):
    """The measures of the build somebody has, or None where the tables are not there. Who has measures of their own (`toon_shape_rio`) goes by those."""
    own = toon_face.table_of("BODIES", name)
    if own:
        return own
    try:
        import toon_shape
    except ImportError:
        return None
    return toon_shape.BUILDS[toon_shape.WHO.get(name, "F1" if sex == "female" else "M1")]


def filled(rows, levels):
    """Rows by level with a gap (nan) where nothing was cut, filled from the levels beside and evened a little; None where hardly any is there."""
    rows, there = np.array(rows, float), ~np.isnan(np.array(rows, float)[:, 0])
    if there.sum() < 3:
        return None
    rows = np.stack([np.interp(levels, levels[there], column[there]) for column in rows.T], axis=1)
    around = np.pad(rows, ((1, 1), (0, 0)), mode="edge")
    return 0.23 * around[:-2] + 0.54 * around[1:-1] + 0.23 * around[2:]


def goes_round(cut, gap):
    """Whether a section goes all the way round, and is no strip of a torn skin."""
    way = cut - (cut.min(axis=0) + cut.max(axis=0)) / 2
    ways = np.sort(np.arctan2(way[:, 1], way[:, 0]))
    return np.diff(np.append(ways, ways[0] + 2 * np.pi)).max() < gap


def girth_of(found, sex, stature, own):
    """How many times as thick as its build somebody is to be, by level ({"trunk", "leg", "arm"}), for `own` of what set them apart from the
    two of the pilot before (0: nothing, 1: all of it). `found`: as `read_figure` gives it."""
    if not own:
        return None
    out = {}
    for name, levels in (("trunk", SHAPE_TRUNK), ("leg", SHAPE_LEG), ("arm", SHAPE_ARM)):
        rows = {skin: {row[0]: row for row in FIGURE[sex].get({"trunk": "bare", "leg": "leg"}.get(name, name) if skin else {"leg": "trousers"}.get(name, name), FIGURE[sex][name])} for skin in (True, False)}
        times = {level: np.sqrt(np.prod(2000 * np.array(seen[2:4]) / stature / [rows[seen[4]][level][at] for at in (1, 3)])) for level, seen in found[name].items() if level in rows[seen[4]]}
        if times:
            out[name] = np.interp(levels, list(times), list(times.values())) ** own
    return out


class Stood:
    """Somebody who stands: the joints, and by level where the middle of a section lies and half its size, in thousandths of the stature.
    `follows` says how much each point goes with each arm and leg and with the head ({"LeftArm", "LeftUpLeg", ..., "Head": n})."""

    def __init__(self, points, joints, follows, floor, stature):
        self.points, self.joints, self.follows, self.floor, self.unit = points, joints, follows, floor, stature / 1000
        pair = lambda name: (joints["Left" + name] + joints["Right" + name]) / 2
        self.pair, self.hip, self.knee, self.ankle = pair, pair("UpLeg"), pair("Leg"), pair("Foot")
        self.heights = np.array([self.ankle[2], self.knee[2], self.hip[2], joints["Neck"][2], joints["Head"][2]])

    def trunk_level(self, height):
        """0 at the hips, 1 at the base of the neck, and under the hips by the length of a thigh."""
        return (height - self.hip[2]) / np.where(height >= self.hip[2], self.heights[3] - self.hip[2], self.hip[2] - self.knee[2])

    def middle(self, height):
        """Where the middle between left and right is at a height of the trunk."""
        return np.interp(height, self.heights[1:], (self.knee[0], self.hip[0], self.joints["Neck"][0], self.joints["Head"][0]))

    def leg_line(self, side, height):
        """The place of the bone of a leg at a height (n x 2)."""
        rows = [self.joints[side + part] for part in ("Foot", "Leg", "UpLeg")]
        return np.stack([np.interp(height, self.heights[:3], [row[axis] for row in rows]) for axis in (0, 1)], axis=1)

    def leg_level(self, height, ankle=None):
        ankle = self.heights[0] if ankle is None else ankle
        return np.where(height > self.knee[2], (self.hip[2] - height) / (self.hip[2] - self.knee[2]), 1 + (self.knee[2] - height) / (self.knee[2] - ankle))

    def limb(self, side, fore):
        """The upper arm or the forearm: where it starts, its axes as rows (across, deep, along), its length."""
        start, end = (self.joints[side + part] for part in (("ForeArm", "Hand") if fore else ("Arm", "ForeArm")))
        long = np.linalg.norm(end - start)
        along = (end - start) / long
        deep = np.array([0.0, 1.0, 0.0]) - along * along[1]
        deep /= np.linalg.norm(deep)
        return start, np.stack([np.cross(deep, along), deep, along]), long

    def read(self, faces, whole=False):
        """{"trunk", "leg", "arm": rows by level (middle across, middle deep, half across, half deep)} off those faces; a leg and an arm from the
        line of their bones, outwards, as the mean of the two; None for what is not there. With `whole` a level counts only where the section goes
        all the way round, and stays a gap (nan) where not."""
        follows, unit, corners = self.follows, self.unit, self.points[faces]
        arms, gap = follows["LeftArm"] + follows["RightArm"], [np.nan] * 4
        core = ((arms[faces] < 0.5) & (follows["Head"][faces] < 0.5)).all(axis=1)
        row = lambda cut, least, ring=None: gap if len(cut) < least or whole and not goes_round(*(ring or (cut, SHAPE_GAP))) else box(cut) / unit
        filled = (lambda rows, levels: np.array(rows, float)) if whole else globals()["filled"]
        out, trunk, legs, limbs = {}, corners[core], [], []
        heights = [self.hip[2] + level * (self.heights[3] - self.hip[2] if level >= 0 else self.hip[2] - self.knee[2]) for level in SHAPE_TRUNK]
        cuts = [section(trunk, height) - (float(self.middle(height)), self.hip[1]) for height in heights]
        out["trunk"] = filled([row(cut, 20, (cut, SHAPE_GAP_BOTH)) for cut in cuts], SHAPE_TRUNK)
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            mine, rows = corners[core & (follows[side + "UpLeg"][faces] > 0.5).all(axis=1)], []
            for level in SHAPE_LEG:
                height = self.hip[2] - level * (self.hip[2] - self.knee[2]) if level < 1 else self.knee[2] - (level - 1) * (self.knee[2] - self.ankle[2])
                # Higher up, where both are one, a leg goes to the middle; from there on one may stand before the other.
                cut = both = section(trunk if level < 0.42 else mine, height)
                if level < 0.42:
                    cut = cut[(cut[:, 0] - float(self.middle(height))) * sign > 0]
                cut = cut - self.leg_line(side, np.array([height]))[0]
                rows.append(row(cut[np.linalg.norm(cut, axis=1) < 160 * unit] * (sign, 1), 12, (both, SHAPE_GAP_BOTH) if level < 0.42 else None))
            legs.append(filled(rows, SHAPE_LEG))
            mine, rows = corners[(follows[side + "Arm"][faces] > 0.5).all(axis=1)], []
            for level in SHAPE_ARM:
                start, axes, long = self.limb(side, level >= 1)
                cut = section((mine - start) @ axes.T, (level - (level >= 1)) * long)
                rows.append(row(cut[np.linalg.norm(cut, axis=1) < 90 * unit] * (sign, 1), 10))
            limbs.append(filled(rows, SHAPE_ARM))
        for name, both in (("leg", legs), ("arm", limbs)):
            both = [rows for rows in both if rows is not None]
            out[name] = np.mean(both, axis=0) if both else None
        return out


def shows_skin(own, bare):
    """At which levels the skin is what shows, and no scrap of it under clothes."""
    return (bare[:, 2:] > 0.82 * own[:, 2:]).all(axis=1)


def shape_skin(table, girth=None):
    """The rows of a build in its skin ({"trunk", "leg", "arm"}), `girth` times as thick (rows by level, if any)."""
    out = {}
    for name in ("trunk", "leg", "arm"):
        rows = np.array(table[name], float)[:, 1:]
        out[name] = np.column_stack([np.zeros(len(rows)), rows]) if name == "trunk" else rows
        if girth and name in girth:
            out[name][:, 2:] *= girth[name][:, None]
    return out


def slowly(rows, much, rounds):
    """Rows by level, where `much` (by level, 0..1) says so evened out along the levels in that many rounds."""
    out = rows
    for _ in range(rounds):
        around = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = out + much[:, None] * (0.25 * around[:-2] + 0.25 * around[2:] - 0.5 * out)
    return out


def of_the_skin(ring, plain, own, want, seat):
    """What the skin of a limb measures by itself, and what it is to: (rows, rows) by level. `ring`: where a section of it is whole (`Stood.read`, nan
    where not), `plain`: how thick the build is there in its skin; `own`, `want`: the same of skin and clothes together. Skin that is torn or
    ends under clothes goes on as the next whole one does: drawn in by as much as the wide shorts over it, a leg had a neck over the knee as a
    bottle has. Where nothing of it is whole, it goes with the clothes. `seat`: at which levels that changes slowly only (`slowly`): a fold that is
    there in one part of a level was filled by the whole of it, and stood out as a ledge beside the fold."""
    at, there = np.arange(len(ring)), ~np.isnan(ring[:, 0])
    if there.sum() < 3:
        return own, want
    with np.errstate(invalid="ignore"):
        sets_apart = np.concatenate([(ring - plain)[:, :2], np.log(ring[:, 2:] / plain[:, 2:])], axis=1)
    sets_apart = slowly(np.stack([np.interp(at, at[there], column[there]) for column in sets_apart.T], axis=1), seat, SHAPE_SEAT_ROUNDS)
    return filled(np.concatenate([plain[:, :2] + sets_apart[:, :2], plain[:, 2:] * np.exp(sets_apart[:, 2:])], axis=1), at), plain


def shape_wanted(table, own, bare, girth=None):
    """The rows a body gets ({"trunk", "leg", "arm"}), from the table of its build. `own`, `bare`: what it has as a whole and in skin alone
    (`Stood.read`): where the skin does not show, the clothes take up some room. `girth`: how many times as thick (rows by level, if any)."""
    levels, want = {"trunk": SHAPE_TRUNK, "leg": SHAPE_LEG, "arm": SHAPE_ARM}, {}
    shown = {name: np.zeros(len(levels[name]), bool) if bare[name] is None else shows_skin(own[name], bare[name]) for name in own if own[name] is not None}
    # Loose shorts over legs that show keep their own room.
    shorts = table.get("shorts") if "leg" in shown and shown["leg"][SHAPE_LEG > 0.95].mean() > 0.5 else None
    for name, skin in shown.items():
        rows = np.array(table[name], float)[:, 1:]
        rows = np.column_stack([np.zeros(len(rows)), rows]) if name == "trunk" else rows
        cloth = np.tile(SHAPE_CLOTH, (len(rows), 1))
        if name == "leg":
            cloth += smooth((levels[name] - 0.8) / 0.5)[:, None] * np.subtract(SHAPE_TROUSERS, SHAPE_CLOTH)
        rows[:, 2:] += np.where(skin[:, None], 0, cloth)
        if shorts and name in shorts:
            loose = np.array(shorts[name], float)[:, 1:]
            loose = np.column_stack([np.zeros(len(loose)), loose]) if name == "trunk" else loose
            most = smooth((0.12 - levels[name]) / 0.1) if name == "trunk" else smooth((0.62 - levels[name]) / 0.1)
            rows[:len(loose)] += most[:len(loose), None] * (loose - rows[:len(loose)])
        if girth and name in girth:
            rows[:, 2:] *= girth[name][:, None]
        want[name] = rows
    return want


def shape_drawn(stood, table, own, bare, skull, girth=None, ring=None):
    """The rule that draws somebody who stands to the measures of a build: `move(points, follows, hangs, skirt)` gives where places go, and beside it
    where the joints go. The soles stay, the hips go to their height, and the heading of a leg is kept, which the clips have the last word on. What
    `hangs` open round a thigh keeps one size down to its hem, and a skirt that of the hips. `skull`: how high its chin and crown are over the joint of the
    head and how far behind it the middle of it is (metres): it goes whole, to where the table has crown and middle. With `ring` (`Stood.read` of what is
    whole of the skin) it is the rule for the skin, without it the one for the clothes."""
    unit, joints, want = stood.unit, stood.joints, shape_wanted(table, own, bare, girth)
    # Where trunk gives way to legs (levels of the trunk, from none to all): skin that ends in rags round the hips, with a skirt over it, goes by the legs up to
    # its rim. By the skirt, which has the trunk there, that rim stood out like a collar.
    thighs = (-0.08, -0.26) if not ring or not np.isnan(ring["trunk"][SHAPE_TRUNK < SHAPE_SEAT[1], 0]).any() else (0.20, 0.02)
    if ring:
        plain, alone = shape_skin(table, girth), {}
        for name in want:
            if name == "trunk":
                # The outlines have the word there but for its lower end, where it is both legs.
                there, low = ~np.isnan(ring[name][:, :1]), SHAPE_TRUNK < SHAPE_SEAT[1]
                alone[name] = np.where(there, np.nan_to_num(ring[name]), own[name]), np.where(there, plain[name], want[name])
                if there[low].all():
                    seat = of_the_skin(ring[name], plain[name], None, None, smooth((SHAPE_SEAT[1] - SHAPE_TRUNK) / 0.1))[0]
                    alone[name][0][low] = seat[low]
            else:
                alone[name] = of_the_skin(ring[name], plain[name], own[name], want[name], smooth((SHAPE_SEAT[0] - SHAPE_LEG) / 0.15) if name == "leg" else np.zeros(len(SHAPE_ARM)))
        own, want = ({**rows, **{name: both[which] for name, both in alone.items()}} for which, rows in enumerate((own, want)))
    aims = {name: np.array(place, float) * unit for name, place in table["joints"].items()}
    hip = np.array([stood.hip[0], stood.hip[1], stood.floor - aims["floor"][2]])
    new = {}
    for name in ("Spine", "Spine1", "Spine2", "Neck", "Head"):
        if name in joints:
            new[name] = np.array([joints[name][0], *(hip + aims[name])[1:]])
    for name in ("UpLeg", "Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Foot"):
        if "Left" + name in joints:
            mean = stood.pair(name)
            for side, sign in (("Left", 1.0), ("Right", -1.0)):
                new[side + name] = np.array([mean[0] + sign * aims[name][0], *((hip + aims[name] - mean)[1:] + joints[side + name][1:])])
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        # A foot stands as high as it stood, for the shoe it is in, and leg and foot keep how they go to the side. But for somebody who was measured: the knees are where they were
        # then, a little nearer to each other than the hips and the ankles are, which is much of the line of a hip.
        new[side + "Foot"][2] = joints[side + "Foot"][2]
        if "stature" in table:
            continue
        for part, above in (("Leg", "UpLeg"), ("Foot", "Leg")):
            fall = (new[side + part][2] - new[side + above][2]) / (joints[side + part][2] - joints[side + above][2])
            new[side + part][0] = new[side + above][0] + fall * (joints[side + part][0] - joints[side + above][0])
    gone_to = Stood(stood.points, {**joints, **new}, stood.follows, stood.floor, 1000 * unit)
    # Where the ankle of the table is over the same floor: the calf goes by it, however high the ankle of a shoe stands.
    ankle = stood.floor + aims["Foot"][2] - aims["floor"][2]
    part = {name: ([spline(levels, column) for column in own[name].T], [spline(levels, column) for column in want[name].T])
            for name, levels in (("trunk", SHAPE_TRUNK), ("leg", SHAPE_LEG), ("arm", SHAPE_ARM)) if name in want}
    at = lambda name, which, level: np.stack([curve(level) for curve in part[name][which]], axis=1)
    sized = lambda had, gets: np.clip(gets[:, 2:] / np.maximum(had[:, 2:], 1e-6), *SHAPE_TIMES)
    aim_head = np.array([0.0, table["head"][2] * unit - skull[2], table["head"][1] * unit - skull[1]])

    def height(places):
        old, now = stood.heights, gone_to.heights
        return np.where(places < old[0], places + now[0] - old[0], np.where(places > old[-1], places + now[-1] - old[-1], np.interp(places, old, now)))

    def on_trunk(points, skirt):
        up, level = height(points[:, 2]), stood.trunk_level(points[:, 2])
        read = np.maximum(level, 0.0) if skirt else level
        had, gets = at("trunk", 0, read), at("trunk", 1, read)
        size = sized(had, gets)
        # Over the last level the middle goes on with the line of the neck.
        over = level > SHAPE_TRUNK[-1]
        neck = lambda who, high: np.where(over, np.interp(high, who.heights[3:], (who.joints["Neck"][1], who.joints["Head"][1])) - np.interp(
            who.hip[2] + SHAPE_TRUNK[-1] * (who.heights[3] - who.hip[2]), who.heights[3:], (who.joints["Neck"][1], who.joints["Head"][1])), 0)
        return np.stack([gone_to.middle(up) + (points[:, 0] - stood.middle(points[:, 2])) * size[:, 0],
                         hip[1] + gets[:, 1] * unit + neck(gone_to, up) + (points[:, 1] - stood.hip[1] - had[:, 1] * unit - neck(stood, points[:, 2])) * size[:, 1], up], axis=1)

    def on_leg(points, side, sign, hangs):
        up = height(points[:, 2])
        level, aim = np.clip(stood.leg_level(points[:, 2]), SHAPE_LEG[0], SHAPE_LEG[-1]), np.clip(gone_to.leg_level(up, ankle), SHAPE_LEG[0], SHAPE_LEG[-1])
        had, gets = at("leg", 0, level), at("leg", 1, aim)
        size = sized(had, gets)
        if hangs.any():
            top, open_ = SHAPE_LEG < 0.36, (hangs * smooth((level - 0.25) / 0.2))[:, None]
            hem = np.maximum(sized(own["leg"][top], want["leg"][top]).mean(axis=0), 0.8)
            size = (1 - open_) * size + open_ * hem
            had, gets = ((1 - open_) * rows + open_ * at("leg", which, np.minimum(spot, 0.35)) for which, rows, spot in ((0, had, level), (1, gets, aim)))
        # A foot is moved and not drawn: it stands in its shoe.
        foot = smooth((level - 1.75) / 0.2)[:, None]
        size, off = (1 - foot) * size + foot, had[:, :2] * (sign, 1) * unit
        now = (1 - foot) * gets[:, :2] * (sign, 1) * unit + foot * off
        return np.column_stack([gone_to.leg_line(side, up) + now + (points[:, :2] - stood.leg_line(side, points[:, 2]) - off) * size, up])

    def on_arm(points, side, sign):
        upper, fore = stood.limb(side, False), stood.limb(side, True)
        past = smooth(0.5 + (points - fore[0]) @ (upper[1][2] + fore[1][2]) / (50 * unit))
        beyond = (points - fore[0]) @ fore[1][2] / fore[2]
        level = np.clip((1 - past) * np.clip((points - upper[0]) @ upper[1][2] / upper[2], 0, 1) + past * (1 + np.clip(beyond, 0, 1)), SHAPE_ARM[0], SHAPE_ARM[-1])
        had, gets = at("arm", 0, level), at("arm", 1, level)
        size, out = sized(had, gets), 0.0
        for (start, axes, long), (start_now, axes_now, long_now), share in ((upper, gone_to.limb(side, False), 1 - past), (fore, gone_to.limb(side, True), past)):
            rel = (points - start) @ axes.T
            flat = gets[:, :2] * (sign, 1) * unit + (rel[:, :2] - had[:, :2] * (sign, 1) * unit) * size
            out = out + share[:, None] * (start_now + np.column_stack([flat, rel[:, 2] * long_now / long]) @ axes_now)
        hand = smooth((beyond - 0.94) / 0.12)[:, None]
        return (1 - hand) * out + hand * hand_goes(points, side)

    def hand_goes(points, side):
        """A hand goes whole, turned as the forearm is."""
        return new[side + "Hand"] + (points - joints[side + "Hand"]) @ stood.limb(side, True)[1].T @ gone_to.limb(side, True)[1]

    def move(points, follows, hangs=None, skirt=False):
        points, hangs = np.asarray(points, float), np.zeros(len(points), bool) if hangs is None else hangs
        out = on_trunk(points, skirt)
        if "leg" in part and not skirt:
            low = smooth((thighs[0] - stood.trunk_level(points[:, 2])) / (thighs[0] - thighs[1]))[:, None]
            left = smooth(0.5 + (points[:, 0] - stood.middle(points[:, 2])) / (40 * unit))
            # Where a leg is by itself it is itself, and not its side of the middle.
            legs, alone = follows["LeftUpLeg"] + follows["RightUpLeg"], smooth((stood.leg_level(points[:, 2]) - 0.3) / 0.15)
            left = np.where(legs > 0.5, (1 - alone) * left + alone * follows["LeftUpLeg"] / np.maximum(legs, 1e-6), left)[:, None]
            out = (1 - low) * out + low * (left * on_leg(points, "Left", 1.0, hangs) + (1 - left) * on_leg(points, "Right", -1.0, hangs))
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            if "arm" in part:
                share = follows[side + "Arm"][:, None]
                out = (1 - share) * out + share * on_arm(points, side, sign)
        head = follows["Head"][:, None]
        return (1 - head) * out + head * (points + new["Head"] + aim_head - joints["Head"])

    places = {}
    for name, place in joints.items():
        side = next((side for side in SIDES if name.startswith(side)), "")
        places[name] = new[name] if name in new else hand_goes(place[None], side)[0] if side and name[len(side):].startswith("Hand") else place + (
            new[side + "Foot"] - joints[side + "Foot"] if "Toe" in name else new["Head"] - joints["Head"])
    return move, places


def carried_back(points, pulls, turns, rests, places):
    """What is drawn in a pose, taken back to the rest: the points (n x 3) that the pose brings there. `pulls` (n x k): how much each follows each
    bone; `turns` (k x 3 x 3): how the pose turns it; `rests`, `places` (k x 3): its joint at rest and in the pose."""
    turn = np.einsum("nk,kij->nij", pulls, turns)
    shift = pulls @ (places - np.einsum("kij,kj->ki", turns, rests))
    return np.linalg.solve(turn, (points - shift)[:, :, None])[:, :, 0]


def mirrored(name):
    """The bone of the other side, or the same one where there is only one."""
    return next((there + name[len(here):] for here, there in (SIDES, SIDES[::-1]) if name.startswith(here)), name)


def both_alike(joints, turns, places, above):
    """A pose with both sides alike, the mean of it and of its image in a mirror. `joints`: where each joint rests, `turns`: how the pose turns its
    bone (3 x 3), `places`: where it brings the joint, `above`: the bone each hangs on (None for the first), from the first one down.
    Gives the three again: a build has both sides alike, and nobody stands so for a moment. The middle is that between the left joints and the right
    ones, and all that has no pair comes to it. The first bone, the hips, stands up to 5 mm beside it in the cast: with that for the middle everybody came to
    stand beside themselves. A clip slides the hips from where they rest, and so it goes on where it went."""
    flip, pairs = np.diag([-1.0, 1.0, 1.0]), [name for name in above if mirrored(name) != name and mirrored(name) in joints]
    middle = np.mean([joints[name][0] for name in pairs or [next(iter(above))]])
    other = lambda some, name: (some[mirrored(name)] if mirrored(name) in some else some[name]) * (-1, 1, 1) + (2 * middle, 0, 0)
    rest, turn, there = {name: (np.asarray(joints[name], float) + other(joints, name)) / 2 for name in above}, {}, {}
    for name, up in above.items():
        left, _, right = np.linalg.svd(turns[name] + flip @ turns.get(mirrored(name), turns[name]) @ flip)
        turn[name] = left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right
        there[name] = (places[name] + other(places, name)) / 2 * (0, 1, 1) + (middle, 0, 0) if up is None else there[up] + turn[up] @ (rest[name] - rest[up])
    return rest, turn, there


def legs_set(turns, places, above, aside):
    """That pose with each leg turned at the hip, as one, till its ankle is so far to the side of the hip for each metre it is lower ({bone: 3 x 3},
    {bone: 3}). The foot goes along and keeps its heading. `legs_in` brings the legs there in every clip: of a body that was drawn while they stood
    apart, the top of each thigh became a ledge under the hip once they came together."""
    turn, there = dict(turns), dict(places)
    for side, sign in zip(SIDES, (1.0, -1.0)):
        way = places[side + "Foot"] - places[side + "UpLeg"]
        angle = np.arctan2(sign * way[0], -way[2]) - np.arctan(aside)
        round_ = np.array([[np.cos(angle), 0, np.sin(angle) * sign], [0, 1, 0], [-np.sin(angle) * sign, 0, np.cos(angle)]])
        by = {side + "UpLeg": round_, side + "Leg": round_}
        for name, up in above.items():
            if name in by:
                turn[name] = round_ @ turns[name]
            if up in by:
                by.setdefault(name, np.eye(3))
                there[name] = there[up] + by[up] @ (places[name] - places[up])
    return turn, there


def idle_pose(scene):
    """The first instant of `idle`: where it brings each joint and how it turns each bone ({bone: 3}, {bone: 3 x 3}), or None for who has no such
    clip or not all the bones that a build is measured by."""
    import parle_clips

    clip = next((action for action in scene.actions() if parle_clips.clip_name(action) == "idle"), None)
    if clip is None:
        return None
    bones, world = scene.rig.data.bones, np.array(scene.rig.matrix_world)
    if any(name not in bones for name in ("Hips", "Neck", "Head", *(side + part for side in SIDES for part in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot")))):
        return None
    stands = {name: moves[0] for name, moves in bone_worlds(scene, clip, np.array([clip.frame_range[0]]), {bone.name for bone in bones}).items()}
    return {name: move[:3, 3] for name, move in stands.items()}, {name: (move @ np.linalg.inv(world @ np.array(bones[name].matrix_local)))[:3, :3] for name, move in stands.items()}


def skull_of(points, faces, head, joint):
    """How high chin and crown stand over the joint of the head, and how far behind it the middle of the skull is, seven tenths of the way up. The
    chin is the lowest place under the face, in the middle, that is not yet far behind it."""
    cut = section(points[faces[(head[faces] > 0.5).all(axis=1)]][:, :, (1, 2, 0)], joint[0])
    crown = points[head > 0.5, 2].max()
    size = crown - joint[2]
    heights = np.arange(crown - 1.5 * size, crown, 0.004 * size)
    front = np.array([min(cut[np.abs(cut[:, 1] - height) < 0.006 * size, 0], default=np.inf) for height in heights])
    face = front[heights > crown - 0.6 * size].min()
    chin = heights[(front < face + 0.3 * size) & (heights < crown - 0.5 * size)].min()
    around = section(points[faces[(head[faces] > 0.5).all(axis=1)]], chin + 0.7 * (crown - chin))[:, 1]
    return np.array([chin - joint[2], crown - joint[2], (around.min() + around.max()) / 2 - joint[1]])


# ---- the outlines of a trunk

# Width and depth do not make a form yet: in one and the same box a chest is a barrel or a shelf. So a build has the outlines of its trunk as well
# ("outline": by level where the middle lies and how far the skin is from it, in even steps from the front to the back, both sides alike, up to
# the skull), and those of the upper arm round its bone ("shoulder": by share of its length, all the way round, from the outside over the
# back). Both are plain surfaces, which meet in one soft hollow. The skin is set on them, and there stays nothing of the relief it had.
#
# How wide that hollow is, and how much air there is between the side and an arm that hangs against it (thousandths).
OUTLINE_SOFT, OUTLINE_AIR = 14, 2
# How finely the surfaces are worked out, by level and in degrees round about.
OUTLINE_GRAIN, OUTLINE_STEP = 0.005, 3
# In how many rounds the points are spread over them, and how far one goes at a time at the most (thousandths).
OUTLINE_ROUNDS, OUTLINE_FAR = 30, 12
# Where the skin goes over to what is drawn without outlines: at the hips (levels), along the upper arm (shares of it), and on the neck by how far a
# point follows the head: from where to where it stops to go by the outline, and from where to where it stays with the head.
OUTLINE_HIPS, OUTLINE_ARM, OUTLINE_HEAD, OUTLINE_HEAD_OWN = (-0.10, 0.02), (0.55, 0.80), (0.42, 0.62), (0.65, 0.95)
# How far the clothes stand off it at the least, and how much of what they stand off more goes (thousandths).
OUTLINE_ROOM, OUTLINE_LOOSE = 3, 6
# How many times as long as wide a triangle may be where the skin was set anew, and how far its neighbour may turn away (the cosine).
OUTLINE_THIN, OUTLINE_BACK = 12, -0.2
# Edges so short in the mean (thousandths) are a knot.
OUTLINE_KNOT = 2.5
# On the shoulders, from this level up to so far over the joint of the head and as long as a place follows the head and the arm by less than these: there the skin beside a neck
# that has become narrow lies in a fold. How far out of a place other skin is looked for (thousandths), and how often.
RIDGE_FROM, RIDGE_OVER, RIDGE_HEAD, RIDGE_ARM, RIDGE_FAR, RIDGE_ROUNDS = 0.78, 25, 0.45, 0.70, 45, 5
# From the hips over the top of the thighs the skin is evened to one sheet: waves shorter than this go (thousandths), between which levels (none, all,
# all, none), and how far beside the middle, where one thigh lies against the other (from none to all).
HIPS_WAVE, HIPS_LEVELS, HIPS_BESIDE = 65, (-0.50, -0.34, -0.08, 0.04), (8, 26)


class Outline:
    """A smooth surface through outlines: `rows` of radii in even steps all the way round, by level. Called with levels and ways round (radians) it
    gives the radius there."""

    def __init__(self, levels, rows):
        rows, ways = np.asarray(rows, float), np.arange(-4, np.shape(rows)[1] + 5) * 360 / np.shape(rows)[1]
        self.levels = np.arange(levels[0], levels[-1] + OUTLINE_GRAIN / 2, OUTLINE_GRAIN)
        fine = np.stack([spline(ways, row)(np.arange(0, 360, OUTLINE_STEP)) for row in np.concatenate([rows[:, -4:], rows, rows[:, :5]], axis=1)])
        self.radii = np.stack([spline(levels, column)(self.levels) for column in fine.T], axis=1)

    def __call__(self, levels, ways):
        up = np.clip((levels - self.levels[0]) / OUTLINE_GRAIN, 0, len(self.levels) - 1.001)
        round_ = (np.degrees(ways) % 360) / OUTLINE_STEP
        low, near, count = up.astype(int), np.floor(round_).astype(int), self.radii.shape[1]
        up, round_ = up - low, round_ - near
        at = lambda row, column: self.radii[row, column % count]
        return (1 - up) * ((1 - round_) * at(low, near) + round_ * at(low, near + 1)) + up * ((1 - round_) * at(low + 1, near) + round_ * at(low + 1, near + 1))


def round_the_bone(rows, ways):
    """The radii of ellipses (rows of middle across, inwards, middle deep, half across, half deep) as seen from the bone, by way: 0 outwards, a
    quarter turn on is the back."""
    across, deep, half, thick = (column[:, None] for column in np.asarray(rows, float).T)
    out, back = np.cos(ways)[None], np.sin(ways)[None]
    one = (out / half) ** 2 + (back / thick) ** 2
    two = -out * across / half ** 2 + back * deep / thick ** 2
    three = (across / half) ** 2 + (deep / thick) ** 2 - 1
    return (two + np.sqrt(np.maximum(two ** 2 - one * three, 0))) / one


def way_off(surface, points, step):
    """How far points are outside of the place where `surface` is nothing (metres, inside is less than nothing), and the way straight out."""
    here = surface(points)
    slope = np.stack([surface(points + step * way) - here for way in np.eye(3)], axis=1) / step
    steep = np.maximum(np.linalg.norm(slope, axis=1), 0.3)
    return here / steep, slope / steep[:, None]


def even_way(ways):
    return ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 0.3)


def met(one, one_way, other, other_way, soft):
    """Two surfaces as one (`way_off` of each), with a soft hollow where they meet at an angle; where they run the same way nothing is filled."""
    wide = soft * np.clip(1 - (one_way * other_way).sum(axis=1), 0.02, 1)
    share = np.clip(0.5 + 0.5 * (other - one) / wide, 0, 1)
    return other + share * (one - other) - wide * share * (1 - share), even_way(other_way + share[:, None] * (one_way - other_way))


class Form:
    """The trunk and the upper arms of a build, about the joints of somebody who stands. `unit`: a thousandth of the stature (metres)."""

    def __init__(self, table, joints, unit, girth=None):
        self.joints, self.unit, self.hip, self.neck = joints, unit, (joints["LeftUpLeg"] + joints["RightUpLeg"]) / 2, joints["Neck"]
        self.high, self.thigh = self.neck[2] - self.hip[2], self.hip[2] - (joints["LeftLeg"][2] + joints["RightLeg"][2]) / 2
        thick = lambda name, levels, at: np.interp(at, levels, girth[name])[:, None] if girth and name in girth else 1.0
        rows = np.array(table["outline"], float)
        self.ends, self.middle = rows[(0, -1), 0], spline(rows[:, 0], rows[:, 1])
        self.trunk = Outline(rows[:, 0], np.concatenate([rows[:, 2:], rows[:, -2:2:-1]], axis=1) * thick("trunk", SHAPE_TRUNK, rows[:, 0]))
        # From where the shoulder ends the arm goes on by its width and depth alone.
        top, arm = np.array(table["shoulder"], float), np.array(table["arm"], float)
        on = np.arange(top[-1, 0] + 0.1, 0.96, 0.05)
        ways = np.arange(top.shape[1] - 1) * 2 * np.pi / (top.shape[1] - 1)
        rows = np.concatenate([top[:, 1:], round_the_bone(np.stack([spline(arm[:, 0], column)(on) for column in arm.T[1:]], axis=1), ways)])
        levels = np.concatenate([top[:, 0], on])
        self.shoulder, self.arm = Outline(levels, rows * thick("arm", SHAPE_ARM, levels)), {side: self.limb(side) for side in SIDES}
        self.sign, self.armpit = {"Left": 1.0, "Right": -1.0}, table["armpit"]

    def limb(self, side):
        start, end = self.joints[side + "Arm"], self.joints[side + "ForeArm"]
        long = np.linalg.norm(end - start)
        along = (end - start) / long
        deep = np.array([0.0, 1.0, 0.0]) - along * along[1]
        deep /= np.linalg.norm(deep)
        return start, np.stack([np.cross(deep, along), deep, along]), long

    def level(self, heights):
        """0 at the hips, 1 at the base of the neck, and under the hips by the length of a thigh."""
        return (heights - self.hip[2]) / np.where(heights >= self.hip[2], self.high, self.thigh)

    def along(self, points, left):
        """How far down the upper arm of its side each point is (0 the shoulder, 1 the elbow)."""
        one, other = (((points - start) @ axes[2]) / long for start, axes, long in (self.arm["Left"], self.arm["Right"]))
        return np.where(left, one, other)

    def on_trunk(self, points):
        level = np.clip(self.level(points[:, 2]), *self.ends)
        across, deep = points[:, 0] - self.hip[0], points[:, 1] - self.hip[1] - self.middle(level) * self.unit
        return np.hypot(across, deep) - self.trunk(level, np.arctan2(across, -deep)) * self.unit

    def on_arm(self, points, left):
        far = []
        for side in SIDES:
            start, axes, long = self.arm[side]
            local = (points - start) @ axes.T
            out = -self.sign[side] * local[:, 0]
            far.append(np.hypot(out, local[:, 1]) - self.shoulder(local[:, 2] / long, np.arctan2(local[:, 1], out)) * self.unit)
        return np.where(left, *far)

    def both(self, points, left):
        """`way_off` of the trunk and of the arm of its side."""
        step = 0.5 * self.unit
        return (*way_off(self.on_trunk, points, step), *way_off(lambda places: self.on_arm(places, left), points, step))

    def off(self, points, arms, left):
        """How far points stand off trunk and arms as one, and the way out. `arms`: how much each follows an arm, `left`: on which side it is. Under
        the armpit the side and the arm are two, and where one hangs against the other each keeps to its half."""
        trunk, trunk_way, arm, arm_way = self.both(points, left)
        far, way = met(trunk, trunk_way, arm, arm_way, OUTLINE_SOFT * self.unit)
        under, its = 1 - smooth((self.level(points[:, 2]) - self.armpit + 0.03) / 0.04), arms < 0.5
        own, own_way, apart = np.where(its, trunk, arm), np.where(its[:, None], trunk_way, arm_way), np.where(its, 1.0, -1.0)
        half, soft = (apart * (trunk - arm) + OUTLINE_AIR * self.unit) / 2, 6 * self.unit
        share = np.clip(0.5 + 0.5 * (half - own) / soft, 0, 1)
        own, own_way = own + share * (half - own) + soft * share * (1 - share), own_way + share[:, None] * (even_way(apart[:, None] * (trunk_way - arm_way)) - own_way)
        return far + under * (own - far), even_way(way + under[:, None] * (own_way - way))

    def kept(self, points, arms, left, head):
        """How much each point stays where it is drawn already (0..1): under the hips, down the arm, on the head."""
        limb = smooth((arms - 0.35) / 0.3)
        low, end = smooth((OUTLINE_HIPS[1] - self.level(points[:, 2])) / np.ptp(OUTLINE_HIPS)), smooth((self.along(points, left) - OUTLINE_ARM[0]) / np.ptp(OUTLINE_ARM))
        return np.maximum.reduce([low * (1 - limb), end * limb, smooth((head - OUTLINE_HEAD_OWN[0]) / np.ptp(OUTLINE_HEAD_OWN))])


def grown(some, edges, rings):
    """Those places (bool, n) and the ones next to them by the `edges`, so many rings out."""
    for _ in range(rings):
        more = some.copy()
        more[edges[some[edges[:, 0]], 1]] = more[edges[some[edges[:, 1]], 0]] = True
        some = more
    return some


def set_anew(points, edges, inside):
    """The places `inside` (bool, n) set as one smooth sheet between those round them, bending as little as it can: where they were counts for
    nothing, so no fold is left to even out."""
    out, left = points.copy(), inside.copy()
    while left.any():
        piece = np.zeros(len(points), bool)
        piece[np.flatnonzero(left)[0]] = True
        while (more := grown(piece, edges, 1) & inside).sum() > piece.sum():
            piece = more
        left &= ~piece
        near = grown(piece, edges, 1)
        some = np.flatnonzero(grown(near, edges, 1))
        at = np.full(len(points), -1)
        at[some] = np.arange(len(some))
        pairs, next_to = at[edges], np.zeros((len(some), len(some)))
        pairs = pairs[(pairs >= 0).all(axis=1)]
        next_to[pairs[:, 0], pairs[:, 1]] = next_to[pairs[:, 1], pairs[:, 0]] = 1
        bend = (next_to / np.maximum(next_to.sum(axis=1), 1)[:, None] - np.eye(len(some)))[near[some]]
        mine = piece[some]
        out[some[mine]] = np.linalg.lstsq(bend[:, mine], -bend[:, ~mine] @ points[some[~mine]], rcond=None)[0]
    return out


def faired(points, edges, much, wave):
    """The places (n x 3) as one sheet that bends little, while each is held to where it is: waves shorter than `wave` go, longer ones stay. `much` (n, 0..1):
    how free each is."""
    inside = much > 0.02
    if not inside.any():
        return points
    near = grown(inside, edges, 1)
    some = np.flatnonzero(grown(near, edges, 1))
    at = np.full(len(points), -1)
    at[some] = np.arange(len(some))
    pairs, next_to = at[edges], np.zeros((len(some), len(some)))
    pairs = pairs[(pairs >= 0).all(axis=1)]
    next_to[pairs[:, 0], pairs[:, 1]] = next_to[pairs[:, 1], pairs[:, 0]] = 1
    bend = (next_to / np.maximum(next_to.sum(axis=1), 1)[:, None] - np.eye(len(some)))[near[some]]
    mine, long = inside[some], np.linalg.norm(points[some][pairs[:, 0]] - points[some][pairs[:, 1]], axis=1).mean()
    # A wave of that length bends by so much from place to place: there the spring pulls as hard as the sheet.
    hold = ((np.pi * long / wave) ** 2 / much[some][mine]) ** 2
    out, sheet = points.copy(), bend[:, mine]
    out[some[mine]] = np.linalg.solve(sheet.T @ sheet + np.diag(hold), hold[:, None] * points[some[mine]] - sheet.T @ (bend[:, ~mine] @ points[some[~mine]]))
    return out


def knots(points, edges, short):
    """The places (bool, n) in a knot of tiny triangles, with edges under `short` in the mean, and two rings round it. The mesh has one at each nipple and
    at the navel."""
    long, count = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1), np.bincount(edges.ravel(), minlength=len(points))
    mean = np.bincount(edges.ravel(), np.repeat(long, 2), len(points)) / np.maximum(count, 1)
    return grown((mean < short) & (count > 0), edges, 2)


def creased(points, faces):
    """The places (bool, n) of triangles that are thin or turned back on a neighbour."""
    corners = points[faces]
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    ways = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.maximum(np.linalg.norm(ways, axis=1), 1e-15)
    bad = sides.max(axis=1) ** 2 / area > OUTLINE_THIN
    pairs = np.sort(np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]]), axis=1)
    order = np.lexsort(pairs.T)
    face, pairs = np.tile(np.arange(len(faces)), 3)[order], pairs[order]
    same = np.flatnonzero((pairs[1:] == pairs[:-1]).all(axis=1))
    one, other = face[same], face[same + 1]
    back = (ways[one] * ways[other]).sum(axis=1) / (area[one] * area[other]) < OUTLINE_BACK
    bad[one[back]] = bad[other[back]] = True
    found = np.zeros(len(points), bool)
    found[faces[bad]] = True
    return found


def covered(points, faces, some, far):
    """Which of `some` (numbers of places) lie under other skin: a line straight out of the place meets a triangle within `far`."""
    corners = points[faces]
    ways = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(ways[:, axis], 3), len(points)) for axis in range(3)], axis=1)[some]
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-15)[:, None]
    low, high, found = corners.min(axis=1), corners.max(axis=1), np.zeros(len(some), bool)
    for k, (start, way) in enumerate(zip(points[some] + 0.007 * far * out, out)):
        end = start + far * way
        near = corners[((high >= np.minimum(start, end)) & (low <= np.maximum(start, end))).all(axis=1)]
        one, two = near[:, 1] - near[:, 0], near[:, 2] - near[:, 0]
        cross, off = np.cross(way, two), start - near[:, 0]
        size = (one * cross).sum(axis=1)
        size = np.where(np.abs(size) < 1e-15, np.inf, size)
        turn = np.cross(off, one)
        first, second, deep = (off * cross).sum(axis=1) / size, turn @ way / size, (two * turn).sum(axis=1) / size
        found[k] = ((first >= 0) & (second >= 0) & (first + second <= 1) & (deep > 0.01 * far) & (deep < far)).any()
    return found


def unfolded(points, faces, edges, zone, free, far):
    """A skin without the folds in a `zone` of it (bool, n): what lies under other skin there or is creased is set anew with what is next to it, as far as it is `free`,
    between the skin round it. What lies in a fold says nothing of where the skin belongs: evened out it stays a fold."""
    some, near, bad, out = np.flatnonzero(zone), faces[zone[faces].any(axis=1)], np.zeros(len(points), bool), points
    for _ in range(RIDGE_ROUNDS):
        now = creased(out, faces) & zone
        now[some[covered(out, near, some, far)]] = True
        if not now.any():
            break
        bad |= now
        out = set_anew(points, edges, grown(bad, edges, 2) & free)
    return out


def skin_laid(form, points, faces, edges, border, arms, head):
    """A skin (places n x 3) set on the outlines of a build and spread evenly over them. `border`: which places lie on an open edge, `arms`, `head`:
    how much each follows an arm and the head."""
    import parle_style

    unit, left = form.unit, points[:, 0] > form.hip[0]

    def ridge(places):
        """The places without the folds on the shoulders."""
        zone = (head < RIDGE_HEAD) & (arms < RIDGE_ARM) & (form.level(places[:, 2]) > RIDGE_FROM) & (places[:, 2] < form.joints["Head"][2] + RIDGE_OVER * unit)
        return unfolded(places, faces, edges, zone, ~border & (head < 0.8) & (arms < 0.9), RIDGE_FAR * unit)

    # Before: two sheets one over the other would both be laid on the outline, and stay two.
    points = ridge(points)
    new = points.copy()
    # The skin between the arm and the side is the roof of the armpit: it comes to the level of that, and what is over and under it goes along.
    pairs = arms[edges]
    over = edges[(pairs.min(axis=1) < 0.5) & (pairs.max(axis=1) >= 0.5)]
    pit = form.hip[2] + form.armpit * form.high
    if len(over):
        was, ends = np.percentile(points[over].mean(axis=1)[:, 2], 4), (form.hip[2], form.neck[2])
        new[:, 2] += (np.interp(points[:, 2], (ends[0] - 9, ends[0], np.clip(was, ends[0] + unit, ends[1] - unit), ends[1], ends[1] + 9),
                                (ends[0] - 9, ends[0], pit, ends[1], ends[1] + 9)) - points[:, 2]) * (1 - head)
    kept, drawn, roof = form.kept(new, arms, left, head), new.copy(), smooth(1 - np.abs(arms - 0.5) / 0.3)
    sure, loose = (1 - smooth((head - OUTLINE_HEAD[0]) / np.ptp(OUTLINE_HEAD))) * (1 - kept), np.where(border, 0, 1 - kept)

    # Only what is not drawn already is asked about: hands, legs and head are two thirds of a body.
    asked = np.flatnonzero(sure > 0)

    def on(places):
        far, way = form.off(places[asked], arms[asked], left[asked])
        places = places.copy()
        places[asked] -= (sure[asked] * np.clip(far, -OUTLINE_FAR * unit, OUTLINE_FAR * unit))[:, None] * way
        return places

    for turn in range(OUTLINE_ROUNDS):
        new = parle_style.relaxed(new, edges, loose, 1)
        new[:, 2] += 0.7 * roof * np.maximum(pit - new[:, 2], 0)
        for _ in range(2 if turn < OUTLINE_ROUNDS - 1 else 4):
            new = on(new)
        new += (kept ** 2)[:, None] * (drawn - new)
    # What lay in the fold under the arm lies there in any order still, and the skin between neck and jaw and behind, between neck and skull, has
    # come from two sides: these three are set anew between what lies round them.
    trunk, trunk_way, arm, arm_way = form.both(new, left)
    fold = (np.abs(trunk) < 5 * unit) & (np.abs(arm) < 5 * unit) & ((trunk_way * arm_way).sum(axis=1) < 0.5) & (np.abs(form.level(new[:, 2]) - form.armpit) < 0.07)
    fold = grown(fold & (form.along(new, left) < 0.6) & (head < 0.3) & (np.abs(arms - 0.5) < 0.35), edges, 2)
    behind = np.abs(np.arctan2(new[:, 0] - form.hip[0], form.neck[1] - new[:, 1])) > np.radians(112)
    jaw = (head > 0.4) & (head < 0.78) & ~behind
    back = behind & (new[:, 1] > form.joints["Head"][1]) & (head > 0.4)
    nape = grown(back & (head < 0.9) & (form.level(new[:, 2]) > 1.05), edges, 2) & back
    for _ in range(5):
        out = set_anew(new, edges, (fold | jaw | nape) & ~border)
        bad = creased(out, faces[fold[faces].any(axis=1)]) & ~fold
        if not bad.any():
            break
        fold |= bad
    # After: at the edge between chest and back the places of the one have come to lie beyond those of the other. What is set anew there goes back on the outline; but where that of the arm
    # meets that of the trunk, or the neck the head, a few places fold again by it, and those stay as they are set anew.
    sole = (arms < 0.02) & (head < OUTLINE_HEAD[1])
    for some in (np.ones(len(out), bool), sole):
        new = ridge(out)
        out = np.where(((new != out).any(axis=1) & some)[:, None], on(on(new)), new)
    return out


def cloth_laid(form, points, arms, head, tight):
    """Clothes (n x 3) over the outlines of a build: nothing of them in it, and where they lie `tight` the folds of the old body go."""
    unit, left, new = form.unit, points[:, 0] > form.hip[0], points.copy()
    free = 1 - form.kept(points, arms, left, head)
    room, loose = OUTLINE_ROOM * unit, OUTLINE_LOOSE * unit
    for turn in range(3):
        far, way = form.off(new, arms, left)
        more = np.maximum(far - room, 0)
        # Of what stands off the most stays, of a small fold hardly any, and an outer layer stays the outer one.
        gets = room + (more ** 2 / (more + loose) if tight and not turn else more)
        new -= (free * np.clip(far - gets, -OUTLINE_FAR * unit, OUTLINE_FAR * unit))[:, None] * way
    return new


# ---- somebody drawn to the shape of a build

# The line of the shoulders as one sees it from the front, for who has it measured ("shoulder line": at so far from the middle how high the uppermost skin is over the joints of the hips).
# Trunk and arm are drawn each by outlines of its own, and between them, where the muscle beside the neck goes over into the cap of the shoulder, the line came out hollow. How far under
# the line the skin goes along with it, over which way it begins and ends (all in thousandths of the stature), how far it goes at the most, and how often it is looked at.
LINE_UNDER, LINE_ENDS, LINE_MOST, LINE_PASSES = 55, 8, 14, 3


def on_line(points, faces, head, middle, base, unit, wanted):
    """The skin (n x 3) with the line of its shoulders where it is `wanted` ((how far from the middle, how high over `base`) in thousandths, from the neck outwards). `head`: how much each
    point follows the head, which is no part of that line; `middle`: where the middle of the body is; `unit` a thousandth of the stature."""
    apart, high = np.array(wanted, float).T
    points = points.copy()
    faces = faces[(head[faces] < 0.5).all(axis=1)]
    for _ in range(LINE_PASSES):
        for side in (1, -1):
            out, up = side * (points[:, 0] - middle) / unit, (points[:, 2] - base) / unit
            tops = np.full(len(apart), np.nan)
            near = faces[(up[faces] > high.min() - 60).any(axis=1)]
            for number, spot in enumerate(apart):
                some = near[(out[near].min(axis=1) < spot) & (out[near].max(axis=1) >= spot)]
                for one, two in ((0, 1), (1, 2), (2, 0)):
                    start, end = some[:, one], some[:, two]
                    cut = (out[start] < spot) != (out[end] < spot)
                    share = (spot - out[start[cut]]) / (out[end[cut]] - out[start[cut]])
                    if cut.any():
                        tops[number] = np.nanmax([tops[number], (up[start[cut]] + share * (up[end[cut]] - up[start[cut]])).max()])
            known = ~np.isnan(tops)
            if known.sum() < 2:
                continue
            spots, off, own = apart[known], np.clip(high - tops, -LINE_MOST, LINE_MOST)[known], tops[known]
            ends = smooth((out - spots[0] + LINE_ENDS) / LINE_ENDS) * smooth((spots[-1] + LINE_ENDS - out) / LINE_ENDS)
            deep = np.interp(out, spots, own) - up
            points[:, 2] += unit * np.interp(out, spots, off) * ends * smooth(1 - np.maximum(deep, 0) / LINE_UNDER) * np.clip(1 - head / 0.5, 0, 1)
    return points


def shaped(pieces, table, joints, floor, unit, girth=None, legs=None):
    """Draws the pieces of somebody who stands (the first one is the skin) to the measures of a build. Each has `points`, `faces`, `follows` ({part:
    n}), `kind` ("skin", "cloth", "bottom", "skirt", "worn", or "" for what goes with its bone alone) and the skin `place`, `edges` and `border` as well.
    `legs`: the measures of the legs of who has them, and which way they look in this pose (`toon_barelegs`). Gives the new points of each and where the joints go."""
    import parle_style

    where = [number for number, piece in enumerate(pieces) if piece.kind in ("skin", "cloth", "bottom", "skirt")]
    solid = [pieces[number] for number in where]
    start = np.cumsum([0] + [len(piece.points) for piece in solid])
    faces = [piece.faces + first for piece, first in zip(solid, start)]
    goes = {part: np.concatenate([piece.follows[part] for piece in solid]) for part in solid[0].follows}
    skin, places, drawn = pieces[0], joints, [piece.points for piece in pieces]
    # A level that follows arm and trunk by halves is not as wide after one pass as it was told to be: the second one sees to the rest.
    for _ in range(SHAPE_PASSES):
        stood = Stood(np.concatenate([drawn[number] for number in where]), places, goes, floor, 1000 * unit)
        # A skirt is no measure of the legs in it.
        own, bare = stood.read(np.concatenate([part for piece, part in zip(solid, faces) if piece.kind != "skirt"])), stood.read(faces[0])
        if any(piece.kind == "skirt" for piece in solid):
            own["trunk"] = stood.read(np.concatenate(faces))["trunk"]
        shows = bare["leg"] is not None and own["leg"] is not None and shows_skin(own["leg"], bare["leg"])[SHAPE_LEG > 0.95].mean() > 0.5
        rule = table, own, bare, skull_of(drawn[0], skin.faces, skin.follows["Head"], places["Head"]), girth
        (move, places), bareskin = shape_drawn(stood, *rule), shape_drawn(stood, *rule, stood.read(faces[0], whole=True))[0]
        drawn = [bareskin(points, piece.follows) if piece.kind in ("skin", "worn") else move(points, piece.follows, np.full(len(points), shows and piece.kind == "bottom"), piece.kind == "skirt")
                 for piece, points in zip(pieces, drawn)]
    form, arms = Form(table, places, unit, girth), lambda piece: piece.follows["LeftArm"] + piece.follows["RightArm"]
    count = np.bincount(skin.place)
    mean = lambda values: np.stack([np.bincount(skin.place, column) / count for column in np.atleast_2d(np.asarray(values, float).T)], axis=1)
    border, limb = mean(skin.border)[:, 0] > 0, mean(arms(skin))[:, 0]
    laid = skin_laid(form, mean(drawn[0]), skin.place[skin.faces], skin.edges, border, limb, mean(skin.follows["Head"])[:, 0])
    # Width and depth widen a level as a whole: where there is a fold under the seat it is filled, and beside it, where there was none, that stood out as a ledge.
    level, (low, full, still, top) = form.level(laid[:, 2]), HIPS_LEVELS
    free = smooth((level - low) / (full - low)) * smooth((top - level) / (top - still)) * smooth((np.abs(laid[:, 0] - form.hip[0]) / unit - HIPS_BESIDE[0]) / np.ptp(HIPS_BESIDE))
    laid = faired(laid, skin.edges, np.where(border | (limb > 0.1), 0, free), HIPS_WAVE * unit)[skin.place]
    if "shoulder line" in table:
        hips = (places["LeftUpLeg"] + places["RightUpLeg"]) / 2
        laid = on_line(laid, skin.faces, skin.follows["Head"], hips[0], hips[2], unit, table["shoulder line"])
    if legs:
        legs = toon_barelegs.Legs(mean(laid), skin.place[skin.faces], skin.edges, {side + "UpLeg": mean(skin.follows[side + "UpLeg"])[:, 0] for side in SIDES}, places, floor, unit, *legs)
        laid, places = legs.points[skin.place], legs.joints
    follow = parle_style.follow_field(drawn[0], laid)
    out = [laid]
    for piece, stood, points in zip(pieces[1:], drawn[1:], drawn[1:]):
        # What lies on the skin goes along with it, and clothes, under which the skin may be torn, are laid over the outlines after that.
        if piece.kind in ("cloth", "bottom", "worn"):
            points = follow(points)
        if piece.kind in ("cloth", "bottom"):
            points = cloth_laid(form, points, arms(piece), piece.follows["Head"], piece.kind == "cloth")
            points = legs.goes(stood, points) if legs else points
        out.append(points)
    return out, places


def to_shape(scene, table, girth=None):
    """Draws a character to the measures of a build (`shape_of`), standing in `idle`, and takes that back to the rest: every mesh, and the joints.
    A clip that slides the hips slides them by as much more as they are higher. Gives by how much farther than their legs the ankles stand apart, as a share of the
    way between the hips: a foot drawn by its own measures has its joint farther ahead in it, and stands a little outwards."""
    pose = idle_pose(scene)
    names = [bone.name for bone in scene.rig.data.bones]
    above = {bone.name: bone.parent.name if bone.parent else None for bone in scene.rig.data.bones}
    rest, turns, joints = both_alike(scene.joints(), pose[1], pose[0], above)
    turns, joints = legs_set(turns, joints, above, (table["joints"]["Foot"][0] - table["joints"]["UpLeg"][0]) / (table["joints"]["UpLeg"][2] - table["joints"]["Foot"][2]))
    turn, still, there = (np.stack([some[name] for name in names]) for some in (turns, rest, joints))
    levels, meshes = Levels(rest, scene.marks().stature), [obj for obj in scene.meshes if len(obj.data.vertices)]
    meshes.sort(key=lambda obj: obj != scene.body)
    pull, pieces = [], []
    for obj in meshes:
        some, points, faces = pulls(obj, names), scene.points(obj), scene.triangles(obj)[0]
        pull.append(some / np.maximum(some.sum(axis=1, keepdims=True), 1e-9))
        clothes = obj in scene.garments and not obj.name.startswith("Acc_")
        kind = "skin" if obj == scene.body else "skirt" if clothes and is_skirt(points, faces, levels) else "bottom" if clothes and "Bottom" in obj.name else "cloth" if clothes else (
            "worn" if obj in scene.garments + scene.worn else "")
        pieces.append(SimpleNamespace(points=np.einsum("nk,kij,nj->ni", pull[-1], turn, points) + pull[-1] @ (there - np.einsum("kij,kj->ki", turn, still)), faces=faces, kind=kind,
                                      follows={part: scene.share(obj, part) for part in ("LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg", "Head")}))
    pieces[0].place, pieces[0].edges, pieces[0].border = scene.places(scene.body), scene.edges(scene.body), scene.border(scene.body)
    floor = min(piece.points[:, 2].min() for piece in pieces if piece.kind and piece.kind != "worn")
    unit = (pieces[0].points[:, 2].max() - floor) / 1000
    legs = toon_barelegs.measures_of(getattr(scene, "person", scene.name))
    if legs:
        # The heights of the table are those over bare soles, and in whatever shoe these stand a little over the floor.
        table = {**table, "joints": {**table["joints"], "floor": np.subtract(table["joints"]["floor"], (0, 0, legs.get("stands", toon_barelegs.STANDS)))}}
    drawn, places = shaped(pieces, table, joints, floor, unit, girth, legs and (legs, toon_barelegs.fronts_of(turns)))
    hips, ankles = (places["Left" + part] - places["Right" + part] for part in ("UpLeg", "Foot"))
    # A knot follows the bones by shares of its own, and was a dimple on the chest in any pose but this one: it gets those of the skin round it.
    skin, count = pieces[0], np.bincount(pieces[0].place)
    mean = lambda values: np.stack([np.bincount(skin.place, column) / count for column in values.T], axis=1)
    where = mean(drawn[0])
    trunk = (mean(np.stack([skin.follows["LeftArm"] + skin.follows["RightArm"], skin.follows["Head"]], axis=1)).max(axis=1) < 0.3) & (where[:, 2] > places["LeftUpLeg"][2]) & (where[:, 2] < places["Neck"][2])
    knot = (knots(where, skin.edges, OUTLINE_KNOT * unit) & trunk)[skin.place]
    if knot.any():
        shares = four_most(np.clip(set_anew(mean(pull[0]), skin.edges, np.bincount(skin.place, knot) > 0)[skin.place][knot], 0, None))
        shares /= shares.sum(axis=1, keepdims=True)
        pulls_laid(scene.body, names, np.flatnonzero(knot), pull[0][knot], shares)
        pull[0][knot] = shares
    # The clips give each bone its heading and the hips their place: from that the rest follows, from the hips out.
    high = (places["Hips"][2] - floor) / (joints["Hips"][2] - floor)
    now = {}
    for name, up in above.items():
        if name == "Hips" or up is None:
            now[name] = rest[name] + (places[name] - joints[name]) - ((high - 1) * (joints[name] - rest[name]) if name == "Hips" else 0)
        else:
            now[name] = now[up] + np.linalg.solve(turns[up], places[name] - places[up])
    scene.scale_slide("Hips", high)
    for obj, points, some in zip(meshes, drawn, pull):
        scene.move(obj, carried_back(points, some, turn, np.stack([now[name] for name in names]), np.stack([places[name] for name in names])) - scene.points(obj))
    scene.move_joints(now)
    scene.rest()
    scene.say(f"figure drawn by the table of its build (toon_shape.py): hips {(joints['LeftUpLeg'][2] - floor) / unit:.0f} -> {(places['LeftUpLeg'][2] - floor) / unit:.0f} thousandths high, shoulders",
              f"{np.linalg.norm(joints['LeftArm'] - joints['RightArm']) / unit:.0f} -> {np.linalg.norm(places['LeftArm'] - places['RightArm']) / unit:.0f} apart,",
              f"the skin moved {1000 * np.linalg.norm(drawn[0] - pieces[0].points, axis=1).max():.0f} mm at the most", "legs and feet by their own measures" if legs else "")
    return ankles[0] / hips[0] - table["joints"]["Foot"][0] / table["joints"]["UpLeg"][0] if legs else 0.0


# ---- the chest of a man without a shirt

# It comes on to a plain barrel: at each level an ellipse about the line from the spine to the neck, as deep as the breastbone and as wide as the
# trunk, which is what the ribs under the breasts of the cast are. These stand 20 to 40 mm in front of it, with a sharp edge under each. On the
# barrel each half gets a low swell: how high it is, how far to the side its middle and how wide it is (thousandths of the stature), and between
# which levels of the trunk (its lower end, its middle, its upper end: the lower side is the steeper one).
CHEST_SWELL = 7, 50, 48, (0.54, 0.66, 0.84)
# In how many rounds the fold under a breast is spread before it is laid on the barrel for good, and how much; and how far at the most a place
# comes forward to it (thousandths).
CHEST_EVEN, CHEST_FORTH = (16, 0.8), 8
# Between which levels of the trunk (from none to all of it, and from all to none), up to which one the arms leave its width to be read, and how
# far to the side, of half that width (from all of it to none).
CHEST_LEVELS, CHEST_READ, CHEST_SIDE = (0.34, 0.44, 0.76, 0.88), 0.72, (0.80, 0.94)


def flat_chest(points, levels, arms, evened):
    """The points (n x 3) with the chest on the barrel, how much each was evened out for it (n, 0..1), and by how much the farthest stood in
    front of it. `arms`: how much each follows an arm, `evened(points, weight)`: the points evened out along the mesh by that weight."""
    unit, (low, high) = levels.stature / 1000, (levels.joints[name] for name in ("Spine1", "Neck"))
    first, whole, last, none = CHEST_LEVELS

    def seen(some):
        """Of places their level, how far to the side they are, and how far in front of the line from the spine to the neck (thousandths)."""
        line = np.interp(some[:, 2], (low[2], high[2]), (low[1], high[1]))
        return levels.trunk(some[:, 2]), np.abs(some[:, 0] - levels.middle) / unit, (line - some[:, 1]) / unit

    level, side, ahead = seen(points)
    front, free = smooth((ahead + 8) / 30), 1 - smooth(arms / 0.5)
    rows = np.arange(first, CHEST_READ + 0.01, 0.04)
    wide = [side[(np.abs(level - row) < 0.03) & (arms < 0.25)] for row in rows]
    bone = (level > first) & (level < none) & (front * free > 0.5) & (side < 7)
    if bone.sum() < 12 or min(map(len, wide)) < 4:
        return points, np.zeros(len(points)), 0.0
    # Plain curves by level: the breasts pull the breastbone into waves.
    half, deep = np.polynomial.Polynomial.fit(rows, [one.max() for one in wide], 2), np.polynomial.Polynomial.fit(level[bone], ahead[bone], 3)
    beside = lambda level, side: side / half(np.minimum(level, CHEST_READ))
    at = free * smooth((level - first) / (whole - first)) * smooth((none - level) / (none - last))
    weight = at * front * smooth((CHEST_SIDE[1] - beside(level, side)) / (CHEST_SIDE[1] - CHEST_SIDE[0]))
    height, aside, broad, (under, middle, over) = CHEST_SWELL
    mine = np.flatnonzero(weight > 0)

    def laid(some):
        """The places on the barrel and its two swells, and how far each stood in front of it."""
        up, out, now = seen(some[mine])
        off = np.hypot((out - aside) / broad, (up - middle) / np.where(up < middle, middle - under, over - middle))
        far = now - deep(up) * np.sqrt(np.clip(1 - beside(up, out) ** 2, 0, None)) - height * bump(off)
        new = some.copy()
        # Over the upper edge the chest goes back to the neck, and nothing comes forward there.
        new[mine, 1] += weight[mine] * np.maximum(far, np.where(up > last, 0, -CHEST_FORTH)) * unit
        return new, (weight[mine] * far).max() * unit

    # A breast hangs over its own edge, so what is laid down goes down, up and down again there: that is spread, then laid down once more. The
    # edge goes on round the flank to the arm.
    even = np.maximum(weight, at * smooth((ahead + 40) / 30))
    flat, far = laid(points)
    return laid(evened(flat, even))[0], even, far


# Where a bone meets the next one (the foot of the neck, the shoulders) a point of the cast may follow it by a tenth and the one beside it by a
# half: a rule that goes by these shares takes the two different ways, and leaves folds of two or three faces. The way the skin has gone is
# evened out there: from what share on, in how many rounds, and how much.
MEET, MEET_ROUNDS, MEET_MUCH = 0.25, 6, 0.6
# The same jumps folded the skin again in every pose, beside the windpipe when the head turns and round the armpits when an arm goes up: so
# these shares are evened out as well, in how many rounds and how much.
PULLS_ROUNDS, PULLS_MUCH = 16, 0.8
# How far from the skin (metres) what is worn on it still takes all of that change, and from where on none.
PULLS_NEAR, PULLS_FAR = 0.025, 0.06


def meeting(shares, smoothed):
    """Where on a skin a bone meets the next (n, 0..1). `shares`: how much each point follows each of these bones, `smoothed(values, weight,
    rounds)`: values (n x k) evened out along the mesh by that weight."""
    everywhere, weight = np.full(len(shares[0]), 0.8), np.zeros(len(shares[0]))
    for share in shares:
        soft = smoothed(share[:, None], everywhere, 6)[:, 0]
        weight = np.maximum(weight, np.clip(np.minimum(soft, 1 - soft) / MEET, 0, 1))
    return smoothed(weight[:, None], everywhere, 2)[:, 0]


def step_evened(step, shares, smoothed):
    """The way each point of a skin has gone (n x 3), evened out where one of the bones that took it along meets the next (`meeting`)."""
    return smoothed(step, MEET_MUCH * meeting(shares, smoothed), MEET_ROUNDS)


def uncrumpled(scene, before):
    """Takes out of the skin the small folds that the change of proportions and figure left in it, since its points were at `before`; what is
    worn on it (a necklace) goes along."""
    import parle_polish
    import parle_style

    body, points = scene.body, scene.points(scene.body)
    step = points - before
    shares = [scene.share(body, "Head"), *(parle_polish.arm_share(body, side) for side in SIDES)]
    evened = step_evened(step, shares, lambda values, weight, rounds: scene.smoothed(body, values, weight, rounds, keep_volume=False)) - step
    follow = parle_style.follow_field(points, points + evened)
    for obj in scene.worn:
        worn = scene.points(obj)
        if len(worn):
            scene.move(obj, follow(worn) - worn)
    scene.move(body, evened)
    far = np.linalg.norm(evened, axis=1)
    scene.say(f"the way of the skin evened out at the neck and the shoulders: {(far > 0.001).sum()} points by more than 1 mm, {1000 * far.max():.0f} mm at the most")


def on_the_face(places, corners):
    """The shares (n x 3) by which places (n x 3) on faces are the mean of their three `corners` (n x 3 x 3)."""
    ways = corners - places[:, None]
    parts = np.linalg.norm(np.cross(ways[:, (1, 2, 0)], ways[:, (2, 0, 1)]), axis=2)
    return parts / np.maximum(parts.sum(axis=1, keepdims=True), 1e-15)


def soft_pulls(scene):
    """Evens out how much the skin follows the bones where one meets the next, at the neck and the shoulders. What is worn there (a collar, a
    strap, a necklace) has its shares from the skin it lies on, and takes the change of that: else the skin came through it in a pose."""
    from mathutils.bvhtree import BVHTree
    import parle_polish

    body = scene.body
    bones = [bone.name for bone in scene.rig.data.bones if not any(part in bone.name for part in ("Hand", "Leg", "Foot", "Toe"))]
    shares = [scene.share(body, "Head"), scene.share(body, "Neck"), *(parle_polish.arm_share(body, side) for side in SIDES)]
    weight = meeting(shares, lambda values, much, rounds: scene.smoothed(body, values, much, rounds, keep_volume=False))
    had = pulls(body, bones)
    pulls_evened(scene, body, bones, PULLS_MUCH * weight, PULLS_ROUNDS)
    change, points, faces = pulls(body, bones) - had, scene.points(body), scene.triangles(body)[0]
    skin = BVHTree.FromPolygons(points.tolist(), faces.tolist())
    for obj in scene.garments + scene.worn:
        places = scene.points(obj)
        if not len(places):
            continue
        spots, _, face, far = zip(*(skin.find_nearest(place) for place in places.tolist()))
        corners = faces[list(face)]
        gets = (change[corners] * on_the_face(np.array([list(spot) for spot in spots]), points[corners])[:, :, None]).sum(axis=1)
        gets *= smooth((PULLS_FAR - np.array(far)) / (PULLS_FAR - PULLS_NEAR))[:, None]
        mine = np.flatnonzero(np.abs(gets).max(axis=1) > 1e-3)
        if len(mine):
            before = pulls(obj, bones)[mine]
            now = np.clip(before + gets[mine], 0, None)
            pulls_laid(obj, bones, mine, before, four_most(now * before.sum(axis=1, keepdims=True) / np.maximum(now.sum(axis=1, keepdims=True), 1e-9)))
    most = np.abs(change).max(axis=1)
    scene.say(f"how much the skin follows the bones evened out at the neck and the shoulders: {(most > 0.05).sum()} points by more than 0.05, {most.max():.2f} at the most")


def bare_chest(scene, stature):
    """The chest of a man without a shirt drawn flatter (`flat_chest`), and what hangs in front of it with it. Over the edge that is gone the skin
    went from the pull of one bone to that of another at once, which made a fold there again in every pose: that is evened out as well."""
    import parle_polish
    import parle_style

    if scene.sex != "male":
        return
    points, levels = scene.points(scene.body), Levels(scene.joints(), stature)
    arms = sum(parle_polish.arm_share(scene.body, side) for side in SIDES)
    faces = scene.triangles(scene.body)[0]
    middle = points[faces].mean(axis=1)
    # Under a shirt the cast has no skin, or scraps of it.
    if (faces[(levels.trunk(middle[:, 2]) > 0.5) & (levels.trunk(middle[:, 2]) < 0.75) & (arms[faces].max(axis=1) < 0.3)]).shape[0] < 200:
        return
    rounds, much = CHEST_EVEN
    new, even, ahead = flat_chest(points, levels, arms, lambda some, weight: scene.smoothed(scene.body, some, much * weight, rounds, keep_volume=False))
    pulls_evened(scene, scene.body, [group.name for group in scene.body.vertex_groups if group.name in scene.rig.data.bones], much * even, rounds)
    follow = parle_style.follow_field(points, new)
    for obj in scene.garments + scene.worn:
        before = scene.points(obj)
        if len(before):
            scene.move(obj, follow(before) - before)
    scene.move(scene.body, new - points)
    scene.rest()
    scene.say(f"the bare chest stood {1000 * ahead:.0f} mm in front of a plain barrel: laid on it, moved at the most {1000 * np.linalg.norm(new - points, axis=1).max():.0f} mm")


# ---- a last evening out by hand

EVEN_ROUNDS = 40


def even_weight(points, at, places):
    """How much each point of the skin is evened out (0..1), by `places` (the "even" of a table): never an eye, nor the lips and the wings
    of the nose. Under the mouth, down on the chin, that guard lets go."""
    local = frame(at)[0](points)
    share = np.zeros(len(local))
    for _, middle, reach, much, near in places:
        for side in (1.0, -1.0):
            share = np.maximum(share, much * (1 - lids(local, near)) * bump(np.linalg.norm((local - np.array(middle) * (side, 1, 1)) / np.array(reach), axis=1)))
    beside = smooth((np.abs(local[:, 0]) - 0.10 - 0.14 * smooth((-0.24 - local[:, 2]) / 0.16)) / 0.2)
    return share * np.maximum(beside, smooth((-1.12 - local[:, 2]) / 0.12))


# ---- the ears

# The ears on the map of the skin, where they are at the same places for all the cast: the middle of each (u, v) and how far one reaches. From
# EAR_ENDS of that on it is the head, which is read out to EAR_HEAD of it.
EARS, EAR_REACH, EAR_ENDS, EAR_HEAD = ((0.8468, 0.6244), (0.8468, 0.3420)), 0.021, 2.0, 4.0
# How far an ear stands out of the side of the head at each height, from the lobe (0) to its top (1), as a share of the most it does: from the
# front a round wedge. The cast has a plate that stands 10 to 20 mm off the cheek all the way down and ends there in a square corner.
EAR_WEDGE = ((0.0, 0.10), (0.06, 0.20), (0.14, 0.28), (0.30, 0.45), (0.50, 0.69), (0.70, 0.92), (0.82, 1.0), (0.92, 0.95), (1.0, 0.72))
# How many times as far as it did it stands out at the most, and between what limits (eye distances).
EAR_OUT, EAR_LIMITS = 1.05, (0.19, 0.225)
# From which height on its top is pressed together, and to how much of that: seen from the front it ends in a point.
EAR_TOP = 0.84, 0.70
# How much stronger its folds become over its middle, at most so many times where it comes to lie flatter; between which heights they come to
# that, those on the lobe staying; in how many rounds the ear without them is found; and how much, in how many rounds, its rim is evened out.
EAR_FOLDS, EAR_FOLDS_MOST, EAR_FOLDS_FROM, EAR_ROUNDS, EAR_RIM = 1.35, 2.0, (0.28, 0.55), 17, (0.6, 4)
# In how many rounds its outline from the front is fitted to the wedge.
EAR_FITS = 4


def laid_over(at, heights):
    """A thin plate bent over scattered places `at` (n x 2) to their `heights` (n): the function that gives it at others (m x 2)."""
    def bend(some):
        square = ((some[:, None] - at[None]) ** 2).sum(axis=2)
        return square * np.log(np.maximum(square, 1e-12))

    count, level = len(at), np.column_stack([np.ones(len(at)), at])
    system = np.zeros((count + 3, count + 3))
    # It need not go through each of them: a head is not that smooth.
    system[:count, :count], system[:count, count:], system[count:, :count] = bend(at) + 0.01 * np.eye(count), level, level.T
    found = np.linalg.solve(system, np.concatenate([heights, np.zeros(3)]))
    return lambda some: bend(some) @ found[:count] + np.column_stack([np.ones(len(some)), some]) @ found[count:]


def crossed(values, height, edges, levels):
    """The values (n) of points at the places where their `edges` cross each of the `levels` (edges x levels), nan where one does not."""
    first, second = height[edges].T[:, :, None]
    part = (levels - first) / np.where(first == second, 1, second - first)
    return np.where((np.minimum(first, second) <= levels) & (levels <= np.maximum(first, second)), values[edges[:, :1]] * (1 - part) + values[edges[:, 1:]] * part, np.nan)


def drawn_ear(ear, far, edges, head):
    """The points of an ear (n x 3: how far each stands out of the side of the head, how far back it is, how high) once it is a wedge, all of it
    in eye distances. `far`: how far each is from the middle of the ear on the map (about 1 at the rim), `edges` (m x 2), `head`: how far out
    the side of the head is under places (back and up).

    Every place goes in or out by one share for its height, so what lay over another still does and no face turns over. That would press the
    folds flat with the ear, so they are taken off it first and laid on again stronger."""
    import parle_style

    ear = np.array(ear, float)
    # From the lowest to the highest place that stands off the head.
    off, rim = (far < 1.6) & (ear[:, 0] > 0.05), edges[(far[edges] < 1.6).all(axis=1)]
    low, tall = ear[off, 2].min(), np.ptp(ear[off, 2])
    height = (ear[:, 2] - low) / tall
    levels, wedge = np.linspace(0.005, 0.995, 50), spline(*zip(*EAR_WEDGE))
    most = float(np.clip(EAR_OUT * ear[off, 0].max(), *EAR_LIMITS))
    sheet = parle_style.relaxed(ear[:, :1], edges, smooth((1.45 - far) / 0.35), EAR_ROUNDS)[:, 0]
    much = np.minimum(EAR_FOLDS / wedge(height), EAR_FOLDS_MOST) - 1
    start, whole = EAR_FOLDS_FROM
    ear[:, 0] += much * smooth((height - start) / (whole - start)) * smooth((1.35 - far) / 0.4) * (ear[:, 0] - sheet)
    # The skin of the head over it stays.
    top, kept = EAR_TOP
    ear[:, 2] -= (1 - kept) * tall * np.maximum(height - top, 0) * smooth((1.8 - far) / 0.5)
    weight, rounds = EAR_RIM
    ear = parle_style.relaxed(ear, edges, weight * smooth((far - 0.45) / 0.25) * smooth((1.6 - far) / 0.3), rounds)
    low, tall = ear[off, 2].min(), np.ptp(ear[off, 2])
    height = (ear[:, 2] - low) / tall
    # The outline from the front is counted over the head under the line of the rim: behind a cheek the head falls away, and a fold further
    # forward would show past the rim.
    rows = np.arange(len(levels))
    furthest = np.nanargmax(crossed(ear[:, 0], height, rim, levels), axis=0)
    line = np.polyfit(levels, crossed(ear[:, 1], height, rim, levels)[furthest, rows], 1)
    over = crossed(head(ear[:, 1:]), height, rim, levels) - head(np.column_stack([np.polyval(line, levels), low + tall * levels]))
    for _ in range(EAR_FITS):
        out = crossed(ear[:, 0], height, rim, levels)
        room = np.where(out > 0.02, (wedge(levels) * most - over) / np.where(out > 0.02, out, 1), np.inf).min(axis=0)
        # Where all of it lies on the head already, at the very end of a lobe, it goes as the height next to it.
        there = np.isfinite(room)
        share = np.interp(height, levels[there], np.clip(room[there], 0.02, 1.2))
        # What goes further out is the ear and not the head over it.
        ear[:, 0] *= np.where(share > 1, 1 + (share - 1) * smooth((1.7 - far) / 0.4), share)
    return ear


# ---- a hand a clip lays on the body

# How often in a second of a clip a hand is looked for inside the body, how long the turn that takes it out comes in and goes out, how much
# of a turn that may be (radians, about the shoulder), and how far under the skin a hand still passes for laid on it and how far over it
# one is left (metres).
HAND_PACE, HAND_EASE_S, HAND_TURN_MOST, HAND_SEEN_M, HAND_OVER_M = 12, 0.4, 0.5, 0.002, 0.003
# How many times it is looked at again: a hand turned out of the ribs may still have its thumb in them. Carlos's left one in `terrified`,
# beside a head that turns, takes four. And how many points of it, at a moment, the way out is felt with.
HAND_ROUNDS, HAND_RAYS = 5, 14
# How far apart the points of a hand are that are looked at (metres).
HAND_GRAIN_M = 0.012
# What it costs that way out to change its heading (radians of turn about the shoulder, for each radian it veers).
HAND_VEER = 0.5
# How fast a hand that hardly moves in a clip may go on its way out and back (metres a second; one that moves goes as fast again as it does of
# itself): in `terrified` the left one of Lúcia went 61 mm in one frame. How fast its arm is turned for it at the most (radians a second): a
# hand on its way to the chin went twice as fast as the clip has it. How much a moment counts that asks for nothing, beside the one that
# asks for the most among so many next to it, and how often the steps are cut and fitted.
HAND_SPEED, HAND_TURN_SPEED, CALM_REST, CALM_NEAR, CALM_ROUNDS = 0.15, 0.9, 0.01, 12, 3000
# How far an arm may be turned for it (radians), or how many times the turn that its depth takes by itself, and how much deeper than in the clip
# the forearm may go into the body for it (metres). The hand of Lúcia that goes 80 mm into her chest in `thankful` takes six times that turn;
# where she hides her face in `terrified`, 40 mm deep, a hand went free with eleven, and the elbow stood under her chin.
HAND_FAR, HAND_FAR_TIMES, HAND_THROUGH_M = 0.4, 6.5, 0.01
# What may be left of it, over a stretch of the clip, in a hand that counts as taken out there, and how often a clip is tried, each time without
# the stretches that were not.
HAND_FREED, HAND_TRIES = 0.25, 5
# The headings a piece of the body is measured in, for a place that lies past any of them is not inside it.
WAYS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)


def turned(quaternions):
    """The matrices (n x 3 x 3) of turns given as w, x, y, z."""
    w, x, y, z = (quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def swing(reach, out, depth):
    """The turn about the shoulder, as an axis times its angle, that takes the end of an arm `depth` along `out`. `reach` goes from the
    shoulder to that end; an arm that points along `out` is not taken there by any turn, and gets none."""
    axis = np.cross(reach, out)
    lever = np.linalg.norm(axis)
    return axis / lever * min(depth / lever, HAND_TURN_MOST) if lever > 0.25 * np.linalg.norm(reach) else np.zeros(3)


def eased(turns, beside, round_):
    """Turns asked for at even moments of a clip (n x 3) as an arm can make them: at every moment as much as is asked there, coming in and
    going out over the `beside` moments next to it, for a hand that is put right in one moment jumps. Where one way goes over into the
    opposite one it goes through nothing: whole all the time, the push turned round between two moments. `round_`: the clip is a loop,
    and what is asked at its end shows at its beginning."""
    asked, count = np.linalg.norm(turns, axis=1), len(turns)
    away = np.abs(np.arange(count)[:, None] - np.arange(count))
    if round_:
        away = np.minimum(away, count - 1 - away)
    share = smooth(1 - away / (beside + 1)) * asked
    way = (share ** 2) @ (turns / np.maximum(asked, 1e-12)[:, None])
    long = np.linalg.norm(way, axis=1, keepdims=True)
    agreed = long / np.maximum((share ** 2).sum(axis=1, keepdims=True), 1e-12)
    return way / np.maximum(long, 1e-12) * share.max(axis=1, keepdims=True) * smooth(2 * agreed)


def calmed(turns, most, round_):
    """The turns of an arm at even moments of a clip (n x 3) with no step from one to the next longer than `most` (n - 1, radians): the nearest
    ones there are, where a moment counts the more the more it asks for, beside those near it: measured by the most of the whole clip, a small
    push was given up for a large one seconds away. So a push begins earlier and ends later, and is not made less.
    `round_`: the clip is a loop, its last moment is its first."""
    if (np.linalg.norm(np.diff(turns, axis=0), axis=1) <= most).all():
        return turns
    count = len(turns) - round_
    asked = turns[:count]
    weight = (asked ** 2).sum(axis=1)
    beside = np.abs(np.arange(count)[:, None] - np.arange(count))
    beside = np.minimum(beside, count - beside) if round_ else beside
    weight = weight / np.maximum((weight * (beside <= CALM_NEAR)).max(axis=1), 1e-12) + CALM_REST
    step = (np.roll(np.eye(count), 1, axis=1) - np.eye(count))[:len(most)]
    fitted = np.linalg.inv(np.diag(weight) + step.T @ step)
    # The steps are cut to their length and the turns fitted to the cut steps, in turn (the method of multipliers).
    start, back = fitted @ (weight[:, None] * asked), fitted @ step.T
    kept, slack = step @ asked, np.zeros((len(most), 3))
    for _ in range(CALM_ROUNDS):
        out = start + back @ (kept - slack)
        went = np.roll(out, -1, axis=0)[:len(most)] - out[:len(most)]
        if (np.linalg.norm(went, axis=1) <= 1.02 * most).all():
            break
        made = went + slack
        kept = made * np.minimum(1.0, most / np.maximum(np.linalg.norm(made, axis=1), 1e-12))[:, None]
        slack = made - kept
    else:
        # Two pushes the opposite way and nothing between them take two thousand; whatever comes, no step is longer than it may be.
        out = out / (np.linalg.norm(went, axis=1) / most).max()
    return np.vstack([out, out[:1]]) if round_ else out


def quaternions(turns):
    """Turns given as an axis times its angle (n x 3), as w, x, y, z."""
    angle = np.linalg.norm(turns, axis=1, keepdims=True)
    return np.hstack([np.cos(angle / 2), np.sin(angle / 2) * turns / np.maximum(angle, 1e-12)])


def joined(turns, more):
    """Turns and `more` turns done after them (n x 3 each, an axis times its angle), as one turn each."""
    import toon_glb

    both = toon_glb.quaternion_times(quaternions(more).T, quaternions(turns))
    size = np.linalg.norm(both[:, 1:], axis=1, keepdims=True)
    return both[:, 1:] / np.maximum(size, 1e-12) * 2 * np.arctan2(size, both[:, :1])


# ---- in Blender

# The keys that part the lips, the plainest first.
OPENS = ("jawOpen", "viseme_aa")


@contextmanager
def lent(module, **values):
    """Those names of a module of the fork, or of the scene, hold these values inside the block, and their own again after it, whatever happens."""
    kept = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in kept.items():
            setattr(module, name, value)


def followed_once():
    """`parle_polish.group_share` and `arm_share` for a stretch in which nobody changes what the points follow (for `lent`): each mesh is read once and not at every question,
    of which `proportions` asks some hundred."""
    import parle_polish

    known = {}

    def share(obj, wanted):
        if obj.name not in known or len(known[obj.name]) != len(obj.data.vertices):
            known[obj.name] = pulls(obj, [group.name for group in obj.vertex_groups])
        follows = np.zeros(len(obj.data.vertices))
        for at, group in enumerate(obj.vertex_groups):
            if wanted(group.name):
                follows += known[obj.name][:, at]
        return follows

    return {"group_share": lambda obj, names: np.clip(share(obj, lambda name: name in names), 0, 1),
            "arm_share": lambda obj, side: np.clip(2 * share(obj, lambda name: name.startswith(side) and any(part in name for part in parle_polish.ARM_BONES)), 0, 1)}


def mouth_inside(scene):
    """Which points of the body are the inside of the mouth (`scene.lining`), looked for once: the map and what hangs together tell it, and those stay."""
    kept = getattr(scene, "_mouth_inside", None)
    if kept is None or len(kept) != len(scene.body.data.vertices):
        kept = scene._mouth_inside = scene.lining()
    return kept


# The lining of the mouth is a bag that reaches back into the throat, and a neck drawn slimmer does not take it along: it came out under the ears. So far under the skin it stays, from so far
# behind its front on (from, whole), since at the lips it is their own edge; how far a point of it goes at the most (all in eye distances), and in how many rounds.
LINING_UNDER, LINING_FROM, LINING_MOST, LINING_ROUNDS = 0.06, (0.35, 0.55), 0.30, 3


def deep_under(points, faces, spots, near=32, some=256):
    """How deep each of the `spots` (m x 3) lies under a skin, less than nothing outside of it, and the way straight out at the place of the skin that is nearest to it (m x 3). `near`: that
    many triangles about a spot are looked at, those with the nearest middles."""
    corners = points[faces]
    flat, out = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), np.zeros_like(points)
    for number in range(3):
        np.add.at(out, faces[:, number], flat)
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
    middles, deep, ways = corners.mean(axis=1), np.empty(len(spots)), np.empty((len(spots), 3))
    dot = lambda one, two: (one * two).sum(axis=2)
    for start in range(0, len(spots), some):
        spot = spots[start:start + some]
        far = (spot ** 2).sum(axis=1)[:, None] - 2 * spot @ middles.T + (middles ** 2).sum(axis=1)[None]
        close = np.argpartition(far, min(near, len(middles)) - 1, axis=1)[:, :near]
        a, b, c = (corners[close, number] for number in range(3))
        # The nearest place of a triangle is straight under the spot, if that is in it, or on one of its three sides: as shares of its corners.
        one, two, off = b - a, c - a, spot[:, None] - a
        size = np.maximum(dot(one, one) * dot(two, two) - dot(one, two) ** 2, 1e-24)
        second, third = (dot(two, two) * dot(off, one) - dot(one, two) * dot(off, two)) / size, (dot(one, one) * dot(off, two) - dot(one, two) * dot(off, one)) / size
        within = (second >= 0) & (third >= 0) & (second + third <= 1)
        shares = [np.where(within[:, :, None], np.stack([1 - second - third, second, third], axis=2), np.nan)]
        for begin, end, first, last in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
            side, share = end - begin, np.zeros((*close.shape, 3))
            share[:, :, last] = np.clip(dot(spot[:, None] - begin, side) / np.maximum(dot(side, side), 1e-24), 0, 1)
            share[:, :, first] = 1 - share[:, :, last]
            shares.append(share)
        shares, which, row = np.concatenate(shares, axis=1), np.tile(close, (1, 4)), np.arange(len(spot))
        places = (corners[which] * shares[:, :, :, None]).sum(axis=2)
        best = np.nanargmin(np.linalg.norm(places - spot[:, None], axis=2), axis=1)
        way = (out[faces[which[row, best]]] * shares[row, best][:, :, None]).sum(axis=1)
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
        deep[start:start + some], ways[start:start + some] = ((places[row, best] - spot) * way).sum(axis=1), way
    return deep, ways


def lining_under(points, faces, lining, place, unit):
    """How far each point goes (n x 3) for the `lining` of the mouth (bool, n) to lie LINING_UNDER under the skin. `place`: points of one number lie at one place and go as one."""
    behind = (points[:, 1] - points[lining, 1].min()) / unit
    skin, held, out = faces[~lining[faces].any(axis=1)], np.flatnonzero(lining & (behind > LINING_FROM[0])), points.copy()
    if len(held):
        low, high = out[held].min(axis=0) - 0.6 * unit, out[held].max(axis=0) + 0.6 * unit
        skin = skin[((points[skin] > low) & (points[skin] < high)).all(axis=2).any(axis=1)]
        _, one, back = np.unique(place[held], return_index=True, return_inverse=True)
        whole = smooth((behind[held[one]] - LINING_FROM[0]) / (LINING_FROM[1] - LINING_FROM[0]))
        for _ in range(LINING_ROUNDS):
            deep, way = deep_under(points, skin, out[held[one]])
            lack = np.clip(LINING_UNDER * unit - deep, 0, LINING_MOST * unit) * whole
            out[held] -= (way * lack[:, None])[back.ravel()]
    return out - points


def lining_in(scene):
    """The lining of the mouth held under the skin of the neck as it is now, the same step for every shape key."""
    body, lining = scene.body, mouth_inside(scene)
    if not lining.any():
        return
    step = lining_under(scene.points(body), scene.triangles(body)[0], lining, scene.places(body), scene.marks().unit)
    far = np.linalg.norm(step, axis=1)
    if far.max() > 1e-5:
        scene.move(body, step)
        scene.say(f"the lining of the mouth held under the skin of the neck: {(far > 1e-5).sum()} points, by {1000 * far.max():.0f} mm at the most")


def head_times(stature, head, above, under, neck, heads, share):
    """How many times its size the head has to be, and how far the neck has to lift it, for a body to stand `heads` tall with its chin `share` of
    its stature over its shoulders. `head` is chin to crown, `above` and `under` how high these two stand over the joint the head grows about,
    and `neck` how high the chin is over the shoulders now. A bigger head stands higher, and the whole then comes back to the stature it had."""
    times = (stature - above - neck + under) / (head * heads * (1 - share) - above + under)
    return times, share * heads * head * times - neck - under * (times - 1)


def neck_share(stature, head, above, under, neck, heads, root, far):
    """The `share` of `head_times` with which the joint of the head comes to stand `far` of the stature over that of the neck, which is `root` over the shoulders. The rest is as told there.
    Told by the chin alone, a short face pushed the head down into the shoulders; and drawn out of them again to its measures, it took the skin beside the neck up to the ears."""
    share = far
    for _ in range(30):
        times = head_times(stature, head, above, under, neck, heads, share)[0]
        share = far + (under * times + root) / (heads * head * times)
    return share


def heads_by_eyes(unit, head, eyes):
    """How many heads tall somebody has to be whose eyes are to be `eyes` thousandths of the stature apart, where they are `unit` apart in a head `head` high: both grow alike."""
    return 1000 * unit / (head * eyes)


def neck_long(scene):
    """How high the chin stands over the shoulders (metres)."""
    joints = scene.joints()
    return scene.marks().chin[2] - (joints["LeftArm"][2] + joints["RightArm"][2]) / 2


def proportions(scene, build, neck, far=None):
    """The legs longer, the head bigger, the shoulders narrower, the arms to their length: with the bones, the clothes and every clip
    (`parle_polish`). Gives how many times their size head and shoulders have become, and how far the head is still to be lifted for the neck
    to be `neck` of the stature: whatever a face does to the chin, the body under it is the same. `far`: for its joint to be so far over that of the neck in its place (`neck_share`)."""
    import parle_build
    import parle_polish

    at, joints, sex = scene.marks(), scene.joints(), scene.sex
    wide = float(np.linalg.norm(joints["LeftArm"] - joints["RightArm"]))
    has = at.stature, at.head, at.crown[2] - joints["Head"][2], at.chin[2] - joints["Head"][2], neck_long(scene), build["heads"]
    if far is not None:
        neck = neck_share(*has, joints["Neck"][2] - (joints["LeftArm"][2] + joints["RightArm"][2]) / 2, far)
    grow, lift = head_times(*has, neck)
    # Only part of the way: a chest keeps its own width, and shoulders much narrower than it hang from it like sleeves from a barrel.
    girdle = 1 + SHOULDERS_WAY * (build["shoulders"] * at.stature / build["heads"] / wide - 1)
    profile = {**parle_build.identity(f"{sex}-pilot"), "girdle": float(girdle)}
    # The fork reads a leg down to its toes, to set the soles on the floor again.
    if all(side + "ToeBase" in joints for side in SIDES):
        profile["lengths"] = {"thigh": build["legs"], "shank": build["legs"]}
    handle, path = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(handle, "w") as file:
            json.dump(profile, file)
        # The trunk takes up what the legs gain. How high the hips then stand in the clips is told once, for all the step (`on_the_floor`):
        # the fork, which looks for the soles key by key, takes a minute for it.
        with lent(parle_build, soles_under=lambda *_: 0.0):
            parle_polish.natural_lengths(scene.meshes, scene.rig, at.stature, path)
        with lent(parle_build, HEAD={sex: float(grow)}, NECK={sex: 1.0}):
            parle_polish.natural_build(scene.meshes, scene.rig, at.stature, path)
    finally:
        os.remove(path)
    scene.rest()
    upper, fore = (build["arm"] * part / sum(build["arm_parts"]) for part in build["arm_parts"])
    with lent(parle_polish, ARM_UPPER_SHARE={sex: upper}, ARM_FORE_SHARE={sex: fore}, ARM_SCALE_LIMITS=ARM_LIMITS):
        parle_polish.natural_arms(scene.meshes, scene.rig, scene.marks().stature + lift, sex)
    scene.rest()
    return grow, girdle, lift


def figure(scene, stature, lift, keep=0.0, age=0.0, limbs=1.0):
    """Draws the figure of a character (`drawn_figure`) who is to be `stature` tall once the head is lifted: every mesh by where it is and what it
    follows, and the joints by the same rule. The older they are (`age`, as WHO has it) the more they keep of how they stood."""
    from mathutils.bvhtree import BVHTree
    import parle_polish

    points, arms, head = {}, {}, {}
    for obj in scene.meshes:
        points[obj], head[obj], arms[obj] = scene.points(obj), scene.share(obj, "Head"), {side: parle_polish.arm_share(obj, side) for side in SIDES}
    seen = [scene.body] + [obj for obj in scene.garments if not obj.name.startswith("Acc_")]
    start = np.cumsum([0] + [len(points[obj]) for obj in seen])
    levels = Levels(scene.joints(), stature)
    skirts = [obj for obj in scene.garments if is_skirt(points[obj], scene.triangles(obj)[0], levels)]
    found = read_figure(np.concatenate([points[obj] for obj in seen]), np.concatenate([scene.triangles(obj)[0] + first for obj, first in zip(seen, start)]),
                        np.repeat([obj is scene.body for obj in seen], np.diff(start)), {side: np.concatenate([arms[obj][side] for obj in seen]) for side in SIDES},
                        np.concatenate([head[obj] for obj in seen]), levels, np.repeat([obj in skirts for obj in seen], np.diff(start)))
    way = OLD_WAY if scene.old else 1.0
    move, places = drawn_figure(found, levels, FIGURE[scene.sex], way, lift, keep, min(way, 1 - (1 - OLD_WAY) * min(max(age, 0), 1)), limbs)
    skin = BVHTree.FromPolygons(points[scene.body].tolist(), scene.triangles(scene.body)[0].tolist())
    for obj in scene.meshes:
        if len(points[obj]):
            room = np.array([skin.find_nearest(point)[3] for point in points[obj].tolist()]) if obj in seen and obj is not scene.body else None
            scene.move(obj, move(points[obj], arms[obj], head[obj], obj in skirts, room) - points[obj])
    scene.move_joints(places)
    scene.rest()
    return found


def mouth_level(scene, at):
    """Where the lips of a character meet, in eye distances (`mouth_line`), by the first of its keys that opens the mouth."""
    there = frame(at)[0]
    for key in OPENS:
        if key in scene.keys(scene.body):
            return mouth_line(there(scene.points(scene.body)), there(scene.points(scene.body, key)))
    return None


# ---- the slit at the back of the neck

# A slit: two corners across from one another this near, and this small a part of what is between the other two.
SLIT_M, SLIT_THIN = 0.005, 0.35


def slits(points, faces):
    """Where the skin is open between two points that should be one: four open edges round nothing, two corners of which stand almost at one
    another. `points`: a place each. Gives [(the one, the other, where they meet)]: between them, where the skin about them goes through."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0, return_counts=True)
    beside = {}
    for a, b in edges[count == 1].tolist():
        beside.setdefault(a, set()).add(b)
        beside.setdefault(b, set()).add(a)
    apart, found = lambda a, b: float(np.linalg.norm(points[a] - points[b])), []
    for a in beside:
        for c in {c for b in beside[a] for c in beside[b] if c > a}:
            ends = beside[a] & beside[c]
            if beside[a] != ends or beside[c] != ends or len(ends) != 2 or any(beside[end] != {a, c} for end in ends):
                continue
            if apart(a, c) < SLIT_M and apart(a, c) < SLIT_THIN * apart(*ends):
                about = np.unique(edges[np.isin(edges, (a, c)).any(axis=1)])
                about = points[about[~np.isin(about, (a, c))]]
                out = np.linalg.svd(about - about.mean(axis=0))[2][2]
                first, second = (points[one] - about.mean(axis=0) for one in (a, c))
                part = (first @ out) / ((first - second) @ out) if abs((first - second) @ out) > 1e-6 else 0.5
                found.append((a, c, points[a] + np.clip(part, 0, 1) * (points[c] - points[a])))
    return found


def closed(scene):
    """The slits of the skin shut: the base has one across the back of every neck, 16 mm wide, a dark dash under short hair. Its two edges
    meet, and follow the same bones from then on."""
    import toon_glb

    body, place = scene.body, scene.places(scene.body)
    at, step = toon_glb.by_place(scene.points(body), place), np.zeros((len(place), 3))
    shapes = [toon_glb.by_place(scene.shape(body, key), place) for key in scene.keys(body)]
    for one, other, spot in slits(at, place[scene.triangles(body)[0]]):
        # The lips part for a word: what the keys tell apart is no slit.
        if any(np.abs(shape[one] - shape[other]).max() > 1e-4 for shape in shapes):
            continue
        for corner in (one, other):
            step[place == corner] = spot - at[corner]
        shares = {body.vertex_groups[share.group].name: share.weight for share in body.data.vertices[int(np.argmax(place == one))].groups}
        for group in body.vertex_groups:
            points = np.flatnonzero(place == other).tolist()
            group.add(points, shares[group.name], "REPLACE") if group.name in shares else group.remove(points)
    if step.any():
        scene.move(body, step)
        # What was two places is one: the scene has to look for them again.
        scene._places.pop(body.name)


# ---- the hem over the shoe

# What of a shoe stands in a leg of trousers, HEM_OVER (metres) and more above the hem, keeps the room it had to the cloth, up to HEM_ROOM.
# The cloth that has to go out for it takes along what lies HEM_REACH around, in as many rounds.
HEM_OVER, HEM_ROOM, HEM_REACH, HEM_ROUNDS = 0.005, 0.008, 0.05, 3


def first_met(starts, ways, corners):
    """How far each ray (`starts` and `ways`, r x 3) goes to the first of the triangles (`corners`, t x 3 x 3) it meets, endless if none."""
    one, two, rel = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], starts[:, None] - corners[None, :, 0]
    side, turn = np.cross(ways[:, None], two[None]), np.cross(rel, one[None])
    lean = (one * side).sum(axis=2)
    flat = np.abs(lean) < 1e-14
    along, across, far = (value.sum(axis=2) / np.where(flat, 1, lean) for value in (rel * side, ways[:, None] * turn, two * turn))
    return np.where(~flat & (along >= 0) & (across >= 0) & (along + across <= 1) & (far > 0), far, np.inf).min(axis=1, initial=np.inf)


def from_shin(points, shin):
    """Of each point (n x 3) its place on the line of the shin (`shin`: where it starts, and its way), the way out from there and how far."""
    start, way = shin
    on = start + ((points - start) @ way)[:, None] * way
    far = np.linalg.norm(points - on, axis=1)
    return on, (points - on) / np.maximum(far, 1e-9)[:, None], far


def hem_room(cloth, faces, inside, shin):
    """How much room each point of a shoe (`inside`) has to the leg of trousers in front of it, less than nothing where it comes through, and
    endless where no cloth is in front."""
    on, away, far = from_shin(inside, shin)
    room, lower = (first_met(on + drop * shin[1], away, cloth[faces]) for drop in (0, HEM_OVER))
    return np.where(np.isfinite(lower), room, np.inf) - far


def hem_push(cloth, faces, inside, had, shin):
    """How far each point of a leg of trousers goes (n x 3), for the shoe in it to have the room it `had`."""
    out = np.asarray(cloth, float).copy()
    for _ in range(HEM_ROUNDS):
        now = hem_room(out, faces, inside, shin)
        short = np.where(np.isfinite(had) & np.isfinite(now), np.clip(np.minimum(had, HEM_ROOM) - now, 0, None), 0)
        far = np.linalg.norm(out[None] - inside[short > 0][:, None], axis=2)
        out += (short[short > 0][:, None] * bump(far / HEM_REACH)).max(axis=0, initial=0)[:, None] * from_shin(out, shin)[1]
    return out - cloth


def trouser_legs(scene):
    """Every leg of trousers that goes over a shoe: the garment, which of its points are that leg, its triangles among them, the points of the
    shoe and the line of the shin."""
    shoes, joints = [obj for obj in scene.garments if obj.name.startswith("Footwear")], scene.joints()
    for obj in scene.garments:
        for side in SIDES if shoes and obj.name.startswith("Outfit_Bottom") else ():
            leg, faces = scene.share(obj, side + "Leg") > 0.5, scene.triangles(obj)[0]
            faces = (np.cumsum(leg) - 1)[faces[leg[faces].all(axis=1)]]
            way = joints[side + "Foot"] - joints[side + "Leg"]
            if len(faces):
                yield obj, leg, faces, np.concatenate([scene.points(shoe)[scene.share(shoe, side + "Leg") > 0.5] for shoe in shoes]), (joints[side + "Leg"], way / np.linalg.norm(way))


def hems(scene, had):
    """The hem of trousers never goes under the shoe that was in it (`had`: its room in each leg, before): the laces of Carlos came through."""
    for (obj, leg, faces, inside, shin), room in zip(trouser_legs(scene), had):
        points, step = scene.points(obj)[leg], np.zeros((len(leg), 3))
        step[leg] = hem_push(points, faces, inside, room, shin)
        scene.move(obj, step)
        scene.say(f"a hem of {obj.name} went out by up to {1000 * np.linalg.norm(step, axis=1).max():.1f} mm, for the shoe in it")


# ---- the web of a thumb

# This far (metres) around the skin that follows both the thumb and the palm, each of them by more than nothing, the weights are evened in so
# many rounds.
WEB_M, WEB_BOTH, WEB_ROUNDS = 0.018, 0.04, 80
# Its side of the back of the hand is filled: so far out, a third as much towards the fingertips, and so far around the skin that both pull (times
# the length of the palm; how much both pull it).
WEB_OUT, WEB_FORTH, WEB_NEAR, WEB_CORE = 0.04, 1 / 3, 0.16, 0.10


def web_weight(points, thumb, palm):
    """How much the weights of each point of a hand are evened (0..1). `thumb` and `palm` are how much it follows the thumb from its second
    bone on, and the palm with the first finger."""
    both = points[thumb * palm > WEB_BOTH]
    if not len(both):
        return np.zeros(len(points))
    return smooth(1 - np.linalg.norm(points[:, None] - both[None], axis=2).min(axis=1) / WEB_M)


def web_filled(points, normals, thumb, palm, along, back):
    """How far each point of a hand goes (n x 3) to fill the web of its thumb. `along`: from the wrist to the first finger, as long as the palm;
    `back`: where the back of the hand looks."""
    core, long = points[thumb * palm > WEB_CORE], np.linalg.norm(along)
    if not len(core):
        return np.zeros(points.shape)
    near = smooth(1 - np.linalg.norm(points[:, None] - core[None], axis=2).min(axis=1) / (WEB_NEAR * long))
    return WEB_OUT * (near * smooth((normals @ back + 0.1) / 0.5))[:, None] * (long * back + WEB_FORTH * along)


def four_most(shares):
    """The weights of points (n x bones) with the four greatest of each alone, as the file keeps them, and the same sum."""
    least = np.sort(shares, axis=1)[:, -4:-3] if shares.shape[1] > 4 else 0
    kept = np.where(shares >= np.maximum(least, 1e-3), shares, 0)
    return kept * shares.sum(axis=1, keepdims=True) / np.maximum(kept.sum(axis=1, keepdims=True), 1e-9)


def pulls(obj, bones):
    """How much each point of a mesh follows each of those bones alone (n x k)."""
    column = {obj.vertex_groups[bone].index: at for at, bone in enumerate(bones) if bone in obj.vertex_groups}
    found = np.zeros((len(obj.data.vertices), len(bones)))
    for vertex in obj.data.vertices:
        for item in vertex.groups:
            if item.group in column:
                found[vertex.index, column[item.group]] = item.weight
    return found


def pulls_laid(obj, bones, mine, had, now):
    """Lets the points `mine` of a mesh follow those bones as much as `now` says, where it was as much as `had` (both one row a point)."""
    for bone, row, old in zip(bones, now.T, had.T):
        other = row != old
        if other.any():
            group = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
            group.remove(mine[other & (row == 0)].tolist())
            for index in np.flatnonzero(other & (row > 0)):
                group.add([int(mine[index])], float(row[index]), "REPLACE")


def pulls_evened(scene, obj, bones, weight, rounds):
    """Evens out along a mesh how much its points follow each of the `bones`, by the `weight` of each point (n, 0..1)."""
    had, changed = pulls(obj, bones), np.flatnonzero(weight > 0)
    pulls_laid(obj, bones, changed, had[changed], four_most(scene.smoothed(obj, had, weight, rounds, keep_volume=False)[changed]))


def webs(scene):
    """The skin between the thumb and the first finger, softer and fuller. The clips lay the thumb along the hand, and this skin, which went over
    from the one to the other within a few millimetres, fell in behind them and left a dark hole at the root of the thumb. Its weights are evened,
    and the back of it comes out as the muscle does there when a thumb closes."""
    body, joints, step = scene.body, scene.joints(), np.zeros((len(scene.body.data.vertices), 3))
    for side in SIDES:
        bones = [group.name for group in body.vertex_groups if group.name.startswith(side + "Hand") and group.name in scene.rig.data.bones]
        if any(side + name not in bones for name in ("HandThumb2", "HandIndex1", "HandPinky1")):
            continue
        mine, points = np.flatnonzero(scene.share(body, side + "Hand") > 0.9), scene.points(body)
        pulls = lambda: (scene.share(body, side + "HandThumb2")[mine], (scene.share(body, side + "HandIndex1") + scene.share(body, side + "Hand", children=False))[mine])
        weight = np.zeros(len(points))
        weight[mine] = web_weight(points[mine], *pulls())
        pulls_evened(scene, body, bones, weight, WEB_ROUNDS)
        along = joints[side + "HandIndex1"] - joints[side + "Hand"]
        back = np.cross(joints[side + "HandPinky1"] - joints[side + "HandIndex1"], along)
        # The thumb lies to the side of the palm.
        back *= -np.sign(back @ (joints[side + "HandThumb2"] - joints[side + "Hand"])) / np.linalg.norm(back)
        step[mine] = web_filled(points[mine], scene.normals(body)[mine], *pulls(), along, back)
    if step.any():
        scene.move(body, step)


def settled(scene, eyes=True):
    """What rests on the skin, once it has moved: the inside of the mouth and the globes behind it, the eyebrows on it, the lids shut. Without `eyes` the globes and the lids are left
    as they are, for a face whose eyes the step of the eyes lays anew, globes, lids and blinks."""
    import parle_polish

    lining, globes = parle_polish.lining_behind_skin(scene.meshes), parle_polish.globes_behind_skin(scene.meshes) if eyes else 0
    brows = parle_polish.brows_on_skin(scene.meshes)
    left = parle_polish.blinks_shut(scene.meshes) if eyes else {}
    scene.say(f"behind the skin again: {lining} points of the mouth, {globes} of the globes; eyebrows were up to {1000 * brows:.1f} mm off; lids still open by",
              ", ".join(f"{1000 * last:.1f} mm ({name})" for name, (_, last) in left.items()) or "nothing")


def pieces(count, edges):
    """Which of so many places hang together by the `edges` (m x 2): the number of the first place of the piece each belongs to."""
    piece = np.arange(count)
    while True:
        was = piece.copy()
        np.minimum.at(piece, edges[:, 0], was[edges[:, 1]])
        np.minimum.at(piece, edges[:, 1], was[edges[:, 0]])
        piece = piece[piece]
        if (piece == was).all():
            return piece


def worn_on_ears(scene, points, step, unit):
    """What hangs on an ear goes with the place of it that it hangs from, each piece as one: left where the lobe had been, a ring was 18 mm
    away from it. `points`, `step` (n x 3): the ears as they were, and how far each place of them went. Gives how many pieces."""
    import toon_glb

    count = 0
    for obj in scene.worn:
        place = scene.places(obj)
        spots = toon_glb.by_place(scene.points(obj), place)
        piece, moved = pieces(len(spots), scene.edges(obj)), np.zeros_like(spots)
        for number in np.unique(piece):
            mine = piece == number
            # The arm of the glasses only lies there.
            if np.ptp(spots[mine], axis=0).max() > unit:
                continue
            off = np.linalg.norm(spots[mine][:, None] - points[None], axis=2).min(axis=0)
            if off.min() < 0.2 * unit:
                moved[mine] = step[off.argmin()]
                count += 1
        if moved.any():
            scene.move(obj, moved[place])
    return count


def ears(scene):
    """Each ear drawn as a wedge that comes out of the cheek at the lobe (`drawn_ear`), with what hangs on it. The side of the head under it is
    a smooth sheet through the skin round it (`laid_over`). It is what a place is off that sheet that changes: seen from the side, where hair and
    glasses meet it, the ear stays where it is but for its top, which comes 2 or 3 mm lower."""
    import toon_glb

    at, body = scene.marks(), scene.body
    place, edges = scene.places(body), scene.edges(body)
    points = toon_glb.by_place(scene.points(body), place)
    corner, uv = np.empty(len(body.data.loops), np.int64), np.empty(2 * len(body.data.loops))
    body.data.loops.foreach_get("vertex_index", corner)
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    step, told = np.zeros_like(points), []
    for middle in EARS:
        away, far = np.linalg.norm(uv.reshape(-1, 2) - middle, axis=1) / EAR_REACH, np.full(len(points), np.inf)
        np.minimum.at(far, place[corner], away)
        core = far < 1.25
        if core.sum() < 40:
            continue
        side = np.sign(np.median(points[core, 0]) - at.middle[0])
        local = (points - at.middle) / at.unit * (side, 1, 1)
        ring = (far > EAR_ENDS) & (far < EAR_HEAD) & (local[:, 0] > 0.3)
        mine = np.flatnonzero(far < EAR_ENDS)
        if ring.sum() < 20 or np.median(local[core, 0]) < 0.6:
            continue
        number = np.full(len(points), -1)
        number[mine] = np.arange(len(mine))
        inner = number[edges][(number[edges] >= 0).all(axis=1)]
        head = laid_over(local[ring, 1:], local[ring, 0])
        ear = np.column_stack([local[mine, 0] - head(local[mine, 1:]), local[mine, 1:]])
        drawn = drawn_ear(ear, far[mine], inner, head)
        step[mine] = at.unit * np.column_stack([side * (drawn[:, 0] + head(drawn[:, 1:]) - local[mine, 0]), drawn[:, 1:] - ear[:, 1:]])
        low = ear[:, 2] < np.percentile(local[core, 2], 5)
        told.append(tuple(1000 * at.unit * value for value in (ear[low, 0].max(), ear[:, 0].max(), drawn[low, 0].max(), drawn[:, 0].max())))
    if not told:
        scene.say("no ears on the map of this skin: left as they are")
        return
    scene.move(body, step[place])
    moved = np.abs(step).max(axis=1) > 0
    hung = worn_on_ears(scene, points[moved], step[moved], at.unit)
    scene.say("ears stood out {:.0f} mm at the lobe and {:.0f} at the most, now {:.0f} and {:.0f};".format(*np.mean(told, axis=0)), hung, "pieces worn on them went along")


def packed(faces, wanted):
    """The faces whose points are all `wanted`, on the points they use alone: (those points, the faces by their place among them)."""
    kept = [face for face in faces if all(wanted[index] for index in face)]
    used = np.unique(np.concatenate([np.asarray(face, int) for face in kept])) if kept else np.zeros(0, int)
    place = np.zeros(len(wanted), int)
    place[used] = np.arange(len(used))
    return used, [place[list(face)].tolist() for face in kept]


def arms_clear(scene):
    """Shoulders that came in bring the hands along, into the hips: 22 mm deep in `idleBreathing` on Lúcia, with nothing to see in `idle`. So
    both arms open in every clip till they hang as far off the body as the fork asks of its cast (`parle_clips.clear_arms`).

    The rule is the fork's; only the way it looks is quicker here. It makes a tree of every face of the character at each of some 120
    moments, a minute and a half on a busy machine, and every step after this one waits for it. A hand that hangs meets nothing over the
    arms nor under the knees, so the trees are made of what lies between, and from arrays."""
    import bpy
    import parle_clips
    from mathutils.bvhtree import BVHTree

    joints, found = scene.joints(), {}
    low, high = (min(joints[side + name][2] for side in ("Left", "Right")) for name in ("Leg", "Arm"))

    def trees(parts):
        graph, out, trunk = bpy.context.evaluated_depsgraph_get(), [], parts is body[0]
        for obj, faces in parts:
            if (obj.name, trunk) not in found:
                level = scene.points(obj)[:, 2]
                near = (level > low) & (level < high) if trunk else np.ones(len(level), bool)
                found[obj.name, trunk] = packed([tuple(face.vertices) for face in obj.data.polygons if face.index in faces], near)
            used, corners = found[obj.name, trunk]
            shown = obj.evaluated_get(graph)
            mesh = shown.to_mesh()
            points = np.empty(3 * len(mesh.vertices), np.float32)
            mesh.vertices.foreach_get("co", points)
            turn = np.array(shown.matrix_world)
            shown.to_mesh_clear()
            if corners:
                out.append(BVHTree.FromPolygons((points.reshape(-1, 3)[used] @ turn[:3, :3].T + turn[:3, 3]).tolist(), corners))
        return out

    body, whole = [None], parle_clips.arm_parts

    def parts(rig, skirted):
        body[0], arm = whole(rig, skirted)
        return body[0], arm

    with lent(parle_clips, posed_trees=trees, arm_parts=parts):
        parle_clips.clear_arms(scene.rig, scene.actions(), False)
    scene.rest()


# How the arms hang where a character only stands, by the mean of a clip: the upper arm and the forearm so far off the vertical, seen from the
# front, and the forearm so much further forward (radians). Nearly one line: opened at the shoulder and brought in again at the elbow, they
# stood about her like brackets. A side goes HANG_WAY of the way there, and keeps the rest of what sets it apart.
HANG, HANG_WAY = {"female": (0.29, 0.22, 0.12), "male": (0.28, 0.23, 0.07)}, 0.75
# How near the body a hand may come by that (metres), and in how many steps an arm goes less far where the hand would come nearer.
HANG_OFF_M, HANG_STEPS = 0.02, 5
# Who has measures of their own has those of the arms too, and goes the whole way there. The least that a hand and a forearm keep off the skin then (metres: they may lie against a wide
# shirt). Where they would come nearer the elbow and the hand go out, each by as little as frees the arm: by such steps, so far at the most, and looked at again so often. A skin that
# slants is counted as no steeper than HANG_SLANT, and the way of a hand, which is looked at, HANG_HAND times that of an elbow.
HANG_ROOM_M, HANG_STEP_M, HANG_OUT_M, HANG_TRIES, HANG_SLANT, HANG_HAND = 0.006, 0.002, 0.12, 4, 0.5, 2.0
# Before that the whole arm may swing to the front, by one of these (degrees), where that spares it more on its way out than so many times what its hand goes forward: seen from the front
# such a hand lies before the edge of a hip, as it does with everybody who has one, and nobody sees the swing.
HANG_FORE, HANG_FORE_COUNTS = (0, 2, 4, 6, 8), 0.5


def off_the_vertical(worlds, side, out):
    """How far the upper arm and the forearm of a side stand off the vertical, seen from the front, by the mean of a clip (radians, `out` is the
    sign of the way out)."""
    places = [worlds[side + name][:, :3, 3] for name in ("Arm", "ForeArm", "Hand")]
    return [np.arctan2(out * (end - start)[:, 0], (start - end)[:, 2]).mean() for start, end in zip(places, places[1:])]


def arms_hang(scene):
    """The arms of the clips where a character only stands (HANG), as near to it as leaves the hands off the hips.
    Gives {(clip, side): (how much of the way there, how near the hand comes, in metres)}."""
    import parle_clips
    import parle_rig

    *wanted, bend = HANG[scene.sex]
    ground, hands, joints, found = laid_on(scene), {side: hand_points(scene, side) for side in SIDES}, scene.joints(), {}
    needed, unposed = hand_frames(scene, ground, hands)
    for action in scene.actions():
        if parle_clips.clip_name(action) not in parle_rig.STANDING:
            continue
        for side, hand in hands.items():
            curves = [scene.curves(action).get((side + name, "rotation_quaternion"), {}) for name in ("Arm", "ForeArm")]
            if min(len(axes) for axes in curves) < 4:
                continue
            frames, out = np.array([key.co[0] for key in curves[1][0].keyframe_points]), 1.0 if joints[side + "Arm"][0] > joints["Hips"][0] else -1.0
            some = frames[::max(1, len(frames) // 40)]
            stood = off_the_vertical(bone_worlds(scene, action, some, needed), side, out)
            for step in range(HANG_STEPS):
                share = 1 - step / (HANG_STEPS - 1)
                upper, fore = (share * HANG_WAY * (to - had) for to, had in zip(wanted, stood))
                # The forearm goes along with the upper arm, and the rest by itself.
                had = [turn_in_world(scene, action, side + "Arm", frames, (0.0, -out * upper, 0.0), needed),
                       turn_in_world(scene, action, side + "ForeArm", frames, (-share * bend, -out * (fore - upper), 0.0), needed)]
                carried = {name: world @ unposed[name] for name, world in bone_worlds(scene, action, some, needed).items()}
                near = how_near(carried, hand, bent(ground, carried))
                if near > HANG_OFF_M or not share:
                    break
                for axes, keys in zip(curves, had):
                    set_keys(axes, keys)
            found[parle_clips.clip_name(action), side] = share, near
    if found:
        scene.say(f"arms hang in {len({name for name, _ in found})} standing clips, {100 * min(share for share, _ in found.values()):.0f} % of the way at the least; no hand nearer than",
                  f"{1000 * min(near for _, near in found.values()):.0f} mm")
    return found


def shortest_turn(way, wanted):
    """The turn (an axis times its angle) that takes one direction to another by the shortest way."""
    way, wanted = (np.asarray(some, float) / np.linalg.norm(some) for some in (way, wanted))
    axis = np.cross(way, wanted)
    long = np.linalg.norm(axis)
    return axis * (np.arctan2(long, way @ wanted) / long if long > 1e-9 else 1.0)


def arm_free(need, along):
    """How far out an elbow and a hand have to go (metres), each by as little as can be, for every place of the arm to get as far as it needs (`need`). `along`: how far down the forearm the
    places are, the elbow 0 and the wrist 1."""
    if not (need > 0).any():
        return 0.0, 0.0
    steps = np.arange(0, HANG_OUT_M + HANG_STEP_M / 2, HANG_STEP_M)
    elbow, hand = (grid.ravel() for grid in np.meshgrid(steps, steps, indexing="ij"))
    free = (elbow[:, None] + (hand - elbow)[:, None] * along[need > 0] >= need[need > 0]).all(axis=1)
    best = np.where(free, elbow ** 2 + HANG_HAND * hand ** 2, np.inf).argmin() if free.any() else -1
    return elbow[best], hand[best]


def off_skin(carried, hand, ground, most):
    """How far each point of a hand is off the skin in each of those moments (moments x points; metres, less than nothing for one that is inside, `most` for one that is further off), and
    how much of a step to the side leads away from the skin there. `carried` as for `how_deep`."""
    places, depth, _ = how_deep(carried, hand, ground)
    off, aside = np.full(depth.shape, most), np.ones(depth.shape)
    for bone, (tree, _, middle, size) in ground.items():
        back = np.linalg.inv(carried[bone])
        rest = places @ back[:, :3, :3].transpose(0, 2, 1) + back[:, None, :3, 3]
        for moment, index in np.argwhere(np.linalg.norm(rest - middle, axis=2) < size + most):
            spot, normal, _, far = tree_at(tree, moment).find_nearest(rest[moment, index].tolist(), max(off[moment, index], 1e-6))
            if spot is not None and far < off[moment, index]:
                off[moment, index], aside[moment, index] = far, abs((carried[bone][moment, :3, :3] @ np.array(normal))[0])
    return places, np.where(depth > 0, -depth, off), aside


def hand_turn(across, way, out, wanted):
    """The turn (an axis times its angle) about the forearm, which runs along `way`, by which a hand comes to be turned as `wanted`: `across` goes from the knuckle of the little finger to
    that of the index, and its degrees are counted from above, from straight to the front (0: the hand is seen edge on from there) towards the body (90: one sees its back). `out` is
    1 for the arm on the side of plus x, -1 for the other."""
    axis = np.asarray(way, float) / np.linalg.norm(way)
    angles = np.radians(np.arange(-90.0, 90.25, 0.5))[:, None]
    ways = np.asarray(across, float) * np.cos(angles) + np.cross(axis, across) * np.sin(angles) + axis * (axis @ across) * (1 - np.cos(angles))
    off = np.degrees(np.arctan2(-out * ways[:, 0], -ways[:, 1])) - wanted
    return axis * angles[np.abs((off + 180) % 360 - 180).argmin(), 0]


def hand_hung(scene, action, side, some, frames, needed, turned_by, hang=None):
    """A hand of a clip turned as `hand_turn` says, half of it by the forearm, for a hand alone would be wrung off; and where its fingers point as `hang` has it (degrees off the vertical,
    aside and forward). A character without fingers keeps its hands."""
    knuckles = [side + "HandPinky1", side + "HandIndex1"]
    tip = next((side + name for name in ("HandMiddle4", "HandMiddle3") if side + name in scene.rig.data.bones), None)
    if tip is None or any(name not in scene.rig.data.bones for name in knuckles):
        return
    out = 1.0 if scene.joints()[side + "Arm"][0] > scene.joints()["Hips"][0] else -1.0

    def spots():
        found = {name: world[:, :3, 3].mean(axis=0) for name, world in bone_worlds(scene, action, some, {*needed, *knuckles, tip}).items()}
        return found[knuckles[1]] - found[knuckles[0]], found[side + "Hand"] - found[side + "ForeArm"], found[tip] - found[side + "Hand"]

    across, fore, fingers = spots()
    turn_in_world(scene, action, side + "ForeArm", frames, hand_turn(across, fore, out, turned_by) / 2, needed)
    if hang is not None:
        beside, before = np.tan(np.radians(hang))
        turn_in_world(scene, action, side + "Hand", frames, shortest_turn(spots()[2], (out * beside, -before, -1.0)), needed)
    across, _, fingers = spots()
    turn_in_world(scene, action, side + "Hand", frames, hand_turn(across, fingers, out, turned_by), needed)


def swung(carried, names, joint, degrees):
    """The bones `names` of `carried` (moments x 4 x 4) with the arm swung to the front by so many degrees about its `joint` (moments x 3)."""
    angle = -np.radians(degrees)
    turn, here, back = np.eye(4), np.tile(np.eye(4), (len(joint), 1, 1)), np.tile(np.eye(4), (len(joint), 1, 1))
    turn[1:3, 1:3] = (np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))
    here[:, :3, 3], back[:, :3, 3] = joint, -joint
    return {**carried, **{name: here @ turn @ back @ carried[name] for name in names}}


def arms_told(scene, aside, forward, turned_by=None, hang=None):
    """The arms of the clips where a character only stands, as the measures of somebody have them: `aside` and `forward`, for the upper arm and the forearm, how many degrees off the
    vertical, seen from the front and from the side. The mean of the clip comes there, and its sway stays. Where a hand or a forearm would come too near to the skin (HANG_ROOM_M) the
    arm swings a little to the front (HANG_FORE) and the elbow and the hand go out by the least that frees them (`arm_free`): opened at the shoulder as one, the arm of somebody with a
    belly had its hand far off the hip, which is narrower. `turned_by`, `hang`: how the hands are held (`hand_hung`).
    What the character came dressed in is no matter: who has measures is dressed anew after this step.
    Gives {(clip, side): (how far out the elbow went, and the hand, and how near to the skin the arm comes; metres)}."""
    import parle_clips
    import parle_rig

    ground, joints, found, fores = laid_on(scene, bare=True), scene.joints(), {}, []
    hands = {side: hand_points(scene, side) + hand_points(scene, side, fore=True) for side in SIDES}
    needed, unposed = hand_frames(scene, ground, hands)
    for action in scene.actions():
        if parle_clips.clip_name(action) not in parle_rig.STANDING:
            continue
        for side, hand in hands.items():
            curves = [scene.curves(action).get((side + name, "rotation_quaternion"), {}) for name in ("Arm", "ForeArm")]
            if min(len(axes) for axes in curves) < 4:
                continue
            frames, out = np.array([key.co[0] for key in curves[1][0].keyframe_points]), 1.0 if joints[side + "Arm"][0] > joints["Hips"][0] else -1.0
            some = frames[::max(1, len(frames) // 16)]
            gone, more_forward, mine = np.zeros(2), 0.0, {bone for bone, _ in hand}

            def needs(carried, worlds):
                """What each place of the arm needs to be free, and how far down the forearm it is."""
                places, off, slant = off_skin(carried, hand, bent(ground, carried), max(HANG_ROOM_M, 0) + 0.01)
                elbow, wrist = (worlds[side + name][:, 2, 3][:, None] for name in ("ForeArm", "Hand"))
                return ((HANG_ROOM_M - off) / np.maximum(slant, HANG_SLANT)).max(axis=0), ((elbow - places[:, :, 2]) / (elbow - wrist)).mean(axis=0), off.min()

            for turn in range(HANG_TRIES + 1):
                # The forearm goes along with the upper arm, and the rest by itself.
                for name, end, beside, before, more in zip(("Arm", "ForeArm"), ("ForeArm", "Hand"), aside, forward, (gone[0], gone[1] - gone[0])):
                    worlds = bone_worlds(scene, action, some, needed)
                    way = worlds[side + end][:, :3, 3] - worlds[side + name][:, :3, 3]
                    long, wanted = np.linalg.norm(way, axis=1, keepdims=True), np.array([np.tan(np.radians(beside)), -np.tan(np.radians(before + more_forward)), -1.0])
                    wanted = (wanted + (more * np.linalg.norm(wanted) / long.mean(), 0, 0)) * (out, 1, 1)
                    turn_in_world(scene, action, side + name, frames, shortest_turn((way / long).mean(axis=0), wanted), needed)
                if turn == 0 and turned_by is not None:
                    hand_hung(scene, action, side, some, frames, needed, turned_by, hang)
                worlds = bone_worlds(scene, action, some, needed)
                carried = {name: world @ unposed[name] for name, world in worlds.items()}
                need, along, near = needs(carried, worlds)
                if turn == 0 and need.max() >= HANG_STEP_M / 2:
                    shoulder, long = worlds[side + "Arm"][:, :3, 3], np.linalg.norm(worlds[side + "Hand"][:, :3, 3] - worlds[side + "Arm"][:, :3, 3], axis=1).mean()
                    costs = []
                    for degrees in HANG_FORE:
                        elbow, wrist = arm_free(*(needs(swung(carried, mine, shoulder, degrees), worlds)[:2] if degrees else (need, along)))
                        costs.append(elbow ** 2 + HANG_HAND * wrist ** 2 + (HANG_FORE_COUNTS * np.radians(degrees) * long) ** 2)
                    more_forward = HANG_FORE[int(np.argmin(costs))]
                    fores.append(more_forward)
                    if more_forward:
                        continue
                if turn == HANG_TRIES or need.max() < HANG_STEP_M / 2:
                    break
                gone += arm_free(need, along)
            found[action.name, side] = *gone, near
    if found:
        scene.say(f"arms hang by measures in {len({name for name, _ in found})} standing clips: {aside[0]:.0f} and {aside[1]:.0f} degrees aside, {forward[0]:.0f} and {forward[1]:.0f} forward; to be free",
                  "{:.0f} degrees more to the front, elbows {:.0f} and hands {:.0f} mm further out at the most; no hand nearer to the skin than {:.0f} mm".format(
                      max(fores, default=0), *(1000 * max(way[which] for way in found.values()) for which in (0, 1)), 1000 * min(way[2] for way in found.values())))
    return found


# The bones whose skin and clothes a hand may be laid on.
LAID_ON = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftUpLeg", "RightUpLeg")
# The one of them that the two next to it bend, and how much of a face has to follow it to be of its piece.
BENT, BENT_FROM = "Neck", 0.05


def laid_on(scene, bare=False):
    """What a hand may be laid on, bone by bone: {bone: (tree of the skin and the clothes that go with it, how far it reaches in each of WAYS,
    its middle and how far that is from its furthest corner)}, at rest; `bare`: without the clothes. A body bends little within a bone, so a place found on the piece of
    its bone at rest is the place in any pose. Not so the neck, for which this has what `bent` makes its trees from, in place of the tree."""
    from mathutils.bvhtree import BVHTree

    pieces = {bone: [] for bone in LAID_ON}
    for obj in [scene.body] + [obj for obj in scene.meshes if obj.name.startswith("Outfit") and not bare]:
        order = {group.index: LAID_ON.index(group.name) for group in obj.vertex_groups if group.name in LAID_ON}
        share = np.zeros((len(obj.data.vertices), len(LAID_ON)))
        for vertex in obj.data.vertices:
            for item in vertex.groups:
                if item.group in order:
                    share[vertex.index, order[item.group]] = item.weight
        if obj is scene.body:
            share[mouth_inside(scene)] = 0
        points, faces = scene.points(obj), scene.triangles(obj)[0]
        faces = faces[(share[faces].sum(axis=2) > 0.6).all(axis=1)]
        owner = share[faces].sum(axis=1).argmax(axis=1)
        # What goes with the neck in part, of the chest and under the jaw, is bent as well.
        owner[share[faces][:, :, LAID_ON.index(BENT)].mean(axis=1) > BENT_FROM] = LAID_ON.index(BENT)
        for index, bone in enumerate(LAID_ON):
            pieces[bone].append(np.hstack([points, share])[faces[owner == index]].reshape(-1, 3 + len(LAID_ON)))
    out = {}
    for bone, found in pieces.items():
        corners, index = np.unique(np.concatenate(found), axis=0, return_inverse=True)
        if len(corners):
            corners, share, faces = corners[:, :3], corners[:, 3:], index.reshape(-1, 3).tolist()
            middle = (corners.min(axis=0) + corners.max(axis=0)) / 2
            tree = (corners, share / share.sum(axis=1, keepdims=True), faces) if bone == BENT else BVHTree.FromPolygons(corners.tolist(), faces)
            out[bone] = tree, (corners @ WAYS.T).max(axis=0), middle, np.linalg.norm(corners - middle, axis=1).max()
    return out


def bent(ground, carried):
    """The pieces of `laid_on` for the moments of a clip. The neck has another shape at each: its points go with the chest and the head too, by
    their shares. A stiff one has a hand before the throat of a head turned aside 29 mm inside, where the skin has it 9 mm deep or lets it be,
    and the arm was thrown out of nothing. `carried` as for `how_deep`."""
    from mathutils.bvhtree import BVHTree

    if BENT not in ground:
        return ground
    (corners, share, faces), _, middle, size = ground[BENT]
    back, trees = np.linalg.inv(carried[BENT]), {}
    # In the axes of its own bone, as the others.
    places = sum(share[:, index, None] * (np.pad(corners, ((0, 0), (0, 1)), constant_values=1.0) @ (back @ carried[bone])[:, :3].transpose(0, 2, 1))
                 for index, bone in enumerate(LAID_ON) if share[:, index].any())

    def at(moment):
        if moment not in trees:
            trees[moment] = BVHTree.FromPolygons(places[moment].tolist(), faces)
        return trees[moment]

    return {**ground, BENT: (at, (places @ WAYS.T).max(axis=1), middle, size)}


def tree_at(tree, moment):
    """The tree of a piece of the body at that moment of the clip."""
    return tree(moment) if callable(tree) else tree


def by_bone(scene, obj, mine):
    """Those points of a mesh at rest by the bone each follows most: {bone: points n x 4}."""
    places, vertices, names, found = scene.points(obj), obj.data.vertices, {group.index: group.name for group in obj.vertex_groups}, {}
    for index in mine:
        most = max((item for item in vertices[int(index)].groups if names[item.group] in scene.rig.data.bones), key=lambda item: item.weight)
        found.setdefault(names[most.group], []).append((*places[index], 1.0))
    return {bone: np.array(points) for bone, points in found.items()}


def hand_points(scene, side, fore=False):
    """The points of the skin of a hand at rest that stand for it, one in each HAND_GRAIN_M of space, by the bone each follows most: [(bone,
    points n x 4)]. Taken by their order in the mesh they were most of them on the fingers, and the ball of a thumb went into a chest unseen.
    `fore`: those of the forearm behind it."""
    share = scene.share(scene.body, side + "Hand")
    mine = np.flatnonzero((scene.share(scene.body, side + "ForeArm") - share if fore else share) > 0.9)
    first = np.unique(np.floor(scene.points(scene.body)[mine] / HAND_GRAIN_M).astype(int), axis=0, return_index=True)[1]
    return list(by_bone(scene, scene.body, mine[first]).items())


def outermost(points, count, low=-1.0, high=1.0):
    """Those of the points (n x 4) that reach the furthest in one of `count` ways, spread over the sphere from the height `low` to `high`."""
    turn, up = np.pi * (3 - 5 ** 0.5) * np.arange(count), np.linspace(low, high, count)
    ways = np.stack([np.sqrt(1 - up ** 2) * np.cos(turn), np.sqrt(1 - up ** 2) * np.sin(turn), up], axis=1)
    return points[np.unique((points[:, :3] @ ways.T).argmax(axis=0))]


def sole_points(scene):
    """The points of the feet and the shoes that can be the lowest of a foot, whichever way it is turned, as `hand_points`."""
    found = []
    for obj in [scene.body] + [garment for garment in scene.garments if garment.name.startswith("Footwear")]:
        for side in SIDES:
            for bone, points in by_bone(scene, obj, np.flatnonzero(scene.share(obj, side + "Foot") > 0.9)).items():
                found.append((bone, outermost(points, 300, high=0.3)))
    return found


def bone_worlds(scene, action, frames, needed):
    """Where the bones `needed` stand at those frames of a clip, from its keys alone: {bone: frames x 4 x 4}. The clips of the cast have a
    key at each frame. To have Blender work out the character at each takes a hundred times as long, and there are 58 clips."""
    table, out = scene.curves(action), {}

    def moves(curve, still):
        keys = curve.keyframe_points
        return any(abs(keys[index].co[1] - still) > 1e-6 for index in (0, len(keys) // 2, -1))

    def read(bone, path, still):
        curves, columns = table.get((bone, path), {}), []
        # The file keys the place and the size of every bone, and only the hips use them: three keys of another bone tell.
        if path != "rotation_quaternion" and bone != "Hips" and not any(moves(curve, still[axis]) for axis, curve in curves.items()):
            return np.tile(np.asarray(still, float), (len(frames), 1))
        for axis, value in enumerate(still):
            keys = np.full((2, 2), value, np.float32)
            if axis in curves:
                keys = np.empty((len(curves[axis].keyframe_points), 2), np.float32)
                curves[axis].keyframe_points.foreach_get("co", keys.ravel())
            columns.append(np.interp(frames, keys[:, 0], keys[:, 1]))
        return np.stack(columns, axis=1)

    for bone in (bone for bone in scene.rig.data.bones if bone.name in needed):
        basis, rest = np.tile(np.eye(4), (len(frames), 1, 1)), np.array(bone.matrix_local)
        basis[:, :3, :3] = turned(read(bone.name, "rotation_quaternion", (1, 0, 0, 0))) * read(bone.name, "scale", (1, 1, 1))[:, None, :]
        basis[:, :3, 3] = read(bone.name, "location", (0, 0, 0))
        above = out[bone.parent.name] @ np.linalg.inv(np.array(bone.parent.matrix_local)) if bone.parent else np.array(scene.rig.matrix_world)
        out[bone.name] = above @ rest @ basis
    return out


def hand_frames(scene, ground, hands):
    """The bones it takes to say where those hands and that ground are in a clip, and for each the way back from its rest."""
    bones = scene.rig.data.bones
    used = {*ground, *(bone for hand in hands.values() for bone, _ in hand)}
    needed = used | {above.name for bone in used for above in bones[bone].parent_recursive}
    return needed, {name: np.linalg.inv(np.array(scene.rig.matrix_world) @ np.array(bones[name].matrix_local)) for name in needed}


def how_deep(carried, hand, ground):
    """How deep each point of a hand is inside the body: (where it is in the world, moments x points x 3; how deep, moments x points; and in
    which piece of `ground`, by its number, or -1). `carried` takes each bone, with all that follows it, from its rest to where it stands:
    {bone: moments x 4 x 4}."""
    posed = np.concatenate([points @ carried[bone].transpose(0, 2, 1) for bone, points in hand], axis=1)
    depth, piece = np.zeros(posed.shape[:2]), np.full(posed.shape[:2], -1)
    for number, (bone, (tree, reach, middle, size)) in enumerate(ground.items()):
        away = np.linalg.norm(posed[:, :, :3].mean(axis=1) - (carried[bone][:, :3, :3] @ middle + carried[bone][:, :3, 3]), axis=1)
        near = np.flatnonzero(away < size + 0.15)
        rest = (posed[near] @ np.linalg.inv(carried[bone][near]).transpose(0, 2, 1))[:, :, :3]
        for row, index in np.argwhere((rest @ WAYS.T < (reach if reach.ndim == 1 else reach[near][:, None])).all(axis=2)):
            point = rest[row, index]
            spot, normal, _, far = tree_at(tree, near[row]).find_nearest(point.tolist(), 0.08)
            under = float((np.array(spot) - point) @ np.array(normal)) if spot is not None else 0.0
            # Square under the nearest face: past an edge of the piece the nearest place is that edge, and the hand is not inside.
            if under > max(depth[near[row], index], 0.8 * (far or 0)):
                depth[near[row], index], piece[near[row], index] = under, number
    return posed[:, :, :3], depth, piece


def least_path(turns, headings):
    """Which of the `headings` to take at each moment, for the least turn over all of them together (`turns`, moments x headings, radians): a
    heading that goes over into another one costs HAND_VEER of the angle between the two."""
    veer = HAND_VEER * np.arccos(np.clip(headings @ headings.T, -1, 1))
    cost, came = turns[0], []
    for now in turns[1:]:
        over = cost[:, None] + veer
        came.append(over.argmin(axis=0))
        cost = over.min(axis=0) + now
    path = [int(cost.argmin())]
    for back in reversed(came):
        path.append(int(back[path[-1]]))
    return path[::-1]


def leaving(tree, point, way):
    """How far it is along `way` from a point inside a piece of the body to where that goes out of it through a face, or infinity: the faces that
    look the other way, as the lining of a collar, are passed."""
    gone = 0.0
    for _ in range(4):
        spot, normal, _, away = tree.ray_cast([at + gone * one for at, one in zip(point, way)], way)
        if spot is None:
            break
        gone += away
        if normal.dot(way) > 0:
            return gone
        gone += 1e-5
    return np.inf


def not_freed(was, now, left):
    """The moments at which a hand is better left where a clip has it (how deep it was and is at each, and those that were left before): the
    stretches, with what lies next to them, in which more than HAND_FREED of it is still in the body."""
    beside, out = round(HAND_EASE_S * HAND_PACE), np.array(left)
    still = np.flatnonzero((now >= HAND_SEEN_M) & ~out)
    for run in np.split(still, np.flatnonzero(np.diff(still) > 2 * beside) + 1) if len(still) else ():
        stretch = slice(max(run[0] - beside, 0), run[-1] + beside + 1)
        if now[stretch].sum() > HAND_FREED * was[stretch].sum():
            out[stretch] = True
    return out


def ways_out(places, depth, piece, carried, ground, shoulder):
    """How a hand that is inside the body leaves it, by the least turn about the `shoulder` (moments x 3): (from where, which way, how far) at
    each moment. While the hand is about there it keeps to one heading, as the piece it is in the most has it, or goes over into another by
    and by (`least_path`), for the turns of two moments that near run into each other (`eased`). The way to the nearest skin does not do: a
    finger half through the chest is as near to the back, and was pushed on, one moment to the front and the next to the back. The way is
    felt through all the pieces about, not alone those the hand is in: a neck is open above and below, and half the time no way led out."""
    start, way, far = np.zeros((len(depth), 3)), np.zeros((len(depth), 3)), np.zeros(len(depth))
    moments, bones = np.flatnonzero(depth.max(axis=1) > 0), list(ground)
    headings = WAYS / np.linalg.norm(WAYS, axis=1, keepdims=True)
    for run in np.split(moments, np.flatnonzero(np.diff(moments) > 2 * HAND_EASE_S * HAND_PACE) + 1) if len(moments) else ():
        frame = carried[bones[np.bincount(piece[run][piece[run] >= 0]).argmax()]][:, :3, :3]
        turns, found = np.zeros((len(run), len(headings))), {}
        for row, moment in enumerate(run):
            mine = np.flatnonzero(depth[moment] > 0)
            mine = places[moment, mine[::max(1, len(mine) // HAND_RAYS)]]
            out, leave = headings @ frame[moment].T, np.full((len(headings), len(mine)), np.inf)
            for bone, (tree, _, middle, size) in ground.items():
                back = np.linalg.inv(carried[bone][moment])
                points = mine @ back[:3, :3].T + back[:3, 3]
                if np.linalg.norm(points.mean(axis=0) - middle) < size + 0.15:
                    rays, points = (out @ back[:3, :3].T).tolist(), points.tolist()
                    leave = np.minimum(leave, [[leaving(tree_at(tree, moment), point, ray) for point in points] for ray in rays])
            reach = mine - shoulder[moment]
            lever = np.linalg.norm(np.cross(reach[None], out[:, None]), axis=2)
            turn = np.where(lever > 0.25 * np.linalg.norm(reach, axis=1), leave / np.maximum(lever, 1e-9), np.inf)
            worst = turn.argmax(axis=1)
            turns[row], found[row] = turn.max(axis=1), (mine[worst], out, leave[np.arange(len(headings)), worst])
        for row, (moment, best) in enumerate(zip(run, least_path(np.minimum(turns, 9.0), headings))):
            if np.isfinite(turns[row, best]):
                start[moment], way[moment], far[moment] = (values[best] for values in found[row])
    return start, way, far


def nearest_out(places, depth, piece, carried, ground, shoulder):
    """The other way out, as `ways_out` gives it: at each moment, from the deepest point of the hand straight to the skin that is nearest to it."""
    start, way, far, bones = np.zeros((len(depth), 3)), np.zeros((len(depth), 3)), np.zeros(len(depth)), list(ground)
    for moment in np.flatnonzero(depth.max(axis=1) > 0):
        mine = depth[moment].argmax()
        bone, start[moment], far[moment] = bones[piece[moment, mine]], places[moment, mine], depth[moment, mine]
        rest = np.linalg.solve(carried[bone][moment], np.append(start[moment], 1.0))[:3]
        out = carried[bone][moment, :3, :3] @ np.array(tree_at(ground[bone][0], moment).find_nearest(rest.tolist())[1])
        way[moment] = out / np.linalg.norm(out)
    return start, way, far


def how_near(carried, hand, ground, most=0.10):
    """The least way from a hand to the body over all those moments, in metres (0 for one that is inside, `most` for one that is further off).
    `carried` as for `how_deep`."""
    places, depth, _ = how_deep(carried, hand, ground)
    if depth.max() > 0:
        return 0.0
    least = most
    for bone, (tree, _, middle, size) in ground.items():
        back = np.linalg.inv(carried[bone])
        rest = places @ back[:, :3, :3].transpose(0, 2, 1) + back[:, None, :3, 3]
        for moment, index in np.argwhere(np.linalg.norm(rest - middle, axis=2) < size + least):
            spot, _, _, far = tree_at(tree, moment).find_nearest(rest[moment, index].tolist(), least)
            least = least if spot is None else min(least, far)
    return least


def read_keys(curves):
    """The keys of the curves of one bone: axes x keys x (frame, value)."""
    return np.array([[key.co[:] for key in curves[axis].keyframe_points] for axis in sorted(curves)])


def set_keys(curves, keys):
    """Writes the keys of the curves of one bone (axis by axis, each n x 2: frame and value)."""
    for axis, values in enumerate(keys):
        curves[axis].keyframe_points.foreach_set("co", values.ravel())
        curves[axis].update()


def turn_bone(scene, action, name, frames, turns):
    """Turns a bone in a clip about its joint by `turns` (at each of `frames`, an axis times its angle, in the axes of the bone above, or of the
    skeleton for one that hangs from none), and all that hangs from it. Gives the keys it had."""
    import toon_glb

    bone, curves = scene.rig.data.bones[name], scene.curves(action)[name, "rotation_quaternion"]
    keys = read_keys(curves)
    had = keys.copy()
    turn = np.stack([np.interp(keys[0, :, 0], frames, turns[:, axis]) for axis in range(3)], axis=1)
    turn = quaternions(turn)
    # A key is told from the rest of the bone itself: there, over to the axes of the bone above, and back.
    own = np.array((bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local).to_quaternion())
    turn = toon_glb.quaternion_times(own * (1, -1, -1, -1), toon_glb.quaternion_times(turn.T, np.tile(own, (len(turn), 1))))
    keys[:, :, 1] = toon_glb.quaternion_times(turn.T, keys[:, :, 1].T).T
    set_keys(curves, keys)
    return had


def lift_bone(scene, action, name, frames, up):
    """Lifts a bone in a clip by so much at each of `frames` (metres of the world)."""
    curves = scene.curves(action)[name, "location"]
    keys = read_keys(curves)
    # A key counts in the axes the bone rests with.
    axes = (np.array(scene.rig.matrix_world) @ np.array(scene.rig.data.bones[name].matrix_local))[:3, :3]
    for axis, way in enumerate(np.linalg.solve(axes, (0.0, 0.0, 1.0))):
        keys[axis, :, 1] += way * np.interp(keys[axis, :, 0], frames, up)
    set_keys(curves, keys)


def turn_in_world(scene, action, name, frames, turn, needed):
    """Turns a bone in a clip about its joint by one `turn` of the world (an axis times its angle), at each of `frames`. Gives the keys it had."""
    above = bone_worlds(scene, action, frames, needed)[scene.rig.data.bones[name].parent.name][:, :3, :3]
    return turn_bone(scene, action, name, frames, np.einsum("nba,b->na", above / np.linalg.norm(above[:, :, :1], axis=1, keepdims=True), np.asarray(turn, float)))


def floors(scene):
    """How high the lowest point of both feet is at each key of each clip: {clip: (frames, heights in metres)}."""
    soles, bones, out = sole_points(scene), scene.rig.data.bones, {}
    needed = {bone for bone, _ in soles} | {above.name for bone, _ in soles for above in bones[bone].parent_recursive}
    unposed = {bone: np.linalg.inv(np.array(scene.rig.matrix_world) @ np.array(bones[bone].matrix_local)) for bone, _ in soles}
    for action in scene.actions():
        slide = scene.curves(action).get(("Hips", "location"), {})
        if soles and len(slide) == 3:
            frames = np.array([key.co[0] for key in slide[0].keyframe_points])
            worlds = bone_worlds(scene, action, frames, needed)
            out[action.name] = frames, np.min([(points @ (worlds[bone] @ unposed[bone])[:, 2, :, None])[:, :, 0].min(axis=1) for bone, points in soles], axis=0)
    return out


# How fast the body goes up or down in a clip to keep its feet on the floor (metres a second): Carlos hopped 8 mm in one frame at every step.
LIFT_SPEED = 0.1


def slowed(values, times, speed):
    """The curve nearest to that one (its values at those times) that nowhere changes faster than `speed`. The ends of a loop stay together."""
    far = np.abs(times[:, None] - times)
    if abs(values[0] - values[-1]) < 1e-4:
        far = np.minimum(far, times[-1] - times[0] - far)
    return ((values - speed * far).max(axis=1) + (values + speed * far).min(axis=1)) / 2


def on_the_floor(scene, had, times):
    """Sets every clip as high again as its feet stood before (`floors`), times `times` for a body of another scale: a longer leg, or one that
    stands straighter, pushes its foot down, and the tip of a longer shoe goes deeper when the heel is up. Where one foot takes over from the
    other the body does not jump: it is lifted no faster than LIFT_SPEED, and that foot is a few millimetres off for as many frames.
    Gives how far a clip was off at the most, in metres."""
    now, most = floors(scene), 0.0
    for action in scene.actions():
        if action.name in had and action.name in now:
            frames, height = now[action.name]
            up = slowed(times * had[action.name][1] - height, frames / scene.fps, LIFT_SPEED)
            lift_bone(scene, action, "Hips", frames, up)
            most = max(most, float(np.abs(up).max()))
    scene.say(f"feet up to {1000 * most:.1f} mm off the height they had in a clip: set again")
    return most


# How near the ankles come to each other in a clip, as a share of the way between the hips, and how much further apart they stay the older
# somebody is (`age`, as WHO has it); how much room is left between the one leg and the other (metres); and the clips in which besides no foot
# goes over the line of the other.
STANCE, STANCE_AGE, LEG_ROOM_M, GAITS = 0.30, 0.10, 0.008, ("walk", "jog", "run")
# A leg is measured from this level down, in bands so high (metres), looked at from these ways along the floor, at so many moments of a clip.
LEG_FROM, LEG_BAND_M, LEG_MOMENTS = 0.8, 0.06, 40
LEG_WAYS = np.stack([np.cos(np.arange(90) * np.pi / 90), np.sin(np.arange(90) * np.pi / 90)], axis=1)
# How often the legs are brought nearer and measured again, and the least way that is worth it (metres); and from how much on (radians, over a
# clip) somebody turns round, and does not only sway.
LEG_ROUNDS, LEG_LEAST, LEG_HEADING = 6, 0.001, 0.8
# How far a leg may turn about its own line to keep its knee from going out, and the pelvis lean to the side for a leg that is too long once it
# stands nearer (radians).
KNEE_TURN, PELVIS_LEAN = 0.35, 0.055
# How near to each other both legs reach (metres) where the one takes over from the other as the one the hips go by.
LEG_SWITCH_M = 0.0015


def pressed(points, wide, deep):
    """The places of a band of cloth round a leg (n x 4) no wider and no deeper than so much, about its own middle: what hangs loose gives way to
    the other leg."""
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    times = np.minimum(1.0, np.array([wide, deep]) / np.maximum(high - low, 1e-9))
    return np.concatenate([(low + high) / 2 + (points[:, :2] - (low + high) / 2) * times, points[:, 2:]], axis=1)


def leg_bands(scene, limbs=1.0, shorts=True):
    """Each leg at rest from over the knee down, as skin, trousers and shoes show it, cut across in bands: {side: [(bone it goes with, points
    n x 4)]}. So short a piece is about as convex as it is seen from above, which a whole shin is not: a foot may stand under a calf. Clothes
    count no wider than the trousers of the table (`pressed`): by the hems of their shorts the men who wear some stood as wide as ever. Without
    `shorts` what ends over the calf does not count at all: it gives way (`thighs_clear`)."""
    joints, stature = scene.joints(), scene.marks().stature
    levels, out = Levels(joints, stature), {side: [] for side in SIDES}
    rows = np.array(FIGURE[scene.sex]["trousers"])
    seen = [scene.body] + [obj for obj in scene.garments if not obj.name.startswith("Acc_") and not is_skirt(scene.points(obj), scene.triangles(obj)[0], levels)]
    for obj in seen:
        high = scene.points(obj)[:, 2]
        if not shorts and obj.name.startswith("Outfit") and levels.leg(SIDES[0], high.min()) < 1.2:
            continue
        for side in SIDES:
            low = joints[side + "UpLeg"][2] * (1 - LEG_FROM) + joints[side + "Leg"][2] * LEG_FROM
            for bone, points in by_bone(scene, obj, np.flatnonzero((scene.share(obj, side + "UpLeg") > 0.9) & (high < low))).items():
                band = np.floor(points[:, 2] / LEG_BAND_M)
                for one in np.unique(band):
                    mine = points[band == one]
                    if obj.name.startswith("Outfit"):
                        level = levels.leg(side, mine[:, 2].mean())
                        mine = pressed(mine, *(np.interp(level, rows[:, 0], rows[:, column]) * limbs * stature / 1000 for column in (2, 4)))
                    out[side].append((bone, outermost(mine, 120)))
    return out


def legs_gap(carried, legs, across=None):
    """The least way from the one leg to the other at each moment of a clip, seen from above, between those of their bands (`leg_bands`) that
    are at one height (metres; less than 0: how far they are in each other). With `across` (moments x 2, the way from the right hip to the
    left one) the feet count at any height, and that way alone. `carried` as for `how_deep`."""
    ways = LEG_WAYS if across is None else np.concatenate([np.broadcast_to(LEG_WAYS, (len(across), *LEG_WAYS.shape)), across[:, None]], axis=1)
    least, most, low, high, foot = {}, {}, {}, {}, {}
    for side in SIDES:
        places = [points @ carried[bone].transpose(0, 2, 1) for bone, points in legs[side]]
        along = [place[:, :, :2] @ np.swapaxes(ways, -1, -2) for place in places]
        least[side], most[side] = (np.stack([pick(one, axis=1) for one in along], axis=1) for pick in (np.min, np.max))
        low[side], high[side] = (np.stack([pick(place[:, :, 2], axis=1) for place in places], axis=1) for pick in (np.min, np.max))
        foot[side] = np.array([bone[len(side):].startswith(("Foot", "Toe")) for bone, _ in legs[side]])
    left, right = SIDES
    over = least[left][:, :, None] - most[right][:, None]
    apart = np.maximum(over, least[right][:, None] - most[left][:, :, None])[..., :len(LEG_WAYS)].max(axis=3)
    beside = (low[left][:, :, None] < high[right][:, None]) & (low[right][:, None] < high[left][:, :, None])
    gap = np.where(beside, apart, np.inf).min(axis=(1, 2))
    if across is not None and foot[left].any() and foot[right].any():
        gap = np.minimum(gap, over[:, foot[left]][:, :, foot[right]][..., -1].min(axis=(1, 2)) + LEG_ROOM_M)
    return gap


def aims(way, to):
    """The least turns that take the headings `way` to the headings `to` (n x 3 each): an axis times its angle."""
    way, to = (some / np.linalg.norm(some, axis=1, keepdims=True) for some in (way, to))
    axis = np.cross(way, to)
    size = np.linalg.norm(axis, axis=1, keepdims=True)
    return axis / np.maximum(size, 1e-12) * np.arctan2(size, (way * to).sum(axis=1, keepdims=True))


def knee_kept(line, knee, wanted, aside):
    """The turn about the `line` from hip to ankle that takes the `knee` to where the one that is `wanted` is `aside`, and not further out (all of
    them from the hip, moments x 3): one that bends more goes where its foot points, and that is outwards. At most KNEE_TURN."""
    along = line / np.linalg.norm(line, axis=1, keepdims=True)
    dot = lambda one, two: (one * two).sum(axis=1)
    out = aside / np.maximum(np.linalg.norm(aside, axis=1, keepdims=True), 1e-9)
    off, goal = (some - dot(some, along)[:, None] * along for some in (knee, wanted))
    at, over, size = dot(off, out), dot(np.cross(along, off), out), np.linalg.norm(off, axis=1)
    first, half = np.arctan2(over, at), np.arccos(np.clip(dot(goal, out) / np.maximum(np.hypot(at, over), 1e-9), -1, 1))
    both = np.stack([(first + sign * half + np.pi) % (2 * np.pi) - np.pi for sign in (1, -1)])
    angle = np.take_along_axis(both, np.abs(both).argmin(axis=0)[None], axis=0)[0]
    # A straight leg has no side a knee could go to.
    return along * (np.clip(angle, -KNEE_TURN, KNEE_TURN) * smooth(size / np.linalg.norm(line, axis=1) / 0.06 - 0.3))[:, None]


def leaning(worlds, lean):
    """The turn of the pelvis that takes the hip of the left leg up over the other one by the angle `lean`, about the way the body faces (an axis
    times its angle, moments x 3), and where both hips are after it ({side: moments x 3})."""
    place = {name: worlds[name][:, :3, 3] for name in ("Hips", "LeftUpLeg", "RightUpLeg")}
    ahead = np.cross((place["LeftUpLeg"] - place["RightUpLeg"]) * (1, 1, 0), (0.0, 0.0, 1.0))
    turn = lean * ahead / np.linalg.norm(ahead, axis=1, keepdims=True)
    return turn, {side: place["Hips"] + np.einsum("nab,nb->na", turned(quaternions(turn)), place[side + "UpLeg"] - place["Hips"]) for side in SIDES}


def reaching(worlds, shift, hips):
    """The way from the hip of each leg (`hips`) to where its ankle is set over to by `shift`, and how much lower than that it comes to stand by a
    turn at the hip alone ({side: moments x 3}, {side: moments})."""
    to, lower = {}, {}
    for side in SIDES:
        hip, ankle = (worlds[side + name][:, :3, 3] for name in ("UpLeg", "Foot"))
        long = np.linalg.norm(ankle - hip, axis=1)
        # A leg that is held up level has no way in.
        share = smooth(((hip - ankle)[:, 2] / long - 0.3) / 0.3)
        to[side] = ankle - hips[side] + share[:, None] * shift[side]
        lower[side] = share * (-np.sqrt(np.maximum(long ** 2 - (to[side][:, :2] ** 2).sum(axis=1), 0)) - to[side][:, 2])
    return to, lower


def pelvis_lean(worlds, shift):
    """How far the pelvis is to lean for a clip in which the ankles are set over by `shift` (radians, the hip of the left leg up): what makes the one
    leg too long is shared as a person shares it, first in the pelvis and only the rest in the knee. The same all through the clip, so that it
    moves nothing."""
    lower = reaching(worlds, shift, leaning(worlds, 0.0)[1])[1]
    wide = np.linalg.norm((worlds["LeftUpLeg"] - worlds["RightUpLeg"])[:, :2, 3], axis=1)
    lean = float(np.clip(((lower["Right"] - lower["Left"]) / wide).mean(), -PELVIS_LEAN, PELVIS_LEAN))
    # A tenth of a degree is not worth its keys.
    return lean if abs(lean) > 0.002 else 0.0


def legs_moved(worlds, shift, hinges, lean=0.0):
    """Both legs with each ankle set over by `shift` ({side: moments x 3, level}), by a turn at the hip and one in the knee; a foot keeps the
    way it points. The pelvis leans by `lean` (`leaning`), and the spine is turned back from it. Gives the bones after it, and how each was
    turned in the world ({bone: moments x 3}: the shin before the thigh, thigh and spine back from the pelvis, the foot back from all).
    `hinges`: the axis of each knee in its shin.

    Both ankles go up or down by as much, which the hips then make good (`on_the_floor`): by what the leg takes that would reach the least far
    down, and the other one bends in the knee. Turned at the hip alone the foot that had stood out came lower than the one under the body, and
    that one hung 16 mm over the floor in the `idle` of Carlos."""
    done, place = dict(worlds), {name: bone[:, :3, 3] for name, bone in worlds.items()}
    pelvis, hips = leaning(worlds, lean)
    turns, (to, lower), over = {"Hips": pelvis, "Spine": -pelvis}, reaching(worlds, shift, hips), turned(quaternions(pelvis))
    done["Hips"], done["Spine"] = worlds["Hips"].copy(), worlds["Spine"].copy()
    done["Hips"][:, :3, :3] = over @ worlds["Hips"][:, :3, :3]
    done["Spine"][:, :3, 3] = place["Hips"] + np.einsum("nab,nb->na", over, place["Spine"] - place["Hips"])
    # The higher of the two, with no corner where that is now the one and now the other: there a knee bent within one frame.
    up = (lower["Left"] + lower["Right"]) / 2 + np.hypot((lower["Left"] - lower["Right"]) / 2, LEG_SWITCH_M)
    for side in SIDES:
        to[side][:, 2] += up
        way, thigh, shin = (place[side + end] - place[side + start] for end, start in (("Foot", "UpLeg"), ("Leg", "UpLeg"), ("Foot", "Leg")))
        hinge = (worlds[side + "Leg"][:, :3, :3] / np.linalg.norm(worlds[side + "Leg"][:, :3, :1], axis=1, keepdims=True)) @ hinges[side]
        dot = lambda one, two: (one * two).sum(axis=1)
        # How far the knee has to bend for the ankle to be as far from the hip as it is to be.
        level, least, most = dot(hinge, thigh) * dot(hinge, shin), dot(thigh, shin), dot(thigh, np.cross(hinge, shin))
        wanted = (dot(to[side], to[side]) - dot(thigh, thigh) - dot(shin, shin)) / 2 - level
        bend = hinge * (np.arctan2(most, least - level) + np.arccos(np.clip(wanted / np.hypot(least - level, most), -1, 1)))[:, None]
        after = np.einsum("nab,nb->na", turned(quaternions(bend)), shin)
        aim = aims(thigh + after, to[side])
        aim = joined(aim, knee_kept(to[side], *(np.einsum("nab,nb->na", turned(quaternions(turn)), thigh) for turn in (aim, aims(way, to[side]))), shift[side]))
        whole = joined(bend, aim)
        turns.update({side + "UpLeg": joined(aim, -pelvis), side + "Leg": bend, side + "Foot": -whole})
        for name, turn, at in (("UpLeg", aim, hips[side]), ("Leg", whole, hips[side] + np.einsum("nab,nb->na", turned(quaternions(aim)), thigh))):
            done[side + name] = worlds[side + name].copy()
            done[side + name][:, :3, :3] = turned(quaternions(turn)) @ worlds[side + name][:, :3, :3]
            done[side + name][:, :3, 3] = at
        for name in ("Foot", "ToeBase"):
            done[side + name] = worlds[side + name].copy()
            done[side + name][:, :3, 3] += hips[side] + to[side] - place[side + "Foot"]
    return done, turns


def legs_in(scene, age=0.0, limbs=1.0, stance=None):
    """The cast stands with its feet a foot apart, in every clip: the clips were made on a body that does. Both ankles are set in by as much
    (`legs_moved`), the same all through a clip, till where they pass nearest to each other they are STANCE (or `stance`) of the way between the hips apart, or
    the legs LEG_ROOM_M (`legs_gap`). So a foot that stands goes on standing: by one angle at the hip it slid 9 cm in `laughing`, where the hips
    sway. A clip where they come that near already keeps every key. Gives {clip: (how far apart the ankles are at the least, as a share of the
    way between the hips, before and after, the least way between the legs after, in metres, and how far the pelvis leans, in radians)}."""
    import parle_clips

    bones, goal, found = scene.rig.data.bones, STANCE + STANCE_AGE * min(max(age, 0), 1) if stance is None else stance, {}
    moved = [side + name for side in SIDES for name in ("UpLeg", "Leg", "Foot")]
    needed = {*moved, *(side + "ToeBase" for side in SIDES), "Hips", "Spine"}
    if not needed <= {bone.name for bone in bones}:
        return found
    needed |= {above.name for above in bones["Hips"].parent_recursive}
    legs, world = leg_bands(scene, limbs, stance is None), np.array(scene.rig.matrix_world)
    unposed = {name: np.linalg.inv(world @ np.array(bones[name].matrix_local)) for name in needed}
    straight = lambda bone: bone[..., :3, :3] / np.linalg.norm(bone[..., :3, :1], axis=-2, keepdims=True)
    # At rest a knee bends about the way across the body.
    hinges = {side: straight(world @ np.array(bones[side + "Leg"].matrix_local)).T @ (1.0, 0.0, 0.0) for side in SIDES}
    for action in scene.actions():
        curves, name = scene.curves(action), parle_clips.clip_name(action)
        if any(len(curves.get((bone, "rotation_quaternion"), {})) < 4 for bone in moved):
            continue
        frames = np.array([key.co[0] for key in curves["LeftUpLeg", "rotation_quaternion"][0].keyframe_points])
        worlds = bone_worlds(scene, action, frames, needed)
        across = (worlds["LeftUpLeg"] - worlds["RightUpLeg"])[:, :2, 3]
        wide = np.linalg.norm(across, axis=1)
        across = across / wide[:, None]
        # Which way the feet go in: the same one all along, but for somebody who turns round.
        heading = np.unwrap(np.arctan2(across[:, 1], across[:, 0]))
        heading = heading if np.ptp(heading) > LEG_HEADING else np.full(len(frames), heading.mean())
        out = np.column_stack([np.cos(heading), np.sin(heading), np.zeros(len(frames))])
        shifts = lambda near, some=slice(None): {"Left": -near * out[some], "Right": near * out[some]}
        some = slice(None, None, max(1, len(frames) // LEG_MOMENTS))
        few = {bone: moves[some] for bone, moves in worlds.items()}
        beside = across[some] if any(gait in name.lower() for gait in GAITS) else None
        keyed = all(len(curves.get((bone, "rotation_quaternion"), {})) == 4 for bone in ("Hips", "Spine"))

        def stand(near):
            """How far apart the ankles are at the least, and the legs, with each ankle set in by so much, and how far the pelvis leans for it."""
            lean = pelvis_lean(few, shifts(near, some)) if near and keyed else 0.0
            now = legs_moved(few, shifts(near, some), hinges, lean)[0] if near else few
            ankles = ((now["LeftFoot"] - now["RightFoot"])[:, :2, 3] * across[some]).sum(axis=1) / wide[some]
            return ankles.min(), legs_gap({bone: moves @ unposed[bone] for bone, moves in now.items()}, legs, beside).min(), lean

        first, room, lean = stand(0.0)
        near, last = 0.0, first
        for _ in range(LEG_ROUNDS):
            step = min((last - goal) * wide.mean(), room - LEG_ROOM_M) / 2
            if near + step < LEG_LEAST or abs(step) < LEG_LEAST / 2:
                break
            near += step
            last, room, lean = stand(near)
        if near:
            for bone, turn in legs_moved(worlds, shifts(near), hinges, lean)[1].items():
                if lean or bone in moved:
                    above = worlds[bones[bone].parent.name] if bones[bone].parent else np.tile(world, (len(frames), 1, 1))
                    turn_bone(scene, action, bone, frames, np.einsum("nba,nb->na", straight(above), turn))
        found[name] = first, last, room, lean
    if found:
        stands = found.get("idle") or next(iter(found.values()))
        scene.say(f"legs nearer in {sum(first - last > 1e-3 for first, last, *_ in found.values())} of {len(found)} clips: ankles {stands[0]:.2f} -> {stands[1]:.2f} of the way between the hips in idle,",
                  f"{1000 * stands[2]:.0f} mm between the legs, the pelvis leans by {np.degrees(stands[3]):.1f} degrees")
    return found


# Between two thighs that have come together: from how far beside the middle (metres) what is there gives way, how much room there is then, how
# fine the heights are told apart, and from which level of the leg to which it comes in: over that is the seat, where they are one.
BETWEEN_M, BETWEEN_ROOM_M, BETWEEN_STEP_M, BETWEEN_FROM = 0.04, 0.001, 0.02, (0.12, 0.26)


def drawn_aside(off, height):
    """How far the places of one leg go out (metres) for none of them to be past the middle between the two. `off`: how far beside it each of
    them is (less than 0: past it), `height`: how high. At each height all that is nearer than BETWEEN_M gives way, the less the further out it
    is: so they stay in their order, and no face turns over."""
    level = np.floor(height / BETWEEN_STEP_M).astype(int)
    level -= level.min()
    past = np.zeros(level.max() + 3)
    np.maximum.at(past, level + 1, np.where(off < BETWEEN_ROOM_M, BETWEEN_ROOM_M - off, 0))
    # Even from one height to the next, and nowhere less than it takes.
    past = np.max([np.roll(past, 1), past, np.roll(past, -1)], axis=0)
    past = (np.roll(past, 1) + 2 * past + np.roll(past, -1)) / 4
    past = np.interp(height / BETWEEN_STEP_M - np.floor(height / BETWEEN_STEP_M).min(), np.arange(len(past)) - 0.5, past)
    return past * np.clip((BETWEEN_M - off) / (BETWEEN_M + past), 0, None) ** 1.5


def thighs_clear(scene):
    """The insides of two thighs, and of the shorts round them, that would cross in the middle in `idle`, now that the legs stand together, go
    back to it (`drawn_aside`): seen from behind one leg of the shorts lay 16 mm over the other. A skirt hangs round both. Gives how far they
    were past the middle at the most, in metres."""
    import parle_clips

    bones, clip = scene.rig.data.bones, next((action for action in scene.actions() if parle_clips.clip_name(action) == "idle"), None)
    joints = scene.joints()
    if clip is None or any(side + name not in joints for side in SIDES for name in ("UpLeg", "Leg", "Foot")):
        return 0.0
    names = [name for name in ("Hips", "Spine", *(side + part for side in SIDES for part in ("UpLeg", "Leg", "Foot"))) if name in joints]
    needed, world = {*names} | {above.name for name in names for above in bones[name].parent_recursive}, np.array(scene.rig.matrix_world)
    worlds = bone_worlds(scene, clip, np.array([clip.frame_range[0]]), needed)
    carried = {name: worlds[name][0] @ np.linalg.inv(world @ np.array(bones[name].matrix_local)) for name in names}
    place = lambda name: worlds[name][0][:3, 3]
    across = (place("LeftUpLeg") - place("RightUpLeg")) * (1, 1, 0)
    across /= np.linalg.norm(across)
    # The middle is a line that goes down with the legs: a hip may be out over one of them.
    line = np.array([(place("Left" + name) + place("Right" + name)) / 2 for name in ("Foot", "Leg", "UpLeg")])
    levels, most = Levels(joints, scene.marks().stature), 0.0
    for obj in [scene.body] + [obj for obj in scene.garments if obj.name.startswith("Outfit")]:
        points, step = scene.points(obj), np.zeros((len(scene.points(obj)), 3))
        if obj is not scene.body and is_skirt(points, scene.triangles(obj)[0], levels):
            continue
        share = np.stack([scene.share(obj, name, children=False) for name in names], axis=1)
        posed = sum(share[:, index, None] * (points @ carried[name][:3, :3].T + carried[name][:3, 3]) for index, name in enumerate(names))
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            level = levels.leg(side, points[:, 2])
            mine = np.flatnonzero((scene.share(obj, side + "UpLeg") > 0.5) & (share.sum(axis=1) > 0.9) & (level > BETWEEN_FROM[0]) & (level < 1.9))
            if not len(mine):
                continue
            at = posed[mine] / share[mine].sum(axis=1, keepdims=True)
            middle = np.stack([np.interp(at[:, 2], line[:, 2], line[:, axis]) for axis in range(3)], axis=1)
            off = sign * (at - middle) @ across
            start, whole = BETWEEN_FROM
            out = drawn_aside(off, at[:, 2]) * smooth((level[mine] - start) / (whole - start))
            most = max(most, -float(off[level[mine] > whole].min(initial=0.0)))
            turn = carried[side + "UpLeg"][:3, :3]
            step[mine] = out[:, None] * sign * (np.linalg.inv(turn / np.linalg.norm(turn[:, 0])) @ across)
        if step.any():
            scene.move(obj, step)
    scene.say(f"the insides of the thighs were up to {1000 * most:.0f} mm past the middle between them in idle, now none")
    return most


def taken_out(scene, action, arm, hand, ground, frames, needed, unposed, rule, left=False, fore=()):
    """Turns an arm in a clip, round after round, by the way out that `rule` finds for its hand (`ways_out`, `nearest_out`). All of it together
    moves no part of the arm faster than HAND_SPEED, or than the hand goes there of itself, nor turns it faster than HAND_TURN_SPEED (`calmed`).
    `left`: the moments, of `frames`, at which the hand may stay where it is; `fore`: the points of the forearm. Gives what each round began with
    and the last ended with: [(how deep the hand is at each of `frames`, or more than it was where the arm pays too much for it, and the keys of
    the arm)]."""
    curves, rounds = scene.curves(action)[arm, "rotation_quaternion"], []
    had, total, second = read_keys(curves), np.zeros((len(frames), 3)), (frames[1] - frames[0]) / scene.fps
    for _ in range(HAND_ROUNDS + 1):
        worlds = bone_worlds(scene, action, frames, needed)
        carried, shoulder = {name: world @ unposed[name] for name, world in worlds.items()}, worlds[arm][:, :3, 3]
        places, depth, piece = how_deep(carried, hand, ground)
        deep, through = depth.max(axis=1), how_deep(carried, fore, ground)[1].max(axis=1) if fore else np.zeros(len(frames))
        if not rounds:
            # A bent arm has its wrist further from the shoulder than the fingers.
            along = np.concatenate([places, *(worlds[arm[:-3] + name][:, None, :3, 3] for name in ("ForeArm", "Hand"))], axis=1)
            lever = np.linalg.norm(along - shoulder[:, None], axis=2).max()
            most = np.minimum(np.maximum(np.linalg.norm(np.diff(places, axis=0), axis=2).max(axis=1), HAND_SPEED * second) / lever, HAND_TURN_SPEED * second)
            bound, was, was_through = max(HAND_FAR, HAND_FAR_TIMES * deep.max() / lever), deep, through
        # An arm turned too far makes another gesture, and a hand came out behind a neck with the forearm through it: no better than one that is
        # left where the clip has it.
        spoilt = (np.linalg.norm(total, axis=1) > bound) | (through > was_through + HAND_THROUGH_M)
        rounds.append((np.where(spoilt, np.maximum(deep, was) + HAND_SEEN_M, deep), read_keys(curves)))
        depth = np.where(np.reshape(left, (-1, 1)), 0.0, depth)
        if depth.max() < HAND_SEEN_M or len(rounds) > HAND_ROUNDS:
            break
        above = worlds[scene.rig.data.bones[arm].parent.name][:, :3, :3]
        above = above / np.linalg.norm(above[:, :, :1], axis=1, keepdims=True)
        start, way, far = rule(places, depth, piece, carried, ground, shoulder)
        asked = np.array([above[k].T @ swing(start[k] - shoulder[k], way[k], far[k] + HAND_OVER_M) if far[k] else np.zeros(3) for k in range(len(frames))])
        loop = np.abs(worlds[arm[:-3] + "Hand"][0] - worlds[arm[:-3] + "Hand"][-1]).max() < 0.01
        total = calmed(joined(total, eased(asked, round(HAND_EASE_S * HAND_PACE), loop)), most, loop)
        set_keys(curves, had)
        turn_bone(scene, action, arm, frames, total)
    return rounds


def hands_out(scene, but=()):
    """A hand that a clip lays on the chest or the hip lies inside a body of another build than the one the clip was made on: 60 mm deep in
    `thankful` on Lúcia before anything was changed, the fingers gone in the shirt. The upper arm gets, in that clip and about those
    moments alone, the least turn that brings the hand out to the skin or the cloth (`ways_out`). Where that does not free it, the way to
    the nearest skin is tried (`nearest_out`): in `terrified` two hands go round a neck and a head that turns between them, and no way holds
    for long. The best of all rounds stays, of those that put the hand nowhere deeper than it was. A stretch of the clip that nothing frees,
    as where a hand holds the other arm too, is left as it is, and the others are done without it (`not_freed`): what was tried there had
    the hand in the body for the rest of the clip. So is one that asks too much of the arm (HAND_FAR). A hand that touches nothing keeps every key, and so do the clips named in `but`.
    Gives {(clip, side): how deep a hand was and is, in metres}."""
    ground, hands, found = laid_on(scene), {side: hand_points(scene, side) for side in SIDES}, {}
    fores = {side: hand_points(scene, side, fore=True) for side in SIDES}
    needed, unposed = hand_frames(scene, ground, {side: hands[side] + fores[side] for side in SIDES})
    for action in scene.actions():
        if action.name in but:
            continue
        first, last = action.frame_range
        frames = np.linspace(first, last, max(3, int(np.ceil((last - first) / scene.fps * HAND_PACE)) + 1))
        carried = {name: world @ unposed[name] for name, world in bone_worlds(scene, action, frames, needed).items()}
        here = bent(ground, carried)
        for side, hand in hands.items():
            deep = how_deep(carried, hand, here)[1].max(axis=1)
            if deep.max() < HAND_SEEN_M:
                continue
            curves, best = scene.curves(action).get((side + "Arm", "rotation_quaternion"), {}), (deep, None)
            if len(curves) == 4:
                own, left = (deep, read_keys(curves)), np.zeros(len(frames), bool)
                for _ in range(HAND_TRIES):
                    tried = [own]
                    for rule in (ways_out, nearest_out):
                        set_keys(curves, own[1])
                        tried += taken_out(scene, action, side + "Arm", hand, here, frames, needed, unposed, rule, left, fores[side])
                        best = min((one for one in tried if one[0].max() <= deep.max()), key=lambda one: one[0][~left].sum())
                        if best[0][~left].max(initial=0.0) < HAND_SEEN_M:
                            break
                    more = not_freed(deep, best[0], left)
                    if (more == left).all():
                        break
                    left, best = more, own
                    if left.all():
                        break
                set_keys(curves, best[1])
            found[action.name, side] = float(deep.max()), float(best[0].max())
    if found:
        scene.say(f"a hand was inside the body in {len({name for name, _ in found})} clips, {1000 * max(was for was, _ in found.values()):.0f} mm at the most; now",
                  f"{1000 * max(now for _, now in found.values()):.0f} mm")
    return found


def apply(scene):
    """The step of the chain (`toon_pilot`)."""
    # No part of it gives a clip a new curve or takes one away, and there are thousands to go through: those of a clip are looked up once.
    with lent(scene, curves=cache(scene.curves)):
        drawn(scene)


def evened(scene, places):
    """The skin of a face evened out where the table says so (`even_weight`)."""
    points = scene.points(scene.body)
    weight = np.where(mouth_inside(scene), 0.0, even_weight(points, scene.marks(), places))
    scene.move(scene.body, scene.smoothed(scene.body, points, weight, EVEN_ROUNDS, keep_volume=False) - points)


def face_by_table(scene, at, who):
    """The face and the neck by the table of their sex (FACE), of which somebody goes part of the way, with what is their own on top of it."""
    mouth = mouth_level(scene, at)
    table = with_own(own_face(FACE[scene.sex], at, mouth, who["way"]), who, AGE[scene.sex], FEATURES[scene.sex])
    scene.warp(face_field(at, scene.kind, table, mouth))
    evened(scene, table["even"])
    scene.warp(neck_field(scene.marks(), scene.points(scene.body), table["neck"]))
    ears(scene)


def face_by_measures(scene, wanted):
    """The face, the skull and the top of the neck by the measures of their person (`toon_face`). What the source has of folds is evened out as in all the others, and what
    that takes off is given back. The ears are drawn anew, and the skull is made finer."""
    toon_face.given(scene, wanted)
    evened(scene, FACE[scene.sex]["even"])
    toon_face.softened(scene)
    face = toon_face.given(scene, wanted, (1.0, 1.0))
    left = toon_face.left_over(face, wanted)
    toon_face.grooved(scene)
    toon_face.nostrils(scene)
    toon_face.finer(scene, wanted)
    toon_face.nostrils_opened(scene)
    ears(scene) if wanted["ear"] is None else toon_face.ears(scene, wanted["ear"])
    toon_face.rounder(scene)
    scene.say("face by measures: {:.3f} eye distances off at the places ({:.3f} at the {}), {:.3f} along the lines ({:.3f} at {})".format(*left["named"], *left["far"]))


def drawn(scene):
    """All of the step, in its order. The face goes first, for the head that grows after it takes the new face along whole."""
    import parle_polish

    closed(scene)
    build, was, stood, neck = BUILD[scene.sex], scene.marks(), floors(scene), neck_long(scene)
    shape = shape_of(getattr(scene, "person", scene.name), scene.sex)
    if shape and not idle_pose(scene):
        shape = None
    if shape:
        # The head comes to its size here, where its shape keys grow along with it.
        heads = SHAPE_HEADS * shape["heads"]
    # Who has measures of their own has a stature too.
    tall = (shape or {}).get("stature", was.stature)
    shod = [hem_room(scene.points(obj)[leg], *rest) for obj, leg, *rest in trouser_legs(scene)]
    person = getattr(scene, "person", scene.name)
    who, measured = who_is(person, scene.old), toon_face.wanted_of(person)
    if measured:
        face_by_measures(scene, measured)
        if shape and "eyes" in shape:
            # All of a face is told in shares of how far the eyes are apart, so that has to be what it is with its person.
            at = scene.marks()
            heads = heads_by_eyes(at.unit, at.head, shape["eyes"])
    else:
        face_by_table(scene, was, who)
    if shape:
        build = {**build, "heads": heads, "shoulders": build["shoulders"] * heads / build["heads"]}
    neck, before = neck / was.stature, scene.points(scene.body)
    with lent(parle_polish, **followed_once()):
        # Who is drawn to measures, the face as well, has the neck of them from here on.
        far = (shape["joints"]["Head"][2] - shape["joints"]["Neck"][2]) / 1000 if shape and measured else None
        grow, girdle, lift = proportions(scene, build, neck * gone(neck, *build["neck"], OLD_WAY if scene.old else 1.0), far)
        # The bigger head stands higher: back to the stature the person is to have.
        times = tall / (scene.marks().stature + lift)
        scene.rig.scale = [value * times for value in scene.rig.scale]
        scene.rest()
        found = figure(scene, tall, lift * times, who.get("keep", 0.0), who.get("age", 0.0), who.get("limbs", 1.0))
        uncrumpled(scene, before)
    if shape:
        soft_pulls(scene)
    bare_chest(scene, tall)
    settled(scene, eyes=measured is None)
    if shape:
        apart = to_shape(scene, shape, girth_of(found, scene.sex, tall, who.get("own", 0.0)))
    else:
        scene.say("figure drawn by FIGURE:", "there is no table of builds here (toon_shape.py)" if shape_of(person, scene.sex) is None else "no clip shows how this one stands")
    lining_in(scene)
    hems(scene, shod)
    webs(scene)
    if shape:
        legs_in(scene, stance=shape["joints"]["Foot"][0] / shape["joints"]["UpLeg"][0] + apart)
    else:
        legs_in(scene, who.get("age", 0.0), who.get("limbs", 1.0))
    thighs_clear(scene)
    on_the_floor(scene, stood, times)
    arms_clear(scene)
    if shape and "hang" in shape:
        told = arms_told(scene, shape["hang"], shape["hang forward"], shape.get("hand turned"), shape.get("hand hang"))
    else:
        arms_hang(scene)
        told = {}
    hands_out(scene, {name for name, _ in told})
    now = scene.marks()
    under = lambda at, name: (at.middle - getattr(at, name))[2] / at.unit
    scene.say(f"head {grow:.2f} times its size, shoulders {girdle:.2f}: {was.heads:.2f} -> {now.heads:.2f} heads, {was.stature:.3f} -> {now.stature:.3f} m;",
              f"chin {under(was, 'chin'):.2f} -> {under(now, 'chin'):.2f} and nose {under(was, 'nose'):.2f} -> {under(now, 'nose'):.2f} eye distances under the eyes")
