"""
    License information: data/licenses/makehuman_license.txt

    Somebody told in words becomes numbers: those of a head and its eyes (as an entry of `toon_heads.TARGETS`), of its paint, and of a figure (as an entry of `toon_figure.FIGURES`). Numpy alone.

        entry(sex, years, "tall, slim, a little broad nose", tone="brown", eyes="dark", ...)      -> {"head", "eyes", "age", "paint", "figure", ...}
        of("ana")                                                                                -> the same for somebody of `toon_people.WORDS`
        fill()                                                                                   lays all of WORDS into the two tables; who was made by hand there stays

    Each word is one line of `WORDS`: which numbers it moves and by how much. "a little" is half of that, "very" one and a half; words add up (what is a factor multiplies), and `LIMITS` keeps the sum
    handsome. The years do the same by `YEARS`. The numbers of the words were chosen BY EYE on our own heads and figures, in December 2026, beginning with those of `toon_heads.PEOPLE` and of the people made by hand.
    The rows of `OWN` and the forms of `toon_heads` were turned, in coarse steps, until our heads came close to the 43 people of the owner's game: those were only looked at and measured beside ours on the
    owner's PC, as targets; no file, mesh, picture or table of them is in this repository.

    What a word may move (`head.<number>`, `more.<slider>`, `eyes.<number>`, `lips`, `figure.<number>`):
      head.*     a number of `toon_heads.STYLE`, added;      face    eight factors on the outline, from the chin up to the eyes (`toon_heads.LEVELS`)
      more.*     a slider of the face, added;                eye     size, opening, slant (up at the outer corner, down at the inner), gap, of the eyes;  brow   how much higher
      lips       a factor on how tall the lips are drawn (and how full they are; `cushion` a factor on that alone);    leg, arm, body, trunk...   see `figure_of`
"""
import copy
import functools
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]

MUCH = {"a little ": 0.5, "very ": 1.5}

# What all of the family share, laid over `toon_heads.STYLE` and `LOOK`: larger almond eyes that fill the face, wings and a round tip on every nose, lips with volume.
FAMILY = {
    # (What is said here is what a sex has over the common form of its heads, `toon_heads.FORM`: from the heads of Larissa and of Rafael, without what is theirs alone.)
    "female": dict(
        head={"nose": 0.450, "mouth": 0.820, "chin": 1.325, "wing": 0.172, "tip": 0.53, "corner": 0.328, "cheek": 0.07, "smile": 0.055, "chin_out": 0.140, "mouth_out": -0.170, "outline": (0.38, 0.555, 0.665, 0.7, 0.745, 0.84, 0.89, 0.94),
              "neck_tube": {"wide": (0.42, 0.43, 0.46, 0.57), "middle": (1.02, 1.02, 1.04, 1.04)}, "ear": {"tall": 0.74}, "relief": {"ground_tip": 0.53}},
        more={"nose_bridge": -0.45, "nose_root": -0.25, "nose_tip_big": 1.0, "nose_wings": 0.4, "lip_upper": 0.3, "lip_lower": 1.1},
        # (Less aslant than Larissa's, whose own that is.)
        eyes={"fold": (0.072, 0.0, 0.030, 0.0), "inner": (-0.257, -0.070), "outer": (0.294, -0.020), "brow": ((0.190, 0.360), (0.32, 0.419), (0.49, 0.461), (0.66, 0.443), (0.81, 0.380)), "brow_tall": (0.100, 0.100, 0.077, 0.044, 0.006)},
        lips=(0.080, 0.136)),
    "male": dict(
        # (`outline`, with `eyes_still`, is told before the lobe of the ear, about a ninth less than the face is broad with its sides.)
        head={"nose": 0.550, "mouth": 0.905, "chin": 1.435, "wing": 0.216, "tip": 0.545, "corner": 0.343, "cheek": 0.0, "smile": 0.045, "chin_out": 0.005, "chin_wide": 1.20, "mouth_out": -0.100,
              "outline": (0.65, 0.74, 0.84, 0.82, 0.835, 0.865, 0.86, 0.94), "neck_tube": {"wide": (0.63, 0.64, 0.69, 0.81)},
              "relief": {"ground": (0.62, 0.585, 0.48), "ground_tip": 0.545, "egg": {"ahead": (0.217, 0.286)}}},
        more={"lip_upper": -0.2, "lip_lower": 0.3, "jaw_corner": -0.2, "forehead_out": -0.2, "cheeks_full": -0.2},
        eyes={"brow": ((0.188, 0.347), (0.36, 0.401), (0.55, 0.449), (0.71, 0.432), (0.86, 0.365)), "brow_tall": (0.118, 0.119, 0.096, 0.050, 0.009)},
        lips=(0.074, 0.150))}

# The two figures a word begins from.
FIGURE = {
    "female": dict(
        seat=0.06, hips=0.14, nipped=0.255, slope=0.20, scale=1.125, slim=0.89, sink=0.35,
        measure=dict(waist=-0.45, bust=-0.65, shoulder=-0.70, neck=-0.70, hips=0.0, underbust=0.0),
        targets={"neck/neck-trans-backward": 0.3, "buttocks/buttocks-volume-decr": 0.45}, hip_wide=-0.35, hip_deep=-0.20,
        long=dict(thigh=1.04, shin=1.065, trunk=0.955, neck=0.88, shoulder=0.62, upperarm=0.96, forearm=0.96), size=dict(body=0.84, hand=0.88, foot=0.94),
        leg=((0.1, 0.117), (0.35, 0.101), (0.7, 0.0765), (1.0, 0.0535), (1.3, 0.0495), (1.65, 0.0360), (1.88, 0.0320), (2.1, 0.034)),
        arm=((0.2, 0.102), (0.5, 0.096), (0.95, 0.077), (1.25, 0.082), (1.6, 0.063), (1.9, 0.0455), (2.1, 0.038))),
    "male": dict(
        seat=0.28, slope=0.080, scale=1.125, hips=0.10, nipped=0.07, upright=0.8, sink=0.12,
        measure=dict(waist=0.25, bust=0.0, shoulder=0.10, neck=-0.55, hips=0.0, underbust=0.0),
        targets={"buttocks/buttocks-volume-decr": 0.8}, hip_wide=-0.60, hip_deep=-0.60,
        long=dict(thigh=1.04, shin=1.05, trunk=0.97, neck=0.98, shoulder=0.79, upperarm=1.0, forearm=1.0), size=dict(body=0.84, hand=0.90, foot=0.94),
        leg=((0.1, 0.092), (0.4, 0.078), (0.7, 0.068), (1.0, 0.0480), (1.3, 0.0490), (1.65, 0.0350), (1.88, 0.0310), (2.1, 0.033)),
        arm=((0.2, 0.108), (0.5, 0.091), (0.95, 0.077), (1.25, 0.079), (1.6, 0.059), (1.9, 0.0425), (2.1, 0.0415)))}


def face(*shares, **more):
    return dict(face=shares, **more)


WORDS = {
    # ---- the outline of the face
    "round face": face(1.10, 1.14, 1.15, 1.11, 1.06, 1.03, 1.01, 1.00, head=dict(chin=-0.035, cheek=0.02), more=dict(jaw_corner=-0.6, face_round=0.3)),
    "oval face": face(0.94, 0.95, 0.97, 0.99, 1.00, 1.00, 0.99, 0.98, head=dict(chin=0.03), more=dict(jaw_corner=-0.3)),
    "long face": face(1.00, 0.98, 0.96, 0.95, 0.95, 0.95, 0.95, 0.95, head=dict(chin=0.075, mouth=0.03, nose=0.02), more=dict(skull_high=0.12)),
    "narrow face": face(0.94, 0.93, 0.92, 0.93, 0.94, 0.95, 0.96, 0.96, head=dict(corner=-0.012), more=dict(skull_wide=-0.2)),
    "broad face": face(1.06, 1.07, 1.07, 1.06, 1.05, 1.04, 1.03, 1.03, more=dict(skull_high=-0.2)),
    "square face": face(1.19, 1.22, 1.17, 1.07, 1.03, 1.01, 1.00, 1.00, head=dict(chin_wide=0.10, corner_out=0.03), more=dict(jaw_corner=0.7, face_round=-0.3)),
    "heart-shaped face": face(0.88, 0.90, 0.94, 1.00, 1.04, 1.05, 1.03, 1.02, head=dict(chin=-0.02), more=dict(jaw_corner=-0.5, skull_wide=0.15)),
    "strong jaw": face(1.06, 1.07, 1.05, 1.02, 1.00, 1.00, 1.00, 1.00, head=dict(chin_wide=0.05, chin_out=0.01, corner_out=0.015), more=dict(jaw_corner=0.4)),
    "soft jaw": face(0.98, 0.96, 0.96, 0.98, 1.00, 1.00, 1.00, 1.00, more=dict(jaw_corner=-0.6)),
    "pointed chin": face(0.78, 0.84, 0.92, 0.98, 1.00, 1.00, 1.00, 1.00, head=dict(chin_wide=-0.14, chin=0.03)),
    "broad chin": face(1.18, 1.10, 1.04, 1.00, 1.00, 1.00, 1.00, 1.00, head=dict(chin_wide=0.18)),
    "short chin": face(1, 1, 1, 1, 1, 1, 1, 1, head=dict(chin=-0.045)),
    "long chin": face(0.98, 1, 1, 1, 1, 1, 1, 1, head=dict(chin=0.045, chin_out=0.01)),
    "double chin": face(1.14, 1.12, 1.07, 1.03, 1.00, 1.00, 1.00, 1.00, more=dict(under_chin=0.8)),
    "full cheeks": face(1.04, 1.10, 1.13, 1.12, 1.07, 1.02, 1.00, 1.00, head=dict(cheek=0.035), more=dict(cheeks_full=0.7, cheekbones_out=-0.4)),
    "hollow cheeks": face(1.01, 0.985, 0.96, 0.955, 0.975, 1.00, 1.00, 1.00, head=dict(cheek=-0.025), more=dict(cheeks_full=-0.3, cheekbones_out=0.15)),
    "high cheekbones": face(0.99, 0.97, 0.96, 0.98, 1.03, 1.05, 1.02, 1.00, more=dict(cheekbones_high=0.5, cheekbones_out=0.5)),
    "high forehead": dict(more=dict(forehead_high=0.3, skull_high=0.25)),
    # A head as a whole, eyes and all: the cartoon gives a slight body a large one.
    "large head": dict(head=dict(head=0.06)),
    "small head": dict(head=dict(head=-0.06)),
    "strong chin": dict(head=dict(chin_ahead=0.04)),
    "weak chin": dict(head=dict(chin_ahead=-0.04)),
    # ---- the nose
    "broad nose": dict(head=dict(wing=0.030), more=dict(nose_wings=0.4, nose_bridge_wide=0.3, nostrils=0.2)),
    "thin nose": dict(head=dict(wing=-0.034), more=dict(nose_bridge_wide=-0.5, nose_wings=-0.4, nose_tip_big=-0.5)),
    "long nose": dict(head=dict(nose=0.040, mouth=0.020, tip=0.05), more=dict(nose_bridge=0.3)),
    "short nose": dict(head=dict(nose=-0.045, mouth=-0.015), more=dict(nose_tip_up=0.15)),
    "small nose": dict(head=dict(nose=-0.012, wing=-0.008, tip=-0.025), more=dict(nose_tip_big=-0.1)),
    "large nose": dict(head=dict(nose=0.04, wing=0.035, tip=0.08), more=dict(nose_tip_big=0.5, nose_bridge=0.3)),
    "round nose": dict(head=dict(wing=0.012), more=dict(nose_tip_big=0.7, nose_wings=0.1)),
    "flat nose": dict(head=dict(tip=-0.06), more=dict(nose_bridge=-0.7, nose_root=-0.4, nose_bridge_wide=0.4)),
    "snub nose": dict(head=dict(nose=-0.025), more=dict(nose_tip_up=0.45, nose_bridge=-0.4)),
    # ---- the mouth
    "full lips": dict(lips=1.10, head=dict(mouth_out=0.015), more=dict(lip_upper=0.35, lip_lower=0.40)),
    "thin lips": dict(lips=0.80, more=dict(lip_upper=-0.4, lip_lower=-0.6)),
    "wide mouth": dict(head=dict(corner=0.045)),
    "small mouth": dict(head=dict(corner=-0.040)),
    "smiling mouth": dict(head=dict(smile=0.035, corner=0.015, cheek=0.015)),
    "stern mouth": dict(head=dict(smile=-0.045), brow=-0.012),
    # ---- eyes and brows
    "large eyes": dict(eye=dict(size=0.055, open=0.06), brow=0.015),
    "small eyes": dict(eye=dict(size=-0.09)),
    "narrow eyes": dict(eye=dict(open=-0.20)),
    "slanted eyes": dict(eye=dict(open=-0.07, slant=0.026)),
    "eyes set wide": dict(eye=dict(gap=0.028), head=dict(wing=0.008)),
    "deep-set eyes": dict(eye=dict(open=-0.06), more=dict(eyes_deep=0.45, brow_bone=0.3)),
    "marked brow bone": dict(more=dict(brow_bone=0.5), brow=-0.02),
    "low brows": dict(brow=-0.040),
    # ---- the ears
    "large ears": dict(head=dict(ears=0.07, ears_up=0.04), more=dict(ears_big=0.1)),
    "ears that stand off": dict(more=dict(ears_out=0.5)),
    # ---- the figure: `girth` of the limbs, `leg` and `arm` beside it, `trunk` how heavy the body is (0 lean, 1 stout), `belly` 0 to 1
    "slim": dict(figure=dict(girth=0.93, trunk=-0.12, shoulder=-0.22)),
    "thin": dict(figure=dict(girth=0.89, trunk=-0.25, shoulder=-0.40), face=(0.98, 0.97, 0.96, 0.96, 0.98, 1, 1, 1)),
    "athletic": dict(figure=dict(girth=1.03, arm=1.06, shoulder=0.30, trunk=-0.04, long=dict(shoulder=1.04))),
    "strong": dict(figure=dict(girth=1.08, arm=1.12, shoulder=0.40, trunk=0.12, neck=0.6, chest=0.4)),
    "full": dict(figure=dict(girth=1.12, trunk=0.55, neck=0.3), face=(1.03, 1.05, 1.05, 1.04, 1.02, 1, 1, 1)),
    "stout": dict(figure=dict(girth=1.24, trunk=0.80, slope=0.05, neck=0.8, belly=0.35, long=dict(thigh=0.94, shin=0.94)), face=(1.05, 1.07, 1.07, 1.05, 1.02, 1.01, 1, 1)),
    "round belly": dict(figure=dict(belly=0.72, trunk=0.10)),
    "deep chest": dict(figure=dict(chest=0.7)),
    "tall": dict(figure=dict(scale=1.045, long=dict(thigh=1.02, shin=1.02))),
    "short": dict(figure=dict(scale=0.945, long=dict(thigh=0.97, shin=0.97))),
    "long legs": dict(figure=dict(long=dict(thigh=1.035, shin=1.04, trunk=0.98))),
    "long trunk": dict(figure=dict(long=dict(thigh=0.90, trunk=1.10))),
    "thin legs": dict(figure=dict(leg=0.92)),
    "thick legs": dict(figure=dict(leg=1.12)),
    "thin arms": dict(figure=dict(arm=0.92)),
    "thick arms": dict(figure=dict(arm=1.12)),
    "short arms": dict(figure=dict(long=dict(upperarm=0.92, forearm=0.93))),
    "long arms": dict(figure=dict(long=dict(upperarm=1.05, forearm=1.05))),
    "broad shoulders": dict(figure=dict(shoulder=0.40, slope=0.18, long=dict(shoulder=1.09))),
    "narrow shoulders": dict(figure=dict(shoulder=-0.45, slope=0.02, long=dict(shoulder=0.94))),
    "sloping shoulders": dict(figure=dict(slope=0.05)),
    "slim waist": dict(figure=dict(waist=-0.35)),
    "broad hips": dict(figure=dict(hips=0.32)),
    "narrow hips": dict(figure=dict(hips=-0.25)),
    "small bust": dict(figure=dict(bust=-0.20)),
    "large bust": dict(figure=dict(bust=0.95)),
    "long neck": dict(figure=dict(neck=-0.15, long=dict(neck=1.18))),
    "short neck": dict(figure=dict(long=dict(neck=0.80))),
    "thick neck": dict(figure=dict(neck=0.6)),
}

# How far a sum may go: (least, most) of a number of the head, a slider, the eyes and the figure.
LIMITS = {
    "head": {"nose": (0.36, 0.64), "mouth": (0.72, 1.00), "chin": (1.22, 1.66), "wing": (0.130, 0.280), "tip": (0.45, 0.70), "corner": (0.280, 0.440), "cheek": (-0.07, 0.19), "ears": (0.8, 1.35), "smile": (0.010, 0.125),
             "chin_wide": (0.80, 1.40), "corner_out": (-0.02, 0.06)},
    "more": (-1.4, 1.8),
    "eye": {"size": (-0.13, 0.09), "open": (-0.30, 0.12), "slant": (-0.045, 0.045), "gap": (0.0, 0.05), "lid": (-1.0, 1.5), "top": (-0.06, 0.03)},
    "brow": (-0.055, 0.03), "lips": (0.62, 1.40), "cushion": (0.55, 1.40),
    "figure": {"girth": (0.82, 1.38), "leg": (0.82, 1.20), "arm": (0.82, 1.22), "trunk": (-0.40, 1.0), "belly": (0.0, 1.35), "shoulder": (-0.85, 0.60), "waist": (-0.5, 0.3), "neck": (-0.3, 1.5), "scale": (0.90, 1.09),
               "slope": (0.0, 0.24), "chest": (0, 1), "hips": (-0.4, 0.7), "bust": (-0.3, 1.2)}}
# A nose of a woman is narrower, and "broad" as much less of it.
WING_OF_WOMEN = 0.6
# Numbers of a head no table tells, where they do nothing.
NOTHING = {"chin_ahead": 0.0, "neck_size": 1.0, "low_cheeks": 0.0, "apples": 0.0, "beside_chin": 0.0, "chin_square": 0.0, "beside_nose": 0.0, "beside_eyes": 1.0, "bridge": 0.0}
# And these so much more or less than the family's.
AROUND = {"chin_out": 0.08, "mouth_out": 0.05}
# The breadth of the lower face against the family's, at the most and at the least, from the chin up to the eyes.
OUTLINE = (np.array((0.60, 0.52, 0.62, 0.72, 0.80, 0.84, 0.90, 0.94)), np.array((1.90, 1.90, 1.80, 1.60, 1.45, 1.28, 1.10, 1.04)))
# How much of what a face is broader at the height of the eyes than the family's the eyes are larger.
SPREAD = 0.5

# What the years do: at each age how far the skin goes to MakeHuman's old one, the lines, and how much of `OLD` there is.
YEARS = ((30, 0.0, 0.0, 0.0), (40, 0.10, 0.10, 0.15), (50, 0.24, 0.32, 0.45), (60, 0.42, 0.60, 0.75), (70, 0.58, 0.85, 1.0), (85, 0.75, 1.0, 1.15))
# Who is young has larger eyes, a shorter lower face and fuller cheeks: all of it up to eighteen, nothing from thirty on.
YOUNG = dict(head=dict(chin=-0.055, mouth=-0.015, cheek=0.030, tip=-0.02), more=dict(jaw_corner=-0.3, cheeks_full=0.35), eye=dict(size=0.055, open=0.05), brow=0.010, face=(0.95, 0.98, 1.03, 1.05, 1.03, 1.0, 1.0, 1.0))
# What makes a face old or hard is said softer of the young, and of women.
HARD, OF_WOMEN = {"hollow cheeks", "long chin", "strong jaw", "large ears", "long face", "long nose"}, 0.66
OLD = dict(head=dict(ears=0.05, nose=0.030, tip=0.04, cheek=0.01, smile=0.010), more=dict(jaw_corner=-0.5, under_chin=0.35, nose_tip_big=0.3, nose_tip_up=-0.2, lip_upper=-0.35, lip_lower=-0.25), lips=0.88,
           eye=dict(size=-0.055, open=-0.12, slant=-0.022), face=(1.05, 1.07, 1.06, 1.03, 1.0, 0.99, 0.99, 1.0), figure=dict(slope=0.02, shoulder=-0.15, trunk=0.08))


# What no words tell and yet makes everybody somebody else: a little of each of these, more or less, thrown by the words and the years themselves, so that the same words always give the same person.
CHANCE = dict(head=dict(nose=0.030, chin=0.055, wing=0.018, tip=0.045, corner=0.024, cheek=0.026, ears=0.08, chin_wide=0.05, smile=0.010),
              more=dict(nose_tip_up=0.25, nose_bridge=0.30, nose_tip_big=0.25, cheekbones_out=0.25, skull_high=0.25, lip_upper=0.20, jaw_corner=0.25), eye=dict(size=0.036, open=0.08, slant=0.020, gap=0.012))


def thrown(sex, years, line):
    """The row of `CHANCE` of these words."""
    throw = np.random.default_rng(zlib.crc32(f"{sex} {years} {line}".encode()))
    out = {group: {name: much * throw.uniform(-1, 1) for name, much in some.items()} for group, some in CHANCE.items()}
    # The outline goes in and out in one slow wave, not at each height for itself.
    low, high = throw.uniform(-0.05, 0.05, 2)
    return {**out, "face": np.exp(np.interp(np.arange(8), (0, 3, 7), (low, high, 0))), "brow": 0.018 * throw.uniform(-1, 1), "lips": np.exp(0.08 * throw.uniform(-1, 1))}


def told(line):
    """[(word, how much of it)] of a line of words; whoever says one that is not known hears of it."""
    out = []
    for one in filter(None, (part.strip() for part in line.split(","))):
        much = next((share for begins, share in MUCH.items() if one.startswith(begins)), 1.0)
        word = re.sub("^(" + "|".join(MUCH) + ")", "", one)
        if word not in WORDS:
            raise KeyError(f"`{word}` is no word for a person here: there are {', '.join(sorted(WORDS))}")
        out.append((word, much))
    return out


FACTORS = {"girth", "leg", "arm", "scale"}


def summed(parts):
    """What some lines of the table (each with how much of it) come to: what is added added, what is a factor multiplied."""
    out = dict(head={}, more={}, eye={}, figure={}, long={}, face=np.zeros(8), lips=0.0, cushion=0.0, brow=0.0)
    for row, much in parts:
        for group in ("head", "more", "eye"):
            for name, value in row.get(group, {}).items():
                out[group][name] = out[group].get(name, 0.0) + much * value
        for name, value in row.get("figure", {}).items():
            if name == "long":
                for part, times in value.items():
                    out["long"][part] = out["long"].get(part, 0.0) + much * np.log(times)
            else:
                out["figure"][name] = out["figure"].get(name, 0.0) + much * (np.log(value) if name in FACTORS else value)
        out["face"] += much * np.log(row.get("face", np.ones(8)))
        out["lips"] += much * np.log(row.get("lips", 1.0))
        out["cushion"] += much * np.log(row.get("cushion", 1.0))
        out["brow"] += much * row.get("brow", 0.0)
    out["figure"] = {name: np.exp(value) if name in FACTORS else value for name, value in out["figure"].items()}
    return out


def aged(years):
    """(how far the skin goes to the old one, the lines, how much of OLD) at that age."""
    rows = np.array(YEARS)
    return tuple(float(np.interp(years, rows[:, 0], rows[:, column])) for column in (1, 2, 3))


# (A whole number is a count, of lashes or lights, and stays one.)
rounded = lambda value, places=4: value if type(value) is int else tuple(rounded(one, places) for one in value) if isinstance(value, (tuple, list, np.ndarray)) else round(float(value), places)


def nose_told(relief, said):
    """The bodies of a nose (`relief` of `toon_relief`) as the sliders of a nose say it. The sliders themselves stay with the net the nose is laid from: turned there, a long nose had its bridge stand out further than
    its tip, and what was laid tore."""
    much = lambda name: float(np.clip(said.get(name, 0.0), -1.5, 1.5))
    out, body = dict(relief), dict(relief["nose"])
    high, ahead = out["root_at"]
    out["root_at"] = (high, ahead + 0.030 * much("nose_bridge") + 0.030 * much("nose_root"))
    out["hollow"] = out["hollow"] - 0.08 * much("nose_bridge")
    body["ridge"] = tuple(one * (1 + 0.30 * much("nose_bridge_wide")) for one in body["ridge"])
    if body.get("bell"):
        body["bell"] = tuple((down, front * (1 + 0.30 * much("nose_bridge_wide")), *rest) for down, front, *rest in body["bell"])
    body["tip_size"] = tuple(one * (1 + share * much("nose_tip_big")) for one, share in zip(body["tip_size"], (0.12, 0.06, 0.12)))
    body["wing_size"] = tuple(one * (1 + share * much("nose_wings")) for one, share in zip(body["wing_size"], (0.14, 0.05, 0.10)))
    body["nostril"] = tuple(one * (1 + 0.25 * much("nostrils")) for one in body["nostril"])
    if body.get("nostril_rim"):
        # (`nostrils_back`: under a nose whose tip hangs far over its wings the openings lie further back, or the skin beside them was laid over itself.)
        body["nostril_rim"] = tuple(one + 0.030 * much("nostrils_back") * (number == 1) for number, one in enumerate(body["nostril_rim"]))
    out["wing_up"] = out["wing_up"] - 0.030 * much("nose_tip_up")
    # A hollow bridge: the nose of a child, that turns up at its end.
    out["hollow"] = out["hollow"] + 0.40 * much("nose_hollow")
    return {**out, "nose": body}


OF_A_NOSE = ("nose_bridge", "nose_root", "nose_bridge_wide", "nose_tip_big", "nose_tip_up", "nose_wings", "nostrils", "nostrils_back", "nose_hollow")


def no_roll(outline, form):
    """An outline that nowhere under the cheeks is much broader against the form's than right above: there a roll lay round the jaw like the strap of a helmet. And from one level to the next it changes
    softly: a face told broad at one and narrow at the next had a furrow from the corner of the mouth to the ear."""
    out = np.array(outline) / form
    out[:-1] = (np.r_[out[0], out[:-2]] + 2 * out[:-1] + out[1:]) / 4
    for level in (3, 2, 1, 0):
        out[level] = min(out[level], 1.12 * out[level + 1])
    return out * form


def head_of(sex, total):
    """The numbers of the head, as `toon_heads.STYLE` has them."""
    import toon_heads

    family, limits = {**FAMILY[sex], "head": toon_heads.on_form(sex, {**FAMILY[sex]["head"], "more": FAMILY[sex]["more"]})[0]}, dict(LIMITS["head"])
    family["more"] = family["head"].pop("more")
    limits.update({name: (family["head"][name] - much, family["head"][name] + much) for name, much in AROUND.items()})
    start = {**toon_heads.STYLE[sex], **family["head"]}
    out = dict(family["head"])
    for name, value in total["head"].items():
        out[name] = start.get(name, NOTHING.get(name)) + value
    out = {name: float(np.clip(value, *limits[name])) if name in limits else value for name, value in out.items()}
    out["outline"] = no_roll(np.array(family["head"]["outline"]) * np.clip(np.exp(total["face"]), *OUTLINE), np.array(out["relief"]["egg"]["as"]))
    total = {**total, "more": {name: value for name, value in total["more"].items() if name not in OF_A_NOSE}, "nose": {name: value for name, value in total["more"].items() if name in OF_A_NOSE}}
    out["relief"] = nose_told(out["relief"], total["nose"])
    if sex == "male":
        # The skin between jaw and ear is evened out longer.
        out["even"] = 18
    else:
        # The underside of the jaw stays where it is in a long face: only the chin goes down.
        out["relief"] = {**out["relief"], "egg": {**out["relief"]["egg"], "lower": rounded(0.13 - 0.38 * (max(out["chin"], out["mouth"] + 0.42) - 1.22))}}
    # Nose, mouth and chin keep their distances, or the nose stands on the lip and the lip on the chin.
    out["mouth"] = max(out["mouth"], out["nose"] + 0.30)
    out["chin"] = max(out["chin"], out["mouth"] + 0.42)
    # A mouth no broader than the face there has room for, and teeth as broad as the mouth.
    out["corner"] = min(out["corner"], 0.60 * out["outline"][3])
    out["teeth"] = float(np.clip(0.74 + 2.0 * (out["corner"] - 0.31), 0.60, 0.95))
    out["more"] = {name: rounded(np.clip(family["more"].get(name, 0.0) + total["more"].get(name, 0.0), min(LIMITS["more"][0], family["more"].get(name, 0.0)), LIMITS["more"][1])) for name in sorted({*family["more"], *total["more"]})}
    if sex == "male":
        # Farther than so far these two pull a dent and a corner into the skin under the lobe of the ear.
        out["more"]["jaw_corner"], out["more"]["under_chin"] = max(out["more"].get("jaw_corner", 0.0), -0.5), min(out["more"].get("under_chin", 0.0), 0.6)
    # A tower of a skull is nobody's: what lengthens the forehead comes together in one number.
    out["more"]["skull_high"] = min(out["more"].get("skull_high", 0.0), 0.20)
    # Each lip a cushion as much taller and thicker than the form's as it is painted taller, and `cushion` times that.
    much = np.ones(2) * np.clip(np.exp(total["lips"] + total["cushion"]), *LIMITS["cushion"])
    out["relief"] = {**out["relief"], "upper": rounded(much[0] * np.array(out["relief"]["upper"])), "lower": rounded(much[1] * np.array(out["relief"]["lower"]))}
    return {name: value if isinstance(value, dict) else rounded(value) if name not in ("nostril", "nose_soft", "even", "smooth") else value for name, value in out.items()}


def eyes_of(sex, total, outline, brows):
    """The numbers of the eyes, as `toon_heads.LOOK` has them. `brows`: thick, arch, as the table of the people tells them."""
    import toon_heads

    base = toon_heads.on_form(sex, None, FAMILY[sex]["eyes"])[1]
    eye = {name: float(np.clip(total["eye"].get(name, 0.0), *LIMITS["eye"][name])) for name in LIMITS["eye"]}
    size, tall = 1 + eye["size"], (1 + eye["size"]) * (1 + eye["open"])
    # The gap goes from the inner corner; what the eye loses there the outer one does not.
    inner, outer = np.array(base["inner"]) * size + (eye["gap"], -0.7 * eye["slant"]), np.array(base["outer"]) * size + (0.3 * eye["gap"], eye["slant"])
    # In a broad face the eyes are a little larger, in a narrow one smaller.
    more = float(np.clip(1 + SPREAD * (outline[-1] / FAMILY[sex]["head"]["outline"][-1] - 1), 0.96, 1.04))
    inner, outer = inner * (1 + 0.6 * (more - 1), 1), outer * (more, 1)
    tall *= 1 + 0.6 * (more - 1)
    # No larger than so much over the family's: the place cut for an eye into the skin ends there, and a larger one tore its rim.
    most = 1.045
    outer = np.minimum(outer, (most * base["outer"][0], 9))
    inner = np.maximum(inner, (most * base["inner"][0], -9))
    tall = min(tall, 1.06)
    out = {"ball": base["ball"] * min((1 + 0.8 * eye["size"]) * (1 + 0.6 * (more - 1)), 1.03), "inner": inner, "outer": outer, "top": (base["top"][0] * tall + eye["top"], *base["top"][1:]), "foot": (base["foot"][0] * tall, *base["foot"][1:]),
           "thick": base["thick"], "iris": base["iris"] * (1 + 0.8 * eye["size"]) * (1 + 0.35 * eye["open"]), "gaze": base["gaze"]}
    out.update({name: value for name, value in base.items() if name not in out})
    # (`top`: how much higher the upper lid stands, the lower one staying where it is; `lid`: how much of the upper lid shows between its edge and the fold over it: 1 a high one with a deep round fold, -1 next to none.)
    out["fold"] = (max(base["fold"][0] + 0.050 * eye["lid"], 0.035), *base["fold"][1:])
    places = np.array(base["brow"])
    # The arch is what a brow rises over the line between its ends.
    line = np.interp(places[:, 0], places[[0, -1], 0], places[[0, -1], 1])
    places[:, 1] = line + (places[:, 1] - line) * (1 + 1.3 * (brows.get("arch", 1.0) - 1)) + np.clip(total["brow"], *LIMITS["brow"]) + 0.6 * (out["top"][0] - base["top"][0])
    places[:, 1] += np.linspace(-0.3, 0.5, 5) * eye["slant"]
    # What somebody has of their own: `up` the whole brow higher, `rise` its outer end more than the inner one, `broad` all of it, `full` how much of its height it keeps past the middle.
    places[:, 1] += brows.get("up", 0.0) + brows.get("rise", 0.0) * np.linspace(-0.5, 0.5, 5)
    out["brow"] = places
    out["brow_tall"] = np.array(base["brow_tall"]) * brows.get("thick", 1.0) * brows.get("broad", 1.0) * brows.get("full", 1.0) ** np.array((0, 0, 1, 1.5, 1))
    return {name: rounded(value) for name, value in out.items()}


# What the tones of the table are on our heads (`TONED`, the same for the darkest and the fairest): the light of the photographs makes them yellow and deep, so they are lighter and lean to red. The lips and the
# cheeks are factors on that tone, by its red (`BY_TONE`): a little redder than the skin on the dark, rose on the fair, never brown.
BY_TONE = (130, 186, 200, 228, 232, 236)
TONED = (1.05, 1.035, 1.155)
UPPER_LIP = {"female": np.array([(1.08, 0.84, 1.00), (0.98, 0.77, 0.82), (0.95, 0.76, 0.79), (0.87, 0.67, 0.68), (0.86, 0.655, 0.67), (0.85, 0.65, 0.67)]),
             "male": np.array([(1.04, 0.85, 0.95), (0.97, 0.81, 0.84), (0.95, 0.815, 0.84), (0.88, 0.735, 0.75), (0.875, 0.725, 0.74), (0.875, 0.725, 0.74)])}
BLUSH = np.array([(1.10, 0.86, 0.90), (1.03, 0.82, 0.84), (1.01, 0.80, 0.78), (0.99, 0.74, 0.73), (0.98, 0.72, 0.70), (0.965, 0.70, 0.67)])
# The lower lip is the skin with so much light peach in it, less on the dark; and nothing on a head is pure black: at the least this brown, a brow, a lock and what is painted under them.
PEACH, MIXED = np.array([258, 146, 149]), (0.30, 0.62, 0.60, 0.55, 0.55, 0.55)
LOWER_LIP = {"female": np.array([(0.98, 0.93, 0.96), (0.98, 0.97, 0.97), (1.00, 1.00, 0.96), (0.99, 1.00, 0.97), (0.99, 1.00, 0.97), (0.99, 1.01, 0.98)]),
             "male": np.array([(1.05, 0.99, 1.02), (1.04, 1.00, 1.00), (1.04, 1.02, 0.99), (1.00, 0.98, 0.965), (1.00, 0.98, 0.97), (1.00, 0.98, 0.97)])}
LEAST_BROW, LEAST_HAIR, LEAST_SCALP = (0.225, 0.140, 0.095), (54, 37, 28), (42, 28, 22)


def paint_of(sex, total, lines, tone, eyes, brow, blush=0.5, beard=None, freckles=0, tint=(1, 1, 1)):
    import toon_heads
    import toon_people

    skin = np.array(toon_people.TONES[tone], float)
    of_tone = lambda table: np.array([np.interp(toon_people.TONES[tone][0], BY_TONE, column) for column in table.T])
    skin = np.minimum(skin * TONED, 250)
    inner, outer = (np.array(colour, float) / 255 for colour in toon_people.EYES[eyes])
    lip = skin + (1.0 if sex == "female" else float(np.interp(toon_people.TONES[tone][0], (172, 228), (0.92, 0.72)))) * float(np.interp(toon_people.TONES[tone][0], BY_TONE, MIXED)) * (PEACH - skin)
    lip, upper = lip * of_tone(LOWER_LIP[sex]) * np.array(tint), skin * of_tone(UPPER_LIP[sex]) * np.sqrt(tint)
    much = np.ones(2) * np.clip(np.exp(total["lips"]), *LIMITS["lips"])
    tall = np.array(FAMILY[sex]["lips"]) * much
    # The red of each lip as much taller than the family's as its cushion is.
    way = toon_heads.PAINT[sex]["lip_way"]
    # (Where hair stands round the lips they are red to its edge, and so nearly to their corners.)
    ends = (0.84, 0.82) if beard and beard["kind"] in ("full", "goatee") else (0, 0)
    way = {**way, "form": tuple((rounded(times * form[0]), max(form[1], end), *form[2:]) for times, form, end in zip(much, way["form"], ends))}
    out = {"iris": rounded(0.65 * inner + 0.35 * outer), "brow": rounded(np.maximum(np.array(brow, float) / 255, LEAST_BROW)), "lash": (0.19, 0.12, 0.09), "eye_rough": 1.0, "tone": rounded(skin, 1), "lip": rounded(np.minimum(lip, 250), 1), "lip_up": rounded(upper, 1),
           "blush": rounded(np.minimum(skin * of_tone(BLUSH), 250), 1), "much": rounded((0.50 if sex == "female" else 0.36) + 0.35 * (blush - 0.5)), "lips": rounded(tall), "lip_way": way, "lines": rounded(lines), "shades": 0.95}
    if freckles:
        out["freckles"] = rounded(min(0.25 + freckles / 100, 0.7))
    return {**out, "whiskers": beard} if beard else out


# How tall somebody of these words is from the soles to the crown (metres): who is told short, who is told neither, who is told tall; and between what every grown-up is. (As the people of the game are, who
# are small and near to each other in size: ours were 3 to 11 % taller till 2026-12-25, so too large beside them and their furniture, and in the studio nearer to the lamps over the head.)
STATURE = {"female": (1.60, 1.62, 1.66), "male": (1.62, 1.65, 1.70)}
GROWN = {"female": (1.58, 1.68), "male": (1.60, 1.72)}


def stature_of(sex, years, line):
    """How tall somebody is, by the words and the years: long legs make it a centimetre more, old age takes one, and who is not grown up lacks two."""
    figure = summed([(WORDS[word], much) for word, much in told(line)])
    tall = float(np.interp(figure["figure"].get("scale", 1.0), (0.945, 1.0, 1.045), STATURE[sex]))
    tall += 0.01 * ("long legs" in line) - 0.01 * (years >= 65)
    return rounded(tall - 0.02 if years < 18 else float(np.clip(tall, *GROWN[sex])))


def yoke_of(heavy, neck):
    """How deep the head of somebody sits between thick shoulders (0..1, `toon_figure.yoked`)."""
    return min(0.55 * max(heavy, 0) + 0.60 * max(neck, 0), 0.75)


def side_of(sex, heavy, chest, belly):
    """The line of the trunk from the side (`toon_figure.side_line`). A deep chest and a heavy trunk are deep to the front: made larger all round they pushed out the back between the blades, up to 6 cm on a stout man,
    and stood like a hump over a flat seat (2026-12-26, measured on twelve bare bodies). What a stout man has behind he has at the seat; and below the navel nobody is hollow."""
    stout = max(heavy, 0)
    if sex == "male":
        blades = 0.020 - 0.070 * chest - 0.130 * stout
        seat, front = 0.085 * stout + 0.018 * chest, 0.036 * (1 - min(1.2 * stout, 1))
        return dict(front=rounded(((0.0, 0.8 * front), (0.18, front), (0.36, 0.45 * front), (0.55, 0.0), (0.70, 0.025 * chest + 0.030 * stout), (0.95, 0.0))),
                    back=rounded(((-0.02, 0.9 * seat), (0.16, seat), (0.36, 0.35 * blades), (0.55, 0.85 * blades), (0.72, blades), (0.88, 0.6 * blades))))
    return dict(front=rounded(((0.0, 0.024), (0.18, 0.020), (0.38, 0.008), (0.56, 0.012), (0.67, 0.026), (0.76, 0.032), (0.86, 0.066), (0.93, 0.056), (1.02, 0.010))),
                back=rounded(((0.0, 0.004), (0.18, 0.012), (0.36, 0.0), (0.55, 0.018), (0.72, 0.014), (0.90, -0.012))),
                thigh=rounded(tuple((at, much * (1 + 0.45 * min(stout, 1))) for at, much in ((0.0, 0.018), (0.15, 0.031), (0.55, 0.031), (0.85, 0.018)))), round=0.050)


def neck_of(scale, girth, told_long):
    """How long the neck of a woman is (`toon_figure.NECK_LONG`: least, most; here they are one): longest on who is tall and slim, shortest on who is short or stout. A word for the neck itself adds a little to that."""
    long = 0.245 + 0.020 * np.clip((scale - 1) / 0.045, -1, 1) + 0.12 * (1 - girth) + 0.06 * told_long
    return (rounded(np.clip(long, 0.21, 0.27)),) * 2


def figure_of(sex, total):
    """An entry of `toon_figure.FIGURES`."""
    base, limits = FIGURE[sex], LIMITS["figure"]
    said = {name: float(np.clip(total["figure"].get(name, 1.0 if name in FACTORS else 0.0), *limits[name])) for name in limits}
    heavy, belly = said["trunk"], said["belly"]
    measure = dict(base["measure"])
    # A man with a belly has it in front, as a ball (`belly`): his flanks and his back do not grow as much, or he is a very fat one.
    round_ = sex == "male" and belly > 0.3 and heavy > 0.3
    # (A full or a stout woman keeps her waist: it is her hips, her bust and her limbs that are full.)
    measure["waist"] += said["waist"] + (0.2 if round_ else 1.7 if sex == "male" else 0.5) * heavy
    measure["bust"] += said["bust"] + (0.45 if sex == "male" else 0.25) * max(heavy, 0) + 0.3 * said["chest"]
    measure["underbust"] += (0.8 if sex == "male" else 0.3) * max(heavy, 0) + 0.4 * said["chest"]
    measure["shoulder"] += said["shoulder"] - (0.25 * heavy if sex == "male" else 0)
    measure["neck"] += said["neck"]
    measure["hips"] += (0.55 if sex == "male" else 0.30) * max(heavy, 0) + (0.3 if sex == "female" else 0) * said["hips"]
    names = dict(waist="waist-circ", bust="bust-circ", underbust="underbust-circ", shoulder="shoulder-dist", neck="neck-circ", hips="hips-circ")
    targets = {f"measure/measure-{names[name]}-{'incr' if value > 0 else 'decr'}": rounded(min(abs(value), 1.3)) for name, value in measure.items() if abs(value) > 0.01}
    targets.update(base["targets"])
    if sex == "female" and heavy > 0.5:
        said["hips"] *= 1 - 0.50 * min(heavy, 1)
        targets["torso/torso-scale-horiz-incr"] = rounded(0.15 * min(heavy, 1))
    for name, value in (("horiz", base["hip_wide"] + said["hips"] + (0.5 if sex == "male" else 0.22) * max(heavy, 0)), ("depth", base["hip_deep"] + 0.4 * said["hips"] + 0.5 * max(heavy, 0))):
        targets[f"hip/hip-scale-{name}-{'incr' if value > 0 else 'decr'}"] = rounded(min(abs(value), 0.8))
    if said["chest"] + max(heavy, 0) > 0.05:
        targets["torso/torso-scale-depth-incr"] = rounded(min(0.5 * said["chest"] + 0.45 * max(heavy, 0), 0.6))
    grows = {"leg": said["girth"] * said["leg"], "arm": said["girth"] * said["arm"]}
    # Ankles and wrists take only half of what a thigh or an upper arm does.
    limb = lambda word: tuple((at, rounded(radius * (1 + (grows[word] - 1) * np.interp(at, (0.7, 1.9), (1.0, 0.75))))) for at, radius in base[word])
    out = dict(seat=base["seat"], slope=rounded(min(base["slope"] + said["slope"], 0.30)), scale=rounded(base["scale"] * said["scale"]), targets=targets,
               long={name: rounded(value * np.exp(total["long"].get(name, 0.0))) for name, value in base["long"].items()}, size=dict(base["size"]), leg=limb("leg"), arm=limb("arm"))
    if sex == "male" and max(heavy, 0) + belly > 0.4:
        # On a heavy man the belly is the broadest place, and the shoulders are narrower than it.
        out["long"]["shoulder"] = rounded(out["long"]["shoulder"] * (1 - 0.13 * min(max(heavy, 0) + 0.5 * belly, 1)))
    # How far the head is let down on its neck.
    out["sink"] = base["sink"]
    if sex == "female":
        out["neck"] = neck_of(said["scale"], said["girth"], total["long"].get("neck", 0.0))
    if sex == "male":
        # Narrow hips and a flat front are for who has no belly.
        lean = 1 - np.clip(max(heavy, 0) + 1.5 * belly, 0, 1)
        out["hips"], out["upright"], out["nipped"] = rounded(base["hips"] + 0.12 * min(belly, 1)), rounded(base["upright"] * lean), rounded(base["nipped"] * lean)
    else:
        # (The broader the hips are told, the less they are drawn in from the sides.)
        out["hips"], out["nipped"] = rounded(base["hips"] - 0.10 * max(said["hips"], 0)), rounded(base["nipped"] * (1 - 0.20 * np.clip(heavy, 0, 1)))
        out["slim"] = rounded(base["slim"] + 0.10 * max(heavy, 0) + 0.10 * max(said["neck"], 0))
    # (A stout woman has no ball there: it would fill her waist. She has one only if a round belly is said of her.)
    if belly > (0.15 if sex == "male" else 0.5):
        # (Who is slim but for it has it as a ball of its own; a heavy trunk is broad already, and on it the ball stands out less. More than 1: a very round one.)
        less, more = (float(np.interp(heavy, (0.15, 0.5, 1), (0, 0.5, 1))), max(belly - 1, 0)) if sex == "male" else (0.0, 0.0)
        ball = min(belly, 1)
        told_ = np.array((0.36 + 0.03 * ball - 0.10 * less, 0.32 + 0.16 * ball - 0.13 * less + 0.17 * more, 0.27 + 0.29 * ball - 0.19 * less + 0.18 * more, 0.43 + 0.07 * ball))
        if round_:
            # The belly of a fat man goes ahead and not aside: about as deep as he is broad there (0.82 to 1 on people measured at a body mass index near 38), farthest out at the navel and under it, and
            # no broader than his hips and chest by more than a hand. As a ball of its own it was broadest over the lowest ribs, an egg from the arms to the fork (Marcos, 2026-12-31).
            fat = float(np.interp(heavy, (0.3, 0.7), (0, 1)))
            told_ = (1 - fat) * told_ + fat * np.array((0.22, 0.355 + 0.05 * more, 0.500 + 0.010 * ball + 0.12 * more, 0.48))
        out["belly"] = rounded(tuple(float(one) for one in told_))
    out["side"] = side_of(sex, heavy, said["chest"], belly)
    yoke = yoke_of(heavy, said["neck"])
    if yoke > 0.2:
        out["yoke"] = rounded(yoke)
        if sex == "female":
            # (Her shoulders do not go up to the head as a heavy man's do: the head goes down to them.)
            out["sink"] = rounded(out["sink"] + 0.30 * yoke)
    if heavy > 0.6 or said["neck"] > 0.9:
        out["stout"] = True
    return out


# How the kinds of garment are cut on our own figures, where that is not as the kind has it: found on the people made by hand (`toon_people.CUTS`), and right for all who wear the kind.
# (In over and under the knee and out at the calf goes the leg, `toon_figure.LEG_FORM`, and not the cloth on it.)
STRAIGHT = ((0, 8, 12), (0.25, 7, 9), (0.55, 9, 3), (0.80, 12, 0), (1, 18, -1), (1.12, 20, -1), (1.32, 19, -2), (1.55, 28, -2), (1.80, 34, -2), (2, 34, -2))
# Of a suit: slim to the calf, and as wide as the shoe where it lies on it.
OF_A_SUIT = ((0, 8, 12), (0.25, 7, 9), (0.55, 6, 3), (0.70, 8, 0), (0.88, 14, -1), (1, 17, -1), (1.12, 17, -1), (1.34, 13, -2), (1.62, 28, -2), (1.86, 36, -2), (2, 36, -2))
# A woman's: near the thigh, and from there down in one line that narrows a little. (Roomy at the knee and close at the ankle they were a pair of carrots.)
SLACKS = ((0, 7, 12), (0.25, 7, 8), (0.55, 9, 1), (0.80, 14, -3), (1, 19, -5), (1.12, 19, -5), (1.32, 14, -5), (1.60, 24, -5), (1.85, 26, -4), (2, 26, -3))
JEANS = ((0, 5, 12), (0.25, 6, 7), (0.50, 8, 0), (0.70, 13, -4), (0.88, 18, -7), (1, 20, -8), (1.12, 18, -8), (1.32, 13, -8), (1.52, 23, -8), (2, 28, -8))
CUTS = {
    # In with the waist, a hand's breadth of air there, and out over the hips in a bell that is at its widest a hand over the hem; behind straight down from the shoulder blades. The hem lies in a bow,
    # lower in the middle than at the sides; short sleeves a little full, to the middle of the upper arm.
    "female": {"tee": dict(swing=((0.036, 0.012, 0.026), 0.012, -0.035, 0.012), taken=0.60, lower=-0.028, drape=0.003, waves=6.0, ease=0.007, hang=(0.85, 0.35, 1.0), off_legs=(0.0015, 0.0015, 0.0), tail=(0.014, 2),
                           sleeve_long=0.52, puff=0.0015, folded=0.015),
               "denim_shorts": dict(over_knee=0.124, rise=0.036), "jeans": dict(loose=JEANS, folds="few"),
               # The blouse in a blazer has a shallow V that leaves the whole neck bare, and the collar lies down: its fold goes low round the nape and out over the shoulders. (A neck turned over once up to the chin, with
               # the collar standing round it to the jaw, and she had no neck. Whoever wants a high one says `polo`.) In the coat it is a low polo neck, and the collar as low.
               # From under the arms its sides are nearly one straight line, out to the hem, which lies over the fork of the legs.
               "blazer": dict(lower=-0.024, band=0.007, band_up=-0.046, vee=(80.0, 0.050), collar_wide=0.021, rise=0.025, leans=0.30, wider=0.018, swing=((0.020, 0.018, 0.012), 0.075, -0.020, 0.012), taken=0.60, cone=0.65, hang=(0.60, 0.0, 0.35), fall=0.0),
               "coat": dict(lower=-0.024, polo=(0.16, -0.046), band_up=-0.036, collar_wide=0.023, rise=0.028, leans=0.15, wider=0.012, swing=((0.024, 0.022, 0.018), 0.075, -0.020, 0.012), taken=0.45, cone=0.75, hang=(0.60, 0.0, 0.35), fall=0.0),
               "suit_trousers": dict(loose=SLACKS), "trousers": dict(loose=SLACKS),
               # Wide and light, a hand longer, standing off the thigh; a small bow.
               "shorts": dict(over_knee=0.114, ease=(0.0260, 0.0090), room=0.017, flare=0.014, plumb=0.92, tails=0.028)},
    "male": {"suit": dict(hem_at=None, under_hips=0.028, pads=(-0.001, -0.012), close=0.0062, slim=0.0110, over=0.0060, arm_out=-0.001, stand=(0.023, 0.034), leaf=(0.034, 0.004), leaf_side=(0.004, 60.0, 120.0), stands_from=(98.0, 48.0), collar_from=8.0, slant=0.0, point_to=30.0, off=(0.0050, 0.0030), flush=1.0, collar_columns=34, band=0.012, band_up=-0.018, rise=0.011, leans=-0.10, wider=0.017, closes=0.75, buttons=((0.71, 0.001), (0.38, 0.001)), gap=((0.75, -0.008), (0.36, -0.008), (0.0, 0.010)), elbows=0.55, fall=0.50),
             # In with the waist like a woman's, with less of a bell under it: the hem is as wide as the chest between the arms.
             "tee": dict(box=None, fall=0.0, ease=0.0105, swing=((0.030, 0.036, 0.050), 0.0, -0.040, 0.012), taken=0.60, hang=(0.60, 0.0, 1.0), tail=(0.010, 2), lower=0.003),
             # They sit on the hips, a hand under the navel, and go down to the middle of the thigh, near it at the hem, with no gap at the fork.
             "shorts": dict(upper=-0.040, apart=-0.0050, over_knee=0.120, ease=(0.0110, 0.0110), room=0.018, hangs=0.6, plumb=0.86),
             # The collar lies open on the shirt with a V of skin between its points, and the hem hangs straight.
             # Round the neck like a cone that widens softly into the shoulder, high behind and at the sides; its front edges upright beside the throat, the points short and down; a slim V.
             "shirt": dict(lower=-0.008, stand=(0.034, 0.052), to_jaw=0.90, leaf=(0.036, 0.012), leaf_to=0.55, open_from=30.0, slant=4.0, point_to=10.0, flush=0.9, uneven=(0.0, 0.0), off=(0.0050, 0.0040), collar_columns=34,
                           under_chin=0.070, open=0.095, drape=0.0, box=(0.90, 0.94, 0.94), falls=(0.018, 0.002, 0.35), long=0.26, soft=0.35, yoke_wide=0.124, yoke_under=0.010),
             "coat": dict(polo=(0.36, -0.040), band_up=-0.014, collar_wide=0.026, rise=0.020, leans=0.05, wider=0.012, swing=((0.026, 0.026, 0.024), 0.0, -0.030, 0.012), taken=0.35, cone=0.60, hang=(0.60, 0.0, 0.60), fall=0.0, pads=(-0.001, -0.010)),
             "suit_trousers": dict(loose=OF_A_SUIT), "trousers": dict(loose=STRAIGHT), "jeans": dict(loose=STRAIGHT, folds="few")}}
# Over a great belly a tee hangs from it and is drawn in under it.
OVER_A_BELLY = {"shirt": dict(falls=(0.016, -0.006, 0.25), soft=0.22), "tee": dict(lower=0.045, swing=None, box=(0.80, 0.80, 0.80), fall=0.30, waist=0.020, drawn=0.0, falls=(0.012, 0.004, 0.9)), "shorts": dict(over_knee=0.095, ease=(0.0070, 0.0040), room=0.008, hangs=0.40, plumb=0.94, tails=0.030)}


# What a woman wears on the beach is a kind nobody cuts yet: a close top with short sleeves and short shorts in its cloth and with its edges, sporty and plain.
SWIM = {"top": ("tee", "trim", dict(swing=(-0.044, 0.045, -0.004, 0.012), lower=-0.070, ease=0.005, sleeve_long=0.36, band=0.012, folded=0.014, thick=0.0034)),
        "bottom": ("shorts", "waistband", dict(upper=0.045, over_knee=0.150, room=0.017, ease=(0.0080, 0.0050), flare=0.004, tails=0.0))}


# What falls by itself (`toon_drape`), for its folds come from the cloth: a dress and a skirt. (Not trousers and suits, which are pressed, nor what is quilted or knitted: seen side by side they lost by it.) What is
# tailored gets the finer mesh alone (`toon_finer`), for the line of its shoulders and lapels; so is the jacket of a cook, whose stiff collar had a corner at every thread.
FALLS, TAILORED = ("dress", "skirt"), ("suit", "blazer", "coat", "whites")


def fallen(outfit):
    """An outfit with those words in the cuts of its garments; what a cut says of it itself stays."""
    word = lambda one: {"simulated": 1.0} if one["kind"] in FALLS else {"finer": 1.0} if one["kind"] in TAILORED else {}
    return {part: {**one, "cut": {**word(one), **one.get("cut", {})}} if part in ("top", "bottom") and word(one) else one for part, one in outfit.items()}


# What is worn on the legs in Rio with its folds in the mesh, by its kind, as in the other cities (`toon_sculpt`). Not the trousers of a suit, which lost their crease by it, nor short ones: on the plain shorts a pinch stood at the
# fork, and under a pattern or on denim nobody saw a difference.
SCULPTED = ("trousers", "jeans")


def takes_folds(look, outfit):
    """Whether the top of an outfit of Rio gets its folds in the mesh (`toon_sculpt_tops`): every tee and shirt that hangs free. Not one with folds of its own that were worked out (`simulated`), one over whose front an apron is
    tied, one that goes into a skirt, and nothing of another city (`paris_cafe`), that was judged as it is. (Under a jacket there is none: that is one garment with what is under it.)"""
    top, below = outfit.get("top") or {}, outfit.get("bottom") or {}
    cut = top.get("cut", {})
    return "_" not in look and top.get("kind") in ("tee", "shirt") and not cut.get("simulated") and not cut.get("apron") and below.get("kind") != "skirt"


def modelled(who, look, outfit):
    """An outfit with the folds in the mesh: the word in the cut of its top if that `takes_folds`, and in that of what is on the legs, as much of it as its kind takes (`toon_sculpt.MUCH`), if that is one of SCULPTED."""
    import toon_sculpt

    if takes_folds(look, outfit):
        top = outfit["top"]
        outfit = {**outfit, "top": {**top, "cut": {**top.get("cut", {}), "modelled": 1.0}}}
    below = outfit.get("bottom")
    if "_" in look or not below or below["kind"] not in SCULPTED:
        # (A look of another city, `paris_cafe`, says it itself.)
        return outfit
    return toon_sculpt.in_shade({"outfit": {**outfit, "bottom": {**below, "cut": {**below.get("cut", {}), "sculpted": toon_sculpt.MUCH[below["kind"]]}}}})["outfit"]


# A dress that is no wear for home (`toon_wardrobe`) is two garments of one cloth: a bodice that ends at the waist and over it a wide skirt to the knee (`toon_skirts`), that has a lining and lies over the thighs of who sits.
# The bodice is the one tied at the neck (`tied`), or one with short sleeves.
HOME_DRESS = {"tied": ("dress", dict(hem_at=0.555, low=12)),
              "sleeved": ("tee", dict(swing=(-0.044, 0.045, -0.004, 0.012), lower=-0.085, ease=0.009, sleeve_long=0.50, band=0.012, folded=0.014, thick=0.0034))}
HOME_SKIRT = dict(longer=0.0, wider=0.45)


def home_dress(outfit, sleeved=False):
    """An outfit with its dress told as those two garments."""
    top = outfit.get("top") or {}
    if top.get("kind") != "dress" or outfit.get("bottom"):
        return outfit
    kind, cut = HOME_DRESS["sleeved" if (top.get("cut") or {}).get("sleeved", sleeved) else "tied"]
    # (How long and how wide the skirt is may be told of the dress: one for a party is longer and has less cloth, or more.)
    told = {word: top["cut"][word] for word in ("longer", "wider", "belted", "band", "sleeved", "buckle") if word in top.get("cut", {})}
    # (So may its neckline and its sleeves, those of a dress for the evening.)
    neat = {word: top["cut"][word] for word in ("round", "sleeve_long") if word in top.get("cut", {})}
    top = {**top, "cut": {word: value for word, value in top.get("cut", {}).items() if word not in told and word not in neat}}
    # Over a belt the bodice lies close to the waist, and there is no knot on it.
    sewn = {} if not told.get("belted") else {"sewn_waist": True} if kind == "dress" else dict(swing=None, hang=(0.30, 0.0, 0.20), waist=0.02, drape=0.0, lower=-0.02, sleeve_long=0.46, puff=0.010)
    return {**outfit, "top": {**top, "kind": kind, "cut": {**top.get("cut", {}), **cut, **sewn, **(neat if kind != "dress" else {})}, "whole": True}, "bottom": {**copy.deepcopy(top), "kind": "skirt", "cut": {**top["cut"], **HOME_SKIRT, **told}, "whole": True}}


def swim_of(outfit):
    """An outfit with its swimming things told as kinds that are cut."""
    out = dict(outfit)
    for word, (kind, edged, cut) in SWIM.items():
        one = out.get(word) or {}
        if one.get("kind") == "swim":
            colours = {name: colour for name, colour in one["colours"].items() if name != "edge" and colour is not None}
            edge = one["colours"].get("edge")
            colours.update({edged: edge} if edge else {}, **({"cord": edge or (244, 242, 236)} if word == "bottom" else {}))
            out[word] = {**one, "kind": kind, "colours": colours, "cut": {**one.get("cut", {}), **cut}, "swim": True}
    return out


# A dress lies badly over the legs of who sits: at home its cloth is a T-shirt, over jeans shorts (light ones under a dark cloth, dark ones under a light one), and over plain ones to above the knee on who is old.
JEANS_SHORTS = {"light": dict(cloth=(232, 230, 222), worn=(244, 243, 238), thread=(206, 202, 190)), "dark": dict(cloth=(62, 88, 128), worn=(104, 132, 170), thread=(196, 160, 104))}
OLD_SHORTS = dict(over_knee=0.050)


def home_of(outfit, years=30):
    """An outfit with its dress told as a T-shirt of the same cloth and shorts."""
    top = outfit.get("top") or {}
    if top.get("kind") != "dress" or outfit.get("bottom"):
        return outfit
    cloth = top["colours"]["cloth"]; dark = sum(cloth) / 3 < 165
    if years >= 50:
        bottom = {"kind": "shorts", "pattern": "plain", "colours": dict(cloth=(232, 226, 212) if dark else (70, 84, 110), cord=(244, 242, 236)), "cut": dict(OLD_SHORTS)}
    else:
        bottom = {"kind": "denim_shorts", "pattern": "denim", "colours": dict(JEANS_SHORTS["light" if dark else "dark"])}
    return {**outfit, "top": {**top, "kind": "tee", "colours": {**top["colours"], "trim": top["colours"].get("trim", cloth)}}, "bottom": bottom}


def belly_of(line):
    """How much of a belly these words make (0 to 1.2)."""
    figure = summed([(WORDS[word], much) for word, much in told(line)])["figure"]
    return min(figure.get("belly", 0.0) + 0.3 * max(figure.get("trunk", 0.0), 0), 1.2)


def cut_of(sex, kind, line=""):
    """The cut of a kind of garment for somebody of these words."""
    if kind in ("jumper", "hoodie", "long_tee", "track_top", "raincoat", "whites", "scrubs"):
        # They hang on everybody as their T-shirts do.
        import toon_layers
        return toon_layers.worn_as(kind, cut_of(sex, "tee", line))
    if kind in ("puffer", "bomber", "denim_jacket", "overcoat", "trench", "leather"):
        import toon_outer
        return toon_outer.worn_as(kind, cut_of(sex, "tee", line), cut_of(sex, "coat", line))
    cut = dict(CUTS[sex].get(kind, {}))
    if kind == "tee" and sex == "female":
        # Over a large bust it goes in as near to the waist as on the others.
        figure = summed([(WORDS[word], much) for word, much in told(line)])["figure"]
        cut["taken"] = round(min(cut["taken"] + 0.30 * max(figure.get("bust", 0.0), 0) + 0.15 * max(figure.get("trunk", 0.0), 0), 0.95), 2)
    if kind == "tee":
        # Where the shoulders go up beside the neck the round of the T-shirt lies as much deeper in front and behind as at its sides.
        figure = summed([(WORDS[word], much) for word, much in told(line)])["figure"]
        yoke = yoke_of(figure.get("trunk", 0.0), figure.get("neck", 0.0))
        if sex == "male":
            # The broader his shoulders, the deeper it goes down in front; what is printed under it goes down with it.
            broad = float(np.clip(figure.get("shoulder", 0.0) / 0.35, 0, 1))
            # Over a small belly it goes out in a soft round in front and falls plainly behind: swung out at the hem there, the small of the back looked hollow. (A great one has a cut of its own.)
            small = float(np.clip(belly_of(line) / 0.35, 0, 1)) if belly_of(line) > 0.2 else 0.0
            if small:
                front, side, back = cut["swing"][0]
                cut.update(swing=((round(front - 0.010 * small, 4), side, round(back - 0.038 * small, 4)), *cut["swing"][1:]), paunch=round(0.022 * small, 4), plain_back=round(0.75 * small, 2))
            cut.update(round=(0.0070, round(0.034 + 0.010 * broad + 0.008 * yoke * (yoke > 0.2), 4), 2.1, 0.0100), **(dict(nape=round(0.021 * yoke, 4)) if yoke > 0.2 else {}))
    if sex == "female" and kind in ("jeans", "trousers", "suit_trousers"):
        # Over broad hips the leg is as much wider from the middle of the thigh down, or it falls in at the knee like breeches.
        figure = summed([(WORDS[word], much) for word, much in told(line)])["figure"]
        broad = float(np.clip(0.6 * max(figure.get("trunk", 0.0), 0) + 0.5 * max(figure.get("hips", 0.0), 0), 0, 1.2))
        cut["loose"] = tuple((at, round(wide + 4 * broad * float(np.interp(at, (0.4, 1.0), (0, 1))), 1), near) for at, wide, near in cut["loose"])
    cut.update(OVER_A_BELLY.get(kind, {}) if sex == "male" and belly_of(line) > (0.5 if kind == "shirt" else 0.8) else {})
    if "over_knee" in cut:
        # A short leg ends at the same share of the thigh, be that long or short.
        cut["over_knee"] = round(cut["over_knee"] * float(np.exp(summed([(WORDS[word], much) for word, much in told(line)])["long"].get("thigh", 0.0))), 4)
    return cut


# What the hair of a style is told otherwise on our own heads, over narrower shoulders: thin plaits fall behind these, or they slide off them and stand out.
HAIR = {"top": dict(slim=0.70), "box_braids": dict(streak_from=(0.0, 0.08), way="middle", curtain=True, thick=0.57, locks=15, front=6, temple=4, bare=0.75, points=20, sides=5, times=28, fan=1.7), "curls": dict(ribbons=True, locks=62, crown_locks=44, hem=147.0, points=12, sheen=0.35, soft=0.6), "waves": dict(bell=True, soft=0.6, sheen=0.35, tip_from=0.12), "dreads": dict(locks=130, apart=1.45), "ponytail": dict(over_ear=True), "puffs": dict(over_ear=True), "short": dict(broad=True), "turban": dict(tall=1.45, flower=0.66, knot_size=2.9, knot_up=0.75)}
# How much of its height hair on the top of a head keeps there: the locks are a cap and no tower.
LOWER = {"top": dict(tall=0.72, fringe=0.55, clump=0.88), "afro": dict(tall=0.80), "short": dict(lift=0.70, quiff=0.8), "coils": dict(tall=0.9)}
# And of what is worn on it.
WORN = {"hat": dict(tall=0.80, wide=0.83, low=True), "cap": dict(close=True)}


def hair_of(told):
    """The hair of the table as it is on our own heads."""
    out = {**told, **HAIR.get(told["style"], {})}
    if told["style"] == "box_braids" and told.get("streaks"):
        out["streaks"] = 0.13
    if "colour" in out:
        out["colour"] = tuple(max(part, least) for part, least in zip(out["colour"], LEAST_HAIR))
    return {**out, **{name: round(out[name] * much, 3) for name, much in LOWER.get(told["style"], {}).items() if name in out}}



# How much higher a shaved side begins and ends than on the head the table was written for (centimetres there): so it fades into the skin over the ear and is no black patch.
FADES = (2.8, 2.6)


def worn_by(sex, line):
    """What else follows from the words, laid over an entry of `toon_people`: a round hairline for all but the old, and arms that hang farther out over a belly."""
    belly = belly_of(line)
    return {"scalp": dict(line="low"), **({"arms_out": round(7 * belly, 1)} if belly > 0.2 else {})}


# What is theirs alone and no word says, of the people of the game: chosen by hand and by eye, beside pictures of them, in round steps; the same grammar as a line of `WORDS`.
OWN = {
    "bruno": face(1.03, 0.94, 1.33, 1.05, 0.97, 0.98, 0.93, 0.98, head=dict(beside_chin=0.5, apples=-0.45, nose=0.04, mouth=-0.03, chin=-0.16, wing=-0.05, neck_size=0.18, ears=-0.1, tip=-0.02, bridge=-0.03, corner=0.01, head=-0.01, chin_ahead=0.01, chin_square=0.2, low_cheeks=-0.1), lips=(0.85, 0.9), cushion=(1.2, 1.05), eye=dict(top=-0.04), brows=dict(up=-0.035, broad=0.93), more=dict(skull_wide=0.2)),
    "thiago": face(1.02, 0.73, 1.07, 1, 0.94, 0.97, 0.94, 0.98, head=dict(beside_chin=0.55, nose=0.03, mouth=0.06, chin=0.07, wing=0.01, tip=0.03, neck_size=0.13, corner=0.06, bridge=0.05, apples=-0.2, low_cheeks=0.2, head=-0.01, chin_ahead=0.01, chin_square=-0.2), lips=(1.2, 0.9), cushion=(0.85, 1.15), more=dict(skull_wide=-0.2, ears_up=-0.5), brows=dict(up=0.015, rise=0.03, broad=1.06)),
    "diego": face(1.03, 0.88, 1.1, 0.96, 0.93, 1.04, 0.93, 0.98, head=dict(beside_eyes=0.3, beside_chin=1.3, low_cheeks=0.35, mouth=-0.01, chin=0.02, wing=-0.04, ears=-0.04, chin_ahead=0.05, neck_size=-0.08, tip=0.01, nose=-0.02, bridge=0.02, corner=0.03, apples=0, head=-0.02, chin_square=-0.2), lips=(1.05, 0.95), cushion=(0.9, 1.05), eye=dict(top=-0.03), brows=dict(up=-0.01, broad=0.95), more=dict(skull_wide=0.3)),
    "marcos": face(1.02, 1.02, 1.19, 1.01, 0.96, 1.03, 0.95, 1, head=dict(beside_chin=1.15, low_cheeks=0.25, chin=-0.08, wing=0.01, tip=0.03, corner=-0.01, nose=0.01, bridge=0.05, apples=-0.05, head=0.02, chin_ahead=0.01), lips=(1.05, 0.9), cushion=(0.95, 1.1), eye=dict(open=0.10), brows=dict(up=-0.015)),
    "lucas": face(1.01, 0.98, 1.25, 1.03, 0.98, 1.02, 0.94, 1, head=dict(beside_chin=1.15, apples=-0.4, nose=0.03, mouth=0.03, wing=-0.03, tip=-0.03, ears=-0.04, neck_size=0.2, corner=0, chin=-0.02, bridge=-0.03, low_cheeks=0.1, head=0.01, chin_ahead=-0.01), lips=(0.9, 0.8), cushion=(1, 1.1), eye=dict(top=-0.03), more=dict(skull_high=-0.4, skull_wide=-0.6), brows=dict(up=-0.01, broad=1.04)),
    "pedro": face(1.01, 0.99, 1.11, 0.99, 0.89, 0.99, 0.95, 1.01, head=dict(beside_chin=0.3, low_cheeks=0.45, apples=-0.45, chin=-0.02, wing=-0.01, tip=0.07, ears=-0.05, corner=-0.02, bridge=0.08, chin_ahead=-0.01, chin_square=-0.3), lips=(1.2, 0.9), cushion=(0.75, 1.1), eye=dict(top=-0.02), more=dict(ears_back=1, skull_high=-0.7, skull_wide=-1.0), brows=dict(up=0.015, rise=-0.02)),
    "gabriel": face(1, 1.06, 1.31, 1.02, 0.98, 1.06, 0.95, 1, head=dict(beside_chin=1, low_cheeks=0.6, apples=-0.15, wing=-0.03, ears=-0.04, neck_size=-0.05, corner=-0.02, chin=-0.01, bridge=0.03, head=-0.01, chin_square=-0.1), lips=(1.15, 0.85), cushion=(0.8, 1.15), eye=dict(top=-0.03), brows=dict(up=0.005), more=dict(skull_wide=-0.4)),
    "carlos": face(1.01, 0.95, 1.15, 0.95, 1.02, 1.01, 0.96, 0.99, head=dict(beside_eyes=0.4, beside_chin=0.6, apples=0.2, nose=0.03, mouth=0.04, chin=0.07, wing=-0.02, tip=-0.09, neck_size=0.12, corner=0.01, bridge=-0.07, low_cheeks=0.05, chin_ahead=0.02, chin_square=0.3), lips=(1, 1), cushion=(1.1, 1), eye=dict(open=0.12), brows=dict(up=0.005, rise=0.025, full=1.08)),
    "joao": face(1.03, 1.28, 1.35, 1.02, 0.93, 0.95, 0.96, 1.01, head=dict(beside_eyes=-0.3, beside_chin=0, low_cheeks=0.15, apples=-0.6, chin=-0.05, tip=0.02, chin_ahead=-0.03, neck_size=0.18, bridge=0.04, corner=0.02, head=0.01, chin_square=0.3), lips=(1.1, 0.9), cushion=(0.85, 1.05), lip=(1.04, 1.0, 0.98), more=dict(skull_wide=-0.6, ears_up=-0.5), brows=dict(broad=0.96)),
    "rafa": face(0.99, 1.04, 1.3, 1.01, 1.04, 0.98, 1.08, 1, head=dict(beside_eyes=0.4, beside_chin=0.6, apples=-0.6, nose=0.04, mouth=0.04, chin=-0.03, wing=0, tip=-0.07, chin_ahead=-0.03, neck_size=0.25, bridge=-0.07, corner=0.02, low_cheeks=-0.25, head=0.02, chin_square=-0.1), lips=(0.95, 1), cushion=(1.15, 1.1), more=dict(ears_up=-0.5, skull_high=-0.6, skull_wide=-1.4), brows=dict(up=0.005)),
    "manoel": face(0.84, 0.6, 0.8, 0.84, 0.85, 1.23, 0.99, 0.99, head=dict(beside_eyes=0.5, apples=0.8, beside_nose=-0.8, low_cheeks=1.3, nose=-0.09, mouth=-0.07, chin=0.04, wing=-0.04, tip=-0.09, chin_ahead=0.05, ears=-0.1, neck_size=-0.28, bridge=-0.01, corner=-0.03, beside_chin=0.1, head=-0.04, chin_square=0.1), lips=(1.15, 1.2), cushion=(1.45, 1.35), eye=dict(top=-0.03, size=0.03, open=0.12, slant=0.015),
                   more=dict(ears_up=1, skull_high=2.0, skull_wide=0.7), brows=dict(up=-0.025)),
    "jorge": face(0.97, 0.8, 1.09, 0.95, 0.95, 1.16, 0.98, 1, head=dict(beside_eyes=0.5, beside_chin=0.1, apples=0.1, low_cheeks=1.05, nose=-0.05, mouth=-0.03, chin=-0.03, wing=-0.03, tip=-0.06, ears=-0.1, corner=0.02, bridge=0.03, head=0.03, chin_square=-0.3), lips=(0.8, 1.1), cushion=(1.3, 1.1), lip=(1.04, 1.04, 1.02), eye=dict(top=-0.03, size=0.08, open=0.15, slant=0.022), more=dict(ears_back=1, skull_high=1.1)),
    "tiao": face(0.83, 0.7, 0.96, 0.97, 1.01, 1.15, 0.93, 0.97, head=dict(beside_eyes=0.6, beside_chin=-0.35, low_cheeks=0.45, apples=0.9, nose=0.05, mouth=0.03, chin=0.04, wing=0.02, tip=0.08, chin_ahead=0.1, neck_size=-0.05, ears=-0.1, corner=0.035, bridge=0.05, head=-0.06, chin_square=0.5), lips=(1.1, 1.2), cushion=(0.58, 1.1), eye=dict(top=-0.03, size=0.10, open=0.10, slant=0.010),
                 more=dict(ears_up=0.5, skull_high=0.6, skull_wide=1, nostrils_back=1.0), brows=dict(up=-0.005, rise=0.03, full=1.25)),
    "nelson": face(0.94, 0.67, 0.97, 0.86, 0.92, 1.07, 0.94, 0.99, head=dict(beside_eyes=0.6, beside_chin=1.15, low_cheeks=0.25, nose=-0.05, mouth=-0.04, chin=-0.03, wing=-0.01, tip=0.01, chin_ahead=0.09, neck_size=-0.1, ears=-0.1, corner=0.01, bridge=0.03, apples=0.2, chin_square=-0.2), lips=(1, 1.1), cushion=(1.2, 1.05), lip=(1.03, 1.04, 1.07), eye=dict(top=-0.03, size=0.05, open=0.18, slant=0.022), more=dict(skull_wide=0.6, ears_up=0.5)),
    "ze": face(1.1, 1.13, 1.47, 1.12, 1.16, 1.04, 1.06, 1, head=dict(beside_eyes=0.2, beside_chin=0.7, low_cheeks=0.2, apples=-0.7, mouth=0.05, chin=0.03, wing=-0.05, tip=-0.14, chin_ahead=-0.02, ears=-0.1, bridge=-0.08, head=0.03, chin_square=-0.5), lips=(0.85, 0.9), cushion=(1.3, 1.15), eye=dict(size=0.02), more=dict(ears_up=-1, skull_high=-0.7, skull_wide=-1.0)),
    "beto": face(0.99, 0.88, 1.18, 1.01, 1.08, 1.09, 0.94, 0.99, head=dict(beside_eyes=0.5, beside_chin=1.05, low_cheeks=0.1, mouth=-0.02, chin=-0.08, wing=-0.06, tip=-0.04, chin_ahead=0.07, ears=-0.1, neck_size=0.03, corner=0.07, nose=-0.02, bridge=-0.03, apples=0.25, chin_square=-0.1), lips=(0.85, 0.9), cushion=(1.2, 0.95), eye=dict(top=-0.03, size=0.03), more=dict(skull_wide=0.6, ears_up=0.5), brows=dict(up=-0.035, rise=0.02, full=1.1)),
    "roberto": face(0.88, 0.71, 0.93, 0.88, 0.86, 1.05, 0.96, 1.01, head=dict(beside_chin=0.2, apples=0.6, low_cheeks=0.65, nose=-0.03, mouth=-0.04, chin=-0.04, wing=-0.03, chin_ahead=0.08, neck_size=-0.15, ears=-0.1, bridge=0.02, corner=0.01, chin_square=-0.2), lips=(0.95, 1.1), cushion=(1.15, 1.05), lip=(1.05, 1.10, 1.08), eye=dict(open=0.10), more=dict(skull_wide=0.5, ears_up=0.5)),
    "heitor": face(1.02, 1.28, 1.28, 1.01, 0.93, 0.98, 0.97, 1.02, head=dict(beside_eyes=-0.2, beside_chin=-0.45, apples=-0.6, low_cheeks=1.05, nose=-0.03, mouth=-0.03, chin=-0.09, wing=0.02, tip=0.03, ears=-0.04, chin_ahead=-0.01, neck_size=0.13, corner=0.05, bridge=0.02, head=0.04, chin_square=-0.1), lips=(1.1, 0.8), cushion=(0.8, 1.2), more=dict(ears_back=0.8, skull_high=0.7), brows=dict(up=0.01, broad=0.95, full=0.8)),
    "andre": face(1, 0.91, 1.09, 1, 0.91, 1.01, 0.97, 1.01, head=dict(low_cheeks=1.05, nose=-0.04, mouth=-0.06, chin=-0.17, wing=-0.02, tip=-0.05, ears=-0.1, corner=0.05, apples=-0.45, beside_chin=-0.1, head=0.03, chin_square=-0.3), lips=(1.05, 0.85), cushion=(0.9, 1.15), eye=dict(size=0.03, open=0.12, slant=0.020), more=dict(ears_back=1.5, ears_up=0.5, skull_high=0.7), brows=dict(up=0.015, rise=-0.015, broad=0.9, full=0.8)),
    "wellington": face(1, 0.94, 1.05, 1, 0.88, 0.92, 0.93, 1.01, head=dict(low_cheeks=0.6, apples=-1, nose=0.05, mouth=0.05, chin=0.04, wing=-0.03, ears=-0.04, chin_ahead=-0.04, neck_size=0.28, tip=-0.01, bridge=-0.01, corner=0.01, beside_chin=-0.1, head=0.01, chin_square=-0.2), lips=(1.05, 0.85), cushion=(0.8, 1.05), eye=dict(open=0.10, slant=0.017), more=dict(ears_up=-1, skull_high=-0.7, skull_wide=-0.8), brows=dict(full=0.93)),
    "valdir": face(0.94, 0.6, 0.85, 0.82, 0.83, 1.04, 0.9, 0.97, head=dict(beside_chin=0.5, apples=0.15, nose=0.01, mouth=0.08, chin=0.14, wing=-0.02, tip=-0.08, neck_size=-0.05, corner=0.03, bridge=-0.01, low_cheeks=0.2, head=-0.01, chin_square=0.1), lips=(0.95, 0.9), cushion=(1.1, 1.05), eye=dict(top=-0.03), more=dict(skull_wide=-0.6, ears_up=-0.5), brows=dict(up=0.005, broad=1.18)),
    "robson": face(0.99, 0.8, 1.03, 0.94, 0.94, 1.08, 0.94, 0.99, head=dict(apples=-0.25, low_cheeks=1.1, nose=-0.03, mouth=-0.07, chin=-0.23, chin_ahead=0.03, ears=-0.1, corner=0.07, wing=-0.01, tip=-0.04, bridge=-0.09, beside_chin=-0.15, head=0.01, chin_square=-0.4), lips=(0.85, 0.75), cushion=(1.05, 1.2), more=dict(ears_up=0.5, skull_high=0.5, skull_wide=0.7)),
    "edson": face(1.03, 1.03, 1.33, 1.07, 1.11, 1.04, 0.99, 1, head=dict(beside_eyes=0.2, beside_chin=0.6, apples=-0.6, nose=-0.03, chin=-0.08, wing=0.01, tip=-0.05, ears=-0.04, neck_size=0.1, corner=0.01, bridge=-0.03, low_cheeks=0.05, head=-0.015, chin_square=0.5), lips=(0.95, 0.9), cushion=(1.05, 1), eye=dict(size=0.04, slant=0.011)),
    "kaua": face(1.02, 1.17, 0.94, 1.07, 0.93, 0.96, 1.03, 1.02, head=dict(beside_eyes=0.4, beside_chin=-1.5, apples=-0.55, low_cheeks=1.3, nose=-0.03, mouth=-0.08, chin=-0.25, wing=-0.04, chin_ahead=-0.02, neck_size=0.06, ears=-0.1, corner=0, bridge=-0.03, head=0.02, chin_square=-0.2), lips=(0.9, 0.85), cushion=(1.05, 1.1), lip=(1.04, 1.05, 1.04), more=dict(skull_wide=0.8, ears_up=0.5, skull_high=2.0), brows=dict(up=0.01, rise=-0.045, broad=0.9, full=0.85)),
    "ana": face(1, 1.06, 0.97, 0.99, 0.87, 0.94, 1, 1.01, head=dict(beside_eyes=-0.3, beside_chin=0.25, low_cheeks=0.25, apples=0.15, beside_nose=1.2, mouth=0.02, nose=0.03, chin=0.02, chin_ahead=-0.03, ears=-0.1, wing=-0.01, tip=0.02, corner=-0.01, chin_square=-0.3), lips=(0.95, 0.95), cushion=(0.95, 1), eye=dict(lid=0.9, open=0.15), more=dict(ears_up=-0.5), brows=dict(up=0.04, rise=-0.015)),
    "beatriz": face(0.99, 0.94, 0.98, 0.86, 0.86, 0.88, 0.95, 0.98, head=dict(beside_eyes=-0.5, beside_chin=-0.05, apples=0.3, low_cheeks=0.3, nose=-0.02, mouth=-0.05, chin=-0.16, wing=-0.01, tip=-0.01, chin_ahead=-0.03, ears=-0.05, corner=0.06, bridge=-0.02, head=0.01, chin_square=-0.3), lips=(1.05, 0.85), cushion=(0.95, 1.15), more=dict(ears_back=0.8), brows=dict(up=-0.04)),
    "juliana": face(1.03, 1.18, 1.17, 1.11, 0.92, 0.95, 1.03, 1.02, head=dict(beside_chin=0.65, low_cheeks=-0.3, apples=0.05, nose=-0.03, wing=-0.02, chin_ahead=-0.02, ears=-0.05, chin=-0.1, corner=0.02, bridge=0.03, head=0.02, chin_square=0.2), lips=(0.8, 0.95), cushion=(1.15, 0.95), eye=dict(lid=0.9, open=0.10, slant=0.018), more=dict(skull_high=0.7, skull_wide=0.3), brows=dict(up=0.035, rise=-0.015)),
    "camila": face(1.01, 1.07, 1, 1.06, 0.95, 1, 0.98, 0.98, head=dict(beside_chin=-0.55, apples=0.1, low_cheeks=-0.1, mouth=-0.02, nose=0.04, chin=-0.06, wing=-0.02, tip=-0.02, corner=0.03, chin_ahead=-0.03, ears=-0.05, bridge=-0.01, head=0.02, chin_square=0.1), lips=(0.9, 0.8), cushion=(1.1, 1.2), eye=dict(slant=-0.017), more=dict(ears_back=0.7), brows=dict(up=-0.015)),
    "fernanda": face(1.01, 1.05, 1.04, 1.04, 0.97, 1, 0.97, 0.99, head=dict(beside_eyes=-0.3, beside_chin=0.2, nose=0.02, mouth=0, chin=-0.11, chin_ahead=0, ears=-0.05, corner=0.01, wing=-0.01, tip=-0.01, bridge=-0.03, low_cheeks=-0.2, head=0.01, chin_square=-0.1), lips=(0.8, 0.85), cushion=(1.2, 1.1), eye=dict(open=0.10), more=dict(ears_back=0.5, skull_wide=0.4), brows=dict(up=-0.01, rise=-0.025)),
    "mariana": face(1.06, 1.22, 1.14, 1.18, 0.96, 0.99, 1.01, 0.99, head=dict(beside_chin=1.15, apples=-0.45, low_cheeks=-0.95, nose=0.01, mouth=0.04, chin=0.06, wing=0, tip=-0.04, bridge=-0.03, corner=0.01, chin_ahead=-0.01, chin_square=-0.2), lips=(0.9, 1), cushion=(1.15, 1.05), eye=dict(lid=0.9, open=0.12, slant=0.017), more=dict(ears_up=-0.5, skull_high=0.5), brows=dict(up=0.055)),
    "patricia": face(0.99, 0.98, 1.06, 1.05, 0.91, 0.96, 1, 1, head=dict(beside_eyes=-0.4, beside_chin=-0.4, apples=0.35, low_cheeks=0.2, nose=-0.05, mouth=-0.05, chin=-0.16, wing=0.02, tip=0.07, chin_ahead=-0.03, ears=-0.05, corner=0.03, bridge=0.12, head=0.01), lips=(0.9, 0.85), cushion=(1.05, 1), more=dict(ears_back=1, skull_high=0.5, skull_wide=0.4), brows=dict(up=-0.02)),
    "renata": face(1.01, 1.02, 1.05, 0.96, 0.88, 1.04, 1.02, 1, head=dict(beside_eyes=0.4, beside_chin=-0.5, apples=0.55, low_cheeks=0.95, nose=-0.03, mouth=-0.02, chin=-0.05, tip=0.04, ears=-0.05, bridge=0.08, head=0.04, chin_ahead=0.01, chin_square=-0.3), lips=(0.95, 0.85), cushion=(1, 1.05), eye=dict(lid=-0.2, open=0.14), more=dict(skull_wide=0.7)),
    "gabriela": face(0.99, 1, 0.99, 0.98, 0.89, 1, 1, 1, head=dict(beside_eyes=-0.9, beside_chin=0.35, low_cheeks=0.5, apples=0.25, beside_nose=1.2, nose=0.01, mouth=-0.03, chin=-0.04, neck_size=-0.1, corner=-0.02, wing=-0.01, tip=0.02, bridge=-0.03, chin_square=-0.1), lips=(0.95, 0.85), cushion=(0.95, 1.05), eye=dict(lid=0.9, size=-0.09, slant=0.034), more=dict(skull_wide=-0.3, ears_back=-0.5, skull_high=-0.5), brows=dict(up=-0.01)),
    "sofia": face(1.01, 1.02, 1.01, 0.92, 0.86, 0.98, 0.96, 0.98, head=dict(beside_eyes=0.4, beside_chin=0.1, low_cheeks=0.45, nose=0.03, mouth=0, chin=0.05, wing=-0.01, tip=0.02, chin_ahead=0.03, ears=-0.05, corner=0.05, bridge=-0.06, apples=0.1, head=-0.03), lips=(0.95, 0.9), cushion=(1, 1.1), eye=dict(lid=-0.5), brows=dict(up=0.015), more=dict(skull_wide=0.2)),
    "marta": face(0.91, 0.84, 0.85, 0.82, 0.88, 1.2, 1.02, 0.99, head=dict(beside_eyes=1, beside_chin=-0.5, apples=1.05, low_cheeks=1.45, nose=-0.02, mouth=-0.01, chin=0.10, wing=0.02, corner=0, ears=-0.1, chin_ahead=0.04, bridge=-0.02, head=-0.06), lips=(1, 1.05), cushion=(1.45, 1.35), eye=dict(top=-0.04, lid=-0.6, size=0.06), more=dict(ears_back=1, skull_wide=0.4)),
    "rosa": face(1, 1.04, 1.06, 1.01, 1.03, 1.08, 1.02, 0.99, head=dict(beside_eyes=0.7, beside_chin=1.75, low_cheeks=0, nose=0.01, mouth=0, wing=0.005, tip=0.06, chin_ahead=0.05, ears=-0.05, corner=-0.01, bridge=0.06, apples=0, chin_square=0.1), lips=(1, 0.95), eye=dict(top=-0.02, lid=-0.5, size=0.06), more=dict(skull_wide=0.4, ears_back=-0.5, ears_up=-0.5), brows=dict(up=-0.02, rise=0.015, broad=1.12, full=1.15)),
    "yasmin": face(0.98, 0.91, 0.89, 0.89, 0.89, 1.01, 0.96, 0.98, head=dict(beside_eyes=0.4, beside_chin=0.6, low_cheeks=0.4, nose=0.04, mouth=0, chin=0.01, tip=0.03, chin_ahead=0.02, corner=-0.01, bridge=0.03, apples=0.2, head=-0.03, chin_square=-0.4), lips=(0.9, 1), cushion=(1.1, 0.95), lip=(1.02, 1.06, 1.0), brows=dict(up=-0.01, rise=-0.015), more=dict(skull_wide=0.4)),
    "jaqueline": face(1, 1.09, 1.02, 1.06, 0.95, 0.97, 1.1, 1.04, head=dict(beside_eyes=0.7, beside_chin=0.8, apples=0.05, nose=0.04, mouth=0.04, tip=0.04, chin_ahead=-0.04, neck_size=0.19, chin=0.08, wing=-0.01, bridge=0.05, corner=-0.01, low_cheeks=0, head=0.04, chin_square=-0.5), lips=(0.95, 0.9), cushion=(1, 1.05), eye=dict(lid=0.6, slant=0.022), more=dict(ears_up=-0.5), brows=dict(up=0.01, rise=0.02, broad=1.1)),
    "katia": face(0.8, 0.7, 0.79, 0.85, 0.88, 1.12, 0.99, 1.01, head=dict(beside_eyes=1.3, beside_chin=0.55, apples=1, low_cheeks=1.05, nose=0, wing=0.02, tip=0.04, ears=-0.04, chin_ahead=0.05, mouth=0.005, chin=0.20, bridge=0.06, corner=0.03, head=-0.08, chin_square=-0.1), lips=(0.85, 1), cushion=(1.2, 1.05), lip=(1.03, 1.07, 1.0), eye=dict(top=-0.02, lid=-0.4), brows=dict(up=-0.01, rise=0.045, broad=1.08)),
    "luana": face(0.84, 0.9, 1.05, 1.04, 0.91, 1, 0.97, 1, head=dict(beside_chin=1.05, low_cheeks=0.05, apples=0.25, chin=-0.09, tip=0.07, chin_ahead=0.04, ears=-0.05, mouth=-0.025, corner=-0.01, nose=-0.01, bridge=0.06, chin_square=0.1), lips=(0.75, 0.9), cushion=(1.3, 1.1), eye=dict(lid=-0.2, size=0.06, slant=-0.017), more=dict(skull_wide=0.3, ears_back=-0.5), brows=dict(up=0.01)),
    "thais": face(1.03, 1.16, 1.07, 1.11, 0.97, 1.04, 1.05, 1.02, head=dict(beside_chin=-0.05, low_cheeks=-0.2, nose=0.04, mouth=0.03, tip=-0.03, corner=0.01, ears=-0.04, chin_ahead=-0.01, neck_size=0.16, wing=-0.02, bridge=-0.05, apples=-0.35, head=0.02, chin=-0.02, chin_square=0.2), lips=(0.7, 0.75), cushion=(1.2, 1.05), eye=dict(size=0.03), more=dict(skull_wide=0.3, ears_back=-0.5), brows=dict(up=0.015)),
}


def laid_flat(row):
    """A line of `OWN` as {(group, name): value}, all of them such as are added."""
    out = {(group, name): value for group in ("head", "more", "eye") for name, value in row.get(group, {}).items()}
    for group, many in (("face", 8), ("lips", 2), ("cushion", 2)):
        out.update({(group, name): float(value) for name, value in enumerate(np.log(np.ones(many) * row.get(group, 1.0)))})
    brows = row.get("brows", {})
    out.update({("brows", name): brows[name] for name in ("up", "rise") if name in brows})
    out.update({("brows", name): float(np.log(brows[name])) for name in ("broad", "full") if name in brows})
    return out


def said_of(group, name, total):
    """How much of that the words themselves say, for the outline of the face, where they say too much of it; of all else None: who asks for a small mouth is to have one."""
    return float(total["face"][name]) if group == "face" else None


# How firmly `akin` holds to what all have in common, against what goes with the years, the breadth of the face and the word itself (chosen by leaving each of the people out in turn).
HOLDS = 8.0


@functools.lru_cache(maxsize=None)
def taught(sex):
    """What the lines of `OWN` have in common: {(group, name): (mean, [(middle, spread, how much of it goes with this)] for the years, the breadth of the face and the word)}."""
    import toon_people

    names = [name for name in OWN if toon_people.PEOPLE["rio-" + name]["sex"] == sex]
    rows, lines = [laid_flat(OWN[name]) for name in names], [toon_people.WORDS[name] for name in names]
    totals = [summed([(WORDS[word], much) for word, much in told(line)]) for _, line in lines]
    years, wide = np.array([age for age, _ in lines], float), np.array([total["face"][:4].mean() for total in totals])
    out = {}
    for key in sorted({key for row in rows for key in row}, key=str):
        own, said = np.array([row.get(key, 0.0) for row in rows]), [said_of(*key, total) for total in totals]
        about = np.stack([years, wide, np.zeros(len(names)) if said[0] is None else np.array(said)], axis=1)
        middle, spread = about.mean(axis=0), about.std(axis=0)
        spread[spread < 1e-6] = np.inf
        z = (about - middle) / spread
        out[key] = float(own.mean()), list(zip(middle, spread, np.linalg.solve(z.T @ z + HOLDS * np.eye(3), z.T @ (own - own.mean()))))
    return out


def akin(sex, years, line):
    """A line like those of `OWN` for somebody who has none. Those were set by eye for each of the people of the game, and most of what they say is no peculiarity of anybody: the words make a
    broad face too broad, a jaw too hollow, cheeks too flat. What all of them have in common, and what goes with the years, the breadth of the face and (in its outline) the word itself, is
    told to everybody.
    (With each of the 41 left out in turn and told by the others, the outline of the face is half as far off for the men and a third nearer for the women as without.)"""
    total, out = summed([(WORDS[word], much) for word, much in told(line)]), dict(head={}, more={}, eye={}, brows={}, face=np.zeros(8), lips=np.zeros(2), cushion=np.zeros(2))
    wide = float(total["face"][:4].mean())
    for (group, name), (mean, goes) in taught(sex).items():
        value = mean + sum(much * float(np.clip((one - middle) / spread, -2, 2)) for one, (middle, spread, much) in zip((years, wide, said_of(group, name, total) or 0.0), goes))
        out[group][name] = np.exp(value) if group == "brows" and name in ("broad", "full") else value
    return {**out, **{group: np.exp(out[group]) for group in ("face", "lips", "cushion")}}


# How much of the face the eyes with their gap fill at the most.
FILLED = {"female": 0.90, "male": 0.92}


def entry(sex, years, line, tone="light-brown", eyes="brown", brows=None, beard=None, wrinkles=None, blush=0.5, freckles=0, chance=1.0, own=None):
    """All the numbers of somebody told in words; `chance`, how much of `CHANCE` there is; `own`, a line like those of `WORDS` for this one alone (where there is none: `akin`)."""
    own = akin(sex, years, line) if own is None else own
    skin, lines, old = aged(years)
    young = float(np.interp(years, (18, 30), (1, 0)))
    softer = lambda word: (OF_WOMEN if sex == "female" else 1.0) * (1 - 0.7 * young) if word in HARD else 1.0
    of_sex = lambda row: {**row, "head": {**row["head"], "wing": WING_OF_WOMEN * row["head"]["wing"]}} if sex == "female" and "wing" in row.get("head", {}) else row
    total = summed([(of_sex(WORDS[word]), much * softer(word)) for word, much in told(line)] + [(YOUNG, young), (OLD, old), (thrown(sex, years, line), chance), (own or {}, 1.0)])
    brows = {**(brows or {}), **((own or {}).get("brows") or {})}
    head = head_of(sex, total)
    look = eyes_of(sex, total, head["outline"], brows)
    # However narrow a face is told, the eyes keep a finger's breadth of it beside them.
    least = (0.5 + look["outer"][0]) / FILLED[sex]
    if head["outline"][-1] < least:
        head = {**head, "outline": (*head["outline"][:-1], rounded(least))}
    # Who has few lines for their age or many: the table knows better than the years.
    lines = lines if wrinkles is None else 0.5 * (lines + wrinkles)
    return {"sex": sex, "age": rounded(skin), "head": head, "eyes": look,
            "paint": paint_of(sex, total, lines, tone, eyes, brows.get("colour", (40, 28, 24)), blush, beard, freckles, (own or {}).get("lip", (1, 1, 1))), "figure": figure_of(sex, total)}


# What is said by hand of the faces of the new people (`toon_new.add`), by name: `row`, a line like those of `OWN` that comes on top of what is `akin` to them, and what is laid over the finished numbers word by
# word: `head`, `eyes`, `paint`. (They do not stand in OWN: from that `akin` learns what the people of the game have in common.)
NEW = {}


def on_top(row, more):
    """Two lines like those of `OWN` as one."""
    out = {group: {**row.get(group, {}), **{name: row.get(group, {}).get(name, 0.0) + value for name, value in more.get(group, {}).items()}} for group in ("head", "more", "eye")}
    times = {"broad", "full"}
    out["brows"] = {**row.get("brows", {}), **{name: row.get("brows", {}).get(name, 1.0) * value if name in times else row.get("brows", {}).get(name, 0.0) + value for name, value in more.get("brows", {}).items()}}
    return {**row, **out, **{group: np.array(row.get(group, 1.0)) * more.get(group, 1.0) for group in ("face", "lips", "cushion")}, **({"lip": more["lip"]} if "lip" in more else {})}


def laid_over(first, second):
    return {**first, **{word: laid_over(first[word], value) if isinstance(value, dict) and isinstance(first.get(word), dict) else value for word, value in second.items()}}


def of(name):
    """The numbers of somebody of `toon_people.WORDS`."""
    import toon_people

    one, (years, line) = toon_people.PEOPLE["rio-" + name], toon_people.WORDS[name]
    if name in NEW:
        made = entry(one["sex"], years, line, one["tone"], one["eyes"], one["brows"], one.get("beard"), one.get("wrinkles"), one.get("blush", 0.5), one.get("freckles", 0), own=on_top(akin(one["sex"], years, line), NEW[name].get("row", {})))
        return {**laid_over(made, {part: NEW[name][part] for part in ("head", "eyes", "paint") if part in NEW[name]}), "as": f"parle-{name}-trabalho"}
    out = entry(one["sex"], years, line, one["tone"], one["eyes"], one["brows"], one.get("beard"), one.get("wrinkles", 0.0) if years < 60 else one.get("wrinkles"), one.get("blush", 0.5), one.get("freckles", 0),
                chance=0.0 if name in OWN else 1.0, own=OWN.get(name))
    return {**out, "as": f"parle-{name}-trabalho"}


def fill():
    """Everybody of the table laid into `toon_heads.TARGETS` and `toon_figure.FIGURES`; who stands there already, made by hand, stays."""
    import toon_figure
    import toon_heads
    import toon_people

    for name, (years, line) in toon_people.WORDS.items():
        if name in toon_figure.FIGURES:
            toon_figure.FIGURES[name].setdefault("stature", stature_of(toon_people.PEOPLE["rio-" + name]["sex"], years, line))
        if name in toon_heads.PEOPLE_AND_TARGETS and name in toon_figure.FIGURES:
            continue
        made = of(name)
        figure = made.pop("figure")
        toon_figure.FIGURES.setdefault(name, {**figure, **toon_people.FIGURE.get(name, {}), "stature": stature_of(toon_people.PEOPLE["rio-" + name]["sex"], years, line)})
        if name not in toon_heads.PEOPLE_AND_TARGETS:
            toon_heads.TARGETS[name] = toon_heads.PEOPLE_AND_TARGETS[name] = made
