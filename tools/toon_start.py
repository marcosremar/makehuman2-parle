#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    The start of the cartoon chain (`toon_pilot`) from MakeHuman alone: a plain young woman and a plain young man, bare, in the form the chain expects of a file. No character
    of the cast, of the game or of any other program is read here, and no measure of one is written down here. Their heads are our two standard heads, in the cartoon style of
    `toon_heads`, by rules and numbers of our own; their bodies are MakeHuman's.

      python tools/toon_start.py <folder> [--clips FOLDER] [--only female|male] [--variant redonda|marcada|<one of toon_heads.PEOPLE>]      writes <folder>/mulher.glb, <folder>/homem.glb and <folder>/start.npz

    What comes from where:
    - The skin, the mouth lining and the places of eyes, teeth, tongue and joints: the base mesh hm08 (`data/base/hm08/base.obj`) with the mean of the three phenotypes at the
      age "young" (`data/target/hm08/macro_age`), everything else average. CC0 by the MakeHuman team, as each file says.
    - The bones: places from `default.mhskel`, weights from `default_weights.mhw` (both CC0), gathered under the names the game's clips use (`FROM`).
    - The shape keys: MakeHuman's targets, its units of the face (`face-poses.json`) and the ten shapes of the pack faceunits01 by Mika Suominen (CC0 by its own list,
      `data/parle_faceunits/faceunits01.json`), mixed as `KEYS` tells, name by name.
    - Made here by rule: the form of the head (`toon_heads`), the globes of the eyes with their lids, lashes and eyebrows (`toon_eyes`, by the numbers of `toon_heads.LOOK`), the teeth and the
      gums, and every picture (skin, iris, tooth, tongue, brow).
    - The clips: from a folder that is named (`--clips`, or TOON_CLIPS), one `<name>.clip.json` each, in the form of three.js (`clip.tracks`, `bindRotations`, `bindPositions`).
      This module says nothing about their licence and brings none along: without a folder there is one clip, `idle`, made here, that stands and breathes.

    Numpy alone. Inside, the axes are those of the file: metres, y up, the face to +z. `body(sex)` gives points, joints and weights in the order of the base mesh, in Blender's axes.
"""
import functools
import json
import os
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

# Many small products of matrices: on a PC that is busy the threads of the library wait for each other, and six seconds became several minutes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parle_mouth  # noqa: E402
import parle_teeth  # noqa: E402
import toon_elbows  # noqa: E402
import toon_eyes  # noqa: E402
import toon_figure  # noqa: E402
import toon_glb  # noqa: E402
import toon_heads  # noqa: E402
import toon_knees  # noqa: E402
import toon_neck  # noqa: E402
import toon_reach  # noqa: E402
import toon_relief  # noqa: E402
import toon_shoulders  # noqa: E402
import toon_smile  # noqa: E402
import toon_tone  # noqa: E402
import toon_words  # noqa: E402
import toon_whiskers  # noqa: E402

sys.modules.setdefault("toon_start", sys.modules[__name__])        # run as a program it is the same module for `toon_heads`
DATA = Path(os.environ.get("TOON_DATA", Path(__file__).resolve().parents[1] / "data"))
SEXES = {"female": "mulher", "male": "homem"}
SKIN = 13380                                                       # points of the skin in the base mesh; after them come its helpers
TONGUE, LOWER, UPPER = (13380, 13606), (14992, 15060), (15060, 15128)
GLOBES = {"Left": (14598, 14670), "Right": (14670, 14742)}
RATE = 24                                                          # frames a second of the clips that are written

# ---- the skeleton: the names of the game's clips, and which bones of MakeHuman each one gathers

FINGERS = {"Thumb": 1, "Index": 2, "Middle": 3, "Ring": 4, "Pinky": 5}
CLIPS = """acknowledging agreeing angryGesture blowKiss counting disappointed dismissingHand excited happyGesture idle idleBreathing idleFemale idleWeightShift jogging laughing
maleStartWalk maleStopWalk maleTurn180 maleWalk maleWalkConfident maleWalkRelaxed maleWalkTexting nodYesFirm pointing reachingOut reactingSurprised rejected relievedSigh shakeNo
shakeNoFirm shakingItOff shrugging startWalk stopWalk surprised talkAmused talkArmSide talkConversation talkHandsForward talking talkQuestionOneHand talkQuestionTwoHands tellingSecret
terrified thankful thinking turn180 turnLeft90 turnRight90 walk walkFemale walkFeminine walkStrut walkTexting waving whateverGesture yellingAngry yellOut""".split()


def tree():
    """The bones in the order of the file: [(name, parent)]."""
    out = [("Hips", None)]
    for side in ("Left", "Right"):
        out += [(side + "UpLeg", "Hips"), (side + "Leg", side + "UpLeg"), (side + "Foot", side + "Leg"), (side + "ToeBase", side + "Foot"), (side + "Toe_End", side + "ToeBase")]
    out += [("Spine", "Hips"), ("Spine1", "Spine"), ("Spine2", "Spine1")]

    def arm(side):
        rows = [(side + "Shoulder", "Spine2"), (side + "Arm", side + "Shoulder"), (side + "ForeArm", side + "Arm"), (side + "Hand", side + "ForeArm")]
        for finger in ("Index", "Middle", "Pinky", "Ring", "Thumb"):
            rows += [(f"{side}Hand{finger}{number}", f"{side}Hand{finger}{number - 1}" if number > 1 else side + "Hand") for number in (1, 2, 3, 4)]
        return rows + [(side + "WristHelper", side + "ForeArm"), (side + "ElbowHelper", side + "Arm"), (side + "ShoulderHelper", side + "Shoulder")]

    return out + arm("Left") + [("Neck", "Spine2"), ("Head", "Neck"), ("HeadTop_End", "Head")] + arm("Right")


TREE = tree()
NAMES, PARENT = [name for name, _ in TREE], dict(TREE)
NUMBER = {name: number for number, name in enumerate(NAMES)}
# Of which bone of MakeHuman each of ours has its place (its head, or with a "!" its tail). The spine has five there and three here: the two that bend least are left out.
FROM = {"Spine": "spine04", "Spine1": "spine02", "Spine2": "spine01", "Neck": "neck01", "Head": "head", "HeadTop_End": "head!"}
# Whose skin goes with whom; a bone that is not here gives its skin to the nearest one above it that is.
GATHERS = {"root": "Hips", "spine04": "Spine", "spine02": "Spine1", "spine01": "Spine2", "neck01": "Neck", "head": "Head"}
for side in ("Left", "Right"):
    at = side[0]
    FROM |= {side + "UpLeg": f"upperleg01.{at}", side + "Leg": f"lowerleg01.{at}", side + "Foot": f"foot.{at}", side + "ToeBase": f"toe3-1.{at}", side + "Toe_End": f"toe3-3.{at}!",
             side + "Shoulder": f"clavicle.{at}", side + "Arm": f"upperarm01.{at}", side + "ForeArm": f"lowerarm01.{at}", side + "Hand": f"wrist.{at}",
             side + "WristHelper": f"wrist.{at}", side + "ElbowHelper": f"lowerarm01.{at}", side + "ShoulderHelper": f"upperarm01.{at}"}
    GATHERS |= {f"upperleg01.{at}": side + "UpLeg", f"lowerleg01.{at}": side + "Leg", f"foot.{at}": side + "Foot", f"clavicle.{at}": side + "Shoulder", f"upperarm01.{at}": side + "Arm",
                f"lowerarm01.{at}": side + "ForeArm", f"wrist.{at}": side + "Hand", **{f"toe{number}-1.{at}": side + "ToeBase" for number in range(1, 6)}}
    for finger, number in FINGERS.items():
        FROM |= {f"{side}Hand{finger}{part}": f"finger{number}-{min(part, 3)}.{at}" + ("!" if part == 4 else "") for part in (1, 2, 3, 4)}
        GATHERS |= {f"finger{number}-{part}.{at}": f"{side}Hand{finger}{part}" for part in (1, 2, 3)}
# A helper turns half as far as the bone below it, and takes the skin in the middle of the joint: (above, below, helper).
HELPERS = [(side + one, side + two, side + helper) for side in ("Left", "Right") for one, two, helper in
           (("Shoulder", "Arm", "ShoulderHelper"), ("Arm", "ForeArm", "ElbowHelper"), ("ForeArm", "Hand", "WristHelper"))]
MOST = 4                                                           # bones a point can hang on

# ---- the shape keys: what each is mixed from. "unit " is a unit of MakeHuman's face (with "-" its way back), "pack " a shape of faceunits01 ("~" mirrored), the others are targets.

BOTH = lambda name, much=1.0: {f"l-{name}": much, f"r-{name}": much}
IN = lambda folder, mix: {f"{folder}/{name}": much for name, much in mix.items()}
SMILE = {"pack mouthSmileLeft": 1.0, "pack ~mouthSmileLeft": 1.0}
WIDE = {"pack mouthStretchLeft": 1.0, "pack mouthStretchRight": 1.0}
PRESS = {"pack mouthPressLeft": 1.0, "pack mouthPressRight": 1.0}


def mixed(*parts):
    """One mix out of several: (mix, how much of it) one after the other."""
    out = {}
    for mix, much in zip(parts[::2], parts[1::2]):
        for name, share in mix.items():
            out[name] = out.get(name, 0.0) + share * much
    return out


JAW = {"pack jawOpen": 1.0}
KEYS = {
    "viseme_sil": {},
    "viseme_PP": mixed(PRESS, 0.7), "viseme_FF": mixed({"pack mouthRollLower": 1.0, "unit UpperLipUp": 0.35}, 0.7),
    "viseme_TH": mixed(JAW, 0.22, {"unit TongueOut": 0.5}, 1.0), "viseme_DD": mixed(JAW, 0.20, {"unit -TonguePointVertical": 0.5}, 1.0),
    "viseme_kk": mixed(JAW, 0.24, {"unit -TongueVertical": 0.4}, 1.0), "viseme_CH": mixed({"pack mouthFunnel": 1.0}, 0.6, JAW, 0.08),
    "viseme_SS": mixed(WIDE, 0.35, JAW, 0.12), "viseme_nn": mixed(JAW, 0.16, {"unit -TonguePointVertical": 0.4}, 1.0), "viseme_RR": mixed({"pack mouthFunnel": 1.0}, 0.35, JAW, 0.20),
    "viseme_aa": mixed(JAW, 0.70), "viseme_E": mixed(JAW, 0.34, WIDE, 0.35), "viseme_I": mixed(JAW, 0.20, WIDE, 0.40, SMILE, 0.15),
    # (With the broader mouths of these heads the funnel alone left an "O" three and a half times as broad as tall.)
    "viseme_O": mixed(JAW, 0.52, {"pack mouthFunnel": 1.0}, 0.8, {"pack mouthPucker": 1.0}, 0.45), "viseme_U": mixed(JAW, 0.05, {"pack mouthPucker": 1.0}, 0.8),
    "jawOpen": JAW,
    **{f"eyeBlink{side}": {f"unit {side}UpperLidClosed": 1.0, f"unit {side}LowerLidUp": 0.3} for side in ("Left", "Right")},
    "browInnerUp": {"unit LeftInnerBrowUp": 1.0, "unit RightInnerBrowUp": 1.0},
    **{f"browDown{side}": {f"unit {side}BrowDown": 1.6} for side in ("Left", "Right")}, **{f"browOuterUp{side}": {f"unit {side}OuterBrowUp": 1.0} for side in ("Left", "Right")},
    **{f"eyeSquint{side}": {f"unit {side}LowerLidUp": 1.0} for side in ("Left", "Right")}, **{f"eyeWide{side}": {f"unit -{side}UpperLidClosed": 1.0} for side in ("Left", "Right")},
    "mouthSmileLeft": {"pack mouthSmileLeft": 1.0}, "mouthSmileRight": {"pack ~mouthSmileLeft": 1.0},
    **{f"mouthFrown{side}": {f"unit -Mouth{side}PullVertical": 1.0} for side in ("Left", "Right")}, **{f"cheekSquint{side}": {f"unit {side}CheekUp": 1.0} for side in ("Left", "Right")},
    "faceJaw": IN("chin", {"chin-width-incr": 1.0}), "faceChin": IN("chin", {"chin-prominent-incr": 1.0}), "faceCheek": IN("cheek", BOTH("cheek-bones-incr")),
    "faceCheekVolume": IN("cheek", BOTH("cheek-volume-incr")), "faceEyeSize": IN("eyes", BOTH("eye-scale-incr")), "faceEyeOpen": IN("eyes", BOTH("eye-height2-incr")),
    "faceEyeSpacing": IN("eyes", BOTH("eye-trans-out")), "faceEyeTilt": IN("eyes", BOTH("eye-corner1-up")), "faceBrowAngle": IN("eyebrows", {"eyebrows-angle-up": 1.0}),
    "faceBrowHeight": IN("eyebrows", {"eyebrows-trans-up": 1.0}), "faceNoseWidth": IN("nose", {"nose-scale-horiz-incr": 1.0}), "faceNoseLength": IN("nose", {"nose-scale-vert-incr": 1.0}),
    "faceNoseTip": IN("nose", {"nose-point-up": 1.0}), "faceNoseHump": IN("nose", {"nose-hump-incr": 1.0}), "faceMouthWidth": IN("mouth", {"mouth-scale-horiz-incr": 1.0}),
    "faceLipVolume": IN("mouth", {"mouth-upperlip-volume-incr": 1.0, "mouth-lowerlip-volume-incr": 1.0}), "faceCupidBow": IN("mouth", {"mouth-cupidsbow-incr": 1.0}),
    "faceHeadWidth": IN("head", {"head-scale-horiz-incr": 1.0}), "faceJawSoft": IN("chin", {"chin-bones-decr": 1.0}), "faceOval": IN("head", {"head-oval": 1.0}),
    "faceVChin": IN("head", {"head-invertedtriangular": 1.0}),
    "noseShape-grego": IN("nose", {"nose-greek-incr": 1.0}), "noseShape-ponta-arredondada": IN("nose", {"nose-point-width-incr": 1.0}),
    "noseShape-base-larga": IN("nose", {"nose-width1-incr": 1.0, "nose-width2-incr": 0.6}), "noseShape-curvo": IN("nose", {"nose-curve-convex": 1.0}),
    "noseShape-curto": IN("nose", {"nose-scale-vert-decr": 1.0}), "noseShape-reto-estreito": IN("nose", {"nose-width2-decr": 1.0, "nose-width3-decr": 0.6}),
    "noseShape-asa-arredondada": IN("nose", {"nose-flaring-incr": 1.0}), "noseShape-pontudo": IN("nose", {"nose-point-width-decr": 1.0, "nose-scale-depth-incr": 0.5}),
    "noseShape-ponta-caida": IN("nose", {"nose-point-down": 1.0}), "noseShape-baixo-largo": IN("nose", {"nose-scale-depth-decr": 0.7, "nose-scale-horiz-incr": 0.8}),
    "mouthClose": {"rule close": 1.0}, "mouthPucker": {"pack mouthPucker": 1.0}, "mouthFunnel": {"pack mouthFunnel": 1.0},
    "mouthPressLeft": {"pack mouthPressLeft": 1.0}, "mouthPressRight": {"pack mouthPressRight": 1.0}, "mouthRollLower": {"pack mouthRollLower": 1.0}, "mouthRollUpper": {"pack mouthRollUpper": 1.0},
    "mouthStretchLeft": {"pack mouthStretchLeft": 1.0}, "mouthStretchRight": {"pack mouthStretchRight": 1.0}}
SPOKEN = [f"viseme_{name}" for name in ("TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "I", "O")] + ["jawOpen"]
# The mouth that is narrow and stands forward, as in "oh" and "oo": the units of the kit bring its corners in by a fifth and leave them pointed, and an "oh" was a broad slit. These are drawn
# on the finished lips, as `toon_smile.ROUND` has them but for what is said here: with the lips as full as they are, the jaw opens them more and the upper one covers more of the teeth.
ROUNDED = {
    "viseme_O": {"wide": 0.47, "up": -0.030, "down": 0.030, "forward": (0.070, 0.065), "jaw": 0.58, "thin": 0.0},
    "viseme_U": {"wide": 0.40, "hole": 0.75, "up": -0.006, "down": 0.012, "forward": (0.085, 0.078), "jaw": 0.10, "thin": 0.40},
    "viseme_CH": {"wide": 0.64, "up": 0.020, "down": 0.030, "forward": (0.065, 0.050), "jaw": 0.10, "thin": 0.0},
    "mouthPucker": {}, "mouthFunnel": {"up": 0.025, "down": 0.035, "thin": 0.0}}
# Beside the lips (from, whole: eye distances from the line they meet on) the skin follows them so many times evened out: drawn alone, it had creases like a star round a narrow mouth.
BESIDE_LIPS, SOFTENED = (0.05, 0.22), 60
# What the game asks of every shape of a mouth but the open jaw: no point goes 1.5 mm another way than the mean of those beside it (its own test refuses the file). Here a little less, for a
# large person makes it more.
STRAY = 0.0011
OF_EYES, OF_TEETH, OF_TONGUE = ["faceEyeSpacing", "faceHeadWidth"], SPOKEN + ["faceMouthWidth", "faceHeadWidth"], SPOKEN + ["faceChin", "faceHeadWidth"]
# How far an eye looks at full weight (degrees): aside, and up or down.
LOOK = {"In": (-28, 0), "Out": (28, 0), "Up": (0, 22), "Down": (0, -22)}

# ---- what is painted: plain tones, chosen by eye (sRGB, 0 to 255)

# How much of the red of the lips is in the colour just inside of them; the rest is that of the mouth (`INNER`).
WET = 0.6
INNER, TONGUE_TONE, LASH = (104, 40, 40), (190, 98, 96), (0.075, 0.052, 0.046)
SKIN_MAP = 2048


# ---- reading MakeHuman

@functools.lru_cache(maxsize=1)
def base():
    """The base mesh: `points` (19158 x 3, decimetres, y up), where its map lies (`flat`), and of the skin and the tongue the faces, as numbers of points and of places on the map."""
    points, flat, faces, group = [], [], {"body": [], "helper-tongue": []}, ""
    for line in (DATA / "base/hm08/base.obj").read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            points.append(line.split()[1:4])
        elif line.startswith("vt "):
            flat.append(line.split()[1:3])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f ") and group in faces:
            faces[group].append([corner.split("/")[:2] for corner in line.split()[1:]])
    return SimpleNamespace(points=np.array(points, float), flat=np.array(flat, float), faces={name: np.array(some, np.int64) - 1 for name, some in faces.items()})


@functools.lru_cache(maxsize=None)
def target(name, folder="target/hm08"):
    """How far a target takes each point of the base mesh and of its helpers (decimetres)."""
    out = np.zeros_like(base().points)
    for line in (DATA / folder / f"{name}.target").read_text(encoding="utf-8").splitlines():
        words = line.split()
        if len(words) == 4 and words[0].isdigit():
            out[int(words[0])] = [float(word) for word in words[1:]]
    return out


def mirrored(step):
    """A step of the points of the base mesh (n x 3) on the other side of the face."""
    points, some = base().points, np.flatnonzero(step.any(axis=1))
    there = np.concatenate([((points[few] * (-1, 1, 1))[:, None] - points[None]).__pow__(2).sum(axis=2).argmin(axis=1) for few in np.array_split(some, len(some) // 100 + 1)])
    out = np.zeros_like(step)
    out[there] = step[some] * (-1, 1, 1)
    return out


@functools.lru_cache(maxsize=1)
def rig():
    """MakeHuman's skeleton: `bones`, the points round each joint, and the weights of the 163 bones (points x bones) in the order of `names`."""
    told = json.loads((DATA / "rigs/hm08/default.mhskel").read_text(encoding="utf-8"))
    given = json.loads((DATA / "rigs/hm08/default_weights.mhw").read_text(encoding="utf-8"))["weights"]
    names = []
    while len(names) < len(told["bones"]):
        names += [name for name, bone in told["bones"].items() if name not in names and (bone["parent"] is None or bone["parent"] in names)]
    share = np.zeros((len(base().points), len(names)))
    for name, rows in given.items():
        if rows:
            where, much = zip(*rows)
            share[list(where), names.index(name)] = much
    share[share.sum(axis=1) == 0, names.index("root")] = 1
    return SimpleNamespace(bones=told["bones"], joints=told["joints"], names=names, share=share / share.sum(axis=1, keepdims=True))


@functools.lru_cache(maxsize=None)
def shaped(sex, head=True, variant=None):
    """The plain young woman or man, helpers and all, in metres with the feet on the floor; with the head of the style, or without it as MakeHuman has it."""
    old = toon_heads.age_of(variant)
    points = base().points + sum(much * target(f"macro_age/{kind}-{sex}-{age}") for kind in ("african", "asian", "caucasian") for age, much in (("young", 1 - old), ("old", old)) if much) / 3
    points = points / 10
    points[:, 1] -= points[:SKIN, 1].min()
    if variant in toon_figure.FIGURES:
        points = toon_figure.shaped(points, sex, variant)
    points = toon_heads.styled(points, sex, variant) if head else points
    if not (head and variant in toon_figure.FIGURES):
        return points
    out, laid = toon_figure.neck_evened(points, variant), toon_heads.LAID.get((sex, variant))
    if laid:
        # Nose, lips and lids are laid on later by the place the head had when it was styled: they go down with it.
        down = to_blender(out - points)[GLOBES["Left"][0]:GLOBES["Right"][1]].mean(axis=0)
        toon_heads.LAID[sex, variant] = (laid[0], laid[1] + down, *laid[2:])
    return out


def joint(points, word):
    """Where the head of a bone of MakeHuman is, or with a "!" its tail: the middle of the points round it."""
    bone = rig().bones[word.rstrip("!")]
    return points[rig().joints[bone["tail" if word.endswith("!") else "head"]]].mean(axis=0)


def joints_of(points):
    """Where each of our bones begins (by its name), the two sides mirrored."""
    out = {name: joint(points, word) for name, word in FROM.items()}
    out["Hips"] = (out["LeftUpLeg"] + out["RightUpLeg"]) / 2 * (0, 0.45, 1) + out["Spine"] * (0, 0.55, 0)
    for name in [name for name in out if name.startswith("Left")]:
        other = "Right" + name[4:]
        out[name] = (out[name] + out[other] * (-1, 1, 1)) / 2
        out[other] = out[name] * (-1, 1, 1)
    for name in [name for name in out if not name.startswith(("Left", "Right"))]:
        out[name] = out[name] * (0, 1, 1)
    return out


# How the three bones of the back of somebody who stands lean ahead (degrees), from the hips up: over the hips ahead, then nearly plumb, and back to the neck. Nearly as the skeleton of the game has them, whose movements
# are laid on ours by the way the bones lie; the lowest by half as much, for a movement stands on hips laid back by 4 degrees, and with 12 ears and shoulders hung 5 cm behind the ankles, with 6 they are over them.
BACKBONE = (("Spine2", "Neck", -10.0), ("Spine1", "Spine2", -2.0), ("Spine", "Spine1", 6.0))


def upright(joints, sex, variant=None):
    """The same joints as a body stands: the hips straight over the knees and the spine straight over the hips, in the middle of the body. MakeHuman has them where the backbone lies, up to 10 cm behind that, and as soon as a movement
    laid the thighs the way it wants them the whole trunk stood 3 cm ahead of the feet (2026-12-26). Not the middle of the trunk itself: a belly would take the joints with it. Only for the finished figure: what
    shapes it (`toon_figure`) goes by the joints as they were.
    A trunk that leans back is set up by that plumb line: a movement lays its bones as they lean on whoever it was made for. One that stands already (MakeHuman's backbone goes straight up in it, as in our women; in our men it
    lies back by a twelfth of its length) was tipped over by the same: waist and chest 15 degrees ahead over the seat, and she stood swaybacked in every movement. There the bones lean as a `BACKBONE` does.
    (Of the people who are drawn, `variant`; the two plain ones, who have no figure of their own, stay on the plumb line.)"""
    over = (joints["LeftLeg"][2] + joints["RightLeg"][2]) / 2 - 0.008
    out = {name: np.array([at[0], at[1], over]) if name in ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "Spine1", "Spine2") else at for name, at in joints.items()}
    long = joints["Neck"][1] - joints["LeftUpLeg"][1]
    stands = float(variant in toon_figure.FIGURES and variant != sex) * toon_figure.smooth(-0.06, 0.01, (joints["Spine2"][2] - joints["Spine"][2]) / long)
    line = {"Neck": out["Neck"][2]}
    for name, above, ahead in BACKBONE:
        line[name] = line[above] - (out[above][1] - out[name][1]) * np.tan(np.radians(ahead))
        out[name] = out[name] + (0, 0, stands * (line[name] - out[name][2]))
    # Nor do the hips stand farther apart on who has more on them: MakeHuman's went with the flesh by a fifth, and the legs of a stout one stood as if astride.
    apart = {"male": 0.0555, "female": 0.0600}[sex] * joints["HeadTop_End"][1]
    for side, way in (("Left", 1), ("Right", -1)):
        out[side + "UpLeg"] = out[side + "UpLeg"] * (0, 1, 1) + (way * apart, 0, 0)
        # The collarbone falls to the shoulder by a quarter, as it lies when somebody stands: from where MakeHuman has it a woman's fell twice as steeply, and every movement, laying it level, lifted her shoulders by 2 to 4 cm.
        root, arm = joints[side + "Shoulder"], joints[side + "Arm"]
        out[side + "Shoulder"] = np.array([root[0], arm[1] + 0.28 * abs(arm[0] - root[0]), root[2]])
    return out


def weights_of(points, joints):
    """How much each point of the base mesh hangs on each of our bones (points x bones): what MakeHuman's say, gathered, the middle of each joint of the arm given to its helper."""
    made, out = rig(), np.zeros((len(points), len(NAMES)))
    for number, name in enumerate(made.names):
        above = name
        while above not in GATHERS:
            above = made.bones[above]["parent"]
        out[:, NUMBER[GATHERS[above]]] += made.share[:, number]
    for above, below, helper in HELPERS:
        up, low, mid = (NUMBER[name] for name in (above, below, helper))
        some = (out[:, up] > 0) & (out[:, low] > 0)
        if helper.endswith("ShoulderHelper"):
            some &= np.linalg.norm(points - joints[below], axis=1) < 0.06
        both, share = out[some, up] + out[some, low], out[some, low] / (out[some, up] + out[some, low])
        out[some, up], out[some, mid], out[some, low] = both * np.maximum(1 - 2 * share, 0), both * (1 - np.abs(1 - 2 * share)), both * np.maximum(2 * share - 1, 0)
    least = np.sort(out, axis=1)[:, -MOST][:, None]
    out = np.where(out >= least, out, 0)
    return out / out.sum(axis=1, keepdims=True)


def skin_hung(points, joints, size=1.0):
    """The same as the skin of a finished figure hangs, with the shoulders and all round them as `toon_shoulders` finds them, the elbows and
    the roots of the thumbs as `toon_elbows` does and the knees as `toon_knees` (`weights_of` alone serves who only asks what is arm and what is trunk, as those who shape a figure do). `size`: how much larger the figure is written than these points are."""
    out, made = weights_of(points, joints), rig()
    between = np.stack([made.share[:SKIN, made.names.index(f"shoulder01.{side}")] for side in "LR"], axis=1)
    skin, faces, joints = size * points[:SKIN], triangles_of("body")[0], {name: size * at for name, at in joints.items()}
    out[:SKIN] = toon_shoulders.hung(skin, faces, joints, out[:SKIN], NAMES, between)
    out[:SKIN] = toon_elbows.webbed(skin, faces, joints, toon_elbows.hung(skin, faces, joints, out[:SKIN], NAMES))
    out[:SKIN] = toon_knees.hung(skin, joints, out[:SKIN], NAMES)
    return out


def neck_hung(points, out):
    """The same for a head whose neck was laid anew (`neck_tube`): there a point is no longer where it was on MakeHuman's head, and what it hangs on is told by the place it has now. All of the jaw is the head's down to the
    throat, under it less and less, and shoulders and chest hold nothing over the foot of the neck: the corner of the jaw came out in spikes as soon as the head was held a little otherwise than the neck."""
    spot = toon_heads.shape.Spot(to_blender(points), toon_heads.marks_of(to_blender(points)), "any")
    foot, local, rise = spot.known.foot, spot.local, toon_heads.rise
    level = local[:, 2] - foot[2] - 0.22 * np.clip(local[:, 1] - foot[1], -0.2, 1.6)
    here = np.flatnonzero((np.arange(len(points)) < SKIN) & (level > -1.7) & (level < 0.6) & (np.abs(local[:, 0]) < 1.6))
    head, neck = NUMBER["Head"], NUMBER["Neck"]
    # (In front of the throat is only chin.)
    share = np.maximum(rise(level, -0.55, 0.02), rise(local[:, 1] - foot[1], 0.55, 0.30) * rise(local[:, 2], foot[2] - 0.35, foot[2] - 0.20))[here]
    rest = out[here].copy()
    rest[:, head] = 0
    whole = rest.sum(axis=1, keepdims=True)
    rest = np.where(whole > 0.02, rest / np.maximum(whole, 1e-9), np.eye(len(NAMES))[neck])
    low = rise(level[here], -0.45, -1.10)[:, None]
    rest = low * rest + (1 - low) * np.eye(len(NAMES))[neck]
    new = out.copy()
    new[here] = share[:, None] * np.eye(len(NAMES))[head] + (1 - share)[:, None] * rest
    # Where what was told ends it goes over into what was: along the net, a few rounds.
    pairs, soft = toon_heads.neighbours(), np.zeros(len(points))
    soft[here] = rise(level[here], -1.7, -1.3) * rise(level[here], 0.6, 0.3)
    # (Behind the axis of the neck there is no jaw, and MakeHuman's shares go over from the head to the neck all the way down it: on the short stretch told here a shelf stood out of the nape
    # whenever a head was laid back.)
    axis = (to_blender(joint(points, "neck01")[None])[0, 1] - spot.marks.middle[1]) / spot.marks.unit
    soft[here] *= rise(local[here, 1], axis + 0.5, axis)
    many = np.maximum(np.bincount(pairs.ravel(), minlength=len(points)), 1)[:, None]
    out = out + soft[:, None] * (new - out)
    for _ in range(4):
        mean = np.stack([np.bincount(pairs[:, 0], out[pairs[:, 1], bone], len(points)) + np.bincount(pairs[:, 1], out[pairs[:, 0], bone], len(points)) for bone in range(out.shape[1])], axis=1) / many
        out[here] = 0.5 * (out[here] + mean[here])
    # (By degrees: cut off at the fourth, a stout man lost a fifth of the head from one point to the next beside the throat.)
    out[here] += soft[here, None] * (toon_shoulders.settled(out[here], NAMES) - out[here])
    return toon_shoulders.on_four(out)


def hang_of(points, joints, sex, variant):
    """How a whole person hangs on the bones: shoulders, throat and nape as each of those finds them."""
    out = skin_hung(points, joints, toon_figure.scale_of(variant, np.ptp(points[:SKIN, 1])))
    if "neck_tube" in toon_heads.told(sex, variant)[0]:
        out = neck_hung(points, out)
    out[:SKIN] = toon_neck.by_degrees(points[:SKIN], triangles_of("body")[0], out[:SKIN], NAMES, joints)
    out[:SKIN] = toon_neck.ending(triangles_of("body")[0], out[:SKIN], NAMES)
    return out


# ---- the shape keys

def posed(points, turns):
    """Where MakeHuman's face goes with some of its bones turned (`turns`: 3 x 3 by name, in the axes of the world), as steps."""
    made, at = rig(), {}
    for name in made.names:
        above = made.bones[name]["parent"]
        whole = at[above] if above else np.eye(4)
        if name in turns:
            own, head = np.eye(4), joint(points, name)
            own[:3, :3], own[:3, 3] = turns[name], head - turns[name] @ head
            whole = whole @ own
        at[name] = whole
    some = [number for number, name in enumerate(made.names) if not np.array_equal(at[name], np.eye(4))]
    step = np.zeros_like(points)
    for number in some:
        whole = at[made.names[number]]
        step += made.share[:, number:number + 1] * (points @ whole[:3, :3].T + whole[:3, 3] - points)
    return step


@functools.lru_cache(maxsize=1)
def units():
    return json.loads((DATA / "base/hm08/face-poses.json").read_text(encoding="utf-8"))


def move_of(points, name):
    """What one ingredient of a key does to every point of the base mesh and its helpers (metres)."""
    kind, _, word = name.rpartition(" ")
    if kind == "pack":
        step = target(word.lstrip("~"), "parle_faceunits") / 10
        return mirrored(step) if word.startswith("~") else step
    if kind == "unit":
        told = units()[word.lstrip("-")]["reverse" if word.startswith("-") else "bones"]
        return posed(points, {bone: np.array(turn).reshape(3, 3) for bone, turn in told.items()})
    if kind == "rule":
        # The lips closed over an open jaw: the lower lip, which is what rolls in `mouthRollLower`, stays where it rests.
        roll = np.linalg.norm(target("mouthRollLower", "parle_faceunits"), axis=1)
        lip = np.clip(roll / (0.35 * roll[:SKIN].max()), 0, 1)
        lip[SKIN:] = 0
        return -(lip * lip * (3 - 2 * lip))[:, None] * target("jawOpen", "parle_faceunits") / 10
    return target(word) / 10


def keys_of(points, size=1.0, jaw=1.0, lips=1.0):
    """Every shape key as steps (metres). `size`: by how much the head is larger than MakeHuman's, for what is told in lengths (a target) grows with it;
    `jaw`: how far the jaw opens against that; `lips`: how far the lips go in all they do by themselves."""
    known = {}
    for mix in KEYS.values():
        for name in mix:
            if name not in known:
                known[name] = move_of(points, name) * (1.0 if name.startswith("unit ") else jaw if name in ("pack jawOpen", "rule close") else size * lips if name.startswith("pack ") else size)
                if name == "pack jawOpen":
                    known[name] = toon_heads.jaw_evened(points, toon_relief.at_corners(points, toon_relief.ringed(toon_heads.lip_rounded(points, known[name]), 4)))
                if name in ("pack mouthFunnel", "pack mouthPucker"):
                    known[name] = toon_relief.ringed(known[name], 2)
                if "mouthSmile" in name:
                    known[name] = toon_heads.SMILE * toon_heads.softened(points, known[name])
    out = {key: sum((much * known[name] for name, much in mix.items()), np.zeros_like(points)) for key, mix in KEYS.items()}
    return {key: toon_heads.calmed(points, step) if key.startswith(("brow", "eyeBlink", "eyeSquint", "eyeWide", "cheekSquint")) else step for key, step in out.items()}


def rounded(points, faces, moves, lining, eyes, marks):
    """The keys of ROUNDED for a finished face (metres, Blender's axes; `lining`: which points line the mouth): {key: steps}. A face whose lips the jaw does not part keeps those it has."""
    skin = SimpleNamespace(points=points, triangles=faces, moves={"jawOpen": moves["jawOpen"]}, lining=lining, balls=[(eye.centre, eye.radius) for eye in eyes.both],
                           middle=marks.middle, unit=marks.unit, nose=marks.nose, chin=marks.chin)
    try:
        mouth, drawn = toon_smile.renewed(skin, ROUNDED, look=ROUNDED)
    except ValueError:
        return {}
    at = mouth.at(points)
    off = np.hypot(np.maximum(np.abs(at[:, 0]) - mouth.half, 0), at[:, 2] - mouth.height(at[:, 0]))
    some = np.flatnonzero(~lining & (off < 1.2) & (at[:, 1] < 1.5))
    number = np.full(len(points), -1)
    number[some] = np.arange(len(some))
    edges = number[np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)]
    edges = edges[(edges >= 0).all(axis=1)]
    beside = np.bincount(edges.ravel(), minlength=len(some))[:, None]
    free = toon_smile.smooth(*BESIDE_LIPS, off[some])[:, None] * (1 - toon_smile.smooth(0.9, 1.2, off[some]))[:, None] * (beside > 0)
    for step in drawn.values():
        own = step[some]
        for _ in range(SOFTENED):
            total = np.stack([np.bincount(edges.ravel(), own[edges[:, ::-1].ravel(), part], len(some)) for part in range(3)], axis=1)
            own = own + 0.7 * free * (total / np.maximum(beside, 1) - own)
        step[some] = own
    return drawn


def tooth_picture(teeth, faces, flat):
    """The picture of the teeth (`teeth`: their points, face to -y; `flat`: where each lies on the map, from the top): those in front as they are, those behind in the dark. No light reaches the back
    of a mouth, and the player has none of that shade: the molars shone as white as the front teeth."""
    clear = parle_teeth.tooth_map()[..., ::-1]
    shade = parle_mouth.grow(parle_mouth.shade_map(parle_teeth.SIZE, parle_teeth.SIZE, flat[faces], parle_mouth.teeth_shade(teeth)[faces]), fill=1.0)
    out, lit = parle_mouth.darken(clear, shade, gums=True, wine=parle_mouth.WINE), parle_mouth.darken(clear, shade)
    # The gum behind the teeth is always in the dark; that before them has the light of the lips when they part.
    for row in range(parle_teeth.TOOTH_ROWS):
        outer = slice(parle_teeth.gum_strip(row), parle_teeth.gum_strip(row) + parle_teeth.GUM_H // 2)
        out[outer] = lit[outer]
    return 255 * np.clip(out, 0, 1)


def in_order(points, faces, moves):
    """The shapes of a mouth as the game takes them (`moves`: {key: steps} of points of the skin, metres; changed in place): what lies in one place goes one way, as the two points in each corner of the
    lips; no point strays from those beside it (`STRAY`); and `mouthClose` is the open jaw taken back, by a share of 0 to 1 at each place."""
    used = np.unique(faces)
    first, place = np.unique(np.round(points[used], 7), axis=0, return_index=True, return_inverse=True)[1:]
    place, count = place.ravel(), np.bincount(place.ravel())[:, None]
    whole = np.zeros(len(points), np.int64)
    whole[used] = place
    edges = np.sort(np.concatenate([whole[faces[:, [0, 1]]], whole[faces[:, [1, 2]]], whole[faces[:, [2, 0]]]]), axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    beside = np.maximum(np.bincount(edges.ravel(), minlength=len(first)), 1)[:, None]
    added = lambda number, values: np.stack([np.bincount(number, values[:, part], len(first)) for part in range(3)], axis=1)
    mouth = {key: added(place, moves[key][used]) / count for key in moves if key.startswith(("mouth", "viseme_", "jaw"))}
    for key, step in mouth.items():
        if key == "mouthClose":
            jaw = mouth["jawOpen"]
            step = -np.clip(-(step * jaw).sum(axis=1) / np.maximum((jaw ** 2).sum(axis=1), 1e-12), 0, 1)[:, None] * jaw
        elif key.startswith("mouth"):
            for _ in range(400):
                off = step - added(edges.ravel(), step[edges[:, ::-1].ravel()]) / beside
                far = np.linalg.norm(off, axis=1, keepdims=True)
                if far.max() < STRAY:
                    break
                step = step - 0.6 * off * np.clip((far - 0.8 * STRAY) / (0.2 * STRAY), 0, 1)
        moves[key][used] = step[place]


def along(before, step, at):
    """What a step known at some points (n x 3) does at other places near them: the straight rule that fits it best."""
    line = lambda some: np.column_stack([some - before.mean(axis=0), np.ones(len(some))])
    return line(at) @ np.linalg.lstsq(line(before), step, rcond=1e-6)[0]


# ---- the parts made by rule

def grid_faces(first, tall, wide, round_=False):
    """Two triangles for each mesh of a grid of `tall` rows of `wide` points; `round_` closes each row."""
    row, column = np.meshgrid(np.arange(tall - 1), np.arange(wide if round_ else wide - 1), indexing="ij")
    a, b = first + row * wide + column, first + row * wide + (column + 1) % wide
    return np.concatenate([np.stack([a, b, b + wide], axis=-1).reshape(-1, 3), np.stack([a, b + wide, a + wide], axis=-1).reshape(-1, 3)])


def ball(points):
    """The middle and the radius of the ball that lies nearest to some points."""
    found = np.linalg.lstsq(np.column_stack([2 * points, np.ones(len(points))]), (points ** 2).sum(axis=1), rcond=None)[0]
    return found[:3], float(np.sqrt(found[3] + found[:3] @ found[:3]))


def globe(middle, radius, rings=18, wide=24):
    """One globe, its first ring at the pole that looks ahead: points, triangles, places on the map (the pole in its middle)."""
    turn, tip = np.meshgrid(np.arange(wide + 1) * 2 * np.pi / wide, np.linspace(0, np.pi, rings))
    way = np.stack([np.sin(tip) * np.cos(turn), np.sin(tip) * np.sin(turn), np.cos(tip)], axis=-1).reshape(-1, 3)
    far = (tip / np.pi * 0.5).ravel()
    flat = np.stack([0.5 + far * np.cos(turn).ravel(), 0.5 + far * np.sin(turn).ravel()], axis=1)
    faces = grid_faces(0, rings, wide + 1)[:, ::-1]
    a, b, c = (way[faces[:, corner]] for corner in range(3))
    return middle + radius * way, faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-9], flat


# How wide the teeth of one side are (mm), from the middle to the back, as anatomy gives them for an upper and a lower row; only what they are to each other counts.
WIDTHS = {"upper": (8.5, 6.5, 7.5, 7.0, 7.0, 10.0, 9.5, 8.5), "lower": (5.3, 5.9, 6.9, 7.0, 7.1, 11.0, 10.5, 10.0)}
CROWN, IN_GUM, THICK = 0.60, 0.12, (0.0024, 0.0060)


def block_front(block, ahead):
    """Which points of a block of teeth are its front, upper edge and lower edge: those at its middle, not farther than so behind the foremost (`ahead`: how far ahead each point is, metres). On a face with a short chin the
    block leans, and of all that lay within 4 mm of its foremost point there was one edge alone: the lower teeth in front had no height, and stood a whole tooth too high."""
    aside = np.abs(block[:, 0])
    return (ahead > ahead.max() - 0.012) & (aside < 0.12 * aside.max())


def arch(helper, low):
    """The row of teeth and its gum in the room MakeHuman leaves for them (`helper`, the points of its plain block): (points, triangles)."""
    half, front, back = np.abs(helper[:, 0]).max(), helper[:, 2].max(), helper[:, 2].min()
    ends = [helper[some, 1] for some in (block_front(helper, helper[:, 2]), helper[:, 2] < back + 0.0055)]
    edge, root = ([some.max() if low == top else some.min() for some in ends] for top in (True, False))
    deep = lambda z, two: np.interp(z, (back, front), two[::-1])
    turn = np.linspace(-np.pi / 2, np.pi / 2, 721)
    line = np.stack([half * np.sin(turn), back + (front - back) * np.cos(turn)], axis=1)
    far = np.concatenate([[0], np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()])
    wide = np.array(WIDTHS["lower" if low else "upper"])
    wide = np.concatenate([wide[::-1], wide]) / wide.sum() / 2 * far[-1]
    places, faces, count = [], [], 0

    def spot(length):
        """The place on the arch that far along, and the way out of the mouth there."""
        x, z, angle = (np.interp(length, far, some) for some in (line[:, 0], line[:, 1], turn))
        out = np.stack([np.sin(angle) / half, np.cos(angle) / (front - back)], axis=-1)
        return x, z, out / np.linalg.norm(out, axis=-1, keepdims=True)

    round_ = np.arange(8) * np.pi / 4
    for number, (middle, broad) in enumerate(zip(wide.cumsum() - wide / 2, wide)):
        x, z, out = spot(middle)
        thick = np.interp(abs(number - 7.5), (0.5, 3.5, 5.5), (THICK[0], THICK[0] * 1.6, THICK[1]))
        rows = []
        for tall, side, fat in ((0.0, 0.82, 0.35), (0.10, 0.96, 0.70), (0.45, 0.98, 1.0), (CROWN + IN_GUM, 0.72, 1.0)):
            aside, ahead = np.sign(np.cos(round_)) * np.abs(np.cos(round_)) ** 0.6 * side * broad / 2, (np.sin(round_) * fat - 1) * thick
            high = deep(z, edge) + tall * (deep(z, root) - deep(z, edge))
            rows.append(np.stack([x + aside * out[1] + ahead * out[0], np.full(8, high), z - aside * out[0] + ahead * out[1]], axis=1))
        tip = rows[0].mean(axis=0)
        places += [*rows, tip[None]]
        faces += [grid_faces(count, 4, 8, True), np.stack([np.full(8, count + 32), count + np.arange(8), count + (np.arange(8) + 1) % 8], axis=1)]
        count += 33
    x, z, out = spot(np.linspace(0, far[-1], 33))
    section = ((CROWN, 0.0008), (CROWN + 0.08, 0.0016), (1.0, 0.0014), (1.0, -0.0090), (CROWN + 0.05, -0.0080), (CROWN, -0.0062))
    gum = np.stack([np.stack([x + off * out[:, 0], deep(z, edge) + tall * (deep(z, root) - deep(z, edge)), z + off * out[:, 1]], axis=1) for tall, off in section], axis=1)
    places.append(gum.reshape(-1, 3))
    faces.append(grid_faces(count, 33, 6, True))
    points, faces = np.concatenate(places), np.concatenate(faces)
    return points, outwards(points, faces)


def kept_in(row, step, points, skin_step, least=0.0022):
    """The move of the lower row of teeth (`step` of its points `row`), all of it so much further back that no part comes nearer than `least` (metres) to the skin before it as that has moved: a chin that goes back
    under a wide open mouth went over the gum, a purple patch on it."""
    faces, now, there = triangles_of("body")[0], (points + skin_step)[:SKIN], row + step
    skin = toon_eyes.Front(now, faces[~toon_relief.inside()[faces].any(axis=1)]).look(there[:, :2])[2]
    out = there[:, 2] + least - skin
    # (What lies far behind is the back of the head, seen through the open mouth.)
    far = np.isfinite(skin) & (out > 0) & (out < 0.035)
    return step - (0, 0, out[far].max()) if far.any() else step


def outwards(points, faces):
    """The triangles of closed pieces, each piece turned so that it looks out."""
    piece = parle_teeth.parts(points, faces)[faces[:, 0]]
    faces = faces.copy()
    for name in np.unique(piece):
        mine = piece == name
        corners = points[faces[mine]] - points[faces[mine]].mean(axis=(0, 1))
        if np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) < 0:
            faces[mine] = faces[mine][:, ::-1]
    return faces


def split(points, faces, corners):
    """A mesh whose map is told by corner (t x 3 x 2) as a file wants it: (the point each new one is, triangles, places on the map)."""
    rows = np.column_stack([faces.ravel(), np.round(corners.reshape(-1, 2) * 1e6).astype(np.int64)])
    kept, first, number = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return kept[:, 0], number.reshape(-1, 3), corners.reshape(-1, 2)[first]


# ---- the pictures

def picture(image):
    """A picture (rows x columns x 3 or 4, 0 to 255) as the bytes of a PNG."""
    image = np.clip(np.round(image), 0, 255).astype(np.uint8)
    tall, wide, parts = image.shape
    chunk = lambda word, data: struct.pack(">I", len(data)) + word + data + struct.pack(">I", zlib.crc32(word + data))
    rows = np.concatenate([np.zeros((tall, 1), np.uint8), image.reshape(tall, -1)], axis=1).tobytes()
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wide, tall, 8, 2 if parts == 3 else 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def texels(flat, faces, size):
    """Which pixels of a map each triangle covers: (pixel, triangle, how deep in it (0 at its rim), shares of its three corners), a pixel as often as triangles lie on it."""
    tri = flat[faces] * size - 0.5
    (ax, ay), (bx, by), (cx, cy) = tri[:, 0].T, tri[:, 1].T, tri[:, 2].T
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    low, high = np.maximum(np.floor(tri.min(axis=1)).astype(int) - 1, 0), np.minimum(np.floor(tri.max(axis=1)).astype(int) + 3, size)
    sound = np.flatnonzero((np.abs(area) > 1e-9) & (high > low).all(axis=1))
    # Triangles whose boxes are of one size (rounded up, so that there are few sizes) go through together.
    box = high - low
    box = np.where(box <= 8, box, np.where(box <= 32, (box + 3) // 4 * 4, (box + 15) // 16 * 16))
    key = box[sound, 0] * 100000 + box[sound, 1]
    order = np.argsort(key, kind="stable")
    found = []
    for some in np.split(sound[order], np.flatnonzero(np.diff(key[order])) + 1):
        wide, tall = box[some[0]]
        for few in np.split(some, range(int(3e6 // (wide * tall)) + 1, len(some), int(3e6 // (wide * tall)) + 1)):
            x, y = low[few, 0][:, None, None] + np.arange(wide)[None, None], low[few, 1][:, None, None] + np.arange(tall)[None, :, None]
            x_a, y_a, x_b, y_b, x_c, y_c, whole = (one[few][:, None, None] for one in (ax, ay, bx, by, cx, cy, area))
            two, three = ((x - x_a) * (y_c - y_a) - (x_c - x_a) * (y - y_a)) / whole, ((x_b - x_a) * (y - y_a) - (x - x_a) * (y_b - y_a)) / whole
            # A pixel past the rim belongs to the triangle still, so that no line of the ground shows at a seam.
            inner = np.minimum(np.minimum(two, three), 1 - two - three)
            which, row, column = np.nonzero((inner >= -1.0 / np.sqrt(np.abs(whole))) & (x < size) & (y < size))
            two, three = two[which, row, column], three[which, row, column]
            found.append(((low[few, 1][which] + row) * size + low[few, 0][which] + column, few[which], inner[which, row, column].astype(np.float32), np.stack([1 - two - three, two, three], axis=1).astype(np.float32)))
    return tuple(np.concatenate(part) for part in zip(*found))


def painted(flat, faces, size, ground, rule):
    """A map of the skin: `rule` (numbers of triangles, shares of their three corners) -> colours says what each pixel is. What no triangle covers takes on the colour beside it for some
    pixels, for a map that is seen from afar mixes in what lies past a rim, and beyond that it is the `ground`."""
    pixel, which, inner, shares = texels(flat, faces, size)
    # Whoever a pixel lies in deepest has it.
    order = np.lexsort((-inner, pixel))
    best = order[np.concatenate([[True], np.diff(pixel[order]) > 0])]
    image, done = np.empty((size * size, 3)), np.zeros(size * size, bool)
    image[:] = ground
    own = np.clip(shares[best], 0, 1).astype(float)
    image[pixel[best]], done[pixel[best]] = rule(which[best], own / own.sum(axis=1, keepdims=True)), True
    image, done = image.reshape(size, size, 3), done.reshape(size, size)
    for _ in range(6):
        total, many = np.zeros_like(image), np.zeros((size, size))
        for way, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            there = np.roll(done, way, axis)
            total += np.roll(image, way, axis) * there[..., None]
            many += there
        new = ~done & (many > 0)
        image[new], done = total[new] / many[new][:, None], done | new
    return image


# ---- the character

def to_blender(points):
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)


def to_file(points):
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def body(sex):
    """The skin of the start in the order of the base mesh and in Blender's axes: `points` (13380 x 3, metres), `joints` by name, `weights` (points x bones, in the order of `bones`)."""
    points = shaped(sex)
    joints = upright(joints_of(points), sex)
    return SimpleNamespace(points=to_blender(points[:SKIN]), joints={name: to_blender(at) for name, at in joints.items()}, weights=weights_of(points, joints)[:SKIN], bones=list(NAMES))


# Everybody of the table who was not made by hand has the head, the eyes, the paint and the figure their words tell (`toon_words`).
toon_words.fill()


def paint_for(sex, variant):
    """What a head is painted with: what `toon_heads` tells, and the beard of the table for the people of the game."""
    paint = toon_heads.painted_as(sex, variant)
    if variant not in toon_heads.TARGETS:
        return paint
    import toon_people

    return {"whiskers": toon_people.PEOPLE["rio-" + variant].get("beard"), **paint}


def triangles_of(group):
    """The faces of a part of the base mesh as triangles: numbers of points, and of places on the map."""
    faces = base().faces[group]
    halves = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    return halves[..., 0], halves[..., 1]


# Where the lids of the right and of the left eye lie on the map: two free places of MakeHuman's, each a ring (its middle, how far in and out it goes).
LIDS_AT = (((0.063, 0.305), (0.066, 0.940)), 0.016, 0.047, 0.052)


def lids_on_map(eyes, faces, first):
    """The faces of the new lids as places on the map: (t x 3, counted from 0, the places). Each eye lies on a ring of its own, the edge of the lids inside and the skin they are sewn to outside. (They used to lie where
    the old skin lay that they came from: two places at once on one spot at the corners, where paint showed as chips and dark lines.)"""
    out, spots, count = np.empty(faces.shape, np.int64), [], 0
    middles, inner, outer, rim = LIDS_AT
    start = first
    for eye, middle in zip(eyes, middles):
        rings, columns = eye.grid.shape[:2]
        grid = rings * columns
        ring, column = np.divmod(np.arange(grid), columns)
        radius, turn = inner + (outer - inner) * ring / (rings - 1), 2 * np.pi * column / columns
        # The skin beside the last ring: how far round it each point is, told by the ring it lies outside of.
        beside = np.asarray(eye.line)
        round_ = lambda some: np.unwrap(np.arctan2(*(some - eye.grid[-1][:, :2].mean(axis=0)).T[::-1]))
        told = round_(eye.grid[-1][:, :2])
        way = np.sign(told[-1] - told[0])
        at = np.arctan2(*(eye.mine[beside][:, :2] - eye.grid[-1][:, :2].mean(axis=0)).T[::-1])
        told, at = way * told, way * at
        at = told[0] + (at - told[0]) % (2 * np.pi)
        own = np.interp(at, np.r_[told, told[0] + 2 * np.pi], np.arange(columns + 1))
        # They stand in the order they are sewn in: round the ring one after the other, or a spike of that line lay over its neighbour.
        steps = (np.diff(own) + columns / 2) % columns - columns / 2
        turned = np.r_[own[0], own[0] + np.cumsum(steps)]
        side = np.sign(turned[-1] - turned[0])
        turned = side * np.maximum.accumulate(side * turned + 0.02 * np.arange(len(turned)))
        own = turned
        radius, turn = np.r_[radius, np.full(len(beside), rim)], np.r_[turn, 2 * np.pi * own / columns]
        spots.append(np.array(middle) + radius[:, None] * np.stack([np.cos(turn), np.sin(turn)], axis=1))
        number = np.full(start + grid, -1)
        number[beside], number[start:] = count + grid + np.arange(len(beside)), count + np.arange(grid)
        mine = ((faces >= start) & (faces < start + grid)).any(axis=1)
        out[mine] = number[faces[mine]]
        start, count = start + grid, count + grid + len(beside)
    return out, np.concatenate(spots)


def clear_of_ball(eye, step, over=0.014):
    """What a shape key does to the lids of an eye, so that none of them comes into the ball: with a deep hollow under the brow the white broke through the lid of an angry face. (rings x count x 3, in the world.)"""
    rest = eye.outward(eye.grid) - eye.centre
    there, least = rest + step, eye.radius + over * eye.unit
    far, before = np.linalg.norm(there, axis=-1, keepdims=True), np.linalg.norm(rest, axis=-1, keepdims=True)
    # What lies nearer than that at rest (the edge, what is hidden behind it) comes no nearer than it is.
    wanted = np.minimum(least, before)
    out = np.where(far < wanted, there / np.maximum(far, 1e-9) * wanted, there) - rest
    out[:toon_eyes.HIDDEN_RINGS] = step[:toon_eyes.HIDDEN_RINGS]
    return out


def coloured(at, known, paint, look, field=None, own=None, low=None):
    """The colour of places `at` of a head (n x 3, in eye distances, by whose landmarks `known` they are told): lines, blush, beard, lips, freckles and shades on the plain tone of `paint`. `look`: the eyes as
    `toon_eyes` has them; `field`, `own`: the relief of nose and mouth and the same places in its measure, for a head that has one; `low`: which of them are of the lower lip."""
    out, hair = np.tile(np.array(paint["tone"], float), (len(at), 1)), 0.0
    for much, colour in ((paint["beard"] * toon_heads.bearded(at, known) if paint["beard"] else 0 * at[:, 0], paint["beard_tone"]),
                         (0.34 * paint["lines"] * toon_heads.lined(at, known) if paint["lines"] else 0 * at[:, 0], 0.55 * np.array(paint["tone"], float)),
                         (toon_heads.blush(at, known) * paint["much"], paint["blush"]), (toon_heads.lip_share(at, known, paint["lips"]) if field is None else 0 * at[:, 0], paint["lip"])):
        out += much[:, None] * (np.array(colour, float) - out)
        if colour is paint["blush"] and paint.get("whiskers"):
            # Over the blush and under the lips.
            hair = toon_whiskers.share(at, known, paint["whiskers"]) * (1 - toon_heads.rise(at[:, 1], known.lobe[1] - 0.01, known.lobe[1] + 0.04) * toon_heads.rise(at[:, 2], known.ear[2] - 1.05 * known.ear_half[1], known.ear[2] - 0.92 * known.ear_half[1]))
            if field is not None:
                # (Under the red none: it would shine through where that is thin; and none on the nose, whose foot ends with its underside: the groove of the lip below it was bare.)
                hair = hair * (1 - toon_heads.rise(sum(toon_relief.red(field, own, paint.get("lip_way"))), 0.5, 1.0)) * (1 - toon_relief.on_the_nose(field, own) * toon_relief.over_the_lip(field, own))
            out += hair[:, None] * (toon_whiskers.colour(at, known, paint["whiskers"]) - out)
    if field is not None:
        out = toon_relief.lips_painted(field, own, out, paint["lip"], paint.get("lip_up"), paint.get("lip_way"), low) * toon_relief.nostrils_painted(field, own)
    if paint["freckles"]:
        out *= 1 - paint["freckles"] * toon_heads.freckled(at, known)[:, None] * (0.22, 0.38, 0.46)
    if paint["shades"]:
        # Lost in the plain tone of the body before the last whole triangle of the neck, whose rim showed as steps.
        lost = toon_heads.rise(at[:, 2], known.foot[2] - 0.75, known.foot[2] - 0.15) * toon_heads.rise(at[:, 1], 1.9, 1.4)
        out *= 1 + (paint["shades"] * lost)[:, None] * (toon_heads.shaded(at, known, look, paint["lips"], field is not None, paint.get("shade"), toon_relief.on_the_nose(field, own) if field is not None else None) - 1)
    return out


def made(sex, variant=None):
    """The whole character: its `joints` and its `parts`, each with points, triangles, map, the number of the place of each point (`place`), weights, shape keys and a picture."""
    plain = shaped(sex, False, variant)
    points, paint = shaped(sex, variant=variant), paint_for(sex, variant)
    joints, moves = upright(joints_of(points), sex, variant), keys_of(points, toon_heads.told(sex, variant)[0]["head"], toon_heads.jaw_share(points, plain),
                                         toon_heads.mouth_share(points, plain))
    hang = hang_of(points, joints, sex, variant)
    on_head = lambda count: np.eye(len(NAMES))[np.full(count, NUMBER["Head"])]
    parts = []

    def part(name, material, own, faces, flat, weights, keys, image, place=None, **more):
        parts.append(SimpleNamespace(name=name, material=material, points=own, faces=faces, flat=flat, weights=weights, keys=keys, image=image,
                                     place=np.arange(len(own)) if place is None else place, more=more))

    # The teeth first, for the lining of the mouth is told from the skin by them.
    rows = []
    for (first, last), low in ((UPPER, False), (LOWER, True)):
        own, faces = arch(points[first:last], low)
        steps = {key: along(points[first:last], moves[key][first:last], own) for key in OF_TEETH}
        if low:
            steps = {key: kept_in(own, step, points, moves[key]) if key in SPOKEN else step for key, step in steps.items()}
        rows.append((own, faces, steps))
    teeth, tooth_faces = np.concatenate([row[0] for row in rows]), np.concatenate([rows[0][1], rows[1][1] + len(rows[0][0])])
    tooth_moves = {key: np.concatenate([row[2][key] for row in rows]) for key in OF_TEETH}

    # The skin, with new lids laid into it: their points come after those of the base mesh.
    faces, corners = triangles_of("body")
    eyes = toon_heads.eyes_of(to_blender(points), sex, variant)
    skin = eyes.skin + sum(eye.outward(np.stack([0 * eye.ease, 0 * eye.ease, eye.ease], axis=1), step=True) for eye in eyes.both)
    turned = {key: to_blender(step[:SKIN]) for key, step in moves.items()}
    for eye in eyes.both:
        for key, step in turned.items():
            eye.step(key, step)
            if key.startswith("brow"):
                # The brow draws the skin over the lid along, less and less down to its edge. Where the old lid lay in a fold its two sides went different ways: that pushed the edge over the
                # line of the lashes, a black dot in the inner corner of an angry eye, and scratched the lid. So all of a lid goes as its rim does.
                way = np.concatenate([np.zeros((toon_eyes.HIDDEN_RINGS, eye.lids.count)), eye.lids.rings().T])
                rim = eye.steps[key][-1]
                for _ in range(4):
                    rim = (np.roll(rim, 1, axis=0) + 2 * rim + np.roll(rim, -1, axis=0)) / 4
                eye.steps[key] = rim[None] * way[..., None] ** 1.5
        for key in turned:
            eye.steps[key] = clear_of_ball(eye, eye.steps[key])
    flat, kept = base().flat, ~np.any([eye.gone for eye in eyes.both], axis=0)
    skin, faces_, skin_moves = toon_eyes.skin_after(eyes.both, skin, faces, turned)
    lids, spots = lids_on_map(eyes.both, faces_[kept.sum():], SKIN)
    faces, lids, flat, skin = faces_, lids + len(flat), np.concatenate([flat, spots]), to_file(skin)
    corners = np.concatenate([corners[kept], lids])
    skin_moves = {key: to_file(step) for key, step in skin_moves.items()}
    skin_hang = np.concatenate([hang[:SKIN], on_head(len(skin) - SKIN)])
    laid = toon_heads.LAID.get((sex, variant))
    if laid:
        # Where the head stands now: a figure may have let it down or brought it ahead as one body since the relief was laid.
        seat = toon_heads.marks_of(to_blender(points))
        laid = laid[0], seat.middle, seat.unit
        names = list(skin_moves)
        within = np.zeros((len(skin), 1))
        within[:SKIN, 0] = toon_relief.inside()
        place, faces, corners, flat, others = toon_relief.finer(*laid, to_blender(skin), faces, corners, flat, [skin_hang, within, *skin_moves.values()])
        skin, skin_hang, within, skin_moves = to_file(place), others[0], others[1][:, 0], dict(zip(names, others[2:]))
        corners, flat = toon_relief.room(laid[0], (place - laid[1]) / laid[2], faces, corners, flat)
    spots, number = np.unique(corners, return_inverse=True)
    of = np.empty(len(flat), np.int64)
    of[corners.ravel()] = faces.ravel()
    of, split_faces, flat = of[spots], number.reshape(-1, 3), flat[spots] * (1, -1) + (0, 1)
    lining = parle_mouth.mouth_piece(to_blender(skin[of]), flat, to_blender(teeth), split_faces)
    # Lips and cheeks are painted by where a place lies on the face and not by its points, whose net is coarse: so their outline is even.
    marks = toon_heads.marks_of(to_blender(points))
    drawn = rounded(to_blender(skin), faces, {"jawOpen": to_blender(skin_moves["jawOpen"])}, np.isin(np.arange(len(skin)), of[lining]), eyes, marks)
    for key, step in drawn.items():
        skin_moves[key] = to_file(step)
        jaw = {**toon_smile.ROUND[key], **ROUNDED[key]}["jaw"]
        moves[key] = np.concatenate([np.zeros_like(moves[key][:SKIN]), jaw * moves["jawOpen"][SKIN:]])
        if key in tooth_moves:
            tooth_moves[key] = jaw * tooth_moves["jawOpen"]
    # The hole of an "oo" is small and wants to be dark: without this the upper row stood right across it, a bar of teeth from corner to corner.
    out_of_it = np.repeat([away * marks.unit for away in toon_smile.TEETH_AWAY["viseme_U"]], [len(row[0]) for row in rows])
    tooth_moves["viseme_U"] = ROUNDED["viseme_U"]["jaw"] * tooth_moves["jawOpen"] + out_of_it[:, None] * (0, 1, 0)
    in_order(skin, faces, skin_moves)
    known, local, inside = toon_heads.shape.known(marks), (to_blender(skin[of]) - marks.middle) / marks.unit, lining.astype(float)
    front = local[split_faces]
    face = ((front[:, :, 2] > known.foot[2] - 1.0) & (front[:, :, 2] < 1.3) & (front[:, :, 1] < 2.2)).all(axis=1)

    if laid:
        # (Which faces are of the lower lip.)
        under = laid[0].fine.low[of[split_faces]].all(axis=1)

    def tone(number, shares):
        out, some = np.tile(np.array(paint["tone"], float), (len(number), 1)), face[number]
        at = (shares[some][:, None] @ local[split_faces[number[some]]])[:, 0]
        out[some] = coloured(at, known, paint, eyes.look, *((laid[0].field, at * (marks.unit / laid[2]) + (marks.middle - laid[1]) / laid[2], under[number[some]]) if laid else ()))
        if laid:
            # Just inside of the lips, before the lining begins: told by its place on the face it had the colour of the cheek or of the beard, seen in the corner of a round mouth from aside.
            # (All of it lies behind the line where the lips meet, so it may begin right there.)
            wet = np.clip(6 * (shares * within[of[split_faces[number]]]).sum(axis=1), 0, 1)
            out += wet[:, None] * (WET * np.array(paint["lip"], float) + (1 - WET) * np.array(INNER, float) - out)
        deep = np.clip((shares * inside[split_faces[number]]).sum(axis=1) * 1.6 - 0.6, 0, 1)
        return out + deep[:, None] * (np.array(INNER, float) - out)

    part("Body", "Human.body", skin[of], split_faces, flat, skin_hang[of], {key: step[of] for key, step in skin_moves.items()},
         painted(flat, split_faces, SKIN_MAP, np.array(paint["tone"], float), tone), of, lining=int(lining.sum()))

    hairs, sheet, corners, steps = toon_eyes.drawn_brows(eyes.both, to_blender(skin), faces, {key: to_blender(step) for key, step in skin_moves.items() if not key.startswith("viseme_")})
    # What a lid does the skin over it does a little too, and a brow that lies low would dip on to the eye with it.
    brow = np.arange(len(hairs)) % (len(hairs) // 2) < toon_eyes.BROW_ALONG * toon_eyes.BROW_ACROSS
    for key, step in steps.items():
        if key.startswith(("eyeBlink", "eyeSquint", "eyeWide")):
            step[brow] = 0
    sheet = np.array(sheet)
    of, split_faces, flat = split(hairs, sheet[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), corners.reshape(-1, 4, 2)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 2) * (1, -1) + (0, 1))
    part("Human.eyebrow", "Human.eyebrow", to_file(hairs[of]), split_faces, flat, on_head(len(of)), {key: to_file(step[of]) for key, step in steps.items() if np.abs(step).max() > 1e-5},
         255 * toon_eyes.brow_map(paint["brow"], np.array(paint.get("lash", LASH)), np.array(paint["tone"], float) / 255 * toon_tone.SUNNED * toon_tone.GOLD if eyes.look.get("brow_soft") else None, eyes.look.get("brow_soft", 0.0),
                                  bool(eyes.look.get("card")))[::-1], of, two_sided=True, blended=bool(eyes.look.get("card")))

    # Both globes in one piece, each with its own half of one map: the light in an eye lies on the same side in both.
    globes, pictures = [], []
    for number, eye in enumerate(eyes.both):
        own, sides, spots = toon_eyes.globe(eye.radius, eye.side, eye.look["gaze"] * eye.unit, toon_eyes.map_rings(eye.look, eye.unit, eye.radius), eye.look.get("gaze_in", toon_eyes.GAZE_IN))
        three = np.array([(face[0], face[step], face[step + 1]) for face in sides for step in range(1, len(face) - 1)])
        start = np.cumsum([0] + [len(face) for face in sides])
        at = np.array([(start[row], start[row] + step, start[row] + step + 1) for row, face in enumerate(sides) for step in range(1, len(face) - 1)])
        steps = {}
        for key in OF_EYES + [f"eyeLook{way}{side}" for side in GLOBES for way in LOOK]:
            step = toon_eyes.looked(own, key, eye.side, toon_heads.GAZE)
            steps[key] = np.zeros_like(own) if key.startswith("eyeLook") and step is None else eye.followed(key, own) if step is None else step
        of, split_faces, flat = split(own, three, (spots[at] * (0.5, 1) + (0.5 * number, 0)) * (1, -1) + (0, 1))
        globes.append((to_file(own + eye.centre)[of], split_faces, flat, {key: to_file(step)[of] for key, step in steps.items()}, of))
        pictures.append(255 * toon_eyes.eye_map(eye.look, eye.unit, eye.radius, paint["iris"], eye.side)[::-1])
    count = len(globes[0][0])
    part("Human.low-poly", "Human.low-poly", np.concatenate([one[0] for one in globes]), np.concatenate([globes[0][1], globes[1][1] + count]), np.concatenate([one[2] for one in globes]),
         on_head(2 * count), {key: np.concatenate([one[3][key] for one in globes]) for key in globes[0][3]}, np.concatenate(pictures, axis=1),
         np.concatenate([globes[0][4], globes[1][4] + globes[0][4].max() + 1]), rough=paint.get("eye_rough", 1.0))

    atlas = parle_teeth.atlas(to_blender(teeth), tooth_faces, np.linalg.norm(tooth_moves["jawOpen"], axis=1)) * (1, -1) + (0, 1)
    of, split_faces, flat = split(teeth, tooth_faces, atlas)
    part("Human.teeth_base", "Human.teeth_base", teeth[of], split_faces, flat, on_head(len(of)), {key: step[of] for key, step in tooth_moves.items()},
         tooth_picture(to_blender(teeth[of]), split_faces, flat), of, rough=0.4)

    faces, corners = triangles_of("helper-tongue")
    where = base().flat[corners]
    where = (where - where.min(axis=(0, 1))) / np.ptp(where, axis=(0, 1)) * (0.96, -0.96) + (0.02, 0.98)
    of, split_faces, flat = split(points, faces, where)
    part("Human.tongue01", "Human.tongue01", points[of], split_faces, flat, on_head(len(of)), {key: moves[key][of] for key in OF_TONGUE}, np.full((32, 32, 3), TONGUE_TONE, float), of, rough=0.5)
    large = toon_figure.scale_of(variant, np.ptp(parts[0].points[:, 1]))
    if large != 1:
        joints = {name: large * place for name, place in joints.items()}
        for one in parts:
            one.points, one.keys = large * one.points, {key: large * step for key, step in one.keys.items()}
    return SimpleNamespace(sex=sex, joints=joints, parts=parts, large=large)


# ---- how the bones lie, and the clips

def unit(way):
    return way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-12)


def frame(way, aside):
    """The axes of a bone (3 x 3, as columns): y along it, x as near to `aside` as that allows."""
    y = unit(np.asarray(way, float))
    x = unit(np.asarray(aside, float) - (np.asarray(aside, float) @ y) * y)
    return np.column_stack([x, y, np.cross(x, y)])


def shortest(way, to):
    """The turn (3 x 3) that takes one way to another by the shortest path."""
    way, to = unit(way), unit(to)
    x, y, z = np.cross(way, to)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + cross + cross @ cross / (1 + way @ to)


NEXT = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head", "Head": "HeadTop_End"}
for side in ("Left", "Right"):
    NEXT |= {side + one: side + two for one, two in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase"), ("ToeBase", "Toe_End"), ("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"),
                                                     ("Hand", "HandMiddle1"))}
    NEXT |= {f"{side}Hand{finger}{number}": f"{side}Hand{finger}{number + 1}" for finger in FINGERS for number in (1, 2, 3)}
# A person who stands with the arms straight out, the palms down and the feet ahead: how the bones of the arms and the legs lie there. (which way, and which way its x axis looks)
DOWN, AHEAD = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])


def rest_of(joints):
    """The axes of each bone at rest, by name: y along the bone; x to the side on trunk, neck and legs, and on arms and hands about where the joint bends, so that a hand has its palm where the
    arm says it is. Also the turns `straight` that bring an arm, a hand and its fingers from the rest into the straight T the clips count from."""
    way = {name: joints[NEXT[name]] - joints[name] for name in NEXT}
    out, straight = {}, {}
    across = {side: hand * (joints[side + "HandIndex1"] - joints[side + "HandPinky1"]) for side, hand in (("Left", -1), ("Right", 1))}
    for name, parent in TREE:
        side = "Left" if name.startswith("Left") else "Right" if name.startswith("Right") else ""
        word = name.removeprefix(side)
        out_ = np.array([1.0 if side == "Left" else -1.0, 0.0, 0.0])
        if name not in way:
            out[name] = out[name.replace("WristHelper", "Hand").replace("ElbowHelper", "ForeArm").replace("ShoulderHelper", "Arm")] if word.endswith("Helper") else out[parent]
        elif word in ("Arm", "ForeArm"):
            # The hinge of the elbow: it bends the forearm ahead, so in the T it stands upright.
            hinge = np.cross(way[side + "Arm"], way[side + "ForeArm"])
            out[name] = frame(way[name], hinge)
            straight[name] = frame(out_, np.cross(out_, AHEAD)) @ out[name].T
        elif word == "Hand" or word.startswith("Hand") and not word.startswith("HandThumb"):
            # z looks out of the palm on both hands, so x to the little finger on the left and to the index on the right: the game puts the turns of the fingers as they are in the clip on ours.
            out[name] = frame(way[name], across[side])
            straight[name] = frame(out_, np.cross(out_, DOWN)) @ out[name].T
        elif word.startswith("HandThumb"):
            out[name] = frame(way[name], np.cross(way[name], np.cross(across[side], way[side + "Hand"])))
        else:
            out[name] = frame(way[name], AHEAD if word.startswith("Shoulder") else np.array([-1.0, 0, 0]) if word in ("UpLeg", "Leg", "Foot", "ToeBase") else np.array([1.0, 0, 0]))
    return out, straight


def turn_of(quaternion):
    """Turns (... x 3 x 3) out of (x, y, z, w)."""
    x, y, z, w = np.moveaxis(np.asarray(quaternion, float) / np.linalg.norm(quaternion, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quaternion_of(turn):
    """(x, y, z, w) of turns (n x 3 x 3), each on the side of the one before it."""
    turn = np.asarray(turn, float).reshape(-1, 3, 3)
    m = lambda row, column: turn[:, row, column]
    four = np.stack([1 + m(0, 0) - m(1, 1) - m(2, 2), 1 - m(0, 0) + m(1, 1) - m(2, 2), 1 - m(0, 0) - m(1, 1) + m(2, 2), 1 + m(0, 0) + m(1, 1) + m(2, 2)], axis=1)
    xy, xz, yz, xw, yw, zw = m(0, 1) + m(1, 0), m(0, 2) + m(2, 0), m(1, 2) + m(2, 1), m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1)
    rows = np.stack([np.stack([four[:, 0], xy, xz, xw], 1), np.stack([xy, four[:, 1], yz, yw], 1), np.stack([xz, yz, four[:, 2], zw], 1), np.stack([xw, yw, zw, four[:, 3]], 1)], axis=1)
    out = unit(rows[np.arange(len(turn)), four.argmax(axis=1)])
    flips = np.where((out[1:] * out[:-1]).sum(axis=1) < 0, -1.0, 1.0)
    return out * np.concatenate([[1.0], np.cumprod(flips)])[:, None]


def sampled(times, values, wanted):
    """Turns (n x 4) at other times: straight between the two nearest, brought back to length one."""
    values = np.array(values, float)
    values *= np.concatenate([[1.0], np.cumprod(np.where((values[1:] * values[:-1]).sum(axis=1) < 0, -1.0, 1.0))])[:, None]
    return unit(np.stack([np.interp(wanted, times, values[:, axis]) for axis in range(4)], axis=1))


def read_clip(path):
    """A clip of three.js: `times`, the turn each bone has made in the world since the T the clip counts from ({bone: n x 3 x 3}), which way its bones lay there, the way of the hips, and where the joints lay (`rest`; nothing when
    the clip does not say it of all that are asked for)."""
    told = json.loads(Path(path).read_text(encoding="utf-8"))
    clip, first, places = told["clip"], {name: turn_of(own) for name, own, _ in told["bindRotations"]}, dict(told["bindPositions"])
    length = float(clip["duration"])
    times = np.arange(int(round(length * RATE)) + 1) / RATE
    tracks = {track["name"]: (np.array(track["times"], float), np.array(track["values"], float)) for track in clip["tracks"]}
    world, since = {}, {}
    for name, parent in TREE:
        if name not in first:
            continue
        before, above = (first[parent], world[parent]) if parent else (np.eye(3), np.broadcast_to(np.eye(3), (len(times), 3, 3)))
        found = tracks.get(f"{name}.quaternion")
        world[name] = above @ (turn_of(sampled(found[0], found[1].reshape(-1, 4), times)) if found else before.T @ first[name])
        since[name] = world[name] @ first[name].T
    when, where = tracks["Hips.position"]
    hips = np.stack([np.interp(times, when, where.reshape(-1, 3)[:, axis]) for axis in range(3)], axis=1) - places["Hips"]
    leg = sum(np.linalg.norm(places[f"Left{name}"]) for name in ("Leg", "Foot"))
    return SimpleNamespace(times=times, since=since, lay={name: turn[:, 1] for name, turn in first.items()}, hips=hips, leg=leg, rest=places_of(first, places))


def places_of(first, places):
    """Where the joints of the skeleton of a clip lay ({bone: place in the world}), out of its places seen from the bone above and its turns; the eyes too, if it has any. None when one is missing."""
    out = {}
    for name, parent in TREE + [("LeftEye", "Head"), ("RightEye", "Head")]:
        if name in places and (parent is None or parent in out and parent in first):
            out[name] = np.array(places[name], float) if parent is None else out[parent] + first[parent] @ places[name]
    return out if all(name in out for name in toon_reach.NEEDED) else None


def still():
    """The one clip made here: standing with the arms down, and breathing."""
    times = np.arange(4 * RATE + 1) / RATE
    breath, many = np.sin(times / 4 * 2 * np.pi), len(times)

    def about(axis, degrees):
        half = np.radians(np.broadcast_to(degrees, (many,))) / 2
        return turn_of(np.column_stack([np.outer(np.sin(half), axis), np.cos(half)]))

    since = {name: about((1, 0, 0), 0.0) for name in NAMES if not name.endswith("Helper")}
    for number, name in enumerate(("Spine", "Spine1", "Spine2")):
        since[name] = about((1, 0, 0), -0.25 * (number + 1) * breath)
    for side, way in (("Left", 1), ("Right", -1)):
        arm = about((0, 0, 1), -way * (76 - 0.5 * breath))
        bent = about((1, 0, 0), -14.0) @ arm
        for name in NAMES:
            if name.startswith(side) and name in since:
                word = name.removeprefix(side)
                since[name] = arm if word == "Arm" else bent if word == "ForeArm" or word.startswith("Hand") else since[name]
    return SimpleNamespace(times=times, since=since, lay=None, hips=np.zeros((many, 3)), leg=1.0, rest=None)


def on_skeleton(clip, joints, rest, straight, sole, marks=None):
    """A clip on our skeleton, as `toon_glb.add_clips` wants it: each bone turned into the pose the clip counts from and then as far as the clip turns it. `sole`: points under the feet
    (bone, place at rest): the lowest of them in the whole clip is on the floor. A hand that met mouth, chest or the other hand meets them here too (`toon_reach`; `marks`: what it wants to
    know of the body), when the clip says how the skeleton was that it was made for."""
    lay = clip.lay or {side + name: DOWN for side in ("Left", "Right") for name in ("UpLeg", "Leg")}
    many, world = len(clip.times), {}
    for name, parent in TREE:
        side = "Left" if name.startswith("Left") else "Right"
        word = name.removeprefix(side)
        if name not in clip.since:
            continue
        turn = np.eye(3)
        if word in ("UpLeg", "Leg"):
            turn = shortest(rest[name][:, 1], lay[name])
        elif name in straight:
            turn = straight[name]
        elif word.startswith("HandThumb"):
            turn = straight[side + "Hand"]
            if clip.lay and not word.endswith("4"):
                turn = shortest(turn @ rest[name][:, 1], lay[name]) @ turn
        world[name] = clip.since[name] @ turn @ rest[name]
    if getattr(clip, "rest", None):
        ours = SimpleNamespace(rest=joints, since={name: turns @ rest[name].T for name, turns in world.items()})
        for name, turns in toon_reach.reached(SimpleNamespace(rest=clip.rest, since=clip.since), ours, marks, step=1 / RATE).items():
            world[name] = turns @ rest[name]
    leg = sum(np.linalg.norm(joints[f"Left{below}"] - joints[f"Left{above}"]) for above, below in (("UpLeg", "Leg"), ("Leg", "Foot")))
    hips = joints["Hips"] + clip.hips * (leg / clip.leg if clip.lay else 1.0)
    place = {"Hips": hips}
    for name in [side + word for side in ("Left", "Right") for word in ("UpLeg", "Leg", "Foot", "ToeBase")]:
        above = PARENT[name]
        place[name] = place[above] + np.einsum("tij,j->ti", world[above], rest[above].T @ (joints[name] - joints[above]))
    low = min((place[bone] + np.einsum("tij,j->ti", world[bone], rest[bone].T @ (at - joints[bone])))[:, 1].min() for bone, at in sole)
    hips = hips - (0, low, 0)
    ends, channels, own = np.array([0.0, clip.times[-1]]), [], {}
    for name, parent in TREE:
        still_ = rest[parent].T @ rest[name] if parent else rest[name]
        if name in world:
            own[name] = (np.swapaxes(world[parent], 1, 2) if parent else np.eye(3)) @ world[name]
    for above, below, helper in HELPERS:
        first = rest[above].T @ rest[below]
        half = quaternion_of(first.T @ own[below])
        half = half * np.where(half[:, 3:] < 0, -1, 1) + (0, 0, 0, 1)
        own[helper] = first @ turn_of(half)
    for name, parent in TREE:
        turns = quaternion_of(own[name])
        moving = np.abs(turns - turns[0]).max() > 1e-5
        channels.append((name, "translation", *((clip.times, hips) if name == "Hips" else (ends, np.tile(rest[parent].T @ (joints[name] - joints[parent]), (2, 1)))), "LINEAR"))
        channels.append((name, "rotation", *((clip.times, turns) if moving else (ends, turns[[0, 0]])), "LINEAR"))
        channels.append((name, "scale", ends, np.ones((2, 3)), "LINEAR"))
    return channels


def clips_from(folder, joints, rest, straight, sole, marks=None):
    """Every clip there is a file for, in the order of `CLIPS`, on our skeleton; `idle` is there in any case."""
    folder, out = Path(folder) if folder else None, {}
    for name in CLIPS:
        path = folder / f"{name}.clip.json" if folder else None
        if path and path.exists():
            out[name] = on_skeleton(read_clip(path), joints, rest, straight, sole, marks)
        elif name == "idle":
            out[name] = on_skeleton(still(), joints, rest, straight, sole)
    return out


def under_feet(points, weights):
    """The lowest points of heel, ball and toes of each foot: [(bone, place at rest)]."""
    out = []
    for side in ("Left", "Right"):
        for bone in (side + "Foot", side + "ToeBase"):
            mine = points[:SKIN][weights[:SKIN, NUMBER[bone]] > 0.6]
            for some in (mine[:, 2] < np.median(mine[:, 2]), mine[:, 2] >= np.median(mine[:, 2])):
                out.append((bone, mine[some][mine[some][:, 1].argmin()]))
    return out


# ---- the file

def normals_of(points, faces, place):
    """The normal of each point, one for all that lie at one place (`place`)."""
    a, b, c = (points[faces[:, corner]] for corner in range(3))
    across, many = np.cross(b - a, c - a), place.max() + 1
    total = sum(np.stack([np.bincount(place[faces[:, corner]], across[:, axis], many) for axis in range(3)], axis=1) for corner in range(3))
    return unit(total)[place]


def written(path, person, folder=None):
    """Writes a character as a file (GLB)."""
    doc = {"asset": {"version": "2.0", "generator": "toon_start, from the MakeHuman base mesh hm08"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [], "meshes": [], "materials": [], "textures": [],
           "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987}], "skins": [], "accessors": [], "bufferViews": [], "buffers": [{}]}
    binary = bytearray()

    def view(data, **more):
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), **more})
        binary.extend(data)
        return len(doc["bufferViews"]) - 1

    def listed(values, code, kind, bounds=False):
        values = np.ascontiguousarray(values, toon_glb.TYPES[code])
        entry = {"bufferView": view(values.tobytes()), "componentType": code, "count": len(values), "type": kind}
        if bounds:
            entry |= {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist()}
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    rest, straight = rest_of(person.joints)
    first = 1 + len(person.parts)
    doc["nodes"].append({"name": "crowd-avatar:0", "children": list(range(1, first + 1))})
    for number, part in enumerate(person.parts):
        most = np.sort(np.argsort(-part.weights, axis=1)[:, :MOST], axis=1)
        share = np.take_along_axis(part.weights, most, axis=1)
        most = np.where(share > 0, most, 0)
        normals = normals_of(part.points, part.faces, part.place)
        found = {"POSITION": listed(part.points, 5126, "VEC3", True), "NORMAL": listed(normals, 5126, "VEC3"), "TEXCOORD_0": listed(part.flat, 5126, "VEC2"),
                 "JOINTS_0": listed(most, 5121, "VEC4"), "WEIGHTS_0": listed(share / share.sum(axis=1, keepdims=True), 5126, "VEC4")}
        targets = [{"POSITION": listed(step, 5126, "VEC3", True), "NORMAL": listed(normals_of(part.points + step, part.faces, part.place) - normals, 5126, "VEC3")} for step in part.keys.values()]
        doc["images"].append({"name": f"start-{part.name.removeprefix('Human.').lower()}", "mimeType": "image/png", "bufferView": view(picture(part.image))})
        doc["textures"].append({"source": number, "sampler": 0})
        more = ({"doubleSided": True} if part.more.get("two_sided") else {}) | ({"alphaMode": "BLEND"} if part.more.get("blended") else {})
        doc["materials"].append({"name": part.material, "pbrMetallicRoughness": {"baseColorTexture": {"index": number}, "metallicFactor": 0.0, "roughnessFactor": part.more.get("rough", 0.9)}, **more})
        doc["meshes"].append({"name": part.name, "primitives": [{"attributes": found, "indices": listed(part.faces.ravel(), 5125, "SCALAR"), "material": number, "targets": targets}],
                              "weights": [0.0] * len(targets), "extras": {"targetNames": list(part.keys)}})
        doc["nodes"].append({"name": part.name, "mesh": number, "skin": 0})
    for name, parent in TREE:
        turn = rest[parent].T @ rest[name] if parent else rest[name]
        away = rest[parent].T @ (person.joints[name] - person.joints[parent]) if parent else person.joints[name]
        node = {"name": name, "translation": away.tolist(), "rotation": quaternion_of(turn)[0].tolist()}
        below = [first + NUMBER[other] for other, above in TREE if above == name]
        doc["nodes"].append({**node, "children": below} if below else node)
    binds = np.tile(np.eye(4), (len(NAMES), 1, 1))
    for number, name in enumerate(NAMES):
        binds[number, :3, :3], binds[number, :3, 3] = rest[name].T, -rest[name].T @ person.joints[name]
    doc["skins"].append({"joints": [first + number for number in range(len(NAMES))], "skeleton": first, "inverseBindMatrices": listed(binds.transpose(0, 2, 1).reshape(-1, 16), 5126, "MAT4")})
    binary = toon_glb.slimmer(doc, binary)
    skin = person.parts[0]
    order = np.full(SKIN, -1)
    order[skin.place[skin.place < SKIN]] = np.flatnonzero(skin.place < SKIN)
    teeth = next(part.points for part in person.parts if "eeth" in part.name)
    marks = toon_reach.measured(person.joints, skin.points, np.array(NAMES, object)[skin.weights.argmax(axis=1)], teeth)
    clips = clips_from(folder, person.joints, rest, straight, under_feet(skin.points[order], skin.weights[order]), marks)
    toon_glb.add_clips(doc, binary, clips)
    toon_glb.write(path, doc, binary)
    return list(clips)


def main(words):
    folder, only, variant = os.environ.get("TOON_CLIPS"), None, None
    if "--variant" in words:
        variant = words.pop(words.index("--variant") + 1)
        words.remove("--variant")
        import toon_new

        toon_new.known(variant)
    if "--clips" in words:
        folder = words.pop(words.index("--clips") + 1)
        words.remove("--clips")
    if "--only" in words:
        only = words.pop(words.index("--only") + 1)
        words.remove("--only")
    if len(words) != 1 or only not in (None, *SEXES):
        raise SystemExit("wanted: <folder> [--clips FOLDER] [--only female|male]")
    if folder and not Path(folder).is_dir():
        raise SystemExit(f"no folder {folder}")
    out = Path(words[0])
    out.mkdir(parents=True, exist_ok=True)
    for sex, name in SEXES.items():
        if only in (None, sex):
            person = made(sex, variant)
            clips = written(out / f"{name}.glb", person, folder)
            print(f"{name}: {person.parts[0].points[:, 1].max():.3f} m, {sum(len(part.faces) for part in person.parts)} triangles, {len(person.parts[0].keys)} shape keys, "
                  f"{len(clips)} clips, {person.parts[0].more['lining']} points of lining, {(out / f'{name}.glb').stat().st_size / 1e6:.1f} MB", flush=True)
    # The two whole bodies as `toon_whole` reads them: its fallback for a skin with holes, made of these and not of the cast.
    if only is None and variant is None:
        two = {sex: body(sex) for sex in SEXES}
        most = np.argsort(-two["female"].weights, axis=1)[:, :MOST]
        share = np.round(255 * np.take_along_axis(two["female"].weights, most, axis=1)).astype(np.uint8)
        np.savez_compressed(out / "start.npz", bone=most.astype(np.uint8), share=share, bones=np.array(NAMES), **{sex: np.round(one.points * 16000).astype(np.int16) for sex, one in two.items()},
                            **{f"{sex}_joints": np.array([one.joints[name] for name in NAMES], np.float32) for sex, one in two.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
