"""
    License information: data/licenses/makehuman_license.txt

    A finished character (GLB) as an avatar that signs Libras: a VRM 1.0 file (`VRMC_vrm`) a player opens and moves, with nothing left to turn, to scale or to bind when it is loaded.

        doc, binary, said = to_vrm(doc, binary, name="Ana", licence="https://...", authors=["..."], hands=1.2)      `said`: what the avatar will do without, a line each

    The signs are recorded as turns of the normalised bones of a VRM humanoid, away from the rest of the avatar they were made on: arms and fingers straight out to the sides, the
    palms down, the thumbs at 45 degrees to the front, the face to +z. Whoever rests in another way makes every sign wrong by just that much (19 degrees at the thumb, measured on
    another cast on 2026-12-01). So the rest itself is made that one here, once:

      the bones    are found by the names of Mixamo (`LeftHandThumb1`, with or without `mixamorig:`) or by those of the MakeHuman default rig (`finger1-1.L`), `BONES`. Who lacks one that
                   a sign or the format needs is refused (`Refused`), with the names that were looked for. Only the eyes are made where the rig has none: the player measures the face
                   by how far apart they are, and without them no hand would touch it (`eyes_of`).
      the rest     every bone of the arms and fingers is turned, parents first, until it points as `RESTS` tells, and the hand about itself until the palm looks down (`rested`). Someone
                   who looks to a side or to the back is turned to +z. The legs come straight down (`stood`): no sign moves them, so whoever was modelled with the feet apart would
                   stand so for good.
      the skin     is written again as it lies in that rest, with its normals and its shape keys, with the soles at y = 0. There is one skeleton and everything hangs on it, a thing that
                   was no skin too; no node carries a scale, and at rest each bind matrix is the inverse of where its bone is, so a program that goes by the skin and one that goes by the
                   bones see the same pose (`reskinned`).
      the hands    `hands` times as large, by `core/toon/libras_hands.py`: small hands are hard to read from far. A file that says its hands are larger already (`asset.extras.libras.hands`,
                   as the cartoon editor writes it) gets only what is missing, and never smaller ones.
      the face     expressions by the names the signs ask for (`WANTED`) and those of the format, out of the shape keys that are there (`FACES`), or out of the bones of the face of the
                   MakeHuman default rig, for the program writes no shape keys (`with_units`). None holds back another.

    What came out is held against all of this once more before it is handed over (`faults`).

      the light    the lamps of the player are strong, and set for a model whose colours are dark: `shade` is how much of the light the colours of this one give back (`shaded`). A light
                   T-shirt went all white in them, and a brown skin lost its tone (2026-12-30).

    What the size of this body means for the player goes along in `asset.extras.libras` (`body_of`): `reach`, by how much a raised hand is to come nearer to its shoulder, and `bodyScale`,
    the size of the space the signs are made in. Both are 1 for the avatar the signs were made on. They can not be put into a rest: they change with every frame.

    Clips are left out: they were made on the old rest. Numpy alone.
"""
import copy
import json
import re

import numpy as np

from core.toon import places

SIDES = {"left": ("Left", "L", 1.0), "right": ("Right", "R", -1.0)}
FINGERS = {"Index": ("Index", 2), "Middle": ("Middle", 3), "Ring": ("Ring", 4), "Little": ("Pinky", 5)}
JOINTS = ("Proximal", "Intermediate", "Distal")
THUMB = ("Metacarpal", "Proximal", "Distal")
# Each bone of the VRM humanoid: what Mixamo calls it, and what the default rig of MakeHuman does ("" where it has none for it; its toes are five, and VRM knows one).
BONES = {"hips": ("Hips", "root"), "spine": ("Spine", "spine05"), "chest": ("Spine1", "spine03"), "upperChest": ("Spine2", "spine01"), "neck": ("Neck", "neck01"), "head": ("Head", "head"),
         "jaw": ("Jaw", "jaw")}
for _side, (_word, _at, _) in SIDES.items():
    BONES |= {_side + bone: (_word + mixamo, f"{own}.{_at}" if own else "") for bone, mixamo, own in
              (("Eye", "Eye", "eye"), ("Shoulder", "Shoulder", "clavicle"), ("UpperArm", "Arm", "upperarm01"), ("LowerArm", "ForeArm", "lowerarm01"), ("Hand", "Hand", "wrist"),
               ("UpperLeg", "UpLeg", "upperleg01"), ("LowerLeg", "Leg", "lowerleg01"), ("Foot", "Foot", "foot"), ("Toes", "ToeBase", ""))}
    BONES |= {f"{_side}Thumb{part}": (f"{_word}HandThumb{number}", f"finger1-{number}.{_at}") for number, part in enumerate(THUMB, 1)}
    BONES |= {f"{_side}{finger}{part}": (f"{_word}Hand{mixamo}{number}", f"finger{own}-{number}.{_at}") for finger, (mixamo, own) in FINGERS.items() for number, part in enumerate(JOINTS, 1)}
# What the format, a sign or the player can not do without: all but these. (The signs turn the chest and the shoulders too. The eyes are made where there are none.)
MAY_LACK = {"jaw", "leftToes", "rightToes"}
# Where each bone points at rest, (bone, the bone it points to; None: the end of the last one of a finger, way for the left side): the avatar of the signs, measured on its file.
# (Its middle knuckle lies 1.3 degrees above the wrist.)
OUT, AHEAD, KNUCKLE = (1.0, 0.0, 0.0), (np.sqrt(0.5), 0.0, np.sqrt(0.5)), (np.cos(np.radians(1.32)), np.sin(np.radians(1.32)), 0.0)
RESTS = [("UpperArm", "LowerArm", OUT), ("LowerArm", "Hand", OUT), ("Hand", "MiddleProximal", KNUCKLE), ("ThumbMetacarpal", "ThumbProximal", AHEAD), ("ThumbProximal", "ThumbDistal", AHEAD), ("ThumbDistal", None, AHEAD),
         *((f"{finger}{one}", f"{finger}{two}" if two else None, OUT) for finger in FINGERS for one, two in (("Proximal", "Intermediate"), ("Intermediate", "Distal"), ("Distal", None)))]
# The height of the head over the shoulders, in lengths of the arm (shoulder to wrist), and that arm in metres, of the avatar the signs were made on.
HEAD_OVER, ARM_M = 0.397, 0.501

BOTH = lambda name, much=1.0: {f"{name}Left": much, f"{name}Right": much}
# The expressions the signs ask for, by the names they use.
WANTED = ("browUp", "browDown", "mouthSmile", "mouthFrown", "mouthPucker", "mouthPress", "cheekPuff", "cheekSuck", "squint", "blink", "aa", "ee", "ih", "oh", "ou", "happy", "angry", "sad",
          "surprised", "lookLeft", "lookRight")
# What each expression is mixed from, the best way first: shape keys named as ARKit and the visemes are, or by a unit of MakeHuman's face (`data/base/hm08/face-poses.json`). A key
# that is named as the expression itself goes before all of them. `mouthClose` is not among them: it is the lip over an open jaw, and with the jaw
# shut it rides up under the nose, seen on people of two programs.
FACES = {
    "blink": [BOTH("eyeBlink"), {"LeftUpperLidClosed": 1, "RightUpperLidClosed": 1, "LeftLowerLidUp": 0.3, "RightLowerLidUp": 0.3}], "blinkLeft": [{"eyeBlinkLeft": 1}, {"LeftUpperLidClosed": 1, "LeftLowerLidUp": 0.3}], "blinkRight": [{"eyeBlinkRight": 1}, {"RightUpperLidClosed": 1, "RightLowerLidUp": 0.3}],
    "browUp": [{"browInnerUp": 1, **BOTH("browOuterUp")}, {f"{side}{part}BrowUp": 1 for side in ("Left", "Right") for part in ("Inner", "Outer")}],
    "browDown": [BOTH("browDown"), {"LeftBrowDown": 1, "RightBrowDown": 1}],
    "mouthSmile": [BOTH("mouthSmile"), {"MouthLeftPullVertical": 1, "MouthRightPullVertical": 1}], "mouthFrown": [BOTH("mouthFrown"), {"-MouthLeftPullVertical": 1, "-MouthRightPullVertical": 1}],
    "mouthPucker": [{"mouthPucker": 1}, {"LipsKiss": 1}],
    "mouthPress": [{**BOTH("mouthPress", 0.35), "mouthRollLower": 0.3, "mouthRollUpper": 0.3}, {"mouthRollLower": 0.6, "mouthRollUpper": 0.6}, BOTH("mouthPress", 0.7), {"-lowerLipDepth": 0.4, "-UpperLipDepth": 0.4}],
    "cheekPuff": [{"cheekPuff": 1}, {"CheeksPump": 1}], "cheekSuck": [{"cheekSuck": 1}, {"CheeksSuck": 1}],
    "aa": [{"viseme_aa": 1}, {"jawOpen": 0.7}, {"JawDrop": 0.7}], "ih": [{"viseme_I": 1}, {"JawDrop": 0.2, "MouthLeftPullSide": 0.5, "MouthRightPullSide": 0.5}],
    "ou": [{"viseme_U": 1}, {"JawDrop": 0.05, "LipsKiss": 0.9}], "ee": [{"viseme_E": 1}, {"JawDrop": 0.35, "MouthLeftPullSide": 0.4, "MouthRightPullSide": 0.4}],
    "oh": [{"viseme_O": 1}, {"JawDrop": 0.5, "LipsKiss": 0.6}],
    "happy": [{**BOTH("mouthSmile"), **BOTH("cheekSquint", 0.5)}, {"MouthLeftPullVertical": 1, "MouthRightPullVertical": 1, "LeftCheekUp": 0.5, "RightCheekUp": 0.5}],
    "sad": [{"browInnerUp": 0.6, **BOTH("mouthFrown", 0.8)}, {"LeftInnerBrowUp": 0.6, "RightInnerBrowUp": 0.6, "-MouthLeftPullVertical": 0.8, "-MouthRightPullVertical": 0.8}],
    "angry": [{**BOTH("browDown"), **BOTH("eyeSquint", 0.4), **BOTH("mouthFrown", 0.3)},
              {"LeftBrowDown": 1, "RightBrowDown": 1, "LeftLowerLidUp": 0.4, "RightLowerLidUp": 0.4, "-MouthLeftPullVertical": 0.3, "-MouthRightPullVertical": 0.3}],
    "surprised": [{"browInnerUp": 0.8, **BOTH("browOuterUp", 0.8), **BOTH("eyeWide", 0.6), "jawOpen": 0.2},
                  {**{f"{side}{part}BrowUp": 0.8 for side in ("Left", "Right") for part in ("Inner", "Outer")}, "-LeftUpperLidClosed": 0.6, "-RightUpperLidClosed": 0.6, "JawDrop": 0.2}],
    "squint": [{**BOTH("eyeSquint"), **BOTH("cheekSquint", 0.4)}, {"LeftLowerLidUp": 1, "RightLowerLidUp": 1, "LeftCheekUp": 0.4, "RightCheekUp": 0.4}],
    # (The teeth bared, for fear. No sign asks for it by name yet, so nothing is said of who has not got it.)
    "mouthStretch": [BOTH("mouthStretch")],
    "lookLeft": [{"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.8}, {"LeftEyeturn": 1, "RightEyeturn": 1}], "lookRight": [{"eyeLookOutRight": 0.8, "eyeLookInLeft": 0.8}, {"-LeftEyeturn": 1, "-RightEyeturn": 1}],
    "lookUp": [BOTH("eyeLookUp", 0.8)], "lookDown": [BOTH("eyeLookDown", 0.8)]}
PRESET = {"happy", "angry", "sad", "relaxed", "surprised", "aa", "ih", "ou", "ee", "oh", "blink", "blinkLeft", "blinkRight", "lookUp", "lookDown", "lookLeft", "lookRight", "neutral"}
# The licence every VRM 1.0 is under, and players refuse a file that names another there (three-vrm does); the avatar's own stands beside it, as `otherLicenseUrl`. What that one allows is
# written out in words of the format only where it is known: everything, in the public domain. Else what the format takes for granted holds, which is very little.
VRM_LICENCE = "https://vrm.dev/licenses/1.0/"
FREE = {"avatarPermission": "everyone", "commercialUsage": "corporation", "creditNotation": "unnecessary", "modification": "allowModificationRedistribution", "allowRedistribution": True,
        "allowExcessivelyViolentUsage": True, "allowExcessivelySexualUsage": True, "allowPoliticalOrReligiousUsage": True, "allowAntisocialOrHateUsage": True}
# Ways a file may be packed that nothing here can read.
PACKED = {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression"}


PICTURES = {"image/png", "image/jpeg"}
# How tall somebody may be, in metres, for the file to be in metres.
TALL = (0.5, 2.6)
# How far (degrees) a bone may rest from where it has to: what is left is rounding.
OFF = 0.1
# What a mesh of an eye is called; not what lies around it.
EYE, AROUND = re.compile(r"eye|cornea|iris|sclera|low-poly|high-poly"), re.compile(r"brow|lash|lid|glass|wear|shadow|liner|occlusion|tear")


class Refused(ValueError):
    """A character that can not become an avatar for signs, said in words for who made it."""


# ---- the bones

def plain(name):
    """The name of a bone without what a program puts before it, and with one way to write the side: `mixamorig:LeftArm`, `mixamorig1_LeftArm` and `LeftArm` are one, as are `wrist.L` and `wrist_L`."""
    return re.sub(r"^mixamorig\d*_?", "", (name or "").split(":")[-1]).replace(".", "_")


def humanoid(doc):
    """{bone of the VRM humanoid: node}. A bone the skin hangs on goes before another node of that name."""
    joints = {joint for skin in doc.get("skins", ()) for joint in skin["joints"]}
    named = {}
    for index in sorted(range(len(doc["nodes"])), key=lambda index: (index not in joints, index)):
        if "mesh" not in doc["nodes"][index]:
            named.setdefault(plain(doc["nodes"][index].get("name")), index)
    # One rig or the other: that of which there is more, for `Head` and `head` alone say nothing.
    ways = [{bone: named[plain(names[way])] for bone, names in BONES.items() if names[way] and plain(names[way]) in named} for way in (0, 1)]
    found = max(ways, key=len)
    missing = [bone for bone in BONES if bone not in found and bone not in MAY_LACK and not bone.endswith("Eye")]
    if missing:
        told = ", ".join(f"{bone} ({' or '.join(name for name in BONES[bone] if name)})" for bone in missing)
        raise Refused(f"this character can not sign, {len(missing)} of the bones it takes are missing: {told}")
    return found


def named_once(doc):
    """No two nodes of one name, for a player finds a bone by it: the later of two gets a number. Bones keep theirs before anything else does."""
    joints, taken = {joint for skin in doc["skins"] for joint in skin["joints"]}, set()
    for index in sorted(range(len(doc["nodes"])), key=lambda index: (index not in joints, index)):
        name = first = doc["nodes"][index].get("name") or f"node{index}"
        number = 1
        while name in taken:
            number += 1
            name = f"{first}_{number}"
        doc["nodes"][index]["name"] = name
        taken.add(name)


def hung(doc, bones):
    """Every mesh on the skeleton: one that is no skin gets one that follows the bone it hung on (the hips if on none). And no bone hangs on a mesh, as the export of the program has it: such a mesh
    gets a node of its own."""
    world, parent = worlds(doc)
    joints = {joint for skin in doc["skins"] for joint in skin["joints"]}
    for index, node in list(enumerate(doc["nodes"])):
        if "mesh" not in node:
            continue
        if "skin" not in node:
            bone = index
            while bone >= 0 and bone not in joints:
                bone = parent[bone]
            bone = bones["hips"] if bone < 0 else int(bone)
            node["skin"] = len(doc["skins"])
            doc["skins"].append({"joints": [bone], "hangs": np.linalg.inv(world[bone]) @ world[index]})
        if node.get("children"):
            doc["nodes"].append({"name": f"{node['name']}_mesh", "mesh": node.pop("mesh"), "skin": node.pop("skin"), **({"weights": node.pop("weights")} if "weights" in node else {})})
            doc["scenes"][doc.get("scene", 0)].setdefault("nodes", []).append(len(doc["nodes"]) - 1)


def binds_of(doc, binary, skin):
    """The bind matrices of a skin (n x 4 x 4)."""
    import toon_glb
    if "hangs" in skin:
        return skin["hangs"][None]
    if "inverseBindMatrices" not in skin:
        return np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
    return toon_glb.accessor(doc, binary, skin["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)


def holds_of(doc, binary, primitive):
    """Which joints of its skin the points of a primitive hang on, and how much (both n x 4, or more); one that hung on a bone as a whole follows the first."""
    import toon_glb
    found = primitive["attributes"]
    sets = sorted(name for name in found if name.startswith("JOINTS_"))
    if not sets:
        count = doc["accessors"][found["POSITION"]]["count"]
        return np.zeros((count, 4), int), np.tile([1.0, 0, 0, 0], (count, 1))
    joints = np.concatenate([toon_glb.accessor(doc, binary, found[name]) for name in sets], axis=1).astype(int)
    shares = np.concatenate([toon_glb.accessor(doc, binary, found[name.replace("JOINTS", "WEIGHTS")]) for name in sets], axis=1).astype(float)
    whole = shares.sum(axis=1, keepdims=True)
    return joints, np.where(whole > 1e-9, shares / np.maximum(whole, 1e-9), np.eye(shares.shape[1])[0])


def eyes_of(doc, binary, world, bones):
    """Where the middle of each eye is, (left, right), for a rig without bones for them: the middle of what of a mesh called an eye lies on that side, else of what an eyelid moves."""
    import toon_glb
    seen, lids = {1: [], -1: []}, {1: [], -1: []}
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        mesh, skin = doc["meshes"][node["mesh"]], doc["skins"][node["skin"]]
        moves = world[skin["joints"]] @ binds_of(doc, binary, skin)
        keys = mesh.get("extras", {}).get("targetNames", [])
        for primitive in mesh["primitives"]:
            words = f"{node.get('name', '')} {mesh.get('name', '')} {doc['materials'][primitive['material']].get('name', '') if 'material' in primitive else ''}".lower()
            is_eye = EYE.search(words) and not AROUND.search(words)
            blinks = [(side, keys.index(name)) for side, name in ((1, "eyeBlinkLeft"), (-1, "eyeBlinkRight")) if name in keys]
            if not is_eye and not blinks:
                continue
            joints, shares = holds_of(doc, binary, primitive)
            move, points = np.einsum("vk,vkab->vab", shares, moves[joints]), toon_glb.accessor(doc, binary, primitive["attributes"]["POSITION"]).astype(float)
            points = np.einsum("vab,vb->va", move[:, :3, :3], points) + move[:, :3, 3]
            for side in (1, -1) if is_eye else ():
                seen[side].append(points[side * (points[:, 0] - world[bones["head"], 0, 3]) > 0])
            for side, number in blinks:
                far = np.linalg.norm(toon_glb.accessor(doc, binary, primitive["targets"][number]["POSITION"]), axis=1)
                lids[side].append(points[far > max(0.2 * far.max(), 1e-9)])
    for found in (seen, lids):
        found = {side: np.concatenate(parts) if parts else np.zeros((0, 3)) for side, parts in found.items()}
        if all(len(points) > 3 for points in found.values()):
            return tuple((found[side].min(axis=0) + found[side].max(axis=0)) / 2 for side in (1, -1))
    raise Refused("its eyes were not found, and a hand that touches the face is placed by them: there is no bone LeftEye or eye.L, no mesh called an eye and no shape key eyeBlinkLeft and eyeBlinkRight")


def worlds(doc):
    """Where each node is (n x 4 x 4), and the number of its parent (-1: none)."""
    import toon_glb
    parent = np.full(len(doc["nodes"]), -1)
    for index, node in enumerate(doc["nodes"]):
        parent[list(node.get("children", ()))] = index
    out = [None] * len(parent)

    def world(index):
        if out[index] is None:
            out[index] = toon_glb.local(doc["nodes"][index]) if parent[index] < 0 else world(parent[index]) @ toon_glb.local(doc["nodes"][index])
        return out[index]
    return np.array([world(index) for index in range(len(parent))]), parent


def beneath(parent, top):
    """Which nodes hang on `top`, itself among them."""
    out = np.arange(len(parent)) == top
    while True:
        more = out | ((parent >= 0) & out[parent])
        if (more == out).all():
            return out
        out = more


def unit(way):
    return np.asarray(way, float) / np.linalg.norm(way)


def shortest(way, to):
    """The turn that takes one way to another without a turn about itself."""
    way, to = unit(way), unit(to)
    axis, cosine = np.cross(way, to), float(way @ to)
    if cosine < -1 + 1e-9:
        aside = unit(np.cross(way, (0, 1, 0) if abs(way[1]) < 0.9 else (1, 0, 0)))
        return 2 * np.outer(aside, aside) - np.eye(3)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + cross + cross @ cross / (1 + cosine)


def turned(world, nodes, turn, about):
    """The nodes turned about a place, in place."""
    move = np.eye(4)
    move[:3, :3], move[:3, 3] = turn, about - turn @ about
    world[nodes] = move @ world[nodes]


def faced(world, bones):
    """The whole character with the face to +z: turned by as many quarters as it takes, for a person who only stands a little askew stands so on purpose."""
    aside = world[bones["leftUpperArm"], :3, 3] - world[bones["rightUpperArm"], :3, 3]
    quarters = round(np.arctan2(aside[2], aside[0]) / (np.pi / 2)) % 4
    if quarters:
        angle = quarters * np.pi / 2
        turned(world, np.ones(len(world), bool), np.round([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]), np.zeros(3))
    return quarters


def tip_of(doc, world, index):
    """Which way the last bone of a finger points: to the end of it, if that is a bone too (`LeftHandIndex4`), else along itself, as the bones of MakeHuman do."""
    ends = [child for child in doc["nodes"][index].get("children", ()) if "mesh" not in doc["nodes"][child]]
    if ends:
        return world[ends[0], :3, 3] - world[index, :3, 3]
    return world[index, :3, 1] if "." in doc["nodes"][index].get("name", "") else None


def rested(doc, world, parent, bones):
    """Turns arms and fingers to the rest of the signs (`RESTS`), in place, parents first; gives how far each had to go (degrees)."""
    far = {}
    for side, (_, _, out) in SIDES.items():
        for bone, to, way in RESTS:
            index = bones[side + bone]
            ahead = tip_of(doc, world, index) if to is None else world[bones[side + to], :3, 3] - world[index, :3, 3]
            if ahead is None or np.linalg.norm(ahead) < 1e-6:
                continue
            nodes, want = beneath(parent, index), np.array(way) * (out, 1, 1)
            turn = shortest(ahead, want)
            turned(world, nodes, turn, world[index, :3, 3].copy())
            far[side + bone] = float(np.degrees(np.arccos(np.clip(unit(ahead) @ want, -1, 1))))
            if bone == "Hand":
                # About itself, till the knuckles lie flat, the first finger to the front: the palm looks down.
                row = world[bones[side + "LittleProximal"], :3, 3] - world[bones[side + "IndexProximal"], :3, 3]
                row -= (row @ want) * want
                turned(world, nodes, shortest(row, (0, 0, -1)), world[index, :3, 3].copy())
                far[side + "Palm"] = float(np.degrees(np.arccos(np.clip(-unit(row)[2], -1, 1))))
    return far


def stood(world, parent, bones):
    """Turns each leg until its ankle is under its hip as seen from the front, in place, the knee as bent as it was and the foot as it stood; gives how far it had to go (degrees)."""
    far = {}
    for side in SIDES:
        hip, foot = bones[side + "UpperLeg"], bones[side + "Foot"]
        down = (world[foot, :3, 3] - world[hip, :3, 3]) * (1, 1, 0)
        if np.linalg.norm(down) < 1e-6:
            continue
        turn = shortest(down, (0, -1, 0))
        turned(world, beneath(parent, hip), turn, world[hip, :3, 3].copy())
        turned(world, beneath(parent, foot), turn.T, world[foot, :3, 3].copy())
        far[side + "UpperLeg"] = float(np.degrees(np.arccos(np.clip(-unit(down)[1], -1, 1))))
    return far


def shaded(doc, much):
    """Every colour gives back `much` of the light it gave, in place."""
    if abs(much - 1) < 1e-6:
        return
    for material in doc.setdefault("materials", []):
        look = material.setdefault("pbrMetallicRoughness", {})
        red, green, blue, cover = look.get("baseColorFactor", (1, 1, 1, 1))
        look["baseColorFactor"] = [min(red * much, 1.0), min(green * much, 1.0), min(blue * much, 1.0), cover]


def body_of(world, bones):
    """What the size of a body means for the player: (reach, scale), as told above."""
    at = {bone: world[index, :3, 3] for bone, index in bones.items()}
    arm = np.linalg.norm(at["leftUpperArm"] - at["leftLowerArm"]) + np.linalg.norm(at["leftLowerArm"] - at["leftHand"])
    over = (at["head"][1] - (at["leftUpperArm"][1] + at["rightUpperArm"][1]) / 2) / arm
    return float(np.clip(over / HEAD_OVER, 0.6, 1.0)), float(np.clip(arm / ARM_M, 0.5, 1.5))


# ---- the face of the MakeHuman default rig

def unit_turns():
    """The units of MakeHuman's face that `FACES` can use: {name: {bone: how it turns, in the axes of the file}}; a name with "-" is the way back of that unit."""
    told = json.loads((places.ROOT / "data" / "base" / "hm08" / "face-poses.json").read_text(encoding="utf-8"))
    names = {name for ways in FACES.values() for way in ways for name in way if name.lstrip("-") in told}
    return {name: {bone: np.array(turn, float).reshape(3, 3) for bone, turn in told[name.lstrip("-")]["reverse" if name[0] == "-" else "bones"].items()} for name in names}


def with_units(doc, binary, world, parent):
    """The program writes a person without shape keys, but the rig has bones in the face: the units of `face-poses.json`, which turn these, are written as shape keys, one each. Gives the
    bytes, or None where there is nothing to do: another rig, or keys that are there already. `world`: the face to +z."""
    import toon_glb
    named = {plain(node.get("name")): index for index, node in enumerate(doc["nodes"]) if "mesh" not in node}
    turns = {name: {named[plain(bone)]: turn for bone, turn in bones.items() if plain(bone) in named} for name, bones in unit_turns().items()}
    if not {"oris01", "oculi01_L", "orbicularis03_L"} <= named.keys() or any(primitive.get("targets") for mesh in doc["meshes"] for primitive in mesh["primitives"]):
        return None
    writer, order = Writer(doc, binary), sorted(range(len(parent)), key=lambda index: int(depth_of(parent, index)))
    for node, mesh in by_skin(doc):
        skin = doc["skins"][doc["nodes"][node]["skin"]]
        read = lambda index: toon_glb.accessor(doc, writer.binary, index).astype(float)
        rest = world[skin["joints"]] @ binds_of(doc, writer.binary, skin)
        steps = []
        for name, bones in sorted(turns.items()):
            moved = np.tile(np.eye(4), (len(parent), 1, 1))
            for index in order:
                if parent[index] >= 0:
                    moved[index] = moved[parent[index]]
                if index in bones:
                    about, move = world[index, :3, 3], np.eye(4)
                    move[:3, :3], move[:3, 3] = bones[index], about - bones[index] @ about
                    moved[index] = moved[index] @ move
            steps.append((name, moved[skin["joints"]]))
        for primitive in doc["meshes"][mesh]["primitives"]:
            found = primitive["attributes"]
            (holds, shares), points = holds_of(doc, writer.binary, primitive), read(found["POSITION"])
            normals = read(found["NORMAL"]) if "NORMAL" in found else None
            skinned = lambda many: np.einsum("vk,vkab->vab", shares, many[holds])
            before = skinned(rest)
            back = np.linalg.inv(before[:, :3, :3])
            primitive["targets"] = []
            for name, moves in steps:
                step = skinned(moves @ rest) - before
                target = {"POSITION": writer.add(np.einsum("vab,vb->va", back, np.einsum("vab,vb->va", step[:, :3, :3], points) + step[:, :3, 3]), "VEC3", True)}
                if normals is not None:
                    target["NORMAL"] = writer.add(np.einsum("vab,vb->va", back, np.einsum("vab,vb->va", step[:, :3, :3], normals)), "VEC3")
                primitive["targets"].append(target)
        doc["meshes"][mesh].setdefault("extras", {})["targetNames"] = [name for name, _ in steps]
    return writer.binary


def depth_of(parent, index):
    """How many nodes stand above one."""
    many = 0
    while parent[index] >= 0:
        index, many = parent[index], many + 1
    return many


# ---- the file

def turn_only(matrices):
    """The nearest turns to what is left of a matrix when its lengths are taken out (n x 3 x 3)."""
    one, _, two = np.linalg.svd(matrices)
    one[np.linalg.det(one @ two) < 0, :, -1] *= -1
    return one @ two


def quaternion_of(turn):
    """A turn as (x, y, z, w)."""
    a, b, c = np.diag(turn)
    squares = np.array([1 + a - b - c, 1 - a + b - c, 1 - a - b + c, 1 + a + b + c])
    most = int(np.argmax(squares))
    p, q, r = turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]
    d, e, f = turn[1, 0] + turn[0, 1], turn[0, 2] + turn[2, 0], turn[2, 1] + turn[1, 2]
    out = np.array([(squares[0], d, e, p), (d, squares[1], f, q), (e, f, squares[2], r), (p, q, r, squares[3])][most])
    return out / np.linalg.norm(out) * (1 if out[3] >= 0 else -1)


class Writer:
    """Lists of numbers added to a file that is there."""

    def __init__(self, doc, binary):
        self.doc, self.binary = doc, bytearray(binary)

    def add(self, values, kind, bounds=False, code=5126):
        import toon_glb
        values = np.ascontiguousarray(values, toon_glb.TYPES[code])
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": values.nbytes})
        self.binary.extend(values.tobytes())
        entry = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": code, "count": len(values), "type": kind}
        if bounds:
            entry |= {"min": values.min(axis=0).astype(float).tolist(), "max": values.max(axis=0).astype(float).tolist()}
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1


def by_skin(doc):
    """[(node, its mesh)] of the skinned ones, each mesh under one skin only: one that two skins share is written twice."""
    seen, out = {}, []
    for index, node in enumerate(doc["nodes"]):
        if "mesh" in node and "skin" in node:
            if seen.setdefault(node["mesh"], node["skin"]) != node["skin"]:
                doc["meshes"].append(copy.deepcopy(doc["meshes"][node["mesh"]]))
                node["mesh"] = len(doc["meshes"]) - 1
                seen[node["mesh"]] = node["skin"]
            out.append((index, node["mesh"]))
    return out


def reskinned(doc, binary, world, more=()):
    """Every mesh written as it lies when the bones are at `world`, with the soles at y = 0, all on one skeleton (with the bones `more`) that rests there; gives the bytes. `world` is then where the
    nodes are."""
    import toon_glb
    writer, read, done, low, high = Writer(doc, binary), lambda index: toon_glb.accessor(doc, binary, index).astype(float), {}, np.inf, -np.inf
    bones = list(dict.fromkeys([*(joint for skin in doc["skins"] for joint in skin["joints"]), *more]))
    parts = [(doc["nodes"][node]["skin"], doc["meshes"][mesh].get("name"), primitive) for node, mesh in dict((mesh, (node, mesh)) for node, mesh in by_skin(doc)).values()
             for primitive in doc["meshes"][mesh]["primitives"]]
    for number, name, primitive in parts:
        key = number, tuple(sorted((word, index) for word, index in primitive["attributes"].items() if word.startswith(("JOINTS", "WEIGHTS")))), doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
        primitive["how"] = key
        if key not in done:
            joints, shares = holds_of(doc, binary, primitive)
            if len(joints) != key[2]:
                raise Refused(f"the mesh {name} has {key[2]} points and weights for {len(joints)}")
            skin = doc["skins"][number]
            move = np.einsum("vk,vkab->vab", shares, (world[skin["joints"]] @ binds_of(doc, binary, skin))[joints])
            if np.abs(np.linalg.det(move[:, :3, :3])).min() < 1e-27:
                raise Refused(f"the mesh {name} is folded flat by its bones")
            done[key] = Placed(move[:, :3, :3], move[:, :3, 3])
            most = np.argsort(-shares, axis=1, kind="stable")[:, :4]
            share = np.take_along_axis(shares, most, axis=1)
            own = np.array([bones.index(joint) for joint in skin["joints"]])[np.take_along_axis(joints, most, axis=1)]
            done[key].joints = writer.add(np.where(share > 0, own, 0), "VEC4", code=5121 if len(bones) < 256 else 5123)
            done[key].shares = writer.add(share / share.sum(axis=1, keepdims=True), "VEC4")
        up = np.einsum("vb,vb->v", done[key].turn[:, 1], read(primitive["attributes"]["POSITION"])) + done[key].away[:, 1]
        low, high = min(low, up.min()), max(high, up.max())
    if not TALL[0] < high - low < TALL[1]:
        raise Refused(f"this character is {high - low:.4g} tall, and a file is in metres: write it in that size (the export of the program does it by its scale of 0.1)")
    world[:, 1, 3] -= low
    for how in done.values():
        how.away[:, 1] -= low
    # (The bones: turns and places alone. What size they had is in the points now.)
    world[:, :3, :3] = turn_only(world[:, :3, :3])
    for number, name, primitive in parts:
        how, attributes = done[primitive.pop("how")], primitive["attributes"]
        old, lengths = dict(attributes), {}
        for word in [word for word in attributes if word.startswith(("JOINTS", "WEIGHTS"))]:
            del attributes[word]
        attributes["JOINTS_0"], attributes["WEIGHTS_0"] = how.joints, how.shares
        for kind in ("POSITION", "NORMAL", "TANGENT"):
            if kind not in old:
                continue
            values = read(old[kind])
            out = np.einsum("vab,vb->va", how.normal if kind == "NORMAL" else how.turn, values[:, :3])
            if kind == "POSITION":
                out += how.away
            else:
                lengths[kind] = np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
                out = np.concatenate([out / lengths[kind], values[:, 3:]], axis=1)
            attributes[kind] = how.once((kind, old[kind]), lambda: writer.add(out, "VEC4" if out.shape[1] == 4 else "VEC3", kind == "POSITION"))
        for target in primitive.get("targets", ()):
            for kind in {"POSITION", "NORMAL", "TANGENT"} & target.keys():
                index = target[kind]
                target[kind] = how.once(("move", kind, old.get(kind), index), lambda: writer.add(np.einsum("vab,vb->va", how.normal if kind == "NORMAL" else how.turn, read(index)) / lengths.get(kind, 1.0),
                                                                                                "VEC3", kind == "POSITION"))
        if np.linalg.det(how.turn[0]) < 0 and primitive.get("mode", 4) == 4:
            # A thing that was mirrored: its faces look out again when they go round the other way.
            net = read(primitive["indices"])[:, 0] if "indices" in primitive else np.arange(len(how.turn))
            primitive["indices"] = writer.add(net.reshape(-1, 3)[:, ::-1].reshape(-1, 1), "SCALAR", code=5125)
    binds = np.linalg.inv(world[bones])
    binds[:, 3] = (0, 0, 0, 1)
    root = {"skeleton": doc["skins"][0]["skeleton"]} if "skeleton" in doc["skins"][0] else {}
    doc["skins"] = [{"name": doc["skins"][0].get("name", "skeleton"), "joints": [int(bone) for bone in bones], "inverseBindMatrices": writer.add(binds.transpose(0, 2, 1).reshape(-1, 16), "MAT4"), **root}]
    for node in doc["nodes"]:
        if "skin" in node:
            node["skin"] = 0
    return writer.binary


class Placed:
    """How the points of one mesh go to the new rest, and what of it is written already."""

    def __init__(self, turn, away):
        self.turn, self.away, self.normal, self.known = turn, away, np.linalg.inv(turn).transpose(0, 2, 1), {}

    def once(self, key, make):
        if key not in self.known:
            self.known[key] = make()
        return self.known[key]


def placed(doc, world, parent):
    """Writes where the nodes are now, each against its parent."""
    for index, node in enumerate(doc["nodes"]):
        for word in ("matrix", "translation", "rotation", "scale"):
            node.pop(word, None)
        if "skin" in node:
            # (The place of a skinned mesh counts for nothing: its bones have it.)
            continue
        here = world[index] if parent[index] < 0 else np.linalg.inv(world[parent[index]]) @ world[index]
        if np.abs(here[:3, 3]).max() > 1e-9:
            node["translation"] = here[:3, 3].tolist()
        if np.abs(here[:3, :3] - np.eye(3)).max() > 1e-9:
            node["rotation"] = quaternion_of(here[:3, :3]).tolist()


def tidied(doc, binary):
    """The file without the lists nothing uses any more, and its bytes without theirs."""
    import toon_glb
    holders = [(holder, word) for mesh in doc["meshes"] for primitive in mesh["primitives"]
               for holder, words in ((primitive, ["indices"] if "indices" in primitive else []), (primitive["attributes"], list(primitive["attributes"])), *((target, list(target)) for target in primitive.get("targets", ())))
               for word in words] + [(skin, "inverseBindMatrices") for skin in doc["skins"]]
    number = {old: new for new, old in enumerate(sorted({holder[word] for holder, word in holders}))}
    for holder, word in holders:
        holder[word] = number[holder[word]]
    doc["accessors"] = [doc["accessors"][old] for old in number]
    return toon_glb.slimmer(doc, binary)


# ---- the face

def face_of(doc):
    """(expressions as the format has them, {expression that lacks something: what is to be said of it})."""
    there = {}
    for index, node in enumerate(doc["nodes"]):
        if "mesh" in node:
            for number, name in enumerate(doc["meshes"][node["mesh"]].get("extras", {}).get("targetNames", ())):
                there.setdefault(name, []).append((index, number))
    expressions, lacking = {"preset": {}, "custom": {}}, {}
    for name, ways in FACES.items():
        ways = [{name: 1}, *ways]
        # The first way that is all there; else the one of which there is most.
        way = next((way for way in ways if way.keys() <= there.keys()), None) or max(ways, key=lambda way: len(way.keys() & there.keys()))
        binds = [{"node": node, "index": number, "weight": float(much)} for key, much in way.items() for node, number in there.get(key, ())]
        if way.keys() - there.keys():
            lacking[name] = f"made without {', '.join(sorted(way.keys() - there.keys()))}" if binds else f"can not be made, there is no shape key {' + '.join(sorted(ways[min(1, len(ways) - 1)]))}"
        if binds:
            expressions["preset" if name in PRESET else "custom"][name] = {"morphTargetBinds": binds, "isBinary": False, "overrideBlink": "none", "overrideLookAt": "none", "overrideMouth": "none"}
    return {word: found for word, found in expressions.items() if found}, lacking


def told_licence(doc):
    """The licence a file says it has: that of a VRM, or an address in `asset.copyright` or `asset.extras`; else None."""
    meta = doc.get("extensions", {}).get("VRMC_vrm", {}).get("meta", {})
    found = meta.get("otherLicenseUrl") or meta.get("licenseUrl")
    if found:
        return found
    more = doc["asset"].get("extras")
    said = [doc["asset"].get("copyright", ""), *(str(value) for word, value in (more.items() if isinstance(more, dict) else ()) if "licen" in word.lower())]
    addresses = re.findall(r"https?://[^\s\"'<>()]+", " ".join(said))
    return addresses[0] if addresses else None


def readable(doc):
    """Refuses a file whose skin or pictures the players can not read, or that is not whole."""
    packed = PACKED & set(doc.get("extensionsUsed", ()))
    if packed:
        raise Refused(f"the file is packed ({', '.join(sorted(packed))}), and not every player opens that: write it again without")
    if not doc.get("skins"):
        raise Refused("this file has no skeleton")
    if any("uri" in one and not one["uri"].startswith("data:") for one in (*doc.get("images", ()), *doc.get("buffers", ()))):
        raise Refused("the pictures of this character lie in files of their own: export it with its textures in the file")
    kinds = {image.get("mimeType") or image.get("uri", "")[5:].split(";")[0].split(",")[0] for image in doc.get("images", ())} - PICTURES
    if kinds:
        raise Refused(f"its pictures are {' and '.join(sorted(kinds))}, and not every player opens these: they have to be PNG or JPEG")


def to_vrm(doc, binary, name, licence=None, authors=None, credit=None, hands=1.2, shade=1.0, version="1"):
    """The character as an avatar for signs: (the JSON of the file, its bytes, what is to be said about it). The file that is given stays as it was. `credit`: whose work its parts are."""
    places.tools()
    import toon_glb
    readable(doc)
    licence, said = licence or told_licence(doc), []
    if not licence:
        raise Refused("nobody said under which licence this avatar is, and the file does not tell: give its address (--licence)")
    old, asset = doc.get("extensions", {}).get("VRMC_vrm", {}).get("meta", {}), doc["asset"]
    authors, credit = list(authors or old.get("authors") or ()), credit or old.get("copyrightInformation") or asset.get("copyright")
    if not authors:
        said.append("nobody said who made it: the file says unknown (--author)")
    if not credit:
        said.append("nobody said whose work its parts are (--credit)")
    extras = asset.get("extras") if isinstance(asset.get("extras"), dict) else {}
    mine, had = extras["libras"] if isinstance(extras.get("libras"), dict) else {}, toon_glb.hands_told(doc)
    doc = json.loads(json.dumps(doc))
    named_once(doc)
    humanoid(doc)
    if hands > had * (1 + 1e-6):
        try:
            from core.toon.libras_hands import enlarge
        except ImportError as error:
            raise Refused(f"to make the hands larger, core/toon/libras_hands.py needs what is not here ({error}); --hands 1 leaves them as they are") from error
        doc, binary = enlarge(doc, binary, hands / had)
    if had != 1:
        said.append(f"its hands were {had:g} times as large already, and " + (f"were made {hands:g} times" if hands > had * (1 + 1e-6) else "were left so"))
    bones = humanoid(doc)
    hung(doc, bones)
    world, parent = worlds(doc)
    quarters = faced(world, bones)
    if quarters:
        said.append(f"it looked another way and was turned by {90 * quarters} degrees")
    own_eyes = {"leftEye", "rightEye"} <= bones.keys()
    if not own_eyes:
        for bone, middle in zip(("leftEye", "rightEye"), eyes_of(doc, binary, world, bones)):
            bones[bone] = len(doc["nodes"])
            doc["nodes"].append({"name": BONES[bone][0]})
            doc["nodes"][bones["head"]].setdefault("children", []).append(bones[bone])
            here = np.eye(4)
            here[:3, 3] = middle
            world, parent = np.concatenate([world, here[None]]), np.append(parent, bones["head"])
        named_once(doc)
    binary = with_units(doc, binary, world, parent) or binary
    rested(doc, world, parent, bones)
    stood(world, parent, bones)
    shaded(doc, shade / float(mine.get("shade", 1)))
    # (Before the skin: from then on the lists of the file are the new ones.)
    if doc.pop("animations", None):
        said.append("its clips were left out: they were made on another rest")
    binary = reskinned(doc, binary, world, bones.values())
    placed(doc, world, parent)
    expressions, lacking = face_of(doc)
    said += [f"expression {word}: {lacking[word]}" for word in WANTED if word in lacking]
    reach, scale = body_of(world, bones)
    meta = {**{word: value for word, value in old.items() if word != "thumbnailImage"}, **(FREE if "creativecommons.org/publicdomain/" in licence else {}), "name": name, "version": version,
            "authors": authors or ["unknown"], "licenseUrl": VRM_LICENCE, **({"otherLicenseUrl": licence} if licence != VRM_LICENCE else {}), **({"copyrightInformation": credit} if credit else {})}
    vrm = {"specVersion": "1.0", "meta": meta, "humanoid": {"humanBones": {bone: {"node": int(bones[bone])} for bone in BONES if bone in bones}}, "expressions": expressions, "firstPerson": {}}
    if own_eyes:
        # (The skin of the eyes follows bones of the rig; those that were made here turn nothing, and the eyes look aside by `lookLeft` and `lookRight` alone.)
        between = (world[bones["leftEye"], :3, 3] + world[bones["rightEye"], :3, 3]) / 2
        ranges = {f"rangeMap{word}": {"inputMaxValue": 90.0, "outputScale": 10.0} for word in ("HorizontalInner", "HorizontalOuter", "VerticalDown", "VerticalUp")}
        vrm["lookAt"] = {"type": "bone", "offsetFromHeadBone": (np.linalg.inv(world[bones["head"]]) @ [*between, 1])[:3].tolist(), **ranges}
    doc["extensions"] = {**{word: value for word, value in doc.get("extensions", {}).items() if word not in ("VRM", "VRMC_vrm")}, "VRMC_vrm": vrm}
    doc["extensionsUsed"] = [*(word for word in doc.get("extensionsUsed", ()) if word not in ("VRM", "VRMC_vrm")), "VRMC_vrm"]
    doc["asset"]["extras"] = {**extras, "libras": {**mine, "reach": round(reach, 4), "bodyScale": round(scale, 4), "hands": max(float(hands), had), "shade": float(shade)}}
    binary = tidied(doc, binary)
    wrong = faults(doc, binary)
    if wrong:
        raise Refused("what came out is not what a player asks for: " + "; ".join(wrong))
    return doc, binary, said


def faults(doc, binary):
    """What of an avatar (VRM) a player of the signs could not take, a line each: nothing is as it should be. What only makes it poorer, as an expression that is missing, is none."""
    import toon_glb
    places.tools()
    out, nodes, vrm = [], doc["nodes"], doc.get("extensions", {}).get("VRMC_vrm")
    if not vrm or vrm.get("specVersion") != "1.0":
        return ["it is no VRM 1.0"]
    try:
        readable(doc)
    except Refused as error:
        out.append(str(error))
    bones = {bone: one["node"] for bone, one in vrm["humanoid"]["humanBones"].items()}
    lacking = [bone for bone in BONES if bone not in bones and bone not in MAY_LACK]
    if lacking:
        return [*out, f"there is no {', '.join(lacking)}"]
    if len(doc["skins"]) != 1 or any("mesh" in node and node.get("skin") != 0 for node in nodes):
        out.append("not every mesh hangs on one and the same skeleton")
    if set(bones.values()) - set(doc["skins"][0]["joints"]):
        out.append("a bone is not of the skeleton")
    names = [node.get("name") for node in nodes]
    if len(set(names)) != len(names) or None in names:
        out.append("two nodes have one name")
    if any("scale" in node or "matrix" in node for node in nodes):
        out.append("a node has a scale")
    if doc.get("animations"):
        out.append("it has clips")
    world, parent = worlds(doc)
    rest = world[doc["skins"][0]["joints"]] @ binds_of(doc, binary, doc["skins"][0])
    if np.abs(rest - np.eye(4)).max() > 1e-4:
        out.append("the skin was bound in another pose than that of the bones")
    points = np.concatenate([toon_glb.accessor(doc, binary, primitive["attributes"]["POSITION"]) for mesh in doc["meshes"] for primitive in mesh["primitives"]])
    if abs(points[:, 1].min()) > 1e-3 or not TALL[0] < np.ptp(points[:, 1]) < TALL[1]:
        out.append("it does not stand on y = 0, or is not in metres")
    if world[bones["leftUpperArm"], 0, 3] <= world[bones["rightUpperArm"], 0, 3] or world[bones["leftEye"], 0, 3] <= world[bones["rightEye"], 0, 3]:
        out.append("its face is not to +z")
    askew = {bone: far for bone, far in rested(doc, world, parent, bones).items() if far > OFF}
    if askew:
        out.append("at rest these are off: " + ", ".join(f"{bone} by {far:.1f} degrees" for bone, far in askew.items()))
    for kind, found in vrm["expressions"].items():
        for name, one in found.items():
            binds = one.get("morphTargetBinds", ())
            if any(bind["index"] >= len(doc["meshes"][nodes[bind["node"]]["mesh"]]["primitives"][0].get("targets", ())) for bind in binds) or (name in PRESET) != (kind == "preset"):
                out.append(f"the expression {name} points to nothing, or is of the wrong kind")
            if one.get("isBinary") or any(one.get(f"override{what}", "none") != "none" for what in ("Blink", "LookAt", "Mouth")):
                out.append(f"the expression {name} holds back another")
    if vrm["meta"].get("licenseUrl") != VRM_LICENCE or not vrm["meta"].get("authors"):
        out.append("it does not name its licence and its author as the format wants")
    return out
