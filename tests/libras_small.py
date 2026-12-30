"""Somebody of boxes, for the tests of the avatars that sign (`test_libras_vrm.py`); not a test itself.

A box for every bone, arms hanging at 40 degrees, fingers and thumb a little apart: far from the rest of the signs. Every awkward thing a file may have can be asked for: bones named by Mixamo or by the
MakeHuman default rig, a skeleton under a size of its own, a back turned to the front, eyes without bones, a ring that is no skin, two nodes of one name. Places are those of the file: metres, y up,
the face to +z.
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_glb  # noqa: E402
from core.toon import libras_vrm  # noqa: E402

EYE = np.array([0.03, 1.56, 0.08])
KEYS = ("eyeBlinkLeft", "eyeBlinkRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
        "mouthPucker", "mouthRollLower", "mouthRollUpper", "cheekPuff", "viseme_aa", "handSwells")
DROP = np.radians(40)


def about(axis, degrees):
    return toon_glb.local({"rotation": [*(np.sin(np.radians(degrees) / 2) * np.array(axis)), np.cos(np.radians(degrees) / 2)]})[:3, :3]


def joints():
    """{bone of the VRM: (its parent, its place, how it rests turned)}."""
    out = {"hips": (None, (0, 0.95, 0)), "spine": ("hips", (0, 1.05, 0)), "chest": ("spine", (0, 1.15, 0)), "upperChest": ("chest", (0, 1.25, 0)), "neck": ("upperChest", (0, 1.42, 0)), "head": ("neck", (0, 1.50, 0))}
    for side, x in (("left", 1), ("right", -1)):
        way = np.array([x * np.cos(DROP), -np.sin(DROP), 0])
        shoulder = np.array([x * 0.16, 1.38, 0])
        wrist = shoulder + 0.5 * way
        out |= {side + "Shoulder": ("upperChest", (x * 0.03, 1.38, 0)), side + "UpperArm": (side + "Shoulder", shoulder), side + "LowerArm": (side + "UpperArm", shoulder + 0.27 * way), side + "Hand": (side + "LowerArm", wrist),
                side + "UpperLeg": ("hips", (x * 0.09, 0.9, 0)), side + "LowerLeg": (side + "UpperLeg", (x * 0.09, 0.5, 0)), side + "Foot": (side + "LowerLeg", (x * 0.09, 0.08, 0))}
        for number, finger in enumerate(("Index", "Middle", "Ring", "Little")):
            at, ahead = wrist + 0.08 * way + (0, 0, 0.03 - 0.02 * number), about((0, 1, 0), x * (6 * number - 9)) @ way
            for part, name in enumerate(libras_vrm.JOINTS):
                out[f"{side}{finger}{name}"] = (f"{side}{finger}{libras_vrm.JOINTS[part - 1]}" if part else side + "Hand", at + 0.025 * part * ahead)
        for part, name in enumerate(libras_vrm.THUMB):
            out[f"{side}Thumb{name}"] = (f"{side}Thumb{libras_vrm.THUMB[part - 1]}" if part else side + "Hand", wrist + 0.02 * way + (0, 0, 0.02) + 0.03 * part * (0.4 * way + (0, 0, 0.9)))
    return {bone: (parent, np.array(place, float), about((0, 0, 1), 7 * number % 90) @ about((1, 0, 0), 11 * number % 70)) for number, (bone, (parent, place)) in enumerate(out.items())}


def small(names="mixamo", size=1.0, turned=0, eyes="mesh", ring=False, twice=False, without=(), keys=KEYS, clip=False, tall=1.0):
    """(JSON, bytes). `size`: that of a node over the skeleton, the bones are written the other way; `turned`: degrees about y; `eyes`: "mesh", "bones", "lids" or "none"."""
    word, rig = {"mixamo": 0, "makehuman": 1}[names], {bone: found for bone, found in joints().items() if bone not in without}
    if eyes == "bones":
        rig |= {side + "Eye": ("head", EYE * (x, 1, 1), np.eye(3)) for side, x in (("left", 1), ("right", -1))}
    name_of = {bone: libras_vrm.BONES[bone][word] for bone in rig}
    if names == "makehuman":
        # Some bones of the face, which the units of MakeHuman turn.
        more = {"oris01": (0, 1.53, 0.08), "oris06": (0, 1.52, 0.08), "oculi01.L": (0.03, 1.585, 0.08), "oculi01.R": (-0.03, 1.585, 0.08), "oculi02.L": (0.04, 1.585, 0.08), "oculi02.R": (-0.04, 1.585, 0.08),
                "orbicularis03.L": (0.03, 1.565, 0.07), "orbicularis03.R": (-0.03, 1.565, 0.07), "levator04.L": (0.04, 1.54, 0.06), "levator04.R": (-0.04, 1.54, 0.06)}
        rig |= {bone: ("head", np.array(place), np.eye(3)) for bone, place in more.items()}
        name_of |= {bone: bone for bone in more}
    order = list(rig)
    base = np.eye(4)
    base[:3, :3] = size * about((0, 1, 0), turned)
    world = {}
    for bone, (_, place, turn) in rig.items():
        world[bone] = np.eye(4)
        world[bone][:3, :3], world[bone][:3, 3] = turn / size, tall * place / size
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Armature", "matrix": base.T.ravel().tolist(), "children": [1]}], "meshes": [], "materials": [], "skins": [], "accessors": [],
           "bufferViews": [], "buffers": [{}]}
    writer = libras_vrm.Writer(doc, bytearray())
    for bone, (parent, _, _) in rig.items():
        here = np.linalg.inv(world[parent]) @ world[bone] if parent else world[bone]
        kept = [1 + order.index(child) for child, found in rig.items() if found[0] == bone]
        doc["nodes"].append({"name": ("mixamorig:" if word == 0 else "") + name_of[bone], "translation": here[:3, 3].tolist(), "rotation": libras_vrm.quaternion_of(libras_vrm.turn_only(here[None, :3, :3])[0]).tolist(),
                             **({"scale": [1 / size] * 3} if not parent and size != 1 else {}), **({"children": kept} if kept else {})})
    binds = np.stack([np.linalg.inv(base @ world[bone]) for bone in order])
    doc["skins"].append({"joints": [1 + number for number in range(len(order))], "inverseBindMatrices": writer.add(binds.transpose(0, 2, 1).reshape(-1, 16), "MAT4")})

    def mesh(name, parts, moves=(), **more):
        """`parts`: (middle, half the size, number of the bone); `moves`: {key: step of each point}."""
        corners = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
        net = np.array([(0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7), (0, 5, 1), (0, 4, 5), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
        points = np.concatenate([tall * (middle + corners * half) for middle, half, _ in parts]) @ about((0, 1, 0), turned).T
        normals = np.tile(corners / np.sqrt(3), (len(parts), 1)) @ about((0, 1, 0), turned).T
        hold = np.zeros((len(points), 4), int)
        hold[:, 0] = np.repeat([bone for _, _, bone in parts], 8)
        doc["materials"].append({"name": name})
        primitive = {"attributes": {"POSITION": writer.add(points, "VEC3", True), "NORMAL": writer.add(normals, "VEC3"), "JOINTS_0": writer.add(hold, "VEC4", code=5123), "WEIGHTS_0": writer.add(np.tile([1.0, 0, 0, 0], (len(points), 1)), "VEC4")},
                     "indices": writer.add(np.concatenate([net + 8 * number for number in range(len(parts))]).reshape(-1, 1), "SCALAR", code=5125), "material": len(doc["materials"]) - 1}
        if moves:
            primitive["targets"] = [{"POSITION": writer.add(step @ about((0, 1, 0), turned).T, "VEC3", True)} for step in moves.values()]
            more["extras"] = {"targetNames": list(moves)}
        doc["meshes"].append({"name": name, "primitives": [primitive], **more})
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1, "skin": 0})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)

    boxes = [(place, 0.01 if any(part in bone for part in (*libras_vrm.FINGERS, "Thumb")) else 0.04, number) for number, (bone, (_, place, _)) in enumerate(rig.items()) if bone[-3:] != "Eye"]
    lid = len(boxes)
    boxes += [(EYE * (x, 1, 1), 0.012, order.index("head")) for x in (1, -1)] if eyes != "none" else []
    moves = {}
    for number, key in enumerate(keys):
        moves[key] = np.zeros((8 * len(boxes), 3))
        which = lid + key.endswith("Right") if key.startswith("eyeBlink") else order.index("leftHand") if key == "handSwells" else order.index("head")
        if which < len(boxes):
            moves[key][8 * which:8 * which + 8] = (0.01, -0.01 - 0.001 * number, 0)
    mesh("Body", boxes, moves)
    if eyes == "mesh":
        mesh("Human.low-poly", [(EYE * (x, 1, 1), 0.01, order.index("head")) for x in (1, -1)])
    if ring:
        # A thing that is no skin: it hangs on a finger, mirrored and with a size of its own.
        mesh("Ring", [(np.zeros(3), 1.0, 0)])
        node = doc["nodes"][-1]
        node.pop("skin")
        for word_ in ("JOINTS_0", "WEIGHTS_0"):
            doc["meshes"][-1]["primitives"][0]["attributes"].pop(word_)
        doc["scenes"][0]["nodes"].pop()
        node["scale"] = [-0.012, 0.012, 0.012]
        doc["nodes"][1 + order.index("leftRingProximal")]["children"].append(len(doc["nodes"]) - 1)
    if twice:
        doc["nodes"].append({"name": doc["nodes"][1 + order.index("head")]["name"]})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    if clip:
        doc["animations"] = [{"name": "idle", "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
                              "samplers": [{"input": writer.add(np.array([[0.0], [1.0]]), "SCALAR", True), "output": writer.add(np.zeros((2, 3)), "VEC3")}]}]
    return doc, writer.binary
