"""A character small enough to be written by hand, for the tests of the pilot (`toon_*`); not a test itself.

It has what a finished character of the cast has: the parts by their names, a skeleton under a scale of its own whose bones rest
turned, shape keys, two clips, maps with seams where the file splits the points. And its measures are known, for they are written
here. Made with numpy alone, as a GLB, so the tests in Blender and the ones without it read the same file. Places are given in
Blender's axes (metres, z up, the face to -y, the character's left at +x) and turned to the file's when they are written.
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import toon_glb  # noqa: E402

SCALE = 0.9
FPS = 24
EYE = np.array([0.03, -0.085, 1.60])
EYE_RADIUS = 0.012
CROWN, CHIN, NOSE = 1.705, 1.5087, 1.5676
HAIR_ABOVE_M = 0.02
LIP_TALL_M = 0.01
SKIN = (204, 150, 120)
ROUGH = 0.9
# Each bone: its parent, where its joint is, and how it rests turned (degrees about the file's x, y and z).
BONES = {"Hips": (None, (0, 0, 0.95), (0, 0, 0)), "Spine": ("Hips", (0, 0, 1.10), (10, 0, 0)), "Neck": ("Spine", (0, 0, 1.44), (-15, 0, 0)), "Head": ("Neck", (0, 0, 1.50), (5, 0, 0)),
         "HeadTop_End": ("Head", (0, 0, 1.70), (5, 0, 0)),
         "LeftShoulder": ("Spine", (0.03, 0, 1.38), (0, 0, -80)), "LeftArm": ("LeftShoulder", (0.16, 0, 1.38), (20, 0, -90)), "LeftForeArm": ("LeftArm", (0.40, 0, 1.38), (25, 0, -90)),
         "LeftHand": ("LeftForeArm", (0.62, 0, 1.38), (25, 10, -90)),
         "RightShoulder": ("Spine", (-0.03, 0, 1.38), (0, 0, 80)), "RightArm": ("RightShoulder", (-0.16, 0, 1.38), (20, 0, 90)), "RightForeArm": ("RightArm", (-0.40, 0, 1.38), (25, 0, 90)),
         "RightHand": ("RightForeArm", (-0.62, 0, 1.38), (25, -10, 90)),
         "LeftUpLeg": ("Hips", (0.09, 0, 0.92), (180, 0, 0)), "LeftLeg": ("LeftUpLeg", (0.09, 0, 0.50), (175, 0, 0)), "LeftFoot": ("LeftLeg", (0.09, 0, 0.08), (100, 0, 0)),
         "RightUpLeg": ("Hips", (-0.09, 0, 0.92), (180, 0, 0)), "RightLeg": ("RightUpLeg", (-0.09, 0, 0.50), (175, 0, 0)), "RightFoot": ("RightLeg", (-0.09, 0, 0.08), (100, 0, 0))}
KEYS = ("jawOpen", "mouthClose", "eyeBlinkLeft", "eyeBlinkRight", "viseme_aa", "mouthSmileLeft", "mouthSmileRight")


def to_file(points):
    points = np.asarray(points, float)
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def quaternion(degrees):
    """The turn about x, then y, then z, as (x, y, z, w)."""
    out = np.array([1.0, 0, 0, 0])
    for axis, angle in enumerate(np.radians(degrees)):
        one = np.zeros(4)
        one[0], one[1 + axis] = np.cos(angle / 2), np.sin(angle / 2)
        out = toon_glb.quaternion_times(one, out[None])[0]
    return out[[1, 2, 3, 0]]


def turned(degrees):
    return toon_glb.local({"rotation": quaternion(degrees)})[:3, :3]


# ---- the shapes: (points, map, faces, names of the bones each point follows with their shares)

def rings(rows, cell):
    """A surface from rows of points (r x (n + 1) x 3), the last of each row at the first's place: the seam, where the file splits it.
    A row that is one place, a pole, gives triangles instead of squares, and a point no triangle stands on is left out."""
    rows = np.asarray(rows, float)
    count, wide = rows.shape[:2]
    faces = []
    for r in range(count - 1):
        for c in range(wide - 1):
            a, b, d, e = r * wide + c, r * wide + c + 1, (r + 1) * wide + c, (r + 1) * wide + c + 1
            if np.linalg.norm(rows[r, c] - rows[r, c + 1]) > 1e-9:
                faces.append((a, d, b))
            if np.linalg.norm(rows[r + 1, c] - rows[r + 1, c + 1]) > 1e-9:
                faces.append((b, d, e))
    u, v = np.meshgrid(np.linspace(0, 1, wide), np.linspace(0, 1, count))
    used, faces = np.unique(np.array(faces), return_inverse=True)
    return rows.reshape(-1, 3)[used], island(np.stack([u, v], axis=-1).reshape(-1, 2), cell)[used], faces.reshape(-1, 3)


def island(uv, cell):
    """A place of its own on the map for each piece: one of sixteen squares, a little apart."""
    return (np.array([cell % 4, cell // 4]) + 0.05 + 0.9 * np.asarray(uv)) / 4


def ball(centre, radii, turns, rows, cell, last=np.pi):
    around = np.pi / 2 + 2 * np.pi * np.arange(turns + 1) / turns
    around[-1] = around[0]
    down = np.linspace(0, last, rows + 1)
    out = np.stack([np.outer(np.sin(down), np.cos(around)), np.outer(np.sin(down), np.sin(around)), np.outer(np.cos(down), np.ones(turns + 1))], axis=-1)
    out[0] = (0, 0, 1)
    if last == np.pi:
        out[-1] = (0, 0, -1)
    return rings(np.asarray(centre) + out * np.asarray(radii), cell)


def tube(start, end, radii, cell, turns=12, rows=8):
    """Open at both ends, from the top down: `radii` across and to the front, or up for a tube that lies along x."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    around = np.pi / 2 + 2 * np.pi * np.arange(turns + 1) / turns
    around[-1] = around[0]
    across = np.array([[1, 0, 0], [0, 1, 0]], float) if abs((end - start)[2]) > abs((end - start)[0]) else np.array([[0, 1, 0], [0, 0, 1]], float) * np.sign((start - end)[0])
    circle = np.cos(around)[:, None] * radii[0] * across[0] + np.sin(around)[:, None] * radii[1] * across[1]
    return rings([start + (end - start) * t + circle for t in np.linspace(0, 1, rows + 1)], cell)


def pane(x, z, y, cell):
    """A square that looks to the front, from x[0] to x[1] and z[0] to z[1]."""
    return np.array([(x[0], y, z[0]), (x[1], y, z[0]), (x[1], y, z[1]), (x[0], y, z[1])], float), island([(0, 0), (1, 0), (1, 1), (0, 1)], cell), np.array([(0, 1, 2), (0, 2, 3)])


def box(low, high, cell):
    x, y, z = zip(low, high)
    points = np.array([(a, b, c) for c in z for b in y for a in x], float)
    faces = np.array([(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)])
    return points, island([(a, b) for c in (0, 1) for b in (0, 1) for a in (0, 1)], cell), faces


def joined(pieces):
    points, uv, faces, start = [], [], [], 0
    for one, two, three in pieces:
        points.append(one), uv.append(two), faces.append(three + start)
        start += len(one)
    return np.concatenate(points), np.concatenate(uv), np.concatenate(faces)


def along(values, stops):
    """The shares of the bones for points at `values`: `stops` are (value, bone), whole at each stop and blended between two."""
    out = {}
    for number, (at, bone) in enumerate(stops):
        grid = np.array([stop[0] for stop in stops], float)
        out[bone] = np.interp(values, grid, np.eye(len(stops))[number]) if len(stops) > 1 else np.ones(len(values))
    return out


def parts():
    """Every mesh: (name, material, points, map, faces, shares, {shape key: step of each point})."""
    head = ball((0, 0, 1.59), (0.075, 0.095, 0.115), 24, 16, 0)
    points = head[0]
    points[:, 1] -= 0.03 * np.exp(-(points[:, 0] / 0.012) ** 2 - ((points[:, 2] - 1.57) / 0.012) ** 2) * (points[:, 1] < 0)
    pieces, shares = [head], [{"Head": np.ones(len(points))}]
    steps = {key: [np.zeros((len(points), 3))] for key in KEYS}

    def more(piece, share, **moves):
        pieces.append(piece), shares.append(share)
        for key in KEYS:
            steps[key].append(np.tile(np.asarray(moves.get(key, (0, 0, 0)), float), (len(piece[0]), 1)))

    head_only = lambda count: {"Head": np.ones(count)}
    for cell, side, key in ((1, -1, "eyeBlinkRight"), (2, 1, "eyeBlinkLeft")):
        x = side * EYE[0]
        more(pane((x - 0.016, x + 0.016), (EYE[2] + 0.019, EYE[2] + 0.051), -0.101, cell), head_only(4), **{key: (0, 0, -0.035)})
    low = 1.535
    more(pane((-0.02, 0.02), (low, low + LIP_TALL_M), -0.11, 3), head_only(4), jawOpen=(0, 0, -0.015), mouthClose=(0, 0, 0.015), viseme_aa=(0, 0, -0.02), mouthSmileLeft=(0.004, 0, 0.004),
         mouthSmileRight=(-0.004, 0, 0.004))
    trunk = tube((0, 0, 1.50), (0, 0, 0.90), (0.05, 0.04), 4)
    trunk[0][:, :2] *= np.interp(trunk[0][:, 2], (0.9, 1.36, 1.46), (2.8, 2.6, 1.0))[:, None]
    more(trunk, along(trunk[0][:, 2], [(0.95, "Hips"), (1.25, "Spine"), (1.45, "Neck"), (1.50, "Head")]))
    for cell, side, sign in ((5, "Left", 1), (6, "Right", -1)):
        arm = tube((sign * 0.10, 0, 1.38), (sign * 0.70, 0, 1.38), (0.035, 0.035), cell)
        more(arm, along(sign * arm[0][:, 0], [(0.10, f"{side}Shoulder"), (0.20, f"{side}Arm"), (0.45, f"{side}ForeArm"), (0.64, f"{side}Hand")]))
        leg = tube((sign * 0.09, 0, 0.92), (sign * 0.09, 0, 0.06), (0.05, 0.05), cell + 2)
        more(leg, along(leg[0][:, 2], [(0.08, f"{side}Foot"), (0.45, f"{side}Leg"), (0.80, f"{side}UpLeg")]))
    keys = {}
    for number in range(len(pieces)):
        for bone in shares[number]:
            keys.setdefault(bone, [np.zeros(len(piece[0])) for piece in pieces])[number] = shares[number][bone]
    out = [("Body", "Human.body", *joined(pieces), {bone: np.concatenate(found) for bone, found in keys.items()}, {key: np.concatenate(found) for key, found in steps.items()})]

    def plain(name, material, found, share, moves=None):
        out.append((name, material, *found, share if share else head_only(len(found[0])), {key: np.tile(np.asarray(step, float), (len(found[0]), 1)) for key, step in (moves or {}).items()}))

    plain("Human.low-poly", "Human.low-poly", joined([ball(EYE * (side, 1, 1), [EYE_RADIUS] * 3, 12, 8, cell) for cell, side in ((0, -1), (1, 1))]), None)
    plain("Human.eyebrow005", "Human.eyebrow005", joined([pane((side * EYE[0] - 0.014, side * EYE[0] + 0.014), (1.622, 1.627), -0.1015, cell) for cell, side in ((0, -1), (1, 1))]), None)
    plain("Human.teeth_base", "Human.teeth_base", joined([box((-0.015, -0.06, 1.541), (0.015, -0.05, 1.549), 0), box((-0.015, -0.06, 1.531), (0.015, -0.05, 1.539), 1)]), None, {"jawOpen": (0, 0, -0.01), "viseme_aa": (0, 0, -0.01)})
    plain("Human.tongue01", "Human.tongue01", box((-0.01, -0.055, 1.531), (0.01, -0.02, 1.537), 0), None, {"jawOpen": (0, 0, -0.01), "viseme_aa": (0, 0, -0.01)})
    plain("Acc_Hair_Long", "Cabelo", ball((0, 0, 1.59), (0.095, 0.115, 0.115 + HAIR_ABOVE_M), 24, 8, 0, last=1.2), None)
    plain("Acc_Glasses", "Oculos", box((-0.05, -0.09, 1.69), (0.05, -0.08, 1.71), 0), None)
    shirt = tube((0, 0, 1.36), (0, 0, 1.05), (0.15, 0.12), 0)
    plain("Outfit_Top", "Roupa_top", shirt, along(shirt[0][:, 2], [(0.95, "Hips"), (1.25, "Spine")]))
    hem = tube((0, 0, 1.05), (0, 0, 0.95), (0.15, 0.12), 1, rows=2)
    plain("Outfit_Top.001", "Roupa_top.001", hem, along(hem[0][:, 2], [(0.95, "Hips"), (1.25, "Spine")]))
    shoes = joined([box((side * 0.09 - 0.04, -0.12, 0.0), (side * 0.09 + 0.04, 0.05, 0.08), cell) for cell, side in ((0, -1), (1, 1))])
    left = (shoes[0][:, 0] > 0).astype(float)
    plain("Footwear", "Roupa_shoes", shoes, {"LeftFoot": left, "RightFoot": 1 - left})
    return out


def normals_of(points, faces):
    """The normal of each point, one for all the points at a place."""
    cross = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    place = np.unique(np.round(points, 6), axis=0, return_inverse=True)[1].ravel()
    total = np.zeros((place.max() + 1, 3))
    for corner in range(3):
        np.add.at(total, place[faces[:, corner]], cross)
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12))[place]


def png(pixels):
    """A PNG of whole pixels (rows from the top x columns x 3)."""
    pixels = np.asarray(pixels, np.uint8)
    block = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    return b"\x89PNG\r\n\x1a\n" + block(b"IHDR", struct.pack(">IIBBBBB", pixels.shape[1], pixels.shape[0], 8, 2, 0, 0, 0)) + block(b"IDAT", zlib.compress(rows)) + block(b"IEND", b"")


def character(clips=True):
    """The character as (JSON, bytes) of a GLB."""
    binary = bytearray()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Armature", "scale": [SCALE] * 3, "children": []}], "meshes": [], "skins": [], "materials": [],
           "textures": [], "images": [], "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}

    def stretch(data):
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return len(doc["bufferViews"]) - 1

    def stored(values, kind, dtype, bounds=False):
        values = np.ascontiguousarray(values, dtype)
        entry = {"bufferView": stretch(values.tobytes()), "componentType": next(code for code, found in toon_glb.TYPES.items() if found == dtype), "count": len(values), "type": kind}
        if bounds:
            entry["min"], entry["max"] = (np.atleast_1d(edge).astype(float).tolist() for edge in (values.min(axis=0), values.max(axis=0)))
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    # The joints: each bone's own matrix in the world, and what it is against its parent's.
    names, world, first = list(BONES), {}, 1
    for name, (parent, place, turn) in BONES.items():
        world[name] = np.eye(4)
        world[name][:3, :3], world[name][:3, 3] = SCALE * turned(turn), to_file(place)
        above = world[parent] if parent else np.diag([SCALE] * 3 + [1.0])
        own = np.linalg.inv(above) @ world[name]
        back = quaternion(BONES[parent][2]) if parent else np.array([0, 0, 0, 1.0])
        spin = toon_glb.quaternion_times(back[[3, 0, 1, 2]] * (1, -1, -1, -1), quaternion(turn)[[3, 0, 1, 2]][None])[0]
        doc["nodes"].append({"name": name, "translation": own[:3, 3].tolist(), "rotation": spin[[1, 2, 3, 0]].tolist()})
        (doc["nodes"][first + names.index(parent)].setdefault("children", []) if parent else doc["nodes"][0]["children"]).append(len(doc["nodes"]) - 1)
    binds = np.stack([np.linalg.inv(world[name]) @ np.diag([SCALE] * 3 + [1.0]) for name in names])
    doc["skins"].append({"joints": list(range(first, first + len(names))), "inverseBindMatrices": stored(binds.transpose(0, 2, 1).reshape(-1, 16), "MAT4", np.float32)})

    # The skin's map: one colour, with a dark square in the last cell, where no piece of the body lies.
    skin = np.tile(np.array(SKIN, np.uint8), (64, 64, 1))
    skin[48:, 48:] = 20
    doc["images"].append({"bufferView": stretch(png(skin)), "mimeType": "image/png", "name": "skin"})
    doc["textures"].append({"source": 0})
    for name, material, points, uv, faces, shares, steps in parts():
        shader = {"baseColorFactor": [0.5, 0.4, 0.3, 1], "metallicFactor": 0, "roughnessFactor": ROUGH}
        if name == "Body":
            shader = {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": ROUGH}
        doc["materials"].append({"name": material, "pbrMetallicRoughness": shader, "doubleSided": True})
        weights = np.stack([shares.get(bone, np.zeros(len(points))) for bone in names], axis=1)
        four = np.argsort(-weights, axis=1)[:, :4]
        much = np.take_along_axis(weights, four, axis=1)
        primitive = {"attributes": {"POSITION": stored(to_file(points) / SCALE, "VEC3", np.float32, True), "NORMAL": stored(to_file(normals_of(points, faces)), "VEC3", np.float32),
                                    "TEXCOORD_0": stored(uv, "VEC2", np.float32), "JOINTS_0": stored(np.where(much > 0, four, 0), "VEC4", np.uint8),
                                    "WEIGHTS_0": stored(much / much.sum(axis=1, keepdims=True), "VEC4", np.float32)},
                     "indices": stored(faces.reshape(-1, 1), "SCALAR", np.uint16), "material": len(doc["materials"]) - 1}
        mesh = {"name": name, "primitives": [primitive]}
        if steps:
            primitive["targets"] = [{"POSITION": stored(to_file(step) / SCALE, "VEC3", np.float32, True)} for step in steps.values()]
            mesh.update({"extras": {"targetNames": list(steps)}, "weights": [0.0] * len(steps)})
        doc["meshes"].append(mesh)
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1, "skin": 0})
        doc["nodes"][0]["children"].append(len(doc["nodes"]) - 1)
    if clips:
        rest = {node["name"]: node for node in doc["nodes"]}

        def turns(bone, angles, axis):
            """The bone turned by each of the angles (degrees) from its rest, about its own axis."""
            spins = np.stack([quaternion(np.eye(3)[axis] * angle)[[3, 0, 1, 2]] for angle in angles])
            return np.stack([toon_glb.quaternion_times(np.array(rest[bone]["rotation"])[[3, 0, 1, 2]], spin[None])[0] for spin in spins])[:, [1, 2, 3, 0]]

        times, short = np.arange(FPS + 1) / FPS, np.arange(FPS // 2 + 1) / FPS
        slide = lambda many, far: np.array(rest["Hips"]["translation"]) + np.outer(np.sin(np.linspace(0, 2 * np.pi, many)), far)
        toon_glb.add_clips(doc, binary, {
            "Idle": [("Hips", "translation", times, slide(FPS + 1, (0, 0.02, 0)), "LINEAR"), ("LeftArm", "rotation", times, turns("LeftArm", 30 * np.sin(np.linspace(0, np.pi, FPS + 1)), 2), "LINEAR"),
                     ("Head", "rotation", times[[0, 12, 24]], turns("Head", (0, 20, 0), 1), "STEP")],
            "Walk": [("Hips", "translation", short, slide(FPS // 2 + 1, (0, 0.01, 0.03)), "LINEAR"), ("LeftUpLeg", "rotation", short, turns("LeftUpLeg", 25 * np.sin(np.linspace(0, 2 * np.pi, FPS // 2 + 1)), 0), "LINEAR"),
                     ("RightUpLeg", "rotation", short, turns("RightUpLeg", -25 * np.sin(np.linspace(0, 2 * np.pi, FPS // 2 + 1)), 0), "LINEAR")]})
    return doc, binary


def write(path, pair=None):
    """The character in a file: the path of it."""
    doc, binary = pair or character()
    toon_glb.write(str(path), doc, binary)
    return str(path)
