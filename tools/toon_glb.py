"""
    License information: data/licenses/makehuman_license.txt

    GLB files of the cast without Blender, for the pilot that takes a finished character further (`toon_pilot`): the parts and the
    landmarks of a character, its proportions, the clips written into a file Blender exported without them, what the player of the game
    asks of a file (`for_the_player`), and the check that what came out still is the character that went in.

      python tools/toon_glb.py <source.glb> <result.glb>        the check alone

    Only measures of the Character Creator cast are ever read with this, never a point, a map or a weight kept: its licence keeps its
    avatars out of a character generator, and this repository is one.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import parle_close_normals

TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# What a mesh is, by the words its material and its object are named with, the first that fits: the two casts name them differently.
PARTS = (("eyelash", "lash"), ("brow", "brow"), ("cornea", "eye"), ("low-poly", "eye"), ("base_eye", "eye"), ("teeth", "mouth"), ("tongue", "mouth"),
         ("hair", "hair"), ("penteado", "hair"), ("coif", "hair"), ("std_skin", "skin"), ("nails", "skin"), ("human.body", "skin"))
# A character that grew past these against its source says so in the check: the phone pays for triangles and for megabytes.
TRIANGLES_MOST = 1.35
SIZE_MOST = 1.35
# Two normals of the skin at one place this far apart (degrees), at more places than this, are a line one sees: a few lie in the back of the mouth.
SEAM_MOST, SEAM_PLACES = 4, 8
SAME_M = 1e-5
# What the player of the game knows a file by (its Godot code, npc_life.gd and mouth_interior.gd, 2026-12-22). The teeth and the tongue are the nodes of these
# names: a file with none gets white teeth made up, a second set over its own. And a mesh moves with the face only if it has the key of a blink: ours had it on
# the body alone, so there the eyes never turned and the teeth and the tongue stood still.
PLAYER_NODES = {"Human.teeth_base": "Base_Teeth", "Human.tongue01": "Base_Tongue"}
PLAYER_KEY = "eyeBlinkLeft"
# A move of a shape key smaller than this is the rounding of the exporter: a normal by its length (0.1 degrees), a point in metres.
STILL = {"NORMAL": 0.002, "POSITION": 1e-6}


def part_of(material, name):
    """What a mesh is: "skin", "eye", "brow", "hair", "mouth", "lash" or "cloth"."""
    words = f"{material or ''} {name or ''}".lower()
    return next((part for word, part in PARTS if word in words), "cloth")


def read(path):
    """A GLB as (its JSON, its bytes)."""
    return parle_close_normals.read_glb(path)


def write(path, doc, binary):
    doc["buffers"][0]["byteLength"] = len(binary) + (-len(binary) % 4)
    parle_close_normals.write_glb(path, doc, binary)


def view(doc, binary, index, offset, dtype, width, count):
    layout = doc["bufferViews"][index]
    step = layout.get("byteStride") or np.dtype(dtype).itemsize * width
    return np.ndarray((count, width), dtype, bytes(binary[layout.get("byteOffset", 0):layout.get("byteOffset", 0) + layout["byteLength"]]), offset,
                      (step, np.dtype(dtype).itemsize)).copy()


def accessor(doc, binary, index):
    """The values of an accessor (count x width), dense or sparse, whole numbers kept whole unless the file calls them shares."""
    entry = doc["accessors"][index]
    dtype, width, count = np.dtype(TYPES[entry["componentType"]]), WIDTH[entry["type"]], entry["count"]
    out = view(doc, binary, entry["bufferView"], entry.get("byteOffset", 0), dtype, width, count) if "bufferView" in entry else np.zeros((count, width), dtype)
    sparse = entry.get("sparse")
    if sparse:
        places = view(doc, binary, sparse["indices"]["bufferView"], sparse["indices"].get("byteOffset", 0), np.dtype(TYPES[sparse["indices"]["componentType"]]), 1, sparse["count"])[:, 0]
        out[places] = view(doc, binary, sparse["values"]["bufferView"], sparse["values"].get("byteOffset", 0), dtype, width, sparse["count"])
    return out / np.iinfo(dtype).max if entry.get("normalized") else out


def local(node):
    """The matrix of a node against its parent."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    out = np.eye(4)
    out[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get("scale", (1, 1, 1)), float)
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out


def to_blender(points):
    """Points of a GLB (y up, the face to +z) in Blender's axes (z up, the face to -y)."""
    points = np.asarray(points, float)
    return np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)


def character(path, shapes=None):
    """A character at rest, in metres and Blender's axes: `meshes` (one entry per primitive: name, material, part, points, triangles,
    corners of the map, the names of its shape keys, how the bones turn and size each point), `joints` by name, and the file itself
    (`doc`, `binary`). `path` can be such a pair already read. `shapes` gives shape keys a weight, by name: an eye shut, a mouth open."""
    doc, binary = path if isinstance(path, tuple) else read(path)
    nodes = doc["nodes"]
    parent = {child: index for index, node in enumerate(nodes) for child in node.get("children", ())}
    placed = {}

    def world(index):
        if index not in placed:
            placed[index] = (world(parent[index]) if index in parent else np.eye(4)) @ local(nodes[index])
        return placed[index]

    meshes = []
    for index, node in enumerate(nodes):
        if "mesh" not in node or "skin" not in node:
            continue
        skin = doc["skins"][node["skin"]]
        binds = accessor(doc, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        bones = np.stack([world(joint) for joint in skin["joints"]]) @ binds
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            found = primitive["attributes"]
            points = accessor(doc, binary, found["POSITION"]).astype(float)
            names = doc["meshes"][node["mesh"]].get("extras", {}).get("targetNames", [])
            for name, much in (shapes or {}).items():
                if name in names:
                    points += much * accessor(doc, binary, primitive["targets"][names.index(name)]["POSITION"])
            weights = accessor(doc, binary, found["WEIGHTS_0"]).astype(float)
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
            blend = np.einsum("vk,vkab->vab", weights, bones[accessor(doc, binary, found["JOINTS_0"]).astype(int)])
            points = np.einsum("vab,vb->va", blend[:, :3, :3], points) + blend[:, :3, 3]
            material = doc["materials"][primitive["material"]] if "material" in primitive else {}
            meshes.append(SimpleNamespace(name=node.get("name", ""), material=material, part=part_of(material.get("name"), node.get("name")), points=to_blender(points),
                                          triangles=accessor(doc, binary, primitive["indices"]).astype(int).reshape(-1, 3),
                                          uv=accessor(doc, binary, found["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in found else None, primitive=primitive, shapes=names, turn=blend[:, :3, :3]))
    joints = {nodes[joint]["name"].split(":")[-1]: to_blender(world(joint)[:3, 3]) for joint in doc["skins"][0]["joints"]}
    return SimpleNamespace(doc=doc, binary=binary, meshes=meshes, joints=joints)


def marks(skin, eyes, floor=None, down=1.0):
    """The landmarks of a head, from the points of its skin and of its eyes (Blender's axes, the face to -y): the middle of each eye
    (`right` and `left` are the character's own, so right is -x), what is between them (`unit`, the distance everything on a face
    is counted in here), the tip of the nose, the chin, the crown of the skull (skin, not hair), how tall the head is and how many
    times it goes into the stature. `floor` is the lowest point of the whole character, shoes and all; else the skin's."""
    skin, eyes = np.asarray(skin, float), np.asarray(eyes, float)
    side = eyes[:, 0] < eyes[:, 0].mean()
    right, left = ((eyes[mine].max(axis=0) + eyes[mine].min(axis=0)) / 2 for mine in (side, ~side))
    middle, unit = (right + left) / 2, float(abs(left[0] - right[0]))
    below = (middle[2] - skin[:, 2]) / unit
    near = np.abs(skin[:, 0] - middle[0])
    # The nose: the furthest to the front on the middle line, from a little to some way below the eyes.
    found = skin[(near < 0.1 * unit) & (below > 0.25) & (below < 1.1)]
    nose = found[np.argmin(found[:, 1])]
    # The chin: the furthest down and to the front at once, so neither the lip nor the throat is taken for it.
    # (A plain man's chin lies up to two eye distances under his eyes: a nearer limit took the front of the chin for its foot, and every man got a longer one than he was told.)
    found = skin[(near < 0.008) & (below > 0.5) & (below < (1.75 if down == 1 else 2.3)) & (skin[:, 1] < middle[1] + (0.06 if down == 1 else -0.18 * unit))]
    # (`down`: how much more the height counts, for heads whose full lower lip stands ahead of a small chin; a soft throat behind it is then left out.)
    # It is looked for from the lips down, and ends where a throat lies under it: over a short neck a large bust is further down and to the front, and one woman had her chin on it.
    found = found[np.argsort(-found[:, 2], kind="stable")]
    worth = found[:, 1] + down * found[:, 2]
    best = np.flatnonzero(worth < np.concatenate([[np.inf], np.minimum.accumulate(worth)[:-1]]))
    line = skin[near < 0.008]
    for place, after in zip(found[best], found[best[1:]]):
        # (Below the mouth only: under a nose it goes back as well.)
        if middle[2] - place[2] > 0.9 * unit and place[2] - after[2] > 0.30 * unit:
            between = line[(line[:, 2] < place[2]) & (line[:, 2] > after[2])]
            front = [line[np.abs(line[:, 2] - up) < 0.08 * unit, 1].min() for up in between[:, 2]]
            if front and max(front) > place[1] + 0.25 * unit:
                chin = place
                break
    else:
        chin = found[best[-1]]
    crown = skin[np.argmax(skin[:, 2])]
    floor = float(skin[:, 2].min()) if floor is None else float(floor)
    head = float(crown[2] - chin[2])
    return SimpleNamespace(right=right, left=left, middle=middle, unit=unit, nose=nose, chin=chin, crown=crown, floor=floor, head=head, stature=float(crown[2] - floor),
                           heads=float((crown[2] - floor) / head))


def gathered(meshes, part, value="points"):
    found = [getattr(mesh, value) for mesh in meshes if mesh.part == part]
    return np.concatenate(found) if found else np.zeros((0, 3))


# The raster of the face, from the front: half a millimetre a pixel.
FACE_PX_M = 0.0005
FACE_WIDE_PX, FACE_TALL_PX = 520, 480


def face_raster(meshes, middle):
    """The face seen from the front: how far to the front the nearest surface is at each pixel, and what it is (0 nothing, 1 skin,
    2 eye). Rows from the bottom."""
    low_x, low_z = middle[0] - FACE_WIDE_PX * FACE_PX_M / 2, middle[2] - 0.16
    near, what = np.full((FACE_TALL_PX, FACE_WIDE_PX), -9.0), np.zeros((FACE_TALL_PX, FACE_WIDE_PX), int)
    for mesh in meshes:
        if mesh.part not in ("skin", "eye"):
            continue
        faces = mesh.points[mesh.triangles]
        up, ahead = faces[:, :, 2], -faces[:, :, 1]
        faces = faces[(up.max(axis=1) > low_z) & (up.min(axis=1) < low_z + FACE_TALL_PX * FACE_PX_M) & (ahead.max(axis=1) > -middle[1] - 0.05)
                      & (np.abs(faces[:, :, 0] - middle[0]).min(axis=1) < FACE_WIDE_PX * FACE_PX_M / 2)]
        for face in faces:
            u, v, deep = (face[:, 0] - low_x) / FACE_PX_M, (face[:, 2] - low_z) / FACE_PX_M, -face[:, 1]
            area = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
            if abs(area) < 1e-9:
                continue
            first, last = max(0, int(u.min())), min(FACE_WIDE_PX, int(u.max()) + 2)
            low, high = max(0, int(v.min())), min(FACE_TALL_PX, int(v.max()) + 2)
            if first >= last or low >= high:
                continue
            xs, ys = np.meshgrid(np.arange(first, last), np.arange(low, high))
            one = ((v[1] - v[2]) * (xs - u[2]) + (u[2] - u[1]) * (ys - v[2])) / area
            two = ((v[2] - v[0]) * (xs - u[2]) + (u[0] - u[2]) * (ys - v[2])) / area
            three = 1 - one - two
            depth = np.where((one >= -1e-6) & (two >= -1e-6) & (three >= -1e-6), one * deep[0] + two * deep[1] + three * deep[2], -9.0)
            region = near[low:high, first:last]
            over = depth > region
            region[over] = depth[over]
            what[low:high, first:last][over] = 1 if mesh.part == "skin" else 2
    return near, what, low_z


def proportions(body):
    """The proportions the two casts are compared by, of a character at rest (`character`). Names in Portuguese, as in
    docs/comparacao-cc of the comparison, so the numbers can be laid side by side."""
    skin, eyes = gathered(body.meshes, "skin"), gathered(body.meshes, "eye")
    every = np.concatenate([mesh.points for mesh in body.meshes])
    at = marks(skin, eyes, every[:, 2].min())
    near, what, low_z = face_raster(body.meshes, at.middle)
    seen = what == 2
    tall, wide, area = [], [], 0.0
    for half in (slice(0, FACE_WIDE_PX // 2), slice(FACE_WIDE_PX // 2, FACE_WIDE_PX)):
        mine = seen[:, half]
        area += mine.sum() * FACE_PX_M ** 2
        tall.append(mine.sum(axis=0).max() * FACE_PX_M)
        columns = np.flatnonzero(mine.any(axis=0))
        wide.append((columns.max() - columns.min() + 1) * FACE_PX_M if len(columns) else 0.0)

    def width(z):
        row = np.flatnonzero(what[int((z - low_z) / FACE_PX_M)] == 1)
        return (row.max() - row.min()) * FACE_PX_M if len(row) else np.nan

    def ahead(z):
        return near[int((z - low_z) / FACE_PX_M), FACE_WIDE_PX // 2 - 6:FACE_WIDE_PX // 2 + 6].max()

    eye_z, unit, face = at.middle[2], at.unit, at.middle[2] - at.chin[2]
    levels = np.arange(eye_z - 0.9 * unit, eye_z - 0.25 * unit, 0.001)
    profile = [ahead(z) for z in levels]
    tip = levels[int(np.argmax(profile))]
    beside = near[int((tip - low_z) / FACE_PX_M), [FACE_WIDE_PX // 2 - int(0.33 * unit / FACE_PX_M), FACE_WIDE_PX // 2 + int(0.33 * unit / FACE_PX_M)]].mean()
    span = lambda one, two: float(np.linalg.norm(body.joints[one] - body.joints[two])) if one in body.joints and two in body.joints else np.nan
    hair = gathered(body.meshes, "hair")
    return {"altura": at.stature, "cabecas": at.heads, "cabeca_mm": 1000 * at.head, "olho_abre_sobre_rosto": np.mean(tall) / face, "olho_largo_sobre_entre": np.mean(wide) / unit,
            "olho_forma": np.mean(tall) / max(np.mean(wide), 1e-9), "olho_area_pct": 100 * area / (face * width(eye_z - 0.6 * unit)), "entre_olhos_sobre_largura": unit / width(eye_z - 0.1 * unit),
            "queixo_sobre_largura": width(at.chin[2] + 0.18 * face) / width(eye_z - 0.35 * unit), "nariz_sai_sobre_entre": (max(profile) - beside) / unit,
            "nariz_altura_sobre_rosto": (eye_z - tip) / face, "ombro_sobre_cabeca": span("LeftArm", "RightArm") / at.head, "perna_sobre_altura": span("LeftUpLeg", "LeftFoot") / at.stature,
            "braco_sobre_altura": span("LeftArm", "LeftHand") / at.stature, "cabelo_acima_pele_mm": 1000 * (hair[:, 2].max() - at.crown[2]) if len(hair) else np.nan}


def moves(path):
    """How far the two moves go that a new face shape breaks first: `olho_piscando_pct`, how much of the eye is still seen with both
    blinks at full weight, of what is seen at rest, and `boca_aa_mm`, how tall the hole is that `viseme_aa` opens in the face on the middle line."""
    pair = read(path)
    rest = character(pair)
    at = marks(gathered(rest.meshes, "skin"), gathered(rest.meshes, "eye"))
    near, what, low_z = face_raster(rest.meshes, at.middle)
    shut = face_raster(character(pair, {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}).meshes, at.middle)[1]
    spoken = face_raster(character(pair, {"viseme_aa": 1.0}).meshes, at.middle)[0]
    low, high = (int((z - low_z) / FACE_PX_M) for z in (at.chin[2], at.nose[2]))
    before, now = (found[low:high, FACE_WIDE_PX // 2 - 4:FACE_WIDE_PX // 2 + 4].max(axis=1) for found in (near, spoken))
    # Where the lips stood there now is a hole: more than 8 mm deeper than the same place at rest.
    return {"olho_piscando_pct": 100 * float((shut == 2).sum()) / max(float((what == 2).sum()), 1.0), "boca_aa_mm": 1000 * FACE_PX_M * float((now < before - 0.008).sum())}


def places(*moves):
    """The points of a mesh that are one: a GLB splits a point wherever the map has a seam, so two points at the same place that go
    the same way in every shape are one point to any step that looks at neighbours. `moves` are the shapes (n x 3 each); what comes
    back is the number of the place of each point. The lips at rest touch too, but part when the jaw opens, so they stay apart."""
    rows = np.round(np.concatenate([np.asarray(move, float) for move in moves], axis=1) / SAME_M).astype(np.int64)
    # Rows are compared by two sums with whole random factors, which is a hundred times faster than sorting whole rows of 74 shapes.
    chance = np.random.default_rng(7)
    keys = np.stack([(rows * chance.integers(1, 2 ** 31, rows.shape[1])).sum(axis=1) for _ in range(2)], axis=1)
    return np.unique(keys, axis=0, return_inverse=True)[1].ravel()


def joined_edges(edges, place):
    """The edges of a mesh between its places (`places`), each once: over a seam of the map the skin goes on."""
    found = np.unique(np.sort(np.asarray(place)[np.asarray(edges, int).reshape(-1, 2)], axis=1), axis=0)
    return found[found[:, 0] != found[:, 1]]


def open_places(triangles, place):
    """Which places of a mesh lie on an open edge of it (bool, one per place), a seam of the map not being one."""
    corner = np.asarray(place)[np.asarray(triangles, int).reshape(-1, 3)]
    sides = np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), axis=1)
    found, seen = np.unique(sides[sides[:, 0] != sides[:, 1]], axis=0, return_counts=True)
    out = np.zeros(int(np.max(place)) + 1, bool)
    out[found[seen == 1].ravel()] = True
    return out


def by_place(values, place):
    """The mean of the values (n or n x k) of the points at each place."""
    values = np.asarray(values, float)
    count = np.bincount(place).astype(float)
    if values.ndim == 1:
        return np.bincount(place, weights=values) / count
    return np.stack([np.bincount(place, weights=values[:, axis]) / count for axis in range(values.shape[1])], axis=1)


def sided_normals(normals, place):
    """The normals (n x 3) of points joined at each place (`place`, the number of the place of each) with those of the points there that
    face the same way, and with no other. A thin thing worn is one sheet with faces on both sides, upper and under point at the same
    place: joined whole, the two normals cancel, and what is left of them lights the sheet in patches (the brim of Tiao's cap)."""
    normals, place = np.asarray(normals, float), np.asarray(place)
    order = np.argsort(place, kind="stable")
    place, normals = place[order], normals[order]
    total = normals.copy()
    for step in range(1, len(place)):
        one = np.flatnonzero(place[step:] == place[:-step])
        if not len(one):
            break
        one = one[(normals[one] * normals[one + step]).sum(axis=1) > 0]
        total[one] += normals[one + step]
        total[one + step] += normals[one]
    out = np.empty_like(total)
    out[order] = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    return out


def quaternion_times(one, many):
    """The turn `one` after each of `many` (n x 4), as (w, x, y, z)."""
    w, x, y, z = one
    a, b, c, d = np.asarray(many, float).T
    return np.stack([w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c, w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a], axis=1)


def faced(doc, times, face):
    """The channels for `add_clips` of a face that moves: `face` gives shape keys their weight at every time, by name; every other key stays as the person has it."""
    out = []
    for node in doc["nodes"]:
        mesh = doc["meshes"][node["mesh"]] if "mesh" in node else {}
        names = mesh.get("extras", {}).get("targetNames", [])
        if any(name in names for name in face):
            still = mesh.get("weights") or [0.0] * len(names)
            out.append((node["name"], "weights", times, np.stack([np.broadcast_to(face.get(name, own), len(times)) for name, own in zip(names, still)], axis=1), "LINEAR"))
    return out


# The clips that say what they say with the head or with both hands, and the word the game reads beside a clip for playing it whole: without it the game pulls the head back to who is spoken to and closes
# the arms. Each of them begins with the head at rest, for the game measures the nod from there.
WHOLE, WORD = ("parleYes", "parleNo", "parleClap", "parleThanks", "parleAngry"), "inteiro"


def whole(name):
    """What a clip of this name says beside its channels."""
    return {"extras": {WORD: True}} if name in WHOLE else {}


def add_clips(doc, binary, clips):
    """Writes the clips into a file that has none: `clips` gives, by name and in order, the channels as (bone, path, times in seconds,
    values n x 3 or n x 4 with x, y, z, w turns, "LINEAR" or "STEP"); a face that moves has the path "weights", all shape keys of the mesh at each time (`faced`). Times and values that are the same twice are written once,
    and each clip's lie in one stretch of the file. The clips of `WHOLE` are marked. Blender's own exporter takes 95 of its 100 seconds on this (58 clips of 71
    bones, 2026-12-22), and a loop that is judged by sight runs it hundreds of times."""
    nodes = {node.get("name"): index for index, node in enumerate(doc["nodes"])}
    doc["animations"] = []
    known = {}

    def stored(values, kind, bounds):
        values = np.ascontiguousarray(values, np.float32)
        key = (kind, values.tobytes())
        if key not in known:
            start = len(binary)
            binary.extend(values.tobytes())
            entry = {"bufferView": len(doc["bufferViews"]) - 1, "byteOffset": start - doc["bufferViews"][-1]["byteOffset"], "componentType": 5126, "count": len(values), "type": kind}
            if bounds:
                entry["min"], entry["max"] = [float(values.min())], [float(values.max())]
            doc["accessors"].append(entry)
            known[key] = len(doc["accessors"]) - 1
        return known[key]

    for name, channels in clips.items():
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": 0})
        clip = {"name": name, "channels": [], "samplers": [], **whole(name)}
        for bone, path, times, values, way in channels:
            clip["samplers"].append({"input": stored(times, "SCALAR", True), "interpolation": way, "output": stored(np.ravel(values), "SCALAR", False) if path == "weights" else stored(values, "VEC4" if path == "rotation" else "VEC3", False)})
            clip["channels"].append({"sampler": len(clip["samplers"]) - 1, "target": {"node": nodes[bone], "path": path}})
        length = len(binary) - doc["bufferViews"][-1]["byteOffset"]
        if length:
            doc["bufferViews"][-1]["byteLength"] = length
        else:
            doc["bufferViews"].pop()
        doc["animations"].append(clip)
    if not doc["animations"]:
        del doc["animations"]


def named_for_the_player(doc):
    """The nodes the player looks for by name, called what it calls them; what they are made of (the material) keeps its name."""
    for node in doc["nodes"]:
        if "mesh" in node and node.get("name") in PLAYER_NODES:
            node["name"] = PLAYER_NODES[node["name"]]
    return doc


def slimmer(doc, binary):
    """The bytes of the file with every move of a shape key written as the points that do move, where that is shorter: half of a character
    was normals that turn by less than the eye or the file can tell, written in full for every point of the body and every key."""
    moves = {index: kind for mesh in doc["meshes"] for primitive in mesh["primitives"] for target in primitive.get("targets", ()) for kind, index in target.items()}
    out, views, placed = bytearray(), [], {}

    def put(data, **more):
        out.extend(b"\0" * (-len(out) % 4))
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data), **more})
        out.extend(data)
        return len(views) - 1

    def kept(index):
        if index not in placed:
            layout = doc["bufferViews"][index]
            start = layout.get("byteOffset", 0)
            placed[index] = put(bytes(binary[start:start + layout["byteLength"]]), **{key: layout[key] for key in ("byteStride", "target") if key in layout})
        return placed[index]

    for index, entry in enumerate(doc["accessors"]):
        if index not in moves:
            for holder in (entry, *(entry["sparse"][part] for part in ("indices", "values") if "sparse" in entry)):
                if "bufferView" in holder:
                    holder["bufferView"] = kept(holder["bufferView"])
            continue
        values = accessor(doc, binary, index).astype(np.float32)
        values[np.linalg.norm(values, axis=1) < STILL[moves[index]]] = 0
        there = np.flatnonzero((values != 0).any(axis=1))
        for part in ("bufferView", "byteOffset", "sparse"):
            entry.pop(part, None)
        small = entry["count"] <= 65535
        if len(there) * (12 + (2 if small else 4)) >= 12 * entry["count"]:
            entry["bufferView"] = put(values.tobytes())
        elif len(there):
            entry["sparse"] = {"count": len(there), "indices": {"bufferView": put(there.astype(np.uint16 if small else np.uint32).tobytes()), "componentType": 5123 if small else 5125},
                               "values": {"bufferView": put(values[there].tobytes())}}
        # With neither the list is all zeros: so says the format.
        if moves[index] == "POSITION":
            entry["min"], entry["max"] = values.min(axis=0).tolist(), values.max(axis=0).tolist()
    for image in doc.get("images", ()):
        if "bufferView" in image:
            image["bufferView"] = kept(image["bufferView"])
    doc["bufferViews"] = views
    return out


def keyed_for_the_player(doc):
    """The key the player looks for on every mesh that has shape keys of its own: where it was not, one that moves nothing."""
    for mesh in doc["meshes"]:
        names = mesh.get("extras", {}).get("targetNames")
        if not names or PLAYER_KEY in names:
            continue
        for primitive in mesh["primitives"]:
            doc["accessors"].append({"componentType": 5126, "count": doc["accessors"][primitive["attributes"]["POSITION"]]["count"], "type": "VEC3", "min": [0.0] * 3, "max": [0.0] * 3})
            primitive["targets"].append({kind: len(doc["accessors"]) - 1 for kind in primitive["targets"][0]})
        names.append(PLAYER_KEY)
        if "weights" in mesh:
            mesh["weights"].append(0.0)
    return doc


def for_the_player(doc, binary):
    """The file as the player of the game wants it, from the one Blender wrote: its bytes; `doc` is changed in place."""
    named_for_the_player(doc)
    binary = slimmer(doc, binary)
    keyed_for_the_player(doc)
    return binary


def clip_table(doc, binary, clip):
    """The channels of a clip by (bone, path): times, values, way."""
    out = {}
    for channel in clip["channels"]:
        sampler = clip["samplers"][channel["sampler"]]
        out[doc["nodes"][channel["target"]["node"]]["name"], channel["target"]["path"]] = (accessor(doc, binary, sampler["input"])[:, 0], accessor(doc, binary, sampler["output"]), sampler.get("interpolation", "LINEAR"))
    return out


def skeleton(doc):
    """The joints of the first skin in order, each with its parent among them."""
    nodes, joints = doc["nodes"], doc["skins"][0]["joints"]
    parent = {child: index for index, node in enumerate(nodes) for child in node.get("children", ())}
    return [(nodes[joint]["name"], nodes[parent[joint]]["name"] if parent.get(joint) in joints else None) for joint in joints]


def shape_names(doc):
    """The shape keys of each mesh, by the name of its node."""
    return {node["name"]: doc["meshes"][node["mesh"]].get("extras", {}).get("targetNames", []) for node in doc["nodes"] if "mesh" in node}


def triangles_of(doc):
    count = {}
    for node in doc["nodes"]:
        if "mesh" in node:
            count[node["name"]] = sum(doc["accessors"][primitive["indices"]]["count"] // 3 for primitive in doc["meshes"][node["mesh"]]["primitives"])
    return count


def degrees_between(one, two):
    length = np.linalg.norm(one, axis=1) * np.linalg.norm(two, axis=1)
    return np.degrees(np.arccos(np.clip((one * two).sum(axis=1) / np.maximum(length, 1e-12), -1, 1)))


def turned_by(one, two):
    """The angle (degrees) between the turns of two lists (n x 4). From the gap between them, not from the arc cosine of their product:
    near no turn at all that one reads 0.05 degrees out of the rounding of the file."""
    one, two = (np.asarray(turns, float) / np.linalg.norm(np.asarray(turns, float), axis=1, keepdims=True) for turns in (one, two))
    gap = np.minimum(np.linalg.norm(one - two, axis=1), np.linalg.norm(one + two, axis=1))
    return np.degrees(4 * np.arcsin(np.clip(gap / 2, 0, 1)))


def moved(source, result):
    """For each mesh two characters (`character`) have with the same triangles, how far its corners went (mm): at rest, and in the shape
    key that went furthest against the rest; and how far its normals turned, as the angle 99 of 100 corners stay under. Two files
    number the points of a mesh their own way, but the corners of its triangles go in order; and each writes the points in the axes
    it likes, so they are compared where the bones set them down."""
    pieces = [{}, {}]
    for found, body in zip(pieces, (source, result)):
        for mesh in body.meshes:
            found.setdefault(mesh.name, []).append(mesh)

    def set_down(body, mesh, index):
        """A list of directions of a mesh, as its bones turn and size them, at each corner."""
        return np.einsum("vab,vb->va", mesh.turn, accessor(body.doc, body.binary, index).astype(float))[mesh.triangles.ravel()]

    out = {}
    for name in [name for name in pieces[0] if name in pieces[1]]:
        far, key, turned = 0.0, ("", 0.0), 0.0
        pairs = list(zip(pieces[0][name], pieces[1][name]))
        if any(len(one.triangles) != len(two.triangles) for one, two in pairs):
            out[name] = None
            continue
        for one, two in pairs:
            far = max(far, float(np.linalg.norm(one.points[one.triangles.ravel()] - two.points[two.triangles.ravel()], axis=1).max()))
            normals = [set_down(body, mesh, mesh.primitive["attributes"]["NORMAL"]) for body, mesh in ((source, one), (result, two))]
            turned = max(turned, float(np.percentile(degrees_between(*normals), 99)))
            for shape in [shape for shape in one.shapes if shape in two.shapes]:
                gap = np.subtract(*(set_down(body, mesh, mesh.primitive["targets"][mesh.shapes.index(shape)]["POSITION"]) for body, mesh in ((source, one), (result, two))))
                key = max(key, (shape, float(np.linalg.norm(gap, axis=1).max())), key=lambda item: item[1])
        out[name] = (1000 * far, key[0], 1000 * key[1], turned)
    return out


def lit_from_behind(body, mesh):
    """How much of a mesh of a character (a share of its area) the light takes for its back: a face looks one way and the normals of its
    corners the other, and whoever sees it sees it dark."""
    normals = to_blender(np.einsum("vab,vb->va", mesh.turn, accessor(body.doc, body.binary, mesh.primitive["attributes"]["NORMAL"]).astype(float)))
    a, b, c = (mesh.points[mesh.triangles[:, corner]] for corner in range(3))
    way = np.cross(b - a, c - a)
    size = np.linalg.norm(way, axis=1)
    return float(size[(normals[mesh.triangles].sum(axis=1) * way).sum(axis=1) < 0].sum() / max(size.sum(), 1e-12))


def seams(body, mesh):
    """How far apart (degrees) the normals of a mesh stand at each place that has more than one point, as where the map has a seam: the
    light draws such a place as a line."""
    normals = np.einsum("vab,vb->va", mesh.turn, accessor(body.doc, body.binary, mesh.primitive["attributes"]["NORMAL"]).astype(float))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    _, place, count = np.unique(np.round(mesh.points, 5), axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(place.ravel(), kind="stable")
    found = []
    for start, many in zip(np.cumsum(count)[count > 1] - count[count > 1], count[count > 1]):
        some = normals[order[start:start + many]]
        found.append(np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(some[:, None] - some[None], axis=2).max() / 2, 0, 1))))
    return np.array(found)


def check(source, result, exact=False):
    """Whether the character in `result` still is the one in `source` to the game that loads it: the same skeleton, shape keys and
    clips, one skin, metres, the face to the front. Returns (what is wrong, what there is to say). With `exact` the shape, the
    normals and the clips have to be the same too: what a chain with no step has to give back."""
    (one, first), (two, second) = read(source), read(result)
    # The source may be from before the player had names for its teeth.
    named_for_the_player(one)
    named_for_the_player(two)
    wrong, said = [], []
    if skeleton(one) != skeleton(two):
        gone = [name for name, _ in skeleton(one) if name not in dict(skeleton(two))]
        wrong.append(f"the skeleton is another: gone {gone or 'none'}, or its order or its parents changed")
    if len(two["skins"]) != 1 or any(node.get("skin") != 0 for node in two["nodes"] if "mesh" in node):
        wrong.append(f"{len(two['skins'])} skins, or a mesh with none: the game wants one skin for all")
    keys_one, keys_two = shape_names(one), shape_names(two)
    every_one, every_two = {key for keys in keys_one.values() for key in keys}, {key for keys in keys_two.values() for key in keys}
    if every_one - every_two:
        wrong.append(f"shape keys gone: {sorted(every_one - every_two)}")
    if every_two - every_one:
        said.append(f"new shape keys: {sorted(every_two - every_one)}")
    for name, keys in keys_one.items():
        gone = [key for key in keys if key not in keys_two.get(name, keys)]
        if gone:
            wrong.append(f"{name}: shape keys gone {gone}")
    clips = [{clip["name"]: clip for clip in doc.get("animations", [])} for doc in (one, two)]
    if list(clips[0]) != list(clips[1]):
        wrong.append(f"clips: {len(clips[0])} before, {len(clips[1])} now, gone {[name for name in clips[0] if name not in clips[1]][:5]}, or in another order")
    ends = [{name: max((doc["accessors"][sampler["input"]]["max"][0] for sampler in clip["samplers"]), default=0.0) for name, clip in found.items()} for doc, found in ((one, clips[0]), (two, clips[1]))]
    late = [name for name in ends[0] if name in ends[1] and abs(ends[0][name] - ends[1][name]) > 0.05]
    if late:
        wrong.append(f"clips with another length: {late[:5]}")
    for index, entry in enumerate(two["accessors"]):
        if entry["componentType"] == 5126 and not np.isfinite(accessor(two, second, index)).all():
            wrong.append(f"accessor {index} holds a number that is not one")
            break
    bodies = character((one, first)), character((two, second))
    at = [marks(gathered(body.meshes, "skin"), gathered(body.meshes, "eye"), min(mesh.points[:, 2].min() for mesh in body.meshes)) for body in bodies]
    if abs(at[1].stature - at[0].stature) > 0.15 * at[0].stature:
        wrong.append(f"the stature went from {at[0].stature:.2f} to {at[1].stature:.2f} m")
    # By the eyes and not by the nose: the tip of the nose is looked for to the front, and on a head turned about it is the nape.
    head = gathered(bodies[1].meshes, "skin")
    head = head[head[:, 2] > at[1].chin[2]]
    if at[1].middle[1] > (head[:, 1].min() + head[:, 1].max()) / 2:
        wrong.append("the face does not look to the front (-y in Blender, +z in the file)")
    behind = [{}, {}]
    for found, body in zip(behind, bodies):
        for mesh in body.meshes:
            found[mesh.name] = max(found.get(mesh.name, 0.0), lit_from_behind(body, mesh))
    for name, share in behind[1].items():
        if share > 0.02 + behind[0].get(name, 0.0):
            said.append(f"LIT FROM BEHIND: {100 * share:.0f} % of {name}, {100 * behind[0].get(name, 0.0):.0f} % in the source")
    apart = [np.concatenate([np.zeros(1), *(seams(body, mesh) for mesh in body.meshes if mesh.part == "skin")]) for body in bodies]
    if (apart[1] > SEAM_MOST).sum() > SEAM_PLACES:
        said.append(f"A SEAM SHOWS: the skin has two normals up to {apart[1].max():.0f} degrees apart at one place, {apart[0].max():.0f} in the source")
    for mesh in bodies[1].meshes:
        off = np.abs(accessor(two, second, mesh.primitive["attributes"]["WEIGHTS_0"]).astype(float).sum(axis=1) - 1) > 0.01
        if off.any():
            wrong.append(f"{mesh.name}: the weights of {off.sum()} points do not add up to one")
    # The export of the other cast calls its images so. Its licence keeps them out of a character generator.
    foreign = [image["name"] for image in two.get("images", []) if image.get("name", "").startswith("Std_")]
    if foreign:
        said.append(f"NOT OURS: the images {foreign}, that came with the source")
    many = [triangles_of(doc) for doc in (one, two)]
    total = [sum(count.values()) for count in many]
    size = [Path(path).stat().st_size / 1e6 for path in (source, result)]
    said.append(f"triangles {total[0]} -> {total[1]}, {size[0]:.1f} -> {size[1]:.1f} MB, {len(clips[1])} clips, {len(every_two)} shape keys, {len(skeleton(two))} bones, {at[0].stature:.3f} -> {at[1].stature:.3f} m")
    if total[1] > TRIANGLES_MOST * total[0]:
        said.append(f"HEAVY: {total[1] / total[0]:.2f} times the triangles of the source")
    if size[1] > SIZE_MOST * size[0]:
        said.append(f"HEAVY: {size[1] / size[0]:.2f} times the bytes of the source")
    for name in sorted(set(many[0]) | set(many[1])):
        if many[0].get(name) != many[1].get(name):
            said.append(f"{name}: {many[0].get(name, 'not there')} -> {many[1].get(name, 'gone')} triangles")
    for name, entry in moved(*bodies).items():
        if entry is None:
            continue
        far, key, key_far, turned = entry
        # Two points of `mouthClose` have normals the fork writes by hand; the rest of a chain with no step comes back as it was.
        if exact and (far > 0.01 or key_far > 0.01 or turned > 1.0):
            wrong.append(f"{name} did not come back as it was: {far:.3f} mm at rest, {key_far:.3f} mm in {key}, normals {turned:.1f} degrees")
        elif far > 0.01 or key_far > 0.01:
            said.append(f"{name}: moved up to {far:.1f} mm at rest, a shape key by up to {key_far:.1f} mm more ({key})")
    turn, slide = 0.0, 0.0
    for name in [name for name in clips[0] if name in clips[1]]:
        before, after = clip_table(one, first, clips[0][name]), clip_table(two, second, clips[1][name])
        for channel in before:
            if channel not in after:
                wrong.append(f"{name}: no {channel[1]} for {channel[0]}")
                continue
            (times, values, _), (_, others, _) = before[channel], after[channel]
            if len(values) != len(others):
                if exact:
                    wrong.append(f"{name}: {channel[0]} has {len(others)} keys of {channel[1]} where there were {len(values)}")
                continue
            if channel[1] == "rotation":
                turn = max(turn, float(turned_by(values, others).max()))
            elif channel[1] == "translation":
                slide = max(slide, float(np.linalg.norm(values.astype(float) - others, axis=1).max()))
    said.append(f"clips: a bone turns up to {turn:.2f} degrees away from the source, and stands up to {1000 * slide:.2f} mm (of the file) away")
    if exact and (turn > 0.2 or slide > 1e-4):
        wrong.append("the clips did not come back as they were")
    return wrong[:20], said


def report(source, result, exact=False):
    """Prints the check and gives back whether it holds."""
    wrong, said = check(source, result, exact)
    for line in said:
        print("  " + line)
    for line in wrong:
        print("  WRONG: " + line)
    print("CHECK", "ok" if not wrong else f"{len(wrong)} wrong", Path(result).name, flush=True)
    return not wrong


if __name__ == "__main__":
    sys.exit(0 if report(sys.argv[1], sys.argv[2], "--exact" in sys.argv) else 1)
