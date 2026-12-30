"""
    License information: data/licenses/makehuman_license.txt

    A garment, hair or an accessory from outside, as a GLB or an OBJ. One says what it is; it is brought to size and place on whoever stands there, laid off the skin where it
    cuts in, bound to the skin next to it, and the skin beneath is taken away. From then on it is a piece like all others and follows the sliders and the clips.

        thing = read("C:/downloads/shirt.glb")          # its parts, each with what it seems to be (`Part.kind`); Refused, with a sentence of SAID, if it can not be opened
        name = keep(thing, thing.of_kind("top"))        # a copy in a form of our own in the folder of the editor: the file itself is not needed any more
        person.set("brought.top", {"thing": name})      # {"thing", "size", "up", "forth", "turn", "tip", "loose", "colour"}: all but the first may be left out
        pieces = brought("top", person, figure)         # what `core/toon/workshop.py` shows and `core/toon/build.py` writes: `along` puts it behind the makers of the parts
        notes(person, figure)                           # what one has to know of it, in words of SAID: that it had to be widened, that skin comes through

    A file from outside is only read, by the few lines here: nothing in it is run, nothing it names is opened but the picture of an OBJ that lies beside it, and every size and
    every number is looked at before it is used.

    What tells how something is worn. A file with a skeleton says where its shoulders and knees are, so each part of a garment goes from the bones it was made for to ours
    (`Rig`). Without one the figure is put into the garment: with the arms at every height the size is looked for at which the cloth lies nearest around it (`into`), and
    where the joints are then is where the garment has its own. Things for the head are fitted to the skull, glasses to the eyes, a thing for the hand lies in the grip.
"""
import hashlib
import json
import math
import re
import struct
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# What is still opened: bytes of a file and of a picture, points and triangles in all, the side of a picture.
MOST_BYTES, MOST_PICTURE, MOST_POINTS, MOST_TRIANGLES, MOST_SIDE = 150_000_000, 40_000_000, 600_000, 600_000, 8192
# What a piece may have on a person of the game; one with more is thinned (`light.Thinner`), and its picture is made so large.
TRIANGLES, SIDE = 9000, 1024
# The slot in the document: the part of a figure it stands in, and what the mesh is called there (the game tells by it what it is).
SLOTS = {"top": ("top", "Outfit_Top"), "bottom": ("bottom", "Outfit_Bottom"), "shoes": ("shoes", "Footwear"), "hair": ("hair", "Hair_Brought"), "hat": ("worn", "Acc_Hat"),
         "glasses": ("worn", "Acc_Glasses"), "held": ("worn", "Acc_Held")}
# What one can say that something is. A dress is a top that takes the place of the bottom as well.
KINDS = {"top": ("Blusa ou casaco", "Top or jacket"), "bottom": ("Calça ou saia", "Trousers or skirt"), "dress": ("Vestido", "Dress"), "shoes": ("Calçado", "Shoes"),
         "hair": ("Cabelo", "Hair"), "hat": ("Chapéu", "Hat"), "glasses": ("Óculos", "Glasses"), "held": ("Para a mão", "For the hand")}
SLOT_OF = {**{slot: slot for slot in SLOTS}, "dress": "top"}
# Words in a name that tell what a part is; the first line that has one counts. "person" is somebody's body: not a thing one can wear.
NAMES = (("person", "body head skin eye eyes eyeleft eyeright teeth tongue lash lashes eyelash brow brows eyebrow eyebrows beard face corpo cabeca pele"),
         ("dress", "dress vestido fullbody jumpsuit macacao overall robe"), ("shoes", "footwear shoe shoes boot boots sneaker sneakers sandal sandals sapato sapatos tenis bota botas heels slipper"),
         ("glasses", "glasses eyewear goggles sunglasses oculos facewear spectacles"), ("hat", "headwear hat cap helmet beanie bone chapeu capacete gorro crown tiara"),
         ("bottom", "bottom pants trousers jeans shorts skirt leggings legwear calca saia bermuda pant short"),
         ("top", "top shirt tshirt tee jacket hoodie blouse sweater coat vest camisa camiseta blusa casaco jaqueta colete torso upper"),
         ("hair", "hair hairs cabelo ponytail bangs wig hairstyle"), ("held", "sword cup mug phone bottle bag hammer guitar ball book umbrella weapon tool prop garrafa copo celular livro bola"))
SAID = {
    "other_kind": ("Só abro arquivos GLB e OBJ.", "Only GLB and OBJ files can be opened."),
    "too_big": ("O arquivo é grande demais: {mb} MB, e o máximo é {most} MB.", "The file is too large: {mb} MB, and the most is {most} MB."),
    "too_many": ("A peça é detalhada demais: {count} triângulos, e o máximo é {most}.", "It has too much detail: {count} triangles, and the most is {most}."),
    "broken": ("O arquivo está incompleto ou estragado.", "The file is incomplete or damaged."),
    "packed": ("O arquivo vem compactado de um jeito que não abro ({how}). Exporte de novo sem compressão.", "The file is packed in a way that cannot be opened here ({how}). Export it again without compression."),
    "elsewhere": ("As partes deste arquivo estão em outros arquivos. Exporte tudo em um GLB só.", "The parts of this file lie in other files. Export it all as one GLB."),
    "empty": ("Não achei nenhum objeto 3D no arquivo.", "There is no 3D object in the file."),
    "gone": ("A cópia da peça não está mais neste computador. Traga o arquivo de novo.", "The copy of the piece is no longer on this computer. Bring in the file again."),
    "no_bare": ("Este modelo não guarda a pele debaixo da roupa, por isso não dá para vestir outra. Chapéu, óculos, cabelo e coisas para a mão funcionam.",
                "This model does not keep the skin under its clothes, so others cannot be put on. Hats, glasses, hair and things for the hand work."),
    "no_picture": ("Veio sem imagem de cor. Escolha uma cor.", "It came without a picture of its colours. Choose a colour."),
    "widened": ("Era mais justa que este corpo: abri até {cm} cm.", "It was tighter than this body: it was opened by up to {cm} cm."),
    "loose_fit": ("Não achei um encaixe bom sozinho. Ajuste o tamanho e a altura.", "No good fit was found. Adjust the size and the height."),
    "thinned": ("Tinha {before} triângulos; ficou com {after}, para o jogo.", "It had {before} triangles; {after} are left, for the game."),
    "comes_through": ("Em algumas poses a pele aparece por cima da peça. Aumente a folga.", "In some poses skin comes over it. Make it looser."),
    "stands_stiff": ("Acompanha a cabeça e o corpo, mas não balança.", "It goes with the head and the body, but does not swing."),
    "open_hand": ("Fica presa na mão. Os dedos não fecham em volta dela.", "It stays in the hand. The fingers do not close around it."),
}


class Refused(ValueError):
    """Something that is not opened: `why` is a word of SAID and what stands in it."""

    def __init__(self, word, **filled):
        super().__init__(SAID[word][1].format(**filled))
        self.why = word, filled


@dataclass(eq=False)
class Part:
    """One thing of a file with one material: metres or whatever it counts in, z up, the face to -y."""
    name: str
    points: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray = None
    image: np.ndarray = None
    relief: np.ndarray = None
    tint: tuple = (1.0, 1.0, 1.0, 1.0)
    rough: float = 0.85
    two_sided: bool = True
    seen_through: str = ""
    normals: np.ndarray = None                  # which way it looks at each point: two at one place are an edge
    bones: np.ndarray = None                    # n x 4 numbers in `Thing.joints`, and their shares
    weights: np.ndarray = None

    @property
    def kind(self):
        return kind_of(self.name)


@dataclass(eq=False)
class Thing:
    name: str
    parts: list
    joints: dict = field(default_factory=dict)     # {name of a joint: where it is}, of a file with a skeleton

    def of_kind(self, kind):
        """The parts that seem to be that; if none does, all that are not somebody's body."""
        found = [part for part in self.parts if part.kind == kind or kind == "dress" and part.kind == "top"]
        return found or [part for part in self.parts if part.kind != "person"] or self.parts

    @property
    def kind(self):
        """What the whole seems to be: of the parts that are no body the one that is told first; None if no name says it."""
        kinds = {part.kind for part in self.parts} | {kind_of(self.name)}
        return next((kind for kind in KINDS if kind in kinds), None)


def kind_of(name):
    """What something is by its name; None if that says nothing."""
    plain = unicodedata.normalize("NFKD", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)).encode("ascii", "ignore").decode().lower()
    words = {word.rstrip("0123456789") for word in re.split(r"[^a-z0-9]+", plain)}
    return next((kind for kind, known in NAMES if words & set(known.split())), None)


# ---- reading, with nothing taken on trust

def read(path):
    path = Path(path)
    how = {".glb": from_glb, ".obj": from_obj}.get(path.suffix.lower())
    if how is None:
        raise Refused("other_kind")
    try:
        bytes_ = path.stat().st_size
        if bytes_ > MOST_BYTES:
            raise Refused("too_big", mb=round(bytes_ / 1e6), most=round(MOST_BYTES / 1e6))
        thing = how(path)
    except Refused:
        raise
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, struct.error, RecursionError, OverflowError, MemoryError) as why:
        # Whatever is wrong in it: it is somebody else's file.
        raise Refused("broken") from why
    thing.parts = [part for part in thing.parts if len(part.triangles)]
    if not thing.parts:
        raise Refused("empty")
    count = sum(len(part.triangles) for part in thing.parts)
    if count > MOST_TRIANGLES or sum(len(part.points) for part in thing.parts) > MOST_POINTS:
        raise Refused("too_many", count=count, most=MOST_TRIANGLES)
    for part in thing.parts:
        checked(part)
    return thing


def checked(part):
    """Numbers that are none, or that point at nothing, are not handed on."""
    part.points = np.asarray(part.points, float).reshape(-1, 3)
    part.triangles = np.asarray(part.triangles, np.int64).reshape(-1, 3)
    if not np.isfinite(part.points).all() or np.abs(part.points).max(initial=0) > 1e7 or part.triangles.min(initial=0) < 0 or part.triangles.max(initial=-1) >= len(part.points):
        raise Refused("broken")
    flat = (part.triangles[:, 0] == part.triangles[:, 1]) | (part.triangles[:, 1] == part.triangles[:, 2]) | (part.triangles[:, 2] == part.triangles[:, 0])
    part.triangles = part.triangles[~flat]
    if part.uv is not None:
        part.uv = np.asarray(part.uv, float).reshape(-1, 2)
        if len(part.uv) != len(part.points) or not np.isfinite(part.uv).all():
            part.uv = None
    if part.normals is not None:
        part.normals = np.asarray(part.normals, float).reshape(-1, 3)
        if len(part.normals) != len(part.points) or not np.isfinite(part.normals).all():
            part.normals = None
    if part.bones is not None and (part.weights is None or len(part.bones) != len(part.points) or len(part.weights) != len(part.points) or not np.isfinite(part.weights).all()):
        part.bones = part.weights = None
    part.tint = tuple(float(np.clip(one, 0, 1)) for one in (*part.tint, 1.0, 1.0, 1.0, 1.0)[:4])
    part.rough = float(np.clip(part.rough, 0, 1))


NUMBERS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# What a file may ask for: the rest changes only the look, and is left out.
KNOWN = ("KHR_mesh_quantization", "KHR_texture_transform", "EXT_texture_webp", "KHR_materials_unlit", "KHR_materials_specular", "KHR_materials_ior", "KHR_materials_pbrSpecularGlossiness",
         "KHR_materials_clearcoat", "KHR_materials_sheen", "KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_emissive_strength", "KHR_lights_punctual")


class Glb:
    """The JSON and the numbers of a GLB, with every place looked at before anything is read there."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        magic, version, length = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF" or version != 2 or length > len(data):
            raise Refused("broken")
        at, self.doc, self.binary = 12, None, b""
        while at + 8 <= length:
            size, kind = struct.unpack_from("<I4s", data, at)
            if at + 8 + size > length:
                raise Refused("broken")
            if kind == b"JSON" and self.doc is None:
                self.doc = json.loads(data[at + 8:at + 8 + size].decode("utf-8"))
            elif kind == b"BIN\0" and not self.binary:
                self.binary = data[at + 8:at + 8 + size]
            at += 8 + size
        if not isinstance(self.doc, dict):
            raise Refused("broken")
        packed = [name for name in self.doc.get("extensionsRequired", ()) if name not in KNOWN]
        if packed:
            raise Refused("packed", how=re.sub(r"[^A-Za-z0-9_]", "", str(packed[0]))[:40])
        if any("uri" in one for one in self.doc.get("buffers", ())):
            raise Refused("elsewhere")

    def of(self, word, number):
        found = self.doc.get(word, [])
        if not isinstance(number, int) or not 0 <= number < len(found):
            raise Refused("broken")
        return found[number]

    def bytes_of(self, number):
        view = self.of("bufferViews", number)
        start, size = int(view.get("byteOffset", 0)), int(view["byteLength"])
        if view.get("buffer", 0) != 0 or start < 0 or size < 0 or start + size > len(self.binary):
            raise Refused("broken")
        return start, size, int(view.get("byteStride", 0))

    def numbers(self, number):
        """An accessor as n x width numbers; whole ones that stand for shares come as shares."""
        told = self.of("accessors", number)
        kind, width, count = np.dtype(NUMBERS[told["componentType"]]), WIDTHS[told["type"]], int(told["count"])
        if not 0 <= count <= 3 * MOST_TRIANGLES:
            raise Refused("too_many", count=count // 3, most=MOST_TRIANGLES)
        if "sparse" in told:
            raise Refused("packed", how="sparse")
        if "bufferView" not in told:
            return np.zeros((count, width), np.float32)
        start, size, stride = self.bytes_of(told["bufferView"])
        stride, first = stride or kind.itemsize * width, int(told.get("byteOffset", 0))
        if first < 0 or stride < kind.itemsize * width or count and first + stride * (count - 1) + kind.itemsize * width > size:
            raise Refused("broken")
        out = np.ndarray((count, width), kind, self.binary, start + first, (stride, kind.itemsize)).copy()
        if told.get("normalized") and kind.kind in "iu":
            out = np.maximum(out / np.float32(np.iinfo(kind).max), -1.0)
        return out

    def picture(self, told):
        """The picture of a texture a material names, None if it can not be read."""
        if not isinstance(told, dict):
            return None
        texture = self.of("textures", told.get("index"))
        source = texture.get("source", texture.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        if source is None:
            return None
        image = self.of("images", source)
        if "bufferView" not in image:
            return None
        start, size, _ = self.bytes_of(image["bufferView"])
        return picture_of(self.binary[start:start + size])

    def worlds(self):
        """The matrix of each node in the world."""
        nodes = self.doc.get("nodes", [])
        above, out = {}, [None] * len(nodes)
        for number, node in enumerate(nodes):
            for child in node.get("children", ()):
                self.of("nodes", child)
                if child in above or child == number:
                    raise Refused("broken")
                above[child] = number
        for number in range(len(nodes)):
            way = [number]
            while out[way[-1]] is None and way[-1] in above:
                way.append(above[way[-1]])
                if len(way) > len(nodes):
                    raise Refused("broken")
            for one in reversed(way):
                if out[one] is None:
                    out[one] = (out[above[one]] if one in above else np.eye(4)) @ local(nodes[one])
        return out


def local(node):
    """The matrix a node says, as it stands in a glTF."""
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = np.array(node.get("rotation", (0, 0, 0, 1)), float) / max(math.sqrt(sum(one * one for one in node.get("rotation", (0, 0, 0, 1)))), 1e-9)
    out = np.eye(4)
    out[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get("scale", (1, 1, 1)), float)
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out


def size_of(data):
    """(width, height) of a PNG, a JPEG or a WebP, read off its first bytes: before anything is unpacked. None if it is none of these."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        if data[12:16] == b"VP8X":
            return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
        if data[12:16] == b"VP8L":
            told = int.from_bytes(data[21:25], "little")
            return 1 + (told & 0x3FFF), 1 + (told >> 14 & 0x3FFF)
        return int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(data[28:30], "little") & 0x3FFF
    at = 2
    while data[:2] == b"\xff\xd8" and at + 9 < len(data) and data[at] == 0xFF:
        if data[at + 1] in (0xC0, 0xC1, 0xC2, 0xC3):
            high, wide = struct.unpack(">HH", data[at + 5:at + 9])
            return wide, high
        at += 2 + int.from_bytes(data[at + 2:at + 4], "big") if data[at + 1] != 0xFF else 1
    return None


def picture_of(data):
    """The pixels, red first, no larger than SIDE; None for what is no picture, or too large a one."""
    import cv2
    size = size_of(data) if len(data) <= MOST_PICTURE else None
    if size is None or not 0 < max(size) <= MOST_SIDE:
        return None
    found = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if found is None:
        return None
    if found.dtype != np.uint8:
        found = (found / 257).astype(np.uint8)
    if found.ndim == 2:
        found = cv2.cvtColor(found, cv2.COLOR_GRAY2BGR)
    if max(found.shape[:2]) > SIDE:
        share = SIDE / max(found.shape[:2])
        found = cv2.resize(found, (max(round(found.shape[1] * share), 1), max(round(found.shape[0] * share), 1)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(found, cv2.COLOR_BGRA2RGBA if found.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def to_blender(points):
    """From y up and the face to +z to z up and the face to -y."""
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def plain_joint(name):
    """"mixamorig:LeftArm" and "LeftArm_012" are the same joint. Where its words end stays to be seen: the L of "Bip01_L_Hand" is a side (`joint_of`)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", re.sub(r"_\d+$", "", str(name).split(":")[-1])).strip("_")


def from_glb(path):
    file = Glb(path)
    doc, worlds, parts, joints, numbers = file.doc, file.worlds(), [], {}, {}
    pictures = {}

    def picture(told):
        index = told.get("index") if isinstance(told, dict) else None
        if index not in pictures:
            pictures[index] = file.picture(told)
        return pictures[index]

    for number, node in enumerate(doc.get("nodes", [])):
        if "mesh" not in node:
            continue
        mesh, skin = file.of("meshes", node["mesh"]), file.of("skins", node["skin"]) if "skin" in node else None
        moves = None
        if skin:
            binds = file.numbers(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float) if "inverseBindMatrices" in skin else np.repeat(np.eye(4)[None], len(skin["joints"]), axis=0)
            if len(binds) < len(skin["joints"]):
                raise Refused("broken")
            file.of("nodes", max(skin["joints"], default=0))
            moves = np.array([worlds[joint] @ bind for joint, bind in zip(skin["joints"], binds)])
            for joint in skin["joints"]:
                name = plain_joint(file.of("nodes", joint).get("name", joint))
                numbers.setdefault(name, len(numbers))
                joints[name] = to_blender(worlds[joint][None, :3, 3])[0]
        for stroke in mesh["primitives"]:
            if stroke.get("mode", 4) != 4 or "POSITION" not in stroke["attributes"]:
                continue
            found = stroke["attributes"]
            points = file.numbers(found["POSITION"])[:, :3].astype(float)
            corners = file.numbers(stroke["indices"]).ravel() if "indices" in stroke else np.arange(len(points))
            corners = corners[:len(corners) // 3 * 3].astype(np.int64).reshape(-1, 3)
            bones = weights = None
            normals = file.numbers(found["NORMAL"])[:, :3].astype(float) if "NORMAL" in found else None
            if moves is not None and "JOINTS_0" in found and "WEIGHTS_0" in found:
                of, weights = file.numbers(found["JOINTS_0"]).astype(int), file.numbers(found["WEIGHTS_0"]).astype(float)
                if of.max(initial=0) >= len(moves) or len(of) != len(points) or len(weights) != len(points):
                    raise Refused("broken")
                weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
                blend = np.einsum("vk,vkab->vab", weights, moves[of])
                points = np.einsum("vab,vb->va", blend[:, :3, :3], points) + blend[:, :3, 3]
                normals = np.einsum("vab,vb->va", blend[:, :3, :3], normals) if normals is not None and len(normals) == len(blend) else None
                bones = np.array([numbers[plain_joint(file.of("nodes", joint).get("name", joint))] for joint in skin["joints"]])[of]
                mirrored = False
            else:
                matrix = worlds[number]
                points, mirrored = points @ matrix[:3, :3].T + matrix[:3, 3], np.linalg.det(matrix[:3, :3]) < 0
                normals = None if normals is None else normals @ matrix[:3, :3].T
            material = file.of("materials", stroke["material"]) if "material" in stroke else {}
            paint = material.get("pbrMetallicRoughness", {})
            uv = file.numbers(found["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in found else None
            tint = paint.get("baseColorFactor", (1, 1, 1, 1) if material else (0.6, 0.6, 0.6, 1))
            parts.append(Part(name=" ".join(str(one) for one in (node.get("name") or mesh.get("name") or f"part {number}", material.get("name")) if one)[:80], points=to_blender(points),
                              triangles=corners[:, ::-1] if mirrored else corners, uv=uv, normals=None if normals is None else to_blender(normals), image=picture(paint.get("baseColorTexture")) if uv is not None else None,
                              relief=picture(material.get("normalTexture")) if uv is not None else None, tint=tuple(tint), rough=paint.get("roughnessFactor", 1.0),
                              two_sided=bool(material.get("doubleSided")), seen_through={"MASK": "MASK", "BLEND": "BLEND"}.get(material.get("alphaMode"), ""), bones=bones, weights=weights))
    order = sorted(numbers, key=numbers.get)
    return Thing(path.stem, parts, {name: joints[name] for name in order})


def from_obj(path):
    """An OBJ: y up, as most programs write it (`turned_right` finds out if it was not). One part for each material of each object."""
    places, maps, ways, parts, name, paint = [], [], [], {}, "", ""
    beside, library = path.parent, {}
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.startswith("v "):
                places.append(line.split()[1:4])
            elif line.startswith("vt "):
                maps.append(line.split()[1:3])
            elif line.startswith("vn "):
                ways.append(line.split()[1:4])
            elif line.startswith("f "):
                corners = parts.setdefault((name, paint), ([], [], []))
                found = []
                for corner in line.split()[1:]:
                    numbers = [int(one) if one else 0 for one in (corner.split("/") + ["", ""])[:3]]
                    # A number below nothing counts back from the last one read so far.
                    found.append([one - 1 if one > 0 else len(read_) + one if one else -1 for one, read_ in zip(numbers, (places, maps, ways))])
                for second, third in zip(found[1:], found[2:]):
                    for row, one in enumerate(corners):
                        one.extend((found[0][row], second[row], third[row]))
                if len(corners[0]) > 3 * MOST_TRIANGLES or len(places) > MOST_POINTS:
                    raise Refused("too_many", count=len(corners[0]) // 3, most=MOST_TRIANGLES)
            elif line.startswith(("o ", "g ")):
                name = line[2:].strip()[:60]
            elif line.startswith("usemtl "):
                paint = line[7:].strip()[:60]
            elif line.startswith("mtllib "):
                library.update(materials(beside_it(beside, line[7:])))
    if not places:
        raise Refused("empty")
    rows = lambda told, width: np.array([(*one, *[0] * width)[:width] for one in told] or [[0] * width], float)
    points, map_, ways, out = rows(places, 3), rows(maps, 2), rows(ways, 3), []
    if len(parts) > 40:
        # One object for every button: they are one thing all the same.
        joined = {}
        for (_, of), numbers in parts.items():
            into_one = joined.setdefault(("", of), ([], [], []))
            for one, more in zip(into_one, numbers):
                one.extend(more)
        parts = joined
    for (name, of), numbers in parts.items():
        corners = np.array(numbers, np.int64).T
        if corners[:, 0].min() < 0 or (corners.max(axis=0) >= (len(points), len(map_), len(ways))).any():
            raise Refused("broken")
        both, number = np.unique(corners, axis=0, return_inverse=True)
        told = library.get(of, SimpleNamespace(tint=(0.6, 0.6, 0.6, 1.0), image=None, through=""))
        uv = map_[both[:, 1]] * (1, -1) + (0, 1) if maps and (both[:, 1] >= 0).all() else None
        # Without a file of its materials nobody knows whether the inside is meant to be seen.
        out.append(Part(name=" ".join(word for word in (name or path.stem, of) if word), points=to_blender(points[both[:, 0]]), triangles=number.ravel().reshape(-1, 3), uv=uv,
                        normals=to_blender(ways[both[:, 2]]) if (both[:, 2] >= 0).all() else None,
                        image=told.image if uv is not None else None, tint=told.tint, seen_through=told.through))
    return Thing(path.stem, out)


def beside_it(folder, told):
    """A file that an OBJ names, only if it lies in the same folder: nothing else is opened, whatever stands there."""
    found = folder / re.split(r"[\\/]", told.strip())[-1]
    return found if found.is_file() and found.resolve().parent == folder.resolve() else None


def materials(path):
    """{name: tint, picture} of the file of materials beside an OBJ."""
    found, now = {}, None
    if path is None or path.suffix.lower() != ".mtl" or path.stat().st_size > 5_000_000:
        return found
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "newmtl":
            now = found[" ".join(words[1:])[:60]] = SimpleNamespace(tint=(1.0, 1.0, 1.0, 1.0), image=None, through="")
        elif now is not None and words[0] == "Kd" and len(words) >= 4:
            now.tint = (*(((float(one) + 0.055) / 1.055) ** 2.4 if float(one) > 0.04045 else float(one) / 12.92 for one in words[1:4]), 1.0)
        elif now is not None and words[0] == "map_Kd":
            picture = beside_it(path.parent, line.split(None, 1)[1])
            if picture is None or picture.stat().st_size > MOST_PICTURE:
                continue
            now.image = picture_of(picture.read_bytes())
            if now.image is not None:
                now.tint = (1.0, 1.0, 1.0, 1.0)
                now.through = "MASK" if now.image.shape[2] == 4 and (now.image[:, :, 3] < 128).mean() > 0.01 else ""
    return found


# ---- the copy that is kept

def folder():
    from core.toon import places
    return places.HOME / "trazidos"


ARRAYS = {"points": np.float32, "triangles": np.int32, "uv": np.float32, "image": np.uint8, "relief": np.uint8, "normals": np.float32, "bones": np.int32, "weights": np.float32}


def keep(thing, parts=None):
    """Writes the parts one wants down in a form of our own, and gives back the name it is known by in a document: that of the file with a mark of what is in it."""
    parts = list(parts if parts is not None else thing.parts)
    data, told = {}, []
    for number, part in enumerate(parts):
        for word in ARRAYS:
            value = getattr(part, word)
            if value is not None:
                data[f"{word}{number}"] = value.astype(ARRAYS[word])
        told.append({"name": part.name, "tint": list(part.tint), "rough": part.rough, "two_sided": part.two_sided, "seen_through": part.seen_through})
    mark = hashlib.md5()
    for word in sorted(data):
        mark.update(word.encode() + np.ascontiguousarray(data[word]).tobytes())
    mark.update(json.dumps(told, sort_keys=True).encode())
    plain = re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFKD", thing.name).encode("ascii", "ignore").decode().lower()).strip("-")[:30] or "peca"
    name = f"{plain}-{mark.hexdigest()[:10]}"
    data["told"] = np.array(json.dumps({"name": thing.name, "parts": told, "joints": {joint: [float(one) for one in place] for joint, place in thing.joints.items()}}))
    folder().mkdir(parents=True, exist_ok=True)
    half = folder() / f"{name}.part.npz"
    np.savez_compressed(half, **data)
    half.replace(folder() / f"{name}.npz")
    return name


def kept(name):
    """The thing of that name again."""
    path = folder() / f"{name}.npz"
    if not re.fullmatch(r"[a-z0-9-]{1,60}", str(name)) or not path.is_file():
        raise Refused("gone")
    with np.load(path, allow_pickle=False) as data:
        told = json.loads(str(data["told"]))
        parts = [Part(**one, **{word: data[f"{word}{number}"] for word in ARRAYS if f"{word}{number}" in data})
                 for number, one in enumerate(told["parts"])]
    for part in parts:
        checked(part)
    return Thing(told["name"], parts, {joint: np.array(place, float) for joint, place in told["joints"].items()})


# ---- bones: where a garment was made for, and where it goes

SIDES = ("Left", "Right")
# The stretches of a body, by the joints they begin and end with.
STRETCHES = {"torso": ("Hips", "Neck"), "head": ("Head", "HeadTop"), **{f"{side}{one}": (f"{side}{one}", f"{side}{two}") for side in SIDES for one, two in
             (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "Fingers"), ("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "Toe"))}}
NAMES_OF = tuple(STRETCHES)
# Which of them lie next to each other: cloth of the one is laid off the skin of the other as well.
LIMB = {name: "torso" if name in ("torso", "head") else name.replace("Fore", "").replace("Up", "").replace("Hand", "Arm").replace("Foot", "Leg") for name in NAMES_OF}
WORDS_OF_JOINTS = (("Fingers", r"middle(1|01|proximal)|fingers"), ("other", r"thumb|index|middle|ring|pinky|little|twist|roll|helper|ik|pole|eye|jaw|breast|end$"), ("Toe", r"toe|ball"), ("Foot", r"foot|ankle"),
                   ("ForeArm", r"forearm|lowerarm|lowarm|elbow"), ("Hand", r"hand|wrist"), ("Shoulder", r"clavicle|collar|shoulder"), ("UpLeg", r"upleg|upperleg|thigh|upleg"), ("Arm", r"upperarm|uparm|arm"),
                   ("Leg", r"calf|shin|lowerleg|lowleg|knee|leg"), ("HeadTop", r"headtop"), ("Head", r"head"), ("Neck", r"neck"), ("Hips", r"hips?$|pelvis|root"), ("Spine", r"spine|chest|torso|waist|abdomen"))


def joint_of(name):
    """What a joint is in the words above ("LeftForeArm"), whichever program named it: mixamorig:LeftForeArm, forearm.L, lowerarm_l, J_Bip_L_LowerArm, CC_Base_L_Forearm."""
    plain = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name).split(":")[-1])
    words = [word for word in re.split(r"[^A-Za-z0-9]+", plain.lower()) if word]
    side = "Left" if any(word in ("left", "l") for word in words) else "Right" if any(word in ("right", "r") for word in words) else ""
    joined = "".join(word for word in words if word not in ("left", "right", "l", "r", "def", "bip", "bip01", "j", "cc", "base"))
    if joined.startswith("headtop"):
        return "HeadTop"
    kind = next((kind for kind, form in WORDS_OF_JOINTS if re.search(form, joined)), "other")
    if kind in ("Head", "HeadTop", "Neck", "Hips", "Spine"):
        return kind
    return f"{side}{kind}" if side and kind != "other" else "other"


def stretch_of(joint):
    """The stretch of the body that a joint of that word moves."""
    if joint in STRETCHES:
        return joint
    if joint in ("Head", "HeadTop", "Neck"):
        return "head" if joint != "Neck" else "torso"
    side = next((side for side in SIDES if joint.startswith(side)), None)
    return {"Fingers": f"{side}Hand", "Toe": f"{side}Foot"}.get(joint[len(side):], "torso") if side else "torso"


def body_of(figure):
    """What is asked of a figure to dress it: its bare skin, how it lies on the stretches of the body, and where its joints are, in the words above."""
    skin = figure.bare or figure.own["skin"][0]
    names = figure.bones.names
    known = {}
    for name in names:
        known.setdefault(joint_of(name), np.asarray(figure.joints[name], float))
    known["Hips"] = (known["LeftUpLeg"] + known["RightUpLeg"]) / 2
    # A finger is no joint of the hand, but the ones of a turned wrist hang on the hand as the hand itself does.
    of = []
    for name in names:
        side = next((side for side in SIDES if name.startswith(side)), "")
        rest = name[len(side):]
        of.append(f"{side}Hand" if side and rest.startswith(("Hand", "Wrist")) else f"{side}ForeArm" if rest.startswith("Elbow") else f"{side}Arm" if rest.startswith("ShoulderHelper") else
                  f"{side}Foot" if side and rest.startswith("Toe") else stretch_of(joint_of(name)))
    table = np.zeros((len(names), len(NAMES_OF)))
    table[np.arange(len(names)), [NAMES_OF.index(one) for one in of]] = 1
    points = np.asarray(skin.points, float)
    shares = np.einsum("nk,nks->ns", np.asarray(skin.weights, float), table[np.asarray(skin.bones)])
    from core.toon.figure import Surface, length_one, places_of
    normals = length_one(Surface(np.asarray(skin.triangles), places_of(points)).facing(points))
    return SimpleNamespace(points=points, triangles=np.asarray(skin.triangles), normals=normals, shares=shares, joints=known, limb=np.array([LIMB[NAMES_OF[one]] for one in shares.argmax(axis=1)]), bare=figure.bare is not None)


def turn_between(one, two):
    """The least turn that takes the one way to the other."""
    one, two = one / max(np.linalg.norm(one), 1e-12), two / max(np.linalg.norm(two), 1e-12)
    axis, along = np.cross(one, two), float(one @ two)
    if along < -0.999999:
        side = np.cross(one, (1, 0, 0) if abs(one[0]) < 0.9 else (0, 1, 0))
        side /= np.linalg.norm(side)
        return 2 * np.outer(side, side) - np.eye(3)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + along)


class Rig:
    """Takes points from a body with its joints `there` to one with its joints `here` (both {word: place}), each stretch from where it lay to where it lies: turned as little as
    can be, as much longer as the bone is, and as much wider as the shoulders are."""

    def __init__(self, there, here, girth=1.0):
        self.ways = {}
        wide = lambda joints, one: abs(joints[f"Left{one}"][0] - joints[f"Right{one}"][0]) if f"Left{one}" in joints and f"Right{one}" in joints else None
        ratio = [wide(here, one) / max(wide(there, one), 1e-9) for one in ("Arm", "UpLeg") if wide(there, one) and wide(here, one)]
        high = lambda joints: (joints["LeftArm"][2] + joints["RightArm"][2]) / 2 - joints["Hips"][2]
        full = {"LeftArm", "RightArm", "Hips"} <= set(there)
        self.tall = high(here) / max(high(there), 1e-9) if full else ratio[0] if ratio else 1.0
        self.wide = float(np.mean(ratio)) if ratio else self.tall
        low, up = (there["Hips"], here["Hips"]) if "Hips" in there else (np.zeros(3), np.zeros(3))
        shoulders = lambda joints: (joints["LeftArm"] + joints["RightArm"]) / 2
        for name, (first, last) in STRETCHES.items():
            if name == "torso":
                # Straight up from the hips, as wide as hips and shoulders are, and leaning as the shoulders do.
                size = np.diag([self.wide, self.wide, self.tall])
                lean = np.zeros((3, 3))
                if full:
                    left = shoulders(here) - up - size @ (shoulders(there) - low)
                    lean[:, 2] = left / max(shoulders(there)[2] - low[2], 1e-9)
                self.ways[name] = size + lean, up - (size + lean) @ low
                continue
            if name == "head":
                start = "Head" if "Head" in there and "Head" in here else None
                self.ways[name] = self.ways["torso"] if start is None else (self.wide * np.eye(3), here[start] - self.wide * there[start])
                continue
            if first not in there or first not in here:
                self.ways[name] = self.ways["torso"]
                continue
            if last in there and last in here:
                one, two = there[last] - there[first], here[last] - here[first]
                turn, longer = turn_between(one, two), np.linalg.norm(two) / max(np.linalg.norm(one), 1e-9)
                along = one / max(np.linalg.norm(one), 1e-9)
            else:
                # The end of an arm of which the file has no hand: as the stretch before it.
                before = next((other for other, (_, end) in STRETCHES.items() if end == first), "torso")
                matrix = self.ways[before][0]
                self.ways[name] = matrix, here[first] - matrix @ there[first]
                continue
            across = self.wide * girth
            size = across * np.eye(3) + (longer - across) * np.outer(along, along)
            self.ways[name] = turn @ size, here[first] - turn @ size @ there[first]
        self.matrices = np.array([self.ways[name][0] for name in NAMES_OF])
        self.slides = np.array([self.ways[name][1] for name in NAMES_OF])

    def moved(self, points, shares):
        return np.einsum("ns,sab,nb->na", shares, self.matrices, points) + shares @ self.slides


def straight_joints(body, arms, legs):
    """The joints of that body with its arms held out straight, `arms` degrees below the horizontal, and its legs `legs` degrees apart from the vertical: as garments are made."""
    out = dict(body.joints)
    for side, sign in (("Left", 1), ("Right", -1)):
        for chain, way in ((("Arm", "ForeArm", "Hand", "Fingers"), (sign * math.cos(math.radians(arms)), 0, -math.sin(math.radians(arms)))),
                           (("UpLeg", "Leg", "Foot"), (sign * math.sin(math.radians(legs)), 0, -math.cos(math.radians(legs))))):
            for one, two in zip(chain, chain[1:]):
                if f"{side}{two}" in body.joints:
                    out[f"{side}{two}"] = out[f"{side}{one}"] + np.linalg.norm(body.joints[f"{side}{two}"] - body.joints[f"{side}{one}"]) * np.array(way)
        if f"{side}Toe" in body.joints:
            out[f"{side}Toe"] = out[f"{side}Foot"] + body.joints[f"{side}Toe"] - body.joints[f"{side}Foot"]
    return out


def sampled(points, triangles, count, seed=5):
    """So many places spread evenly over a surface."""
    a, b, c = points[triangles].transpose(1, 0, 2)
    size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    dice = np.random.default_rng(seed)
    chosen = np.searchsorted(np.cumsum(size) / max(size.sum(), 1e-18), dice.random(count)).clip(0, len(triangles) - 1)
    u, v = dice.random((2, count, 1))
    over = u + v > 1
    u, v = np.where(over, 1 - u, u), np.where(over, 1 - v, v)
    return a[chosen] + u * (b - a)[chosen] + v * (c - a)[chosen]


# ---- a garment without a skeleton: the figure is put into it

# For each kind: which part of the trunk it lies on for sure, as shares of the way from the hips (0) to the shoulders (1), how tall it may be as such shares, and which limbs count.
LIES_ON = {"top": ((0.5, 1.02), (0.75, 1.9), "arms"), "dress": ((0.05, 1.0), (1.6, 3.4), "arms"), "bottom": ((-0.22, 0.22), (0.5, 2.9), "legs")}


def into(points, triangles, kind, body):
    """Where the joints of the body are in a garment as it comes: ({word: place}, how well it fits, in metres on average). Looked for with the arms at every height."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    (low, high), (least, most), limbs = LIES_ON[kind]
    hips = body.joints["Hips"]
    shoulder = (body.joints["LeftArm"] + body.joints["RightArm"]) / 2
    trunk = shoulder[2] - hips[2]
    cloth, dense = sampled(points, triangles, 500), cKDTree(sampled(points, triangles, 4000, 6))
    middle = (np.percentile(cloth, 1, axis=0) + np.percentile(cloth, 99, axis=0)) / 2
    middle[0] = (points[:, 0].min() + points[:, 0].max()) / 2
    tall = max(np.ptp(points[:, 2]), 1e-9)
    dice = np.random.default_rng(3)
    some = dice.permutation(np.flatnonzero(body.limb != "head"))[:3500]
    share = (body.points[:, 2] - hips[2]) / trunk
    lies = np.flatnonzero((share > low) & (share < high) & (np.abs(body.points[:, 0]) < abs(body.joints["LeftArm"][0]) + 0.01) & np.isin(body.limb, ("torso", "LeftLeg", "RightLeg")))
    lies = dice.permutation(lies)[:300]
    kept = {}

    def posed(angle):
        """The skin with its limbs so, coarse enough to be asked for often."""
        key = round(angle * 2) / 2
        if key not in kept:
            rig = Rig(body.joints, straight_joints(body, key if limbs == "arms" else 45.0, key if limbs == "legs" else 4.0))
            # The trunk stays as it is: only what is held elsewhere moves.
            rig.matrices[NAMES_OF.index("torso")], rig.slides[NAMES_OF.index("torso")] = np.eye(3), 0
            rig.matrices[NAMES_OF.index("head")], rig.slides[NAMES_OF.index("head")] = np.eye(3), 0
            skin = rig.moved(body.points[some], body.shares[some])
            ways = np.einsum("ns,sab,nb->na", body.shares[some], rig.matrices, body.normals[some])
            kept[key] = cKDTree(skin), ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9), rig.moved(body.points[lies], body.shares[lies])
        return kept[key]

    def placed(told):
        size, taller = math.exp(told[0]), math.exp(told[3])
        return np.array([size, size, size * taller]), np.array([0.0, told[1], told[2]])

    def cost(told):
        angle = float(np.clip(told[4], 0, 80 if limbs == "arms" else 25))
        tree, ways, must = posed(angle)
        size, slide = placed(told)
        now = (cloth - middle) * size + slide
        far, near = tree.query(now)
        inside = -((now - tree.data[near]) * ways[near]).sum(axis=1)
        bare = dense.query((must - slide) / size + middle)[0] * size[0]
        return float(np.minimum(np.abs(far - 0.01), 0.08).mean() + 2 * np.clip(inside - 0.004, 0, 0.05).mean() + 1.2 * np.minimum(np.maximum(bare - 0.012, 0), 0.08).mean()
                     + 0.05 * told[3] ** 2 + 0.002 * abs(told[4] - angle))

    top = hips[2] + trunk * (1.12 if kind != "bottom" else 0.35)
    tries = []
    for angle in ((0, 20, 45, 65) if limbs == "arms" else (2, 10)):
        for size in np.geomspace(least, most, 7) * trunk / tall:
            for down in (-0.05, 0.0, 0.05):
                told = np.array([math.log(size), body.points[lies, 1].mean(), top - size * tall / 2 + down, 0.0, angle])
                tries.append((cost(told), told))
    tries.sort(key=lambda one: one[0])
    best = min((minimize(cost, told, method="Nelder-Mead", options={"maxfev": 220, "xatol": 1e-3, "fatol": 1e-6,
                         "initial_simplex": told + np.vstack([np.zeros(5), np.diag([0.08, 0.02, 0.02, 0.05, 8.0])])}) for _, told in tries[:3]), key=lambda found: found.fun)
    size, slide = placed(best.x)
    angle = float(np.clip(best.x[4], 0, 80 if limbs == "arms" else 25))
    there = straight_joints(body, angle if limbs == "arms" else 45.0, angle if limbs == "legs" else 4.0)
    return {name: (place - slide) / size + middle for name, place in there.items()}, float(best.fun), angle


def shares_by(points, body, there):
    """How each point of a garment hangs on the stretches of the body, by the skin next to it once the body stands in the garment with its joints `there`."""
    from scipy.spatial import cKDTree
    skin = Rig(body.joints, there).moved(body.points, body.shares)
    far, near = cKDTree(skin).query(points, k=6)
    much = 1 / (far + 0.1 * far.mean(axis=1, keepdims=True) + 1e-9) ** 2
    return (body.shares[near] * (much / much.sum(axis=1, keepdims=True))[..., None]).sum(axis=1)


# ---- off the skin

class Skin:
    """The skin of a body to lay things on: the nearest place of it, looked for only on the limbs a thing hangs on. A sleeve is never laid off the belly."""

    def __init__(self, body):
        from scipy.spatial import cKDTree
        self.body, self.trees = body, {}
        of = body.limb[body.triangles]
        middles = body.points[body.triangles].mean(axis=1)
        for limb in np.unique(body.limb):
            mine = np.flatnonzero((of == limb).any(axis=1))
            if len(mine):
                self.trees[limb] = mine, cKDTree(middles[mine])

    def under(self, points, shares):
        """For each point: how far it stands off the skin (less than nothing: inside), and the way out."""
        from core.toon.follow import in_triangle
        body = self.body
        much = {limb: sum(shares[:, number] for number, name in enumerate(NAMES_OF) if LIMB[name] == limb) for limb in self.trees}
        most = np.max(list(much.values()), axis=0)
        best, gap, way = np.full(len(points), np.inf), np.zeros(len(points)), np.zeros((len(points), 3))
        for limb, (mine, tree) in self.trees.items():
            rows = np.flatnonzero((much[limb] > 0.25) | (much[limb] == most))
            if not len(rows):
                continue
            near = mine[tree.query(points[rows], k=min(6, len(mine)))[1].reshape(len(rows), -1)]
            for column in range(near.shape[1]):
                corners = body.triangles[near[:, column]]
                held = in_triangle(points[rows], *(body.points[corners[:, corner]] for corner in range(3)))
                off = points[rows] - np.einsum("nc,nca->na", held, body.points[corners])
                far = np.linalg.norm(off, axis=1)
                nearer = far < best[rows]
                out = np.einsum("nc,nca->na", held, body.normals[corners])
                out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
                side = (off * out).sum(axis=1)
                chosen = rows[nearer]
                best[chosen], way[chosen] = far[nearer], out[nearer]
                # Straight above the skin it is as far as it is; beside the rim of a limb it is not as deep inside as that is far away.
                gap[chosen] = np.where(side[nearer] >= 0, far[nearer], side[nearer])
        return gap, way


def neighbours(points, triangles):
    """The mean over the points next to each one: a matrix. Points that lie at one place are one."""
    from scipy import sparse
    from core.toon.figure import places_of
    place = places_of(points)
    count = int(place.max()) + 1
    edges = np.concatenate([place[triangles[:, pair]] for pair in ([0, 1], [1, 2], [2, 0])])
    edges = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    table = sparse.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    often = np.maximum(np.asarray(table.sum(axis=1)).ravel(), 1)
    return place, sparse.diags(1 / often) @ table


def laid_off(points, triangles, shares, skin, least, loose=1.0):
    """The garment with no point nearer to the skin than `least`: what is pushed takes along what lies round it, so nothing gets a dent. `loose` times as far off as it comes
    is it laid before. Gives back the points and how far each was pushed out."""
    place, mean = neighbours(points, triangles)
    first = np.unique(place, return_index=True)[1]
    now, hang = points[first].copy(), shares[first]
    if loose != 1.0:
        gap, way = skin.under(now, hang)
        far = np.clip(gap - least, 0, 0.06)
        step = ((loose - 1) * far)[:, None] * way
        for _ in range(6):
            step = 0.5 * step + 0.5 * (mean @ step)
        now += step
    start = now.copy()
    for _ in range(5):
        gap, way = skin.under(now, hang)
        need = np.clip(least - gap, 0, 0.12)
        if need.max() < 2e-4:
            break
        step = need[:, None] * way
        for _ in range(12):
            step = mean @ step
            lacks = np.clip(need - (step * way).sum(axis=1), 0, None)
            step += lacks[:, None] * way
        now += step
    pushed = np.linalg.norm(now - start, axis=1)
    return now[place], pushed[place]


def covered(points, triangles, body, reach=0.05):
    """For each point of the skin whether cloth lies over it: on its own way out, and on four that lean by thirty degrees."""
    from scipy.spatial import cKDTree
    from core.toon.build import struck
    corners = points[triangles]
    middles = corners.mean(axis=1)
    size = float(np.percentile(np.linalg.norm(corners - middles[:, None], axis=2).max(axis=1), 98))
    tree = cKDTree(middles)
    found = np.zeros(len(body.points), bool)
    here = np.flatnonzero(np.isfinite(tree.query(body.points, distance_upper_bound=reach + size)[0]))
    if not len(here):
        return found
    near = tree.query(body.points[here], k=min(64, len(middles)), distance_upper_bound=reach + size)[1].reshape(len(here), -1)
    side = np.cross(body.normals[here], np.where(np.abs(body.normals[here, 2:]) < 0.8, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    other, hits = np.cross(body.normals[here], side), np.zeros(len(here), int)
    for one, two in ((0, 0), (0.58, 0), (-0.58, 0), (0, 0.58), (0, -0.58)):
        way = body.normals[here] + one * side + two * other
        hits += struck(body.points[here] - 0.004 * body.normals[here], way / np.linalg.norm(way, axis=1, keepdims=True), corners, near, 0.0, reach)
    found[here] = hits >= 4
    return found


def without_islands(over, body, least=0.006):
    """Skin that is seen in one small place with cloth all round, in an armpit or between the legs, is taken for covered: nobody cuts such holes into a garment (`least`: from so many
    square metres on it is an opening)."""
    from scipy.sparse.csgraph import connected_components
    place, mean = neighbours(body.points, body.triangles)
    free, area = np.zeros(mean.shape[0], bool), np.zeros(mean.shape[0])
    free[place[~over]] = True
    a, b, c = body.points[body.triangles].transpose(1, 0, 2)
    np.add.at(area, place[body.triangles], np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1)[:, None] / 6, 3, axis=1))
    rows = np.flatnonzero(free)
    if not len(rows) or free.all():
        return over
    count, which = connected_components(mean[rows][:, rows], directed=False)
    size = np.bincount(which, area[rows], count)
    # What touches no cloth at all is a part of its own, as the inside of the mouth.
    beside = np.bincount(which, np.asarray(mean[rows][:, np.flatnonzero(~free)].sum(axis=1)).ravel(), count) > 0
    closed = np.zeros(len(free), bool)
    closed[rows[((size < least) & beside)[which]]] = True
    return over | closed[place]


def beneath(over, body, margin=0.022, deep=0.004):
    """What becomes of the skin under a garment: (where it is not drawn, how far it goes in where it is). It ends some way inside of the rim, and up to there it dips under."""
    from scipy.spatial import cKDTree
    over = without_islands(over, body)
    hides, tucks = np.zeros(len(over), bool), np.zeros_like(body.points)
    if not over.any():
        return hides, tucks
    if over.all():
        return over.copy(), tucks
    far = np.zeros(len(over))
    far[over] = cKDTree(body.points[~over]).query(body.points[over])[0]
    hides = far > margin
    share = np.clip(far / margin, 0, 1)
    tucks = -deep * (share * share * (3 - 2 * share))[:, None] * body.normals
    return hides, tucks


# ---- things for the head

def nearest_way(tree, points):
    far, near = tree.query(points)
    return tree.data[near] - points, far


def on_the_head(points, triangles, kind, figure):
    """How hair or a hat is brought to the skull: (size, slide), so that `size * points + slide` sits on it, and how well it fits. What counts is the skull that has to be under
    it: from there it should be a finger's breadth to the thing, and never the other way round; and the face stays free."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from core.toon.figure import Surface, length_one, places_of
    marks, skin = figure.marks, figure.own["skin"][0]
    own = np.asarray(skin.points, float)
    normals = length_one(Surface(np.asarray(skin.triangles), places_of(own)).facing(own))
    unit, middle, crown = marks.unit, marks.middle, marks.crown
    head = np.flatnonzero((own[:, 2] > marks.chin[2]) & (np.abs(own[:, 0] - middle[0]) < 1.3 * unit))
    back = own[head, 1].max()
    share = np.clip((own[head, 1] - middle[1]) / max(back - middle[1], 1e-6), 0, 1)
    front, behind, gap = {"hat": (0.85, 0.35, 0.006), "hair": (1.1, -0.35, 0.010)}[kind]
    over = head[own[head, 2] > middle[2] + unit * (front + (behind - front) * share)]
    face = head[(own[head, 1] < middle[1] + 0.1 * unit) & (own[head, 2] < middle[2] + 0.45 * unit) & (np.abs(own[head, 0] - middle[0]) < 0.75 * unit) & (normals[head, 1] < -0.3)]
    dice = np.random.default_rng(4)
    over, face = dice.permutation(over)[:320], dice.permutation(face)[:120]
    cloud = sampled(points, triangles, 6000)
    tree, centre = cKDTree(cloud), (points.min(axis=0) + points.max(axis=0)) / 2
    top, wide, skull = points[:, 2].max(), np.ptp(points[:, 0]), 2 * np.abs(own[over, 0] - middle[0]).max()

    def cost(told):
        size = math.exp(told[0])
        slide = np.array([middle[0] - size * centre[0], told[1], told[2]])
        way, far = nearest_way(tree, (own[over] - slide) / size)
        out = (way * normals[over]).sum(axis=1) * size
        free, near = nearest_way(tree, (own[face] - slide) / size)
        before = (near * size < 0.03) & ((free * normals[face]).sum(axis=1) > -0.002 / size)
        return float(np.minimum(np.abs(far * size - gap), 0.03).mean() + 2.5 * np.clip(-out, 0, 0.05).mean() + 0.02 * before.mean())

    tries = []
    for size in np.geomspace(0.5, 1.5, 11) * skull / wide:
        for down in (-0.04, -0.02, 0.0, 0.015, 0.03, 0.06):
            for forth in (-0.02, 0.0, 0.025):
                told = np.array([math.log(size), (own[over, 1].min() + own[over, 1].max()) / 2 - size * centre[1] + forth, crown[2] + 0.012 + down - size * top])
                tries.append((cost(told), told))
    tries.sort(key=lambda one: one[0])
    best = min((minimize(cost, told, method="Nelder-Mead", options={"maxfev": 160, "xatol": 1e-4, "fatol": 1e-7, "initial_simplex": told + np.vstack([np.zeros(3), np.diag([0.06, 0.012, 0.012])])})
                for _, told in tries[:3]), key=lambda found: found.fun)
    size = math.exp(best.x[0])
    return size, np.array([middle[0] - size * centre[0], best.x[1], best.x[2]]), float(best.fun)


def before_the_eyes(points, figure):
    """The same for glasses: as wide as the head is at the temples, the lenses at the height of the eyes, and nothing of the frame in the face, whatever that does."""
    from core.toon.parts.worn import in_every_shape
    marks, skin = figure.marks, np.asarray(figure.own["skin"][0].points, float)
    low, high = points.min(axis=0), points.max(axis=0)
    level = np.abs(skin[:, 2] - marks.middle[2]) < 0.2 * marks.unit
    temples = level & (skin[:, 1] > marks.middle[1] + 0.25 * marks.unit) & (skin[:, 1] < marks.middle[1] + 0.8 * marks.unit)
    size = (2 * np.abs(skin[temples, 0] - marks.middle[0]).max() + 0.008) / max(high[0] - low[0], 1e-9)
    now = size * points
    front = now[:, 1] < now[:, 1].min() + 0.3 * marks.unit
    slide = np.array([marks.middle[0] - (now[:, 0].min() + now[:, 0].max()) / 2, 0.0, marks.middle[2] - 0.03 * marks.unit - (now[front, 2].min() + now[front, 2].max()) / 2])
    # So far to the front that at no place of the frame the skin, in any expression, stands before it.
    face, cell = in_every_shape(figure), 0.004
    held = now[front] + slide
    key = lambda at: np.round(at[:, [0, 2]] / cell).astype(int) @ (100003, 1)
    order = np.argsort(face[:, 1])
    known, first = np.unique(key(face[order]), return_index=True)
    ahead = dict(zip(known.tolist(), face[order][first, 1].tolist()))
    gaps = [ahead[one] - y for one, y in zip(key(held).tolist(), held[:, 1].tolist()) if one in ahead]
    slide[1] = (min(gaps) if gaps else marks.middle[1] - 0.2 * marks.unit - held[:, 1].max()) - 0.0015
    return size, slide, 0.0


# ---- a thing for the hand

def in_the_hand(points, figure, side):
    """(size, turn, slide) for something that is held: its longest way through the grip, its thinnest place between the fingers."""
    joints = figure.joints
    wrist, index, middle, small = (np.asarray(joints[f"{side}Hand{one}"], float) for one in ("", "Index1", "Middle1", "Pinky1"))
    through = index - small
    through /= np.linalg.norm(through)
    along = middle - wrist
    palm = np.cross(along, through) * (1 if side == "Right" else -1)
    palm /= np.linalg.norm(palm)
    hand = np.linalg.norm(along)
    grip = wrist + 0.95 * along + 0.28 * hand * palm
    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low
    longest = float(size.max())
    # A length no thing one holds has is a file that counts in other units.
    much = next((one for one in (1.0, 0.1, 0.01, 0.0254, 0.001, 10.0, 100.0) if 0.03 <= one * longest <= 1.6), 0.25 / longest)
    # It is made for a hand as tall as a grown-up's; ours may be smaller.
    much *= float(np.clip(hand / 0.085, 0.75, 1.2)) if much * longest > 0.05 else 1.0
    axis = int(np.argmax(size))
    if axis != 2 and size[axis] < 1.6 * size[2]:
        axis = 2
    up, rest = np.eye(3)[axis], [one for one in range(3) if one != axis]
    share = (points[:, axis] - low[axis]) / max(size[axis], 1e-9)
    place = np.clip((share * 20).astype(int), 0, 19)
    thick = np.array([np.ptp(points[place == one][:, rest], axis=0).max() if (place == one).any() else np.inf for one in range(20)]) * much
    cost = np.abs(thick - 0.03) + 0.06 * np.abs((np.arange(20) + 0.5) / 20 - 0.45)
    at = int(np.argmin(np.where(np.isfinite(thick), cost, np.inf)))
    here = points[place == at]
    held = (here.min(axis=0) + here.max(axis=0)) / 2
    turn = turn_between(up, through)
    # What was its front looks away from the palm.
    front = turn @ np.array([0.0, -1.0, 0.0])
    flat, wanted = front - through * (front @ through), palm
    if np.linalg.norm(flat) > 1e-6:
        turn = turn_between(flat, wanted) @ turn if abs(flat @ through) < 1e-6 else turn
    return much, turn, grip - much * turn @ held


# ---- as it is worn

WORDS = {"size": 1.0, "up": 0.0, "forth": 0.0, "turn": 0.0, "tip": 0.0, "loose": 1.0, "colour": None, "side": "Right"}
FITS, MADE = {}, {}
# How far cloth stands off the skin at the least, in metres.
LEAST = {"top": 0.005, "dress": 0.005, "bottom": 0.004}


def number(told, word, low, high):
    """What the document says, inside of what makes sense."""
    try:
        return float(np.clip(float(told.get(word, WORDS[word])), low, high))
    except (TypeError, ValueError):
        return WORDS[word]


def about(degrees, axis):
    turn = math.radians(degrees)
    skew = np.zeros((3, 3))
    one, two = [(1, 2), (2, 0), (0, 1)][axis]
    skew[one, two], skew[two, one] = -1, 1
    return np.eye(3) + math.sin(turn) * skew + (1 - math.cos(turn)) * skew @ skew


class Worn:
    """One thing on one figure: `pieces`, and what one should know of it, `notes` ([word of SAID, what stands in it])."""

    def __init__(self, name, slot, told, figure):
        self.slot, self.told, self.figure, self.notes = slot, told, figure, []
        self.thing, self.kind = kept(name), told.get("kind") or slot
        parts = self.thing.parts
        starts = np.cumsum([0, *(len(part.points) for part in parts)])
        self.points = np.concatenate([part.points for part in parts])
        self.triangles = np.concatenate([part.triangles + start for part, start in zip(parts, starts)])
        self.of = np.repeat(np.arange(len(parts)), np.diff(starts))
        self.uv = np.concatenate([np.zeros((len(part.points), 2)) if part.uv is None else part.uv for part in parts])
        self.normals = np.concatenate([part.normals if part.normals is not None else np.zeros((len(part.points), 3)) for part in parts])
        self.hides = self.tucks = None
        self.lift = 0.0
        self.stiff = slot in ("hair", "hat", "glasses", "held")
        if len(self.triangles) > 1.3 * TRIANGLES:
            self._thinned()
        self.name = name
        {"hair": self.on_head, "hat": self.on_head, "glasses": self.on_head, "held": self.in_hand, "shoes": self.on_feet}.get(slot, self.on_body)()

    def _thinned(self):
        from core.toon import light
        before = len(self.triangles)
        size = max(float(np.ptp(self.points, axis=0).max()), 1e-9)
        images = [None if part.image is None or part.uv is None else light.contrast(part.image) for part in self.thing.parts]
        seen = np.zeros(before)
        for place, much in enumerate(images):
            rows = np.flatnonzero(self.of[self.triangles[:, 0]] == place)
            if much is not None:
                at = (np.mod(self.uv[self.triangles[rows]], 1.0) * 128).astype(int).clip(0, 127)
                seen[rows] = much[at[:, :, 1], at[:, :, 0]].max(axis=1)
        # The thinner counts in metres of a person: brought to about their size it knows what a hair's breadth is.
        self.triangles = light.Thinner([self.points / size], self.uv, self.triangles, self.of, np.ones(before), seen).to(TRIANGLES)
        self.notes.append(("thinned", {"before": before, "after": len(self.triangles)}))

    def fit(self, find, *told):
        """What `find` finds, which takes a second: kept for this thing on this figure, in the memory and beside the thing, so the window and the file for the game say the same."""
        mark = hashlib.md5(json.dumps([self.name, self.kind, list(told), figure_mark(self.figure)], sort_keys=True).encode()).hexdigest()
        path = folder() / "encaixes" / f"{mark}.json"
        if mark not in FITS:
            try:
                FITS[mark] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                FITS[mark] = json.loads(json.dumps(find(), default=lambda value: value.tolist()))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(FITS[mark]), encoding="utf-8")
        return FITS[mark]

    # ---- where it goes

    def on_head(self):
        """Hair, a hat, glasses: they go with the head as one thing. Long hair lies on the shoulders and goes with them below."""
        from core.toon import follow
        told, figure, marks = self.told, self.figure, self.figure.marks
        used = np.unique(self.triangles)
        some, corners = self.points[used], np.searchsorted(used, self.triangles)
        size, slide, miss = self.fit(lambda: before_the_eyes(some, figure) if self.slot == "glasses" else on_the_head(some, corners, self.slot, figure))
        now = size * self.points + np.array(slide)
        if miss > 0.016:
            self.notes.append(("loose_fit", {}))
        # What somebody wants otherwise is about the middle of the skull, for glasses about the bridge of the nose.
        middle = np.array([marks.middle[0], marks.middle[1] + (0.0 if self.slot == "glasses" else 0.6 * marks.unit), marks.middle[2] + (0.0 if self.slot == "glasses" else 0.6 * marks.unit)])
        turn = about(number(told, "turn", -180, 180), 2) @ about(number(told, "tip", -90, 90), 0)
        now = (now - middle) * number(told, "size", 0.4, 2.5) @ turn.T + middle + np.array([0, -number(told, "forth", -30, 30), number(told, "up", -30, 30)]) / 100
        self.bones, self.weights = follow.with_joint(now, figure, "Head")
        if self.slot == "hair":
            now = self.over_the_skin(now)
            # From the chin down it goes over to what lies under it, at the shoulders by two thirds.
            neck = float(figure.joints["Neck"][2])
            low = np.clip((marks.chin[2] - 0.01 - now[:, 2]) / max(marks.chin[2] - 0.01 - neck + 0.05, 0.02), 0, 1)
            rows = np.flatnonzero(low > 0)
            if len(rows):
                bones, weights = follow.bound(now[rows], figure)
                table = np.zeros((len(rows), len(figure.bones.names)), np.float32)
                np.add.at(table, (np.arange(len(rows))[:, None], bones), weights * 0.66 * low[rows, None])
                table[:, figure.bones.names.index("Head")] += 1 - 0.66 * low[rows]
                self.bones[rows], self.weights[rows] = follow.strongest(table)
        self.notes.append(("stands_stiff", {}))
        self.now = now

    def over_the_skin(self, now):
        """Hair that has gone into the head or into the shoulders comes out again."""
        body = body_of(self.figure)
        shares = np.zeros((len(now), len(NAMES_OF)))
        near = np.array(["head" in name for name in NAMES_OF])
        shares[:, near] = 1.0
        out, _ = laid_off(now, self.triangles, shares, Skin(body), 0.002)
        return out

    def in_hand(self):
        from core.toon import follow
        side = "Left" if self.told.get("side") == "Left" else "Right"
        size, turn, slide = self.fit(lambda: in_the_hand(self.points[np.unique(self.triangles)], self.figure, side), side)
        now = size * self.points @ np.array(turn).T + np.array(slide)
        joints = self.figure.joints
        grip = np.asarray(joints[f"{side}HandMiddle1"], float)
        through = np.asarray(joints[f"{side}HandIndex1"], float) - np.asarray(joints[f"{side}HandPinky1"], float)
        through /= np.linalg.norm(through)
        spin, lean = turned_about(through, number(self.told, "turn", -180, 180)), turned_about(np.cross(through, (0.0, 0.0, 1.0)), number(self.told, "tip", -90, 90))
        held = now.mean(axis=0) if number(self.told, "size", 0.2, 5) == 1.0 else grip
        now = (now - held) * number(self.told, "size", 0.2, 5) + held
        now = (now - grip) @ (lean @ spin).T + grip + through * number(self.told, "up", -60, 60) / 100
        self.bones, self.weights = follow.with_joint(now, self.figure, f"{side}Hand")
        self.notes.append(("open_hand", {}))
        self.now = now

    def on_body(self):
        """A garment for the trunk, the arms or the legs."""
        figure, told = self.figure, self.told
        body = body_of(figure)
        if not body.bare:
            raise Refused("no_bare")
        points = self.points @ about(90 * round(number(told, "turn", -180, 180) / 90), 2).T @ about(90 * round(number(told, "tip", -90, 90) / 90), 0).T
        there, shares = self.made_for(points)
        if there is None:
            quarter = round(number(told, "turn", -180, 180) / 90), round(number(told, "tip", -90, 90) / 90)
            used = np.unique(self.triangles)
            there, miss, _ = self.fit(lambda: into(points[used], np.searchsorted(used, self.triangles), self.kind if self.kind in LIES_ON else self.slot, body), *quarter)
            there = {name: np.array(place) for name, place in there.items()}
            if miss > 0.032:
                self.notes.append(("loose_fit", {}))
            shares = shares_by(points, body, there)
        now = Rig(there, body.joints, 1.0).moved(points, shares)
        self.shares, skin = shares, Skin(body)
        now = self.wide_enough(now, body, skin, number(told, "size", 0.6, 1.8))
        if self.kind in ("top", "dress"):
            now = self.on_the_shoulders(now, body, skin)
        now[:, 2] += number(told, "up", -30, 30) / 100
        now, pushed = laid_off(now, self.triangles, shares, skin, LEAST.get(self.kind, 0.005), number(told, "loose", 0.0, 3.0))
        used = np.unique(self.triangles)
        self.opened = max(self.opened, float(np.percentile(pushed[used], 98)))
        if self.opened > 0.02:
            self.notes.append(("widened", {"cm": round(100 * self.opened)}))
        self.bones, self.weights = self.hung(now, shares, body)
        self.hides, self.tucks = beneath(covered(now, self.triangles, body), body)
        self.now = now

    def made_for(self, points):
        """The joints a garment was made for and how it hangs on them, if the file has a skeleton that says enough; else nothing."""
        parts, joints = self.thing.parts, self.thing.joints
        words = {}
        for name, place in joints.items():
            words.setdefault(joint_of(name), np.asarray(place, float))
        limbs = ("Arm", "ForeArm") if self.kind in ("top", "dress") else ("UpLeg", "Leg", "Foot")
        if not {"LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg", *(f"{side}{one}" for side in SIDES for one in limbs)} <= set(words) or any(part.bones is None for part in parts):
            return None, None
        turn = lambda place: about(90 * round(number(self.told, "tip", -90, 90) / 90), 0) @ about(90 * round(number(self.told, "turn", -180, 180) / 90), 2) @ place
        words = {name: turn(place) for name, place in words.items()}
        words["Hips"] = (words["LeftUpLeg"] + words["RightUpLeg"]) / 2
        order = list(joints)
        table = np.zeros((len(order), len(NAMES_OF)))
        table[np.arange(len(order)), [NAMES_OF.index(stretch_of(joint_of(name))) for name in order]] = 1
        # A cap at the back of a hood goes with the shoulders, not with the head.
        table[:, NAMES_OF.index("torso")] += table[:, NAMES_OF.index("head")]
        table[:, NAMES_OF.index("head")] = 0
        return words, np.concatenate([np.einsum("nk,nks->ns", part.weights / np.maximum(part.weights.sum(axis=1, keepdims=True), 1e-9), table[part.bones]) for part in parts])

    def wide_enough(self, now, body, skin, wanted):
        """Each stretch as much wider as most of it needs to lie over the skin: before single places are pushed, so that folds stay folds. `wanted`: as wide as somebody wants it."""
        self.opened = 0.0
        used, least = np.unique(self.triangles), LEAST.get(self.kind, 0.005)
        for step in range(3):
            gap, _ = skin.under(now[used], self.shares[used])
            out = np.zeros_like(now)
            for number_, name in enumerate(NAMES_OF):
                share = self.shares[:, number_]
                rows = np.flatnonzero(share[used] > 0.6)
                first, last = STRETCHES[name] if name not in ("torso", "head") else ("Hips", "Neck")
                if len(rows) < 12 or first not in body.joints or last not in body.joints:
                    continue
                start, way = body.joints[first], body.joints[last] - body.joints[first]
                way = way / np.linalg.norm(way)
                radial = now - start - ((now - start) @ way)[:, None] * way
                long = np.linalg.norm(radial[used[rows]], axis=1)
                needs = np.where(long > 0.01, 1 + np.clip(least - gap[rows], 0, 0.1) / np.maximum(long, 0.01), 1.0)
                much = float(np.clip(np.percentile(needs, 80), 1.0, 1.6))
                if step == 0:
                    much *= wanted
                self.opened = max(self.opened, (much - 1) * float(np.median(long)) if step or wanted == 1.0 else 0.0)
                out += share[:, None] * (much - 1) * radial
            now = now + out
            if np.abs(out).max() < 5e-4:
                break
        return now

    def on_the_shoulders(self, now, body, skin, thick=0.009):
        """A garment hangs from the shoulders: what stands over them, because it was made for others, comes down till it lies there, and takes along what is next to it."""
        place, mean = neighbours(now, self.triangles)
        first = np.unique(place, return_index=True)[1]
        at, hang = now[first], self.shares[first]
        gap, way = skin.under(at, hang)
        near = np.zeros(len(at))
        for side in SIDES:
            joint, elbow = body.joints[f"{side}Arm"], body.joints[f"{side}ForeArm"]
            wide, long = abs(joint[0] - body.joints["Neck"][0]), np.linalg.norm(elbow - joint)
            out = (at[:, 0] - joint[0]) * np.sign(joint[0] - body.joints["Neck"][0])
            # From half way to the neck over the joint to a third of the arm.
            here = np.clip((out + 0.7 * wide) / (0.3 * wide), 0, 1) * np.clip((0.45 * long - np.linalg.norm(at - joint, axis=1)) / (0.2 * long) + 1, 0, 1)
            near = np.maximum(near, here)
        need = np.clip(gap - thick, 0, 0.08) * np.clip((way[:, 2] - 0.15) / 0.35, 0, 1) * near * 0.85
        step = -need[:, None] * way
        for _ in range(14):
            step = mean @ step
            lacks = np.clip(need + (step * way).sum(axis=1), 0, None)
            step -= lacks[:, None] * way
        return now + step[place]

    def hung(self, now, shares, body):
        """The joints that take each point along: those of the skin next to it on its own limb, and evened out where the cloth hangs free."""
        from scipy.spatial import cKDTree
        from core.toon import follow
        skin = self.figure.bare or self.figure.own["skin"][0]
        bones, weights = np.asarray(skin.bones), np.asarray(skin.weights, float)
        table = np.zeros((len(now), len(self.figure.bones.names)))
        for limb in np.unique(body.limb):
            much = sum(shares[:, number_] for number_, name in enumerate(NAMES_OF) if LIMB[name] == limb)
            rows, mine = np.flatnonzero(much > 0.02), np.flatnonzero(body.limb == limb)
            if not len(rows) or len(mine) < 6:
                continue
            far, near = cKDTree(body.points[mine]).query(now[rows], k=6)
            share = 1 / (far + 0.1 * far.mean(axis=1, keepdims=True) + 1e-6) ** 2
            share *= much[rows, None] / share.sum(axis=1, keepdims=True)
            for column in range(6):
                of = mine[near[:, column]]
                np.add.at(table, (rows[:, None], bones[of]), share[:, column, None] * weights[of])
        place, mean = neighbours(now, self.triangles)
        first = np.unique(place, return_index=True)[1]
        evened, gap = table[first], Skin(body).under(now[first], shares[first])[0]
        free = np.clip((gap - 0.01) / 0.04, 0, 1)[:, None]
        for _ in range(10):
            evened = evened + (0.1 + 0.8 * free) * (mean @ evened - evened)
        return follow.strongest(evened[place].astype(np.float32))

    def on_feet(self):
        """Shoes: each is brought over its foot, as long and as wide as that is; what of the foot is inside is not drawn."""
        from core.toon import follow
        figure, told, body = self.figure, self.told, body_of(self.figure)
        if not body.bare:
            raise Refused("no_bare")
        points = self.points @ about(90 * round(number(told, "turn", -180, 180) / 90), 2).T
        used = np.unique(self.triangles)
        middle = (points[used, 0].min() + points[used, 0].max()) / 2
        pair = np.ptp(points[used, 0]) > 0.75 * np.ptp(points[used, 1])
        sole = 0.0
        now, hides, floor = points.copy(), np.zeros(len(body.points), bool), []
        for side, sign in (("Left", 1), ("Right", -1)):
            mine = np.flatnonzero((points[:, 0] - middle) * sign > 0) if pair else np.arange(len(points))
            if not pair and side == "Right":
                break
            low, high = points[np.intersect1d(mine, used)].min(axis=0), points[np.intersect1d(mine, used)].max(axis=0)
            foot = np.isin(body.shares.argmax(axis=1), [NAMES_OF.index(f"{side}Foot")])
            skin = body.points[foot]
            below, above = skin.min(axis=0), skin.max(axis=0)
            flat = skin[skin[:, 2] < below[2] + 0.35 * (above[2] - below[2])]
            below, above = np.minimum(flat.min(axis=0), below + (0, 0, 0)), flat.max(axis=0)
            size = number(told, "size", 0.6, 1.8)
            long, wide = (above[1] - below[1]) * 1.08 / max(high[1] - low[1], 1e-9), (above[0] - below[0]) * 1.10 / max(high[0] - low[0], 1e-9)
            wide = float(np.clip(wide, 0.8 * long, 1.25 * long))
            scale = np.array([wide, long, (wide + long) / 2]) * size
            thick = 0.07 * scale[2] * (high[1] - low[1])
            at = np.array([(below[0] + above[0]) / 2, (below[1] + above[1]) / 2, below[2] - thick]) - scale * np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
            now[mine] = points[mine] * scale + at
            sole = max(sole, thick)
            floor.append(below[2] - thick)
        if not pair:
            raise Refused("loose_fit")
        self.shares = np.zeros((len(now), len(NAMES_OF)))
        for side, sign in (("Left", 1), ("Right", -1)):
            mine = (points[:, 0] - middle) * sign > 0
            high_up = np.clip((now[:, 2] - body.joints[f"{side}Foot"][2]) / 0.08, 0, 1)
            self.shares[mine, NAMES_OF.index(f"{side}Foot")] = 1 - high_up[mine]
            self.shares[mine, NAMES_OF.index(f"{side}Leg")] = high_up[mine]
        skin = Skin(body)
        # Only above the ankle is it laid off the skin: in the shoe the foot is not drawn.
        shaft = now[:, 2] > body.joints["LeftFoot"][2]
        off, _ = laid_off(now, self.triangles, self.shares, skin, 0.004)
        now = np.where(shaft[:, None], off, now)
        self.bones, self.weights = follow.bound(now, figure)
        over = covered(now, self.triangles, body, 0.04)
        for side, sign in (("Left", 1), ("Right", -1)):
            mine = used[(points[used, 0] - middle) * sign > 0]
            foot = np.flatnonzero(body.shares[:, NAMES_OF.index(f"{side}Foot")] > 0.5)
            # Inside of it lies what is lower than the lowest place of its opening, there where the shoe is.
            opening = float(np.percentile(now[mine, 2], 60))
            over[foot[body.points[foot, 2] < opening]] = True
        self.hides, self.tucks = beneath(over, body, 0.012, 0.003)
        self.lift = float(figure.marks.floor - min(floor))
        self.now = now + (0, 0, number(told, "up", -30, 30) / 100)

    # ---- the pieces of it

    def pieces(self):
        from core.toon.figure import Piece, Surface, length_one, places_of
        part_of_figure, name = SLOTS[self.slot]
        out = []
        given = (np.abs(self.normals).sum(axis=1) > 0).all()
        place = places_of(self.points, self.normals if given else None)
        normals = length_one(Surface(self.triangles, place).facing(self.now)).astype(np.float32)
        colour = self.told.get("colour")
        for number_, part in enumerate(self.thing.parts):
            corners = self.triangles[self.of[self.triangles[:, 0]] == number_]
            if not len(corners):
                continue
            used, triangles = np.unique(corners, return_inverse=True)
            image, tint = coloured(part, colour)
            out.append(Piece(name=name if not out else f"{name}+{len(out)}", part=part_of_figure, points=self.now[used].astype(np.float32), triangles=triangles.reshape(-1, 3).astype(np.int32),
                             uv=self.uv[used].astype(np.float32), image=image, two_sided=part.two_sided or self.slot in ("top", "bottom", "hair"), seen_through=part.seen_through, tint=tint,
                             rough=max(part.rough, 0.5) if self.slot != "glasses" else part.rough, gloss=0.0 if self.slot in ("top", "bottom", "shoes", "hair", "hat") else 0.5,
                             relief=None if part.relief is None else part.relief[:, :, :3], normals=normals[used], bones=self.bones[used], weights=self.weights[used]))
        if self.hides is not None:
            out[0].hides, out[0].tucks = self.hides, self.tucks.astype(np.float32)
        out[0].lift = self.lift
        if colour is None and all(part.image is None and min(part.tint[:3]) == max(part.tint[:3]) for part in self.thing.parts):
            self.notes.append(("no_picture", {}))
        return out


def turned_about(axis, degrees):
    """A turn about any axis."""
    axis = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-9)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = math.radians(degrees)
    return np.eye(3) + math.sin(turn) * skew + (1 - math.cos(turn)) * skew @ skew


def coloured(part, colour):
    """The image and the tint of a part in another colour: light and dark of its picture stay."""
    from core.toon.figure import light_of
    if not colour:
        return part.image, part.tint
    wanted = np.array(light_of(colour)[:3])
    if part.image is None:
        return None, (*(float(one) for one in wanted), part.tint[3])
    seen = part.image[:, :, :3].astype(np.float32) / 255
    linear = np.where(seen <= 0.04045, seen / 12.92, ((seen + 0.055) / 1.055) ** 2.4)
    grey = linear @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # The brightest third of it is what one takes for its colour.
    usual = max(float(np.percentile(grey, 70)), 0.02)
    now = np.clip((grey / usual)[..., None] * wanted, 0, 1)
    back = np.where(now <= 0.0031308, now * 12.92, 1.055 * now ** (1 / 2.4) - 0.055)
    image = part.image.copy()
    image[:, :, :3] = np.round(255 * back)
    return image, (1.0, 1.0, 1.0, part.tint[3])


# ---- in the workshop

def figure_mark(figure):
    """What a figure is known by: its file, as it was written."""
    try:
        told = figure.path.stat()
        return f"{figure.path.name}-{told.st_size}-{told.st_mtime_ns}"
    except (OSError, AttributeError):
        return f"{figure.name}-{len(figure.own['skin'][0].points)}"


def worn_on(slot, told, figure):
    """The thing of a slot on a figure: made once for all that is said of it, and what is to be known of it written down for the window (`notes`)."""
    told = {word: value for word, value in told.items() if value is not None}
    key = json.dumps([slot, {word: value for word, value in told.items()}, figure_mark(figure)], sort_keys=True)
    if key not in MADE:
        try:
            found = Worn(told.get("thing"), slot, told, figure)
            pieces, notes_ = found.pieces(), found.notes
        except Refused as why:
            pieces, notes_ = None, [why.why]
        MADE[key] = pieces, notes_
        while len(MADE) > 12:
            MADE.pop(next(iter(MADE)))
        path = noted(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(notes_, ensure_ascii=False), encoding="utf-8")
    return MADE[key]


def noted(key):
    return folder() / "notas" / f"{hashlib.md5(key.encode()).hexdigest()}.json"


def notes(person, figure):
    """{slot: [(word of SAID, what stands in it)]} of all that this person wears from outside, as far as it was made already."""
    out = {}
    for slot, told in (person.get("brought") or {}).items():
        if isinstance(told, dict) and told.get("thing"):
            told = {word: value for word, value in told.items() if value is not None}
            try:
                out[slot] = [tuple(one) for one in json.loads(noted(json.dumps([slot, told, figure_mark(figure)], sort_keys=True)).read_text(encoding="utf-8"))]
            except (OSError, ValueError):
                pass
    return out


def told_of(person, slot):
    told = (person.get("brought") or {}).get(slot)
    return told if isinstance(told, dict) and told.get("thing") else None


def brought(part, person, figure):
    """The pieces from outside that this person has of a part of the figure, None if there are none, or if they can not be put on."""
    out = []
    for slot, (of, _) in SLOTS.items():
        told = told_of(person, slot) if of == part else None
        pieces = worn_on(slot, told, figure)[0] if told else None
        out += pieces or []
    return out or None


class Along:
    """The maker of a part with what was brought from outside for it. `file` is the maker there is, or None."""

    def __init__(self, part, file):
        self.part, self.file = part, file
        slots = [slot for slot, (of, _) in SLOTS.items() if of == part]
        # A dress takes the trousers away, and hair is pressed under a hat.
        more = {"bottom": ("brought.top",), "hair": ("brought.hat",)}.get(part, ())
        self.READS = {part: tuple(dict.fromkeys((*(file.READS[part] if file else ()), *(f"brought.{slot}" for slot in slots), *more)))}
        # Without a file there is nobody here who could make what the other words of the document say.
        self.FINAL = bool(file) and getattr(file, "FINAL", True)

    def __getattr__(self, name):
        if name.startswith("__") or self.__dict__.get("file") is None:
            raise AttributeError(name)
        return getattr(self.file, name)

    def make(self, part, person, figure, quick=True):
        return self.with_brought(part, person, figure, lambda: self.file.make(part, person, figure, quick) if self.file else list(figure.own[part]))

    @staticmethod
    def with_brought(part, person, figure, own):
        """The pieces of a part: those from outside in the place of the person's own, or beside them where these are worn things. `own` makes the person's own, if they are wanted."""
        found = brought(part, person, figure)
        dress = told_of(person, "top") if part == "bottom" else None
        if dress and dress.get("kind") == "dress" and found is None and worn_on("top", dress, figure)[0]:
            return []
        pieces = found if part != "worn" and found is not None else [*own(), *(found or [])]
        hat = told_of(person, "hat") if part == "hair" else None
        return under_the_hat(pieces, worn_on("hat", hat, figure)[0], figure) if hat else pieces


def along(makers):
    """The makers of the parts, {part: file}, each with what is brought from outside for its part."""
    parts = dict.fromkeys([*makers, *(part for part, _ in SLOTS.values())])
    return {part: file if isinstance(file, Along) else Along(part, file) for part, file in ((part, makers.get(part)) for part in parts)}


def parts_of(person):
    """The parts of a figure that anything from outside has to do with, and those of them in whose place it is, whatever else is said of them: (touched, taken)."""
    touched, taken = set(), set()
    for slot, (part, _) in SLOTS.items():
        told = told_of(person, slot)
        if told:
            touched |= {part, *(("hair",) if slot == "hat" else ("bottom",) if told.get("kind") == "dress" else ())}
            taken |= {part, *(("bottom",) if told.get("kind") == "dress" else ())} - {"worn"}
    return touched, taken


def under_the_hat(pieces, hat, figure):
    """Hair as it lies under a hat: what would come through it is pressed to just below its inside."""
    from dataclasses import replace
    from scipy.spatial import cKDTree
    if not hat:
        return pieces
    marks = figure.marks
    centre = np.array([marks.middle[0], marks.middle[1] + 0.65 * marks.unit, marks.middle[2] + 0.45 * marks.unit])
    cloud = np.concatenate([sampled(np.asarray(piece.points, float), np.asarray(piece.triangles), 9000) for piece in hat])
    way = cloud - centre
    far = np.linalg.norm(way, axis=1)
    tree, out = cKDTree(way / far[:, None]), []
    for piece in pieces:
        points = np.asarray(piece.points, float) - centre
        long = np.maximum(np.linalg.norm(points, axis=1), 1e-9)
        off, near = tree.query(points / long[:, None], k=8)
        # The inside of the hat that way, where it has one: next to it in all eight.
        inside = far[near].min(axis=1) - 0.004
        over = (off.max(axis=1) < 0.12) & (long > inside)
        if over.any():
            points[over] *= (np.maximum(inside, 0.3 * marks.unit) / long)[over, None]
            piece = replace(piece, points=(points + centre).astype(np.float32), normals=None)
        out.append(piece)
    return out
