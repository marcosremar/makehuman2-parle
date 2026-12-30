"""
    License information: data/licenses/makehuman_license.txt

    From the document of a person to the GLB for the game, beside whatever else goes on: one, or many in a row.

        line = Line()                              # those that are to be made, as they stood when the program was closed
        job = line.add(person, "ana", folder)      # will be `ana.glb` in that folder, with the document beside it
        line.go()                                  # one after the other, in a thread; `line.halt()`: the one that is being made is the last; `line.go(job)`: that one next
        job.state                                  # "waiting", "running", "done", "failed" or "stopped"
        job.step, job.share, job.left              # what it is at, how far it is (0 to 1), how many seconds are left; None: nobody has measured that yet
        job.why, job.report                        # of one that failed a sentence of SAID; of one that is done what came out

    A person goes the shortest way there is (`plan_of`):

      straight    The screen shows the finished person of a GLB, some pieces that were made anew (`core/toon/parts`), and the fields of the sliders over all of it. The same is
                  done here once more, with the maps in their full size, and written into a copy of that GLB (`written`). It takes seconds and no Blender, and the file has
                  what the screen showed because it is the same sum: each file is read again and laid beside it before it is handed over (`far_off`).
      the chain   What no file in `core/toon/parts` can make yet goes through the steps in Blender (`tools/toon_pilot.py`), and that takes minutes: only the steps for what is
                  another now (GROUPS), on the head of this person that was kept, and only what they made comes out. Each group is kept by itself, with no slider in it, and the
                  rest is done straight on that. So who moves a slider afterwards does not pay for Blender again, and of six versions with one new shirt one pays for it.
      as a whole  Another sex, age or build is another body, and then everything of a person goes through the chain.

    Both run in a process of their own, which is this file:

      python core/toon/build.py <document.json> <result.glb> [--on finished.glb | --with clothes.npz,hair.npz]
      blender -b --factory-startup -P core/toon/build.py -- <result.glb> --as <document.json> [--groups clothes,hair --garments finished.glb]

    What each step took is written down, and only from that it is told how long the next one will take. Nothing is ever written into a folder that belongs to a project
    (`belongs_to`): not into the game, and not into this program.
"""
import contextlib
import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.toon import places  # noqa: E402
from core.toon.person import SILENT, Person  # noqa: E402

HERE = Path(__file__).resolve()
OUT = places.HOME / "exportar"
# What is said when something does not go as one wanted, Portuguese and English. The window says them; the log has the rest.
SAID = {
    "no_base": ("Não achei o modelo de onde {name} começou ({base}).", "The model {name} was started from is not there ({base})."),
    "old_cast": ("{name} é do elenco antigo: rosto, corpo e {can} saem no arquivo, mas {what} ainda não.", "{name} is of the old cast: face, body and {can} go into the file, but {what} not yet."),
    "no_blender": ("Para mudar {what} é preciso o Blender, e não o achei neste computador.", "To change {what} takes Blender, and it is not on this computer."),
    "no_cast": ("Para mudar {what} preciso dos corpos de origem, e não os achei neste computador.", "To change {what} takes the bodies it starts from, and they are not on this computer."),
    "no_place": ("O computador está ocupado com outros trabalhos e não abriu vaga. Tente de novo daqui a pouco.", "The computer is busy with other work and had no room. Try again in a while."),
    "too_long": ("Passou do tempo limite no passo {step} e foi interrompido.", "It took too long at the step {step} and was stopped."),
    "no_disk": ("Faltou espaço no disco.", "The disk is full."),
    "no_memory": ("Faltou memória. Feche algum programa e tente de novo.", "There was not enough memory. Close a program and try again."),
    "no_write": ("Não consegui gravar em {folder}. O arquivo está aberto em outro programa?", "Could not write into {folder}. Is the file open in another program?"),
    "project": ("{folder} é de um projeto ({project}). Escolha outra pasta: aqui nada é gravado dentro do jogo.", "{folder} belongs to a project ({project}). Choose another folder: nothing is written into the game from here."),
    "wrong": ("O arquivo não passou na conferência, por isso não foi entregue: {what}.", "The file did not pass the check, so it was not handed over: {what}."),
    "broken": ("Parou no passo {step} por um erro do programa. O registro ficou guardado.", "It stopped at the step {step} by a fault of the program. The log was kept."),
    "bad_person": ("Este arquivo não é de uma pessoa do editor: {name}.", "This file is not a person of the editor: {name}."),
}
STEPS = {"place": ("Esperando vaga no computador", "Waiting for room on the computer"), "blender": ("Abrindo o Blender", "Opening Blender"), "body": ("Corpo", "Body"), "eyes": ("Olhos", "Eyes"),
         "smile": ("Boca", "Mouth"), "skin": ("Pele", "Skin"), "clothes": ("Roupa", "Clothes"), "worn": ("Acessórios", "Accessories"), "hair": ("Cabelo", "Hair"), "save": ("Gravando", "Writing"),
         "hand": ("Entregando as peças", "Handing over the pieces"),
         "read": ("Abrindo a pessoa", "Opening the person"), "pieces": ("Fazendo as peças novas", "Making the new pieces"), "write": ("Montando o arquivo", "Putting the file together"),
         "check": ("Conferindo", "Checking"), "light": ("Fazendo as versões leves", "Making the light versions")}
# What a word of the document changes, in the parts of a figure (`figure.PARTS`). A word that is not here is of the whole person: their sex, their age, their build.
TOUCHES = {"tone": ("skin",), "scalp": ("skin",), "wrinkles": ("skin",), "freckles": ("skin",), "blush": ("skin",), "makeup": ("skin",), "tattoos": ("skin",), "beard": ("beard", "skin"), "eyes": ("eyes",),
           "brows": ("brows",), "hair": ("hair",), "worn": ("worn",), "outfit.top": ("top",), "outfit.bottom": ("bottom",), "outfit.shoes": ("shoes",)}
# And what changes nothing that a step in Blender or a piece would have to be made for; what is brought from outside (`bring_in.py`) is put on afterwards, straight.
NOTHING = {"base", "name", "job", "shape", "libras_hands", "mix", "kind", "version", "brought"}
OF_PART = {"skin": ("a pele", "the skin"), "beard": ("a barba", "the beard"), "eyes": ("os olhos", "the eyes"), "brows": ("as sobrancelhas", "the brows"), "hair": ("o cabelo", "the hair"),
           "worn": ("os acessórios", "the accessories"), "top": ("a roupa", "the clothes"), "bottom": ("a roupa", "the clothes"), "shoes": ("o calçado", "the shoes"), "whole": ("o tipo de corpo", "the kind of body")}
# The steps in Blender in their order, and which of them one waits for as one ("whole", "body" and "marks" are the body). "own" would put the sliders on; here it has none to
# put on, for they are held back, and it goes by while one waits for the file.
CHAIN = {"whole": "body", "body": "body", "marks": "body", "eyes": "eyes", "smile": "smile", "skin": "skin", "clothes": "clothes", "worn": "worn", "hair": "hair", "own": "save"}
# What the steps after the body make, each group by itself: the parts of a figure, the steps for it, and the words of the document these go by besides what the body is made of.
GROUPS = {"head": (("skin", "beard", "eyes", "brows", "lashes", "mouth"), ("eyes", "smile", "skin"), ("tone", "eyes", "brows", "beard", "scalp", "wrinkles", "freckles", "blush", "makeup", "tattoos")),
          "clothes": (("top", "bottom", "shoes"), ("clothes",), ("outfit",)),
          "worn": (("worn",), ("worn",), ("worn", "hair", "outfit")),
          "hair": (("hair",), ("hair",), ("hair", "scalp", "worn", "outfit"))}
# To be raised when `some_groups` hands something else over: what was kept from before is then made again.
WAY = 1
# Skin nearer than this to where the file has it is where it was (metres); a head that is further off is another one, and nothing made on it fits.
SAME_SKIN, OTHER_HEAD = 0.0005, 0.0015
OTHER_BODY = 3
# A run that takes longer than this hangs (seconds). A body in Blender once took 27 minutes, on a PC that did six other things: it is kept as soon as it is made, so who is
# stopped after that and tried again goes on from there.
LONGEST = {"chain": 1800, "straight": 900}
NO_PLACE, TOO_LONG = 75, 124
KEPT_BYTES, KEPT_SCENES = 400e6, 300e6
JPEG = 92


# ---- the file: a figure with sliders and other pieces, written into a copy of the GLB it was read from

def readily():
    """`toon_glb` with numbers read where they lie. That file copies the whole stretch of a clip for each of its two hundred lists, which is half the time of a run here; and what
    is written in it is part of the name of every body the chain has kept, so it stays as it is and only this program reads faster."""
    places.tools()
    import toon_glb

    def view(doc, binary, index, offset, dtype, width, count):
        layout, size = doc["bufferViews"][index], np.dtype(dtype).itemsize
        return np.ndarray((count, width), dtype, binary, layout.get("byteOffset", 0) + offset, (layout.get("byteStride") or size * width, size)).copy()

    toon_glb.view = view
    return toon_glb


def to_file(points):
    """Blender's axes (z up, the face to -y) as a GLB has them (y up, the face to +z)."""
    points = np.asarray(points)
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


class Sheet:
    """A GLB that is being written: what is added gets a number, as the format wants it. `source` is the pair (JSON, bytes) of the file that materials and images come from."""

    def __init__(self, source):
        self.source, self.binary, self.known = source, bytearray(), {}
        self.doc = {"asset": {"version": "2.0", "generator": "MakeHuman 2, cartoon editor"}, "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}], "meshes": [], "materials": [],
                    "textures": [], "images": [], "samplers": copy.deepcopy(source[0].get("samplers", []))}

    def stretch(self, data):
        """Bytes of their own, at a place that four divides."""
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary.extend(data)
        return len(self.doc["bufferViews"]) - 1

    def numbers(self, values, kind, dtype, bounds=False):
        """A list of numbers (`kind` as the format calls it: "VEC3"); `bounds`: with the least and the greatest of each column, as it wants them for places."""
        import toon_glb
        values = np.ascontiguousarray(values, dtype).reshape(len(values), -1)
        entry = {"bufferView": self.stretch(values.tobytes()), "componentType": next(code for code, found in toon_glb.TYPES.items() if found == np.dtype(dtype).type), "count": len(values), "type": kind}
        if bounds:
            entry["min"], entry["max"] = values.min(axis=0).astype(float).tolist(), values.max(axis=0).astype(float).tolist()
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1

    def moves(self, there, ways, count, kind):
        """What a shape key does (`kind`: "POSITION" or "NORMAL"): only the points it moves, if that is shorter; nothing at all if it moves none."""
        import toon_glb
        ways = np.asarray(ways, np.float32).reshape(-1, 3)
        far = np.linalg.norm(ways, axis=1) >= toon_glb.STILL[kind]
        there, ways = np.asarray(there, np.int64)[far], ways[far]
        order = np.argsort(there)
        there, ways = there[order], ways[order]
        entry, small = {"componentType": 5126, "count": count, "type": "VEC3"}, count <= 65535
        if len(there) * (12 + (2 if small else 4)) >= 12 * count:
            whole = np.zeros((count, 3), np.float32)
            whole[there] = ways
            entry["bufferView"] = self.stretch(whole.tobytes())
        elif len(there):
            entry["sparse"] = {"count": len(there), "indices": {"bufferView": self.stretch(there.astype(np.uint16 if small else np.uint32).tobytes()), "componentType": 5123 if small else 5125},
                               "values": {"bufferView": self.stretch(ways.tobytes())}}
        if kind == "POSITION":
            rest = np.zeros((1 if len(there) < count else 0, 3), np.float32)
            entry["min"], entry["max"] = (edge(np.concatenate([ways, rest]), axis=0).astype(float).tolist() for edge in (np.min, np.max))
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1

    def once(self, key, make):
        if key not in self.known:
            self.known[key] = make()
        return self.known[key]

    def texture(self, index):
        """A texture of the file it comes from, with its image as it was, byte for byte."""
        doc, binary = self.source

        def image(number):
            told = {word: value for word, value in doc["images"][number].items() if word != "bufferView"}
            layout = doc["bufferViews"][doc["images"][number]["bufferView"]]
            start = layout.get("byteOffset", 0)
            self.doc["images"].append({**told, "bufferView": self.stretch(bytes(binary[start:start + layout["byteLength"]]))})
            return len(self.doc["images"]) - 1

        def make():
            told = doc["textures"][index]
            self.doc["textures"].append({**told, "source": self.once(("image", told["source"]), lambda: image(told["source"]))})
            return len(self.doc["textures"]) - 1
        return self.once(("texture", index), make)

    def painted(self, pixels, name, only=None):
        """An image somebody made (h x w x 3 or 4, red first), as a texture: a JPEG, or a PNG if something of it is seen through. `only`: a function that takes out of it what is
        wanted. The colours of a JPEG are kept as fine as its light: red letters on yellow have no other edge."""
        def make():
            import cv2
            found = np.ascontiguousarray(pixels if only is None else only(pixels))
            clear = found.shape[2] == 4 and (found[:, :, 3] < 255).any()
            kind, turned = (".png", cv2.cvtColor(found, cv2.COLOR_RGBA2BGRA)) if clear else (".jpg", cv2.cvtColor(found[:, :, :3], cv2.COLOR_RGB2BGR))
            data = cv2.imencode(kind, turned, [] if clear else [cv2.IMWRITE_JPEG_QUALITY, JPEG, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()
            self.doc["images"].append({"bufferView": self.stretch(data), "mimeType": "image/png" if clear else "image/jpeg", "name": name})
            if not self.doc["samplers"]:
                self.doc["samplers"].append({"magFilter": 9729, "minFilter": 9987})
            self.doc["textures"].append({"sampler": 0, "source": len(self.doc["images"]) - 1})
            return len(self.doc["textures"]) - 1
        return self.once(("pixels", id(pixels), name.rsplit("-", 1)[-1]), make)

    def copied(self, told):
        """Something of the JSON of a material, with every texture that is named in it brought over."""
        if isinstance(told, dict):
            return {word: {**value, "index": self.texture(value["index"])} if word.endswith("Texture") else self.copied(value) for word, value in told.items()}
        return [self.copied(one) for one in told] if isinstance(told, list) else told

    def material(self, piece, before=None, told=None):
        """The material of a piece. Of one that comes from the file (`before` the piece as it was there, `told` its material) only what is another now is written anew."""
        out = self.copied(told) if told else {"name": piece.name}
        paint = out.setdefault("pbrMetallicRoughness", {"metallicFactor": 0})
        for word, pixels, old, holder in (("baseColorTexture", piece.image, before and before.image, paint), ("normalTexture", piece.relief, before and before.relief, out)):
            if pixels is not old:
                holder.pop(word, None)
                if pixels is not None:
                    holder[word] = {"index": self.painted(pixels, f"{piece.name}-{'relevo' if word == 'normalTexture' else 'cor'}", (lambda all_: all_[:, :, :3]) if word == "normalTexture" else None)}
                if word == "normalTexture":
                    # The fourth value of a relief says how rough it is there (`figure.rough_too`); the format has that in the green of a map of its own.
                    paint.pop("metallicRoughnessTexture", None)
                    if pixels is not None and pixels.shape[2] == 4:
                        paint["metallicRoughnessTexture"] = {"index": self.painted(pixels, f"{piece.name}-brilho", lambda all_: np.dstack([0 * all_[:, :, 3], all_[:, :, 3], 0 * all_[:, :, 3]]))}
        for word, value, old, silent, holder in (("baseColorFactor", list(map(float, piece.tint)), before and list(map(float, before.tint)), [1.0] * 4, paint), ("roughnessFactor", float(piece.rough), before and before.rough, 1.0, paint),
                                                 ("doubleSided", bool(piece.two_sided), before and before.two_sided, False, out), ("alphaMode", piece.seen_through or "OPAQUE", before and (before.seen_through or "OPAQUE"), "OPAQUE", out)):
            if value != old:
                holder.pop(word, None)
                if value != silent:
                    holder[word] = value
        if out.get("alphaMode") != "MASK":
            out.pop("alphaCutoff", None)
        if before is None or piece.gloss != before.gloss:
            out.setdefault("extensions", {}).setdefault("KHR_materials_specular", {})["specularFactor"] = float(piece.gloss)
        if piece.glow != (before.glow if before else 0.0) or piece.glow and piece.image is not before.image:
            # It shines in its own colours.
            for word in ("emissiveFactor", "emissiveTexture"):
                out.pop(word, None)
            if piece.glow:
                out["emissiveFactor"] = [float(piece.glow) * float(one if piece.image is None else 1.0) for one in piece.tint[:3]]
                if "baseColorTexture" in paint:
                    out["emissiveTexture"] = dict(paint["baseColorTexture"])
        self.doc["materials"].append(out)
        return len(self.doc["materials"]) - 1


def laid(figure, values):
    """The figure with the sliders at `values` as the screen has it: all its `points` and `normals`, its `joints`, and how far a clip slides it (`stride`)."""
    from core.toon.figure import Shaped, length_one, shape_rules, turned
    rules, whole = shape_rules(), figure.whole
    shaped = Shaped(figure, rules.SLIDERS)
    values = {name: float(value) for name, value in values.items() if value and name in rules.SLIDERS}
    points, joints = shaped.at(values)
    normals = turned(whole.normals, whole.facing, whole.surface.facing(points)) if values else whole.normals
    return SimpleNamespace(points=points, normals=length_one(normals).astype(np.float32), joints=joints, stride=shaped.stride(values), values=values, shaped=shaped)


def rested(bones, joints):
    """The skeleton with its joints at those places (Blender's axes), each keeping the heading it has: (its matrices in the world, what each is slid by against its parent)."""
    lying = bones.lying.copy()
    lying[:, :3, 3] = to_file(joints)
    over = np.where((bones.parent < 0)[:, None, None], bones.over, lying[bones.parent])
    return lying, np.einsum("jab,jb->ja", np.linalg.inv(over[:, :3, :3]), lying[:, :3, 3] - over[:, :3, 3])


def origins(source, figure):
    """Which mesh and which part of it each piece of the file is: {number of the piece in memory: (number of the node, number of the primitive)}."""
    found, left = {}, {}
    for index, node in enumerate(source[0]["nodes"]):
        if "mesh" in node and "skin" in node:
            left.setdefault(node.get("name", ""), []).extend((index, number) for number in range(len(source[0]["meshes"][node["mesh"]]["primitives"])))
    for pieces in figure.own.values():
        for piece in pieces:
            found[id(piece)] = left[piece.name.split("+")[0]].pop(0)
    return found


def groups(source, figure):
    """The pieces as the meshes of the file: [(its node in the file it comes from or None, [pieces])]. A mesh has one piece for each of its materials."""
    of, known = origins(source, figure), {}
    named = {piece.name: of[id(piece)][0] for pieces in figure.own.values() for piece in pieces}
    for piece in figure.pieces:
        known.setdefault(piece.name.split("+")[0], []).append(piece)
    order = lambda entry: (named.get(entry[1][0].name, len(source[0]["nodes"])))
    return sorted(((named.get(pieces[0].name), pieces) for pieces in known.values()), key=order)


class Frame:
    """A GLB with everything of a person but the meshes: skeleton, clips and what lies around them come from `source`, the file (JSON, bytes) that the figure was read from, with
    the joints where they are `seen` (`laid`). Then come the meshes, one after the other, and `write`."""

    def __init__(self, source, figure, seen):
        old, bones = source[0], figure.bones
        self.source, self.figure, self.seen, self.sheet = source, figure, seen, Sheet(source)
        # All nodes that are no mesh stay; the meshes come after them.
        stay = [index for index, node in enumerate(old["nodes"]) if "mesh" not in node]
        number = {index: place for place, index in enumerate(stay)}
        self.nodes = [{**copy.deepcopy(old["nodes"][index]), **({"children": [number[child] for child in old["nodes"][index]["children"] if child in number]} if "children" in old["nodes"][index] else {})} for index in stay]
        for node in self.nodes:
            if not node.get("children", True):
                del node["children"]
        parent = {child: index for index, node in enumerate(old["nodes"]) for child in node.get("children", ())}
        self.above = number.get(next((parent.get(index) for index, node in enumerate(old["nodes"]) if "mesh" in node and "skin" in node), None))
        self.scene = copy.deepcopy(old["scenes"][old.get("scene", 0)])
        self.scene["nodes"] = [number[index] for index in self.scene["nodes"] if index in number]
        lying, self.slides = rested(bones, seen.joints)
        for joint, slide in zip(bones.order, self.slides):
            self.nodes[number[joint]]["translation"] = slide.astype(np.float32).astype(float).tolist()
        binds = np.linalg.inv(lying).transpose(0, 2, 1).reshape(-1, 16)
        self.skin = {word: value for word, value in old["skins"][0].items() if word not in ("joints", "inverseBindMatrices", "skeleton")}
        self.skin.update(joints=[number[joint] for joint in bones.order], inverseBindMatrices=self.sheet.numbers(binds, "MAT4", np.float32))
        if old["skins"][0].get("skeleton") in number:
            self.skin["skeleton"] = number[old["skins"][0]["skeleton"]]

    def primitive(self, taken, triangles, material, moves=None, uv=None):
        """One stroke of the game: the points `taken` of the whole figure, triangles between them (numbers in `taken`), and what the shape keys do: {key: (which of `taken`, ways,
        turns)}, in the order of the names of the mesh. `uv`: other places on the map than the figure has."""
        sheet, whole, seen = self.sheet, self.figure.whole, self.seen
        out = {"attributes": {"POSITION": sheet.numbers(to_file(seen.points[taken]), "VEC3", np.float32, True), "NORMAL": sheet.numbers(to_file(seen.normals[taken]), "VEC3", np.float32),
                              "TEXCOORD_0": sheet.numbers(whole.uv[taken] if uv is None else uv, "VEC2", np.float32), "JOINTS_0": sheet.numbers(whole.bones[taken], "VEC4", np.uint8),
                              "WEIGHTS_0": sheet.numbers(whole.weights[taken], "VEC4", np.float32)},
               "indices": sheet.numbers(np.reshape(triangles, (-1, 1)), "SCALAR", np.uint16 if len(taken) <= 65535 else np.uint32), "material": material}
        for there, ways, turns in (moves or {}).values():
            out.setdefault("targets", []).append({"NORMAL": sheet.moves(there, to_file(turns), len(taken), "NORMAL"), "POSITION": sheet.moves(there, to_file(ways), len(taken), "POSITION")})
        return out

    def mesh(self, name, primitives, keys=(), origin=None):
        """A mesh with the names of its shape keys, and the node it hangs on. `origin`: the number of the node in the old file that it stands for, whose other words it keeps."""
        old = self.source[0]
        told = old["nodes"][origin] if origin is not None else {}
        mesh = {word: value for word, value in old["meshes"][told["mesh"]].items() if word not in ("primitives", "weights", "extras")} if told else {"name": name}
        extras = {word: value for word, value in (old["meshes"][told["mesh"]].get("extras", {}) if told else {}).items() if word != "targetNames"}
        mesh["primitives"] = primitives
        if keys:
            mesh.update(extras={**extras, "targetNames": list(keys)}, weights=[0.0] * len(keys))
        elif extras:
            mesh["extras"] = extras
        self.sheet.doc["meshes"].append(mesh)
        self.nodes.append({**{word: value for word, value in told.items() if word not in ("mesh", "skin", "children", "translation", "rotation", "scale", "matrix")}, "name": told.get("name", name),
                           "mesh": len(self.sheet.doc["meshes"]) - 1, "skin": 0})
        (self.scene["nodes"] if self.above is None else self.nodes[self.above].setdefault("children", [])).append(len(self.nodes) - 1)

    def write(self, path):
        import toon_glb
        sheet, doc = self.sheet, self.sheet.doc
        doc.update(scene=0, scenes=[self.scene], nodes=self.nodes, skins=[self.skin])
        used = sorted(set(re.findall(r'"(KHR_[a-z_]+)"', json.dumps([doc["materials"], doc["textures"]]))))
        if used:
            doc["extensionsUsed"] = used
        toon_glb.named_for_the_player(doc)
        toon_glb.keyed_for_the_player(doc)
        toon_glb.add_clips(doc, sheet.binary, clips_of(self.source, self.figure.bones, self.slides, self.seen.stride))
        for word in ("textures", "images", "samplers"):
            if not doc[word]:
                del doc[word]
        half = Path(f"{path}.part")
        toon_glb.write(str(half), doc, sheet.binary)
        os.replace(half, path)


def written(path, figure, seen, source, hands=1.0):
    """Writes the figure as it is `seen` (`laid`) as a GLB. `source` is the pair (JSON, bytes) it was read from: skeleton, clips, materials and images that did not change go
    over as they are, and what its `asset.extras` say; `hands`: how many times as large those are by the word `libras_hands`, which the file then says too. Gives back what every mesh of the file should hold when it is read again, for `far_off`: [(name, points, {key: moves})]."""
    frame, old, whole = Frame(source, figure, seen), source[0], figure.whole
    spans = {id(piece): (points, triangles) for piece, points, triangles in whole.spans}
    of = origins(source, figure)
    before, wanted = {piece.name: piece for pieces in figure.own.values() for piece in pieces}, []
    for origin, pieces in groups(source, figure):
        keys, primitives = list(dict.fromkeys(key for piece in pieces for key in piece.keys)), []
        for piece in pieces:
            points, triangles = spans[id(piece)]
            corners = whole.triangles[triangles] - points.start
            if not len(corners):
                continue
            # Skin that lies under a garment and is in no triangle is left out.
            used, place = np.unique(corners), np.full(points.stop - points.start, -1)
            place[used] = np.arange(len(used))
            mine, moves = before.get(piece.name), {}
            node, part = of.get(id(mine), (None, None))
            for key in keys:
                there, ways, turns = seen.shaped.moves(piece, key, seen.values) if key in piece.keys else (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)))
                stays = place[there] >= 0
                moves[key] = place[there][stays], np.asarray(ways)[stays], np.asarray(turns)[stays]
            material = frame.sheet.material(piece, mine, old["materials"][old["meshes"][old["nodes"][node]["mesh"]]["primitives"][part]["material"]] if mine is not None else None)
            primitives.append(frame.primitive(points.start + used, place[corners], material, moves))
            wanted.append((piece.name.split("+")[0], to_file(seen.points[points.start + used]).astype(np.float32), {key: (there, to_file(ways)) for key, (there, ways, _) in moves.items()}))
        if primitives:
            frame.mesh(pieces[0].name.split("+")[0], primitives, keys, origin)
    if "extras" in old["asset"]:
        frame.sheet.doc["asset"]["extras"] = copy.deepcopy(old["asset"]["extras"])
    if hands != 1:
        import toon_glb
        toon_glb.tell_hands(frame.sheet.doc, hands)
    frame.write(path)
    return wanted


def clips_of(source, bones, slides, stride):
    """The clips of the file as `toon_glb.add_clips` takes them, for a skeleton whose joints rest elsewhere (`rested`): each is slid from its new rest by as much as before from
    the old one, and the whole figure by `stride` times as much."""
    import toon_glb
    number, rest, out = {name: place for place, name in enumerate(bones.full)}, bones.rest[1], {}
    for clip in source[0].get("animations", ()):
        channels = out[clip["name"]] = []
        for (joint, path), (times, values, way) in toon_glb.clip_table(*source, clip).items():
            if path == "translation" and joint in number:
                place = number[joint]
                values = slides[place] + (stride if bones.parent[place] < 0 else 1.0) * (np.asarray(values, float) - rest[place])
            channels.append((joint, path, times, values, way))
    return out


# ---- whether it is what the screen showed, and what came out

def far_off(path, wanted, figure, seen, some=None):
    """How far the file is from the screen, in millimetres: (on average, at most), over all points at rest, in every expression and in `some` moments of the clips (`moments`)."""
    import toon_glb
    from core.toon.figure import Figure
    doc, binary = toon_glb.read(str(path))
    body, gaps = toon_glb.character((doc, binary)), []
    if [mesh.name for mesh in body.meshes] != [toon_glb.PLAYER_NODES.get(name, name) for name, _, _ in wanted]:
        raise ValueError("the file has other meshes than it should")
    for mesh, (_, points, moves) in zip(body.meshes, wanted):
        gaps.append(np.linalg.norm(to_file(mesh.points) - points, axis=1))
        for number, key in enumerate(mesh.shapes):
            if key in moves:
                there, ways = moves[key]
                now = toon_glb.accessor(doc, binary, mesh.primitive["targets"][number]["POSITION"]).astype(float)
                now = np.einsum("vab,vb->va", mesh.turn, now)
                now[there] -= ways
                gaps.append(np.linalg.norm(now[np.abs(now).max(axis=1) > 0], axis=1))
    back = Figure.read(path, images=False)
    joints = np.linalg.norm(back.bones.at_rest - seen.joints, axis=1).max()
    few = np.arange(0, len(figure.whole.points), 7)
    points, bones, weights = seen.points[few], figure.whole.bones[few], figure.whole.weights[few]
    for clip, time_ in moments(figure, 4) if some is None else some:
        both = [np.einsum("vk,vkab->vab", weights, one[bones]) for one in (figure.pose(clip, time_, seen.joints, seen.stride), back.pose(clip, time_))]
        gaps.append(np.linalg.norm(np.einsum("vab,vb->va", (both[0] - both[1])[:, :3, :3], points) + (both[0] - both[1])[:, :3, 3], axis=1))
    every = np.concatenate(gaps)
    return round(1000 * float(every.mean()), 4), round(1000 * float(max(every.max(), joints)), 4)


# Cloth this far under the skin is cloth the skin came through, and nearer than the second nobody sees it (metres). What has cloth over it as well is not seen either.
UNDER, NOT_SEEN, OVER = 0.008, 0.0005, 0.05
# As much skin as this over the cloth is told of (square centimetres), unless there was as much before.
SEEN_CM2 = 1.0


def struck(starts, ways, corners, near, low, high):
    """For each ray (n x 3, its way of length one) whether one of its triangles (`near`, n x k numbers in `corners`, or their count for none) lies on it from `low` to `high`."""
    from core.toon.figure import cross
    ray, triangle = np.nonzero(near < len(corners))
    triangle = near[ray, triangle]
    a, way = corners[triangle, 0], ways[ray]
    s = starts[ray] - a
    # Most are thrown out by their plane alone: it is not met between `low` and `high`.
    ab, ac = corners[triangle, 1] - a, corners[triangle, 2] - a
    flat = cross(ab, ac)
    along = (way * flat).sum(axis=1)
    far = -(s * flat).sum(axis=1) / np.where(np.abs(along) > 1e-14, along, np.inf)
    some = np.flatnonzero((far > low) & (far < high))
    s, ab, ac, way, along = s[some], ab[some], ac[some], way[some], along[some]
    turned = cross(s, way)
    u, v = -(ac * turned).sum(axis=1) / along, (ab * turned).sum(axis=1) / along
    out = np.zeros(len(starts), bool)
    out[ray[some[(u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0001)]]] = True
    return out


def comes_through(figure, points, where=None):
    """How much skin stands out of the cloth that should lie over it (square centimetres), for each garment: {name: cm2}. Skin that has cloth just beneath it has come through
    it. Hands are left out: a finger is as thin as what is looked for, and lies on what it touches. `where`, a dict, is told which way most of it looks: {name: (x, y, z)}."""
    from scipy.spatial import cKDTree
    from core.toon.figure import length_one
    whole, out = figure.whole, {}
    skins = [span for span in whole.spans if span[0].part == "skin"]
    clothes = [(piece, triangles) for piece, _, triangles in whole.spans if piece.part in ("top", "bottom", "shoes") and triangles.stop > triangles.start]
    if not skins or not clothes:
        return out
    hands = np.array(["Hand" in name for name in figure.bones.names]) if figure.bones else np.zeros(256, bool)
    _, mine, drawn = skins[0]
    ways = length_one(whole.surface.facing(points))
    corners = whole.triangles[drawn]
    size = np.linalg.norm(np.cross(points[corners[:, 1]] - points[corners[:, 0]], points[corners[:, 2]] - points[corners[:, 0]]), axis=1) / 2
    area = np.bincount(corners.ravel(), np.repeat(size / 3, 3), minlength=len(points))[mine]
    skin, way = points[mine], ways[mine]
    here = np.flatnonzero((area > 0) & ~hands[whole.bones[mine][:, 0]])
    cloth = [points[whole.triangles[triangles]].astype(float) for _, triangles in clothes]
    every = np.concatenate(cloth)
    middles, reach = every.mean(axis=1), float(np.percentile(np.linalg.norm(every - every.mean(axis=1, keepdims=True), axis=2).max(axis=1), 99))
    all_ = cKDTree(middles)
    here = here[np.isfinite(all_.query(skin[here], distance_upper_bound=UNDER + reach)[0])]
    for (piece, _), part in zip(clothes, cloth):
        near = cKDTree(part.mean(axis=1)).query(skin[here], k=min(24, len(part)), distance_upper_bound=UNDER + reach)[1].reshape(len(here), -1)
        found = here[struck(skin[here], -way[here], part, near, NOT_SEEN, UNDER)]
        if len(found):
            near = all_.query(skin[found], k=min(48, len(every)), distance_upper_bound=OVER)[1].reshape(len(found), -1)
            found = found[~struck(skin[found], way[found], every, near, 0.0, OVER)]
        out[piece.name] = round(1e4 * float(area[found].sum()), 2)
        if where is not None:
            where[piece.name] = (area[found, None] * way[found]).sum(axis=0)
    return out


def moments(figure, count=6):
    """Some moments of the clips, as unlike each other as there are: [(clip, seconds)]. Which clips a file has, and how they are called, nobody needs to know."""
    found, looks = [], []
    for clip in figure.clips:
        for part in (0.0, 0.3, 0.6):
            time_ = part * figure.clip(clip).length
            at = np.einsum("jab,jb->ja", figure.pose(clip, time_)[:, :3, :3], figure.bones.at_rest) + figure.pose(clip, time_)[:, :3, 3]
            found.append((clip, round(time_, 3)))
            looks.append((at - at[0]).ravel())
    if not found:
        return []
    looks = np.array(looks)
    chosen = [0]
    far = np.linalg.norm(looks - looks[0], axis=1)
    while len(chosen) < min(count, len(found)):
        chosen.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(looks - looks[chosen[-1]], axis=1))
    return [found[place] for place in chosen]


def through_in(figure, seen, some):
    """The same in some moments of the clips: how much it is at the worst of them, through which garment (and which part of `figure.PARTS` that is), in which clip and when, and
    whether one sees it from behind."""
    parts, worst = {piece.name: piece.part for piece, _, _ in figure.whole.spans}, {"cm2": 0.0, "piece": "", "part": "", "clip": "", "at": 0.0, "behind": False}
    for clip, time_ in some or [("", 0.0)]:
        points, where = figure.posed(figure.pose(clip, time_, seen.joints, seen.stride), seen.points), {}
        for name, much in comes_through(figure, points, where).items():
            if much > worst["cm2"]:
                worst = {"cm2": much, "piece": name, "part": parts[name], "clip": clip, "at": time_, "behind": bool(where[name][1] > 0)}
    return worst


def as_it_was(base, first):
    """(the `moments` of the one somebody started from, how much of their skin came through in these before anything was changed): measured once and kept."""
    file = OUT / "antes" / f"{Path(base).stem}-{stamp(base)}.json"
    try:
        told = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        some = moments(first)
        told = {"moments": some, "before": through_in(first, laid(first, {}), some)}
        save(file, told)
    return [tuple(one) for one in told["moments"]], told["before"]


def report_of(path, base, own_shape):
    """What came out, for the window: size, triangles, calls (how often the game has to draw for one person), clips, expressions, bones, and what the check of the game's files
    says is wrong (`toon_glb.check`) against the person it was started from."""
    import toon_glb
    doc = toon_glb.read(str(path))[0]
    wrong, said = toon_glb.check(str(base), str(path))
    if own_shape:
        # Somebody made them taller or smaller on purpose, and `far_off` has looked at every point.
        wrong = [line for line in wrong if not line.startswith("the stature went")]
    return {"mb": round(Path(path).stat().st_size / 1e6, 1), "triangles": sum(toon_glb.triangles_of(doc).values()), "calls": sum(len(mesh["primitives"]) for mesh in doc["meshes"]),
            "clips": len(doc.get("animations", ())), "expressions": len({key for keys in toon_glb.shape_names(doc).values() for key in keys}), "bones": len(doc["skins"][0]["joints"]), "wrong": wrong, "said": said}


# ---- straight: this file as a program of its own

@contextlib.contextmanager
def step(name):
    """Tells who listens when a step begins and what it took."""
    began = time.time()
    print("STEP", name, flush=True)
    yield
    print("STEP", name, "done in", round(time.time() - began, 2), "s", flush=True)


def straight(document, result, on=None, groups=()):
    """A person from the finished one they were started from, or from `on`, what the chain made of the same document; `groups`: the files of what it made of GROUPS alone. Writes the
    GLB, and beside it `<result>.report.json`."""
    toon_glb = readily()
    from core.toon import bring_in
    from core.toon.figure import Figure
    from core.toon.workshop import Workshop, makers
    with step("read"):
        person = Person.read(document)
        base = places.glb(person.get("base"))
        first = Figure.read(base, images=on is None)
        figure = first if on is None else Figure.read(on)
        source = toon_glb.read(str(base if on is None else on))
        start = Person.start(person.get("base"))
        if on is not None:
            start = with_words(start, person)
            if not touched(person, Person.start(person.get("base"))) & {"whole"}:
                # The screen reads the marks the sliders go by off the person one started from, with the clothes and the shoes these had on.
                figure.marks = first.marks
    with step("pieces"):
        shop = Workshop(figure, start, bring_in.along(makers()))
        for path in groups:
            print("   from the chain:", Path(path).stem.partition("-")[0], flush=True)
            for part, pieces in handed(figure, path).items():
                figure.put(part, bring_in.Along.with_brought(part, person, figure, lambda pieces=pieces: pieces))
                if part in shop.makers:
                    shop.made[part] = person.copy()
        for part in shop.wanted(person):
            print("  ", part, flush=True)
            pieces = shop.makers[part].make(part, person, figure, False)
            figure.put(part, pieces)
    with step("write"):
        seen = laid(figure, person.drawn())
        wanted = written(result, figure, seen, source, person.hands())
    with step("check"):
        told = report_of(result, base if on is None else on, bool(seen.values) or any(piece.lift for piece in figure.pieces))
        some, told["before"] = as_it_was(base, first)
        told["mm"], told["most_mm"] = far_off(result, wanted, figure, seen, some[:4])
        if told["mm"] > 1.0:
            told["wrong"].append(f"the points are {told['mm']} mm from those on the screen")
        told["through"] = through_in(figure, seen, some)
        told["brought"] = bring_in.notes(person, figure)
    said(result, told)
    return told


class OtherBody(Exception):
    """What the chain has made was made on another body than the file has: its generators have changed since the file was written."""


def handed(figure, path):
    """What the chain made of one of GROUPS (`some_groups`), as pieces of this figure: {part: pieces}. Garments bring along what they do to the skin beneath them, as those of
    `core/toon/parts` do; of a skin only the paint is taken, for its shape and its expressions are those the file has."""
    from core.toon.figure import Figure
    told = dict(np.load(path))
    group, names = str(told["group"]), [str(name) for name in told["names"]]
    number = {name: place for place, name in enumerate(figure.bones.names)}
    # In high heels the whole body stands higher. A piece is told as it is on the figure of the file, and the shoe says how much higher that stands in it.
    steps = np.zeros((len(number), 3))
    for name, there in zip(names, told["joints"]):
        steps[number[name]] = there - figure.bones.at_rest[number[name]]
    up = np.array([0.0, 0.0, steps[number["Hips"]][2]])
    pieces, near = [], beneath(figure.own["skin"][0], told, figure.joints["Hips"][2]) if "bare" in told else None
    if Path(path).with_suffix(".glb").is_file():
        there = Figure.read(Path(path).with_suffix(".glb"))
        of = np.array([number[name] for name in there.bones.names], np.uint8)
        for piece in there.pieces:
            piece.points, piece.bones = (piece.points - up).astype(np.float32), of[piece.bones]
            piece.keys = {key: tuple(move) for key, move in piece.keys.items()}
            pieces.append(piece)
    out = {part: [piece for piece in pieces if piece.part == part] for part in GROUPS[group][0]}
    if group == "head":
        skin = figure.own["skin"][0]
        same_moves(skin, told, near)
        paint = out.pop("skin")[0]
        out["skin"] = [replace(skin, **{word: getattr(paint, word) for word in ("image", "relief", "tint", "rough", "gloss", "glow")}), *figure.own["skin"][1:]]
    if group == "clothes" and any(out.values()):
        skin, garments = figure.own["skin"][0], [found for found in out.values() if found]
        shared_out(skin, garments, *under_the_clothes(skin, told, near, up))
        shoe = next(iter(out["shoes"]), garments[0][0])
        shoe.lift = float(up[2]) if abs(up[2]) > 1e-5 else 0.0
        shoe.joints = {name: tuple(step - up) for name, step in zip(figure.bones.names, steps) if np.abs(step - up).max() > 1e-5}
    return out


def beneath(skin, told, hips):
    """Which point of the body in Blender each point of a skin is: the one at the same place of the map, and of several there the one that lies nearest. Raises OtherBody if it is
    not the same body: a head and a neck are never under a garment, so they lie where they lay."""
    from scipy.spatial import cKDTree
    lower = np.array([0.0, 0.0, hips - told["hips"]])
    rows = lambda uv, points: np.concatenate([1000.0 * uv, points], axis=1)
    near = cKDTree(rows(told["uv"], told["bare"] + lower)).query(rows(skin.uv, skin.points))[1]
    if np.abs(told["uv"][near] - skin.uv).max() > 1e-4:
        raise OtherBody("its map is another")
    far = np.linalg.norm(told["bare"][near] + lower - skin.points, axis=1)[told["head"][near]]
    if len(far) and np.percentile(far, 99) > OTHER_HEAD:
        raise OtherBody(f"its head is {1000 * np.percentile(far, 99):.1f} mm off")
    return near


def under_the_clothes(skin, told, near, up):
    """(how far the garments take in each point of that skin, which of its triangles they hide)."""
    now = told["points"][near] - up
    steps = now - skin.points
    # What no garment has touched, neither the new ones nor those the file has on, stays just where the file has it.
    untouched = np.abs(told["points"] - told["bare"] - (0, 0, told["raised"])).max(axis=1)[near] < 1e-5
    steps[untouched & (np.linalg.norm(steps, axis=1) < SAME_SKIN)] = 0
    rows = lambda triangles: {tuple(row) for row in np.sort(triangles, axis=1).tolist()}
    there, mine = rows(told["triangles"]), np.sort(near[skin.triangles], axis=1).tolist()
    if there - {tuple(row) for row in mine} - rows(told["sewn"]):
        raise OtherBody("the file has not all of the skin the new clothes show")
    return steps.astype(np.float32), np.array([tuple(row) not in there for row in mine])


def shared_out(skin, garments, tucks, hides):
    """To each garment what it does itself to the skin beneath, that is where it lies nearest (as `Figure.undress` has it): so another thing can take the place of one of them."""
    from scipy.spatial import cKDTree
    trees = [cKDTree(np.concatenate([piece.points for piece in pieces])) for pieces in garments]
    nearest = lambda places_: np.stack([tree.query(places_)[0] for tree in trees]).argmin(axis=0)
    by_point, by_triangle = nearest(skin.points), nearest(skin.points[skin.triangles].mean(axis=1))
    for number, pieces in enumerate(garments):
        pieces[0].tucks, pieces[0].hides = tucks * (by_point == number)[:, None], hides & (by_triangle == number)


def same_moves(skin, told, near):
    """Raises OtherBody if the expressions of the body in Blender are not those the skin of the file has."""
    place = np.full(len(told["bare"]), -1)
    place[near] = np.arange(len(near))
    few = told["few"]
    here = place[few] >= 0
    for key, moves in zip(told["keys"], told["moves"]):
        if str(key) in skin.keys:
            there, ways, _ = skin.keys[str(key)]
            mine = np.zeros((len(skin.points), 3))
            mine[there] = ways
            far = np.linalg.norm(mine[place[few[here]]] - moves[here], axis=1).max(initial=0.0)
            if far > 2 * OTHER_HEAD:
                raise OtherBody(f"its {key} goes {1000 * far:.1f} mm elsewhere")


def said(result, told):
    """What came out, for whoever started this program: beside the result, and in the log."""
    Path(f"{result}.report.json").write_text(json.dumps(told, ensure_ascii=False), encoding="utf-8")
    print("REPORT", json.dumps(told, ensure_ascii=False), flush=True)


def with_words(start, person):
    """The person one started from, saying of all that the chain has made what the new one says."""
    out = person.copy()
    out.words = {word: value for word, value in out.words.items() if word not in ("shape", "libras_hands", "brought")}
    return out


# ---- the chain: this file as a script in Blender

def in_blender(words):
    """`tools/toon_pilot.py`, asked for a person of the editor, without a line of it changed: the bodies it has kept are kept under the text of that file. What the sliders say is
    held back from it. No step of it goes by them, but a person who has some would count as another one, whose body has to be made anew: ten to thirty minutes."""
    sys.path.insert(0, os.environ["TOON_TOOLS"])
    import toon_people
    import toon_pilot
    known = toon_pilot.somebody

    def somebody(name):
        who = {word: value for word, value in known(name).items() if word not in ("shape", "libras_hands", "mix", "brought")}
        begun = toon_people.person(who.get("begun", "")) or {}
        # By the name the freckles are sown: who only calls somebody by another name keeps theirs.
        return {**who, "name": begun.get("name", who.get("name", ""))}

    toon_pilot.somebody = somebody
    if "--groups" in words:
        words, told = taken_out(words, ("--groups", "--garments"))
        some_groups(toon_pilot, words, told["--groups"].split(","), told["--garments"])
    else:
        toon_pilot.main(words)


def taken_out(words, names):
    """(the words without those, {name: the word after it})."""
    told, words = {}, list(words)
    for name in names:
        if name in words:
            place = words.index(name)
            told[name] = words[place + 1]
            del words[place:place + 2]
    return words, told


def some_groups(pilot, words, groups, garments):
    """Makes only these of GROUPS, on the head of the person as it is kept, and lays each down by itself beside the result: `clothes.glb` with the meshes and `clothes.npz` with
    where the joints and the skin are now. The body with all its expressions, which takes longer to write than all the rest, stays inside. `garments`: the GLB that has what they
    have on, for who gets no new clothes: a necklace lies on them, and long hair."""
    source, result, asked = pilot.options(words)
    scene = head_of(pilot)(source, asked, "head" in groups)
    print("OPEN", scene.name, scene.kind, flush=True)
    helper = pilot.step_module("stand_in")
    if helper:
        helper.prepare(scene)
    pilot.chain(scene, pilot.OF_RIO[:pilot.OF_RIO.index(pilot.HEAD) + 1])
    # From here on nothing is there that was kept.
    scene.begun, bare, hips = "", scene.points(scene.body), scene.joints()
    sides = {tuple(row) for row in np.sort(scene.triangles(scene.body)[0], axis=1).tolist()}
    if "clothes" in groups:
        pilot.chain(scene, ["clothes"])
    elif {"worn", "hair"} & {*groups}:
        dressed(pilot, scene, garments)
    if {"worn", "hair"} & {*groups}:
        # Hair goes under the hat, so what is worn has to be there first.
        pilot.chain(scene, ["worn", *(["hair"] if "hair" in groups else [])])
    with step("hand"):
        going = {"head": lambda: [obj for obj in scene.meshes if obj not in (*scene.hair, *scene.garments, *scene.worn)], "clothes": lambda: scene.garments, "worn": lambda: scene.worn, "hair": lambda: scene.hair}
        # The normals, as the chain works them out last of all; those of what stays here are nobody's affair, and the body, of which only the paint goes out, has the most.
        out = {obj.name for group in groups for obj in going[group]()} - {scene.body.name}
        scene._was = {name: was for name, was in scene._was.items() if name in out}
        scene.finish()
        joints = scene.joints()
        short = {name.split(":")[-1]: name for name in joints}
        # The head last, for the body goes with it as a thing without expressions, for the sake of its paint.
        for group in sorted(groups, key=lambda name: name == "head"):
            told = {"group": group, "names": list(short), "joints": np.array([joints[name] for name in short.values()])}
            if group in ("head", "clothes"):
                told.update(skin_told(scene, bare, hips[short["Hips"]][2], joints[short["Hips"]][2], sides, short["Head"]))
            if group == "head":
                few = np.arange(0, len(bare), 8)
                told.update(few=few, keys=scene.keys(scene.body), moves=np.array([scene.shape(scene.body, key)[few] for key in scene.keys(scene.body)], np.float32))
                scene.body.shape_key_clear()
            path, objects = Path(result).with_name(f"{group}.glb"), going[group]()
            if objects:
                handed_over(pilot, scene, path, objects)
            np.savez(path.with_suffix(".npz"), **told)
    print("PILOT ok", scene.name, "groups", ",".join(groups), flush=True)


def head_of(pilot):
    """The `Scene` of the pilot, for `some_groups`: (source, options, whether the head itself is wanted). Who wants clothes or hair alone may have them made on any head of this person
    that was kept, for its colours are no affair of theirs, and more than one of each person is kept: six versions of somebody have six tones."""
    class Kept(pilot.Scene):
        def __init__(self, source, asked, anew):
            self.anew = anew
            super().__init__(source, asked.sex, asked.old, [pilot.LONG, pilot.HEAD], asked.who)
            if self.begun:
                os.utime(self.kept[self.begun])

        def same_shape(self):
            """What the shape of a head hangs on: the body, how the steps are written, and the brows, over which hair begins."""
            return [super().kept_word(pilot.LONG), pilot.written_so(",".join(GROUPS["head"][1]), ""), json.dumps(self.who.get("brows"), sort_keys=True)]

        def kept_word(self, step_):
            word, plain = super().kept_word(step_), pilot.kept_as(self.source, self.fps)
            if step_ == pilot.HEAD and not self.anew and not pilot.kept_as(self.source, self.fps, word).exists():
                for beside in sorted(plain.parent.glob(f"{plain.stem}-{self.person}-{step_}-*.json"), key=lambda path: -path.stat().st_mtime):
                    if beside.with_suffix(".blend").exists() and json.loads(beside.read_text(encoding="utf-8")) == self.same_shape():
                        return beside.stem[len(plain.stem):]
            return word

        def keep(self, step_):
            path, total = self.kept.get(step_), 0
            if path is None:
                return
            self.lay_down(path)
            path.with_suffix(".json").write_text(json.dumps(self.same_shape()), encoding="utf-8")
            for one in sorted(path.parent.glob("cast-*-rio-*.blend"), key=lambda path: -path.stat().st_mtime):
                total += one.stat().st_size
                if total > KEPT_SCENES and one != path:
                    with contextlib.suppress(OSError):
                        one.unlink()
                        one.with_suffix(".json").unlink(missing_ok=True)

    return Kept


def dressed(pilot, scene, garments):
    """The clothes of a finished person on the scene, in the place of those the old file came in."""
    import toon_glb
    for obj in list(scene.garments):
        scene.remove(obj)
    doc, binary = toon_glb.read(str(garments))
    person, names = toon_glb.character((doc, binary)), [doc["nodes"][joint]["name"] for joint in doc["skins"][0]["joints"]]
    here = {name.split(":")[-1]: place for name, place in scene.joints().items()}
    up = np.array([0.0, 0.0, person.joints["Hips"][2] - here["Hips"][2]])
    for mesh in person.meshes:
        if mesh.name.startswith(pilot.GARMENTS):
            found = mesh.primitive["attributes"]
            joints, shares = toon_glb.accessor(doc, binary, found["JOINTS_0"]).astype(int), toon_glb.accessor(doc, binary, found["WEIGHTS_0"])
            scene.add_mesh(mesh.name, mesh.points - up, mesh.triangles.tolist(), weights={names[joint]: np.where(joints == joint, shares, 0).sum(axis=1) for joint in np.unique(joints[shares > 0])})


def skin_told(scene, bare, before, after, sides, head):
    """The body as it is in Blender, for `beneath` and `under_the_clothes`: its places on the map as a GLB counts them, its points before (`bare`) and after the clothes went on, its
    triangles and those that were sewn in, how high the hips were (`before`) and how much higher they stand `after`, and which points are of the head."""
    body = scene.body
    points, (triangles, loops), uv = scene.points(body), scene.triangles(body), np.empty(2 * len(body.data.loops))
    if len(points) != len(bare):
        print("OTHER BODY: the clothes have cut the skin", flush=True)
        sys.exit(OTHER_BODY)
    body.data.uv_layers.active.data.foreach_get("uv", uv)
    at = np.zeros((len(points), 2))
    at[triangles.ravel()] = uv.reshape(-1, 2)[loops.ravel()]
    sewn = [row for row in np.sort(triangles, axis=1).tolist() if tuple(row) not in sides]
    return {"uv": np.stack([at[:, 0], 1 - at[:, 1]], axis=1), "bare": bare, "points": points, "triangles": triangles, "sewn": np.array(sewn, int).reshape(-1, 3), "hips": before,
            "raised": after - before, "head": scene.share(body, head) > 0.9}


def handed_over(pilot, scene, path, objects):
    """These meshes with the skeleton as a GLB, without a clip."""
    import bpy
    import toon_glb
    names = {obj.name for obj in objects} | {scene.rig.name}
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.data.objects:
        obj.select_set(obj.name in names)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_skins=True, export_morph=True, export_animations=False,
                              export_image_format="JPEG", export_image_quality=pilot.JPEG_QUALITY)
    doc, binary = toon_glb.read(str(path))
    toon_glb.write(str(path), doc, toon_glb.for_the_player(doc, binary))


# ---- what a person needs

def touched(person, start):
    """The parts of the figure that are not as the file has them, by the words that say something else; "whole" for a change of the body itself."""
    found = set()
    for word in {*person.words, *start.words} - NOTHING:
        if person.says([word]) == start.says([word]):
            continue
        if word == "outfit":
            one, other = (who.get("outfit") or {} for who in (person, start))
            for name in {*one, *other}:
                if one.get(name) != other.get(name):
                    found.update(TOUCHES.get(f"outfit.{name}", ("top", "bottom", "shoes")))
        else:
            found.update(TOUCHES.get(word, ("whole",)))
    return found


def finest(found=None):
    """The files of `core/toon/parts` that make a piece as fine as the game wants it: {part: the file}. One that can not says `FINAL = False`, and its pieces come from the chain."""
    from core.toon.workshop import makers
    return {part: file for part, file in (makers() if found is None else found).items() if getattr(file, "FINAL", True)}


def signature(folder):
    """A word for how the generators are written now."""
    found = hashlib.md5()
    for path in sorted(Path(folder).glob("*.py")):
        found.update(path.name.encode() + path.read_bytes())
    return found.hexdigest()[:12]


def stamp(path):
    about = Path(path).stat()
    return f"{about.st_size}-{about.st_mtime_ns}"


def key_of(person, base, tools, group=None):
    """The name a person, or one of GROUPS of them, comes out of the chain under: another one if anything a step goes by is another."""
    said = {word: person.get(word) for word in sorted(person.words if group is None else GROUPS[group][2]) if word not in NOTHING}
    return hashlib.md5(json.dumps([str(person.get("base")), stamp(base), said, signature(tools), WAY], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def hangs_on_them(base):
    """Whether the hair of a finished person comes down to their clothes: then it lies on these, and goes another way over others."""
    import toon_glb
    doc = toon_glb.read(str(base))[0]
    ends = {}
    for node in doc["nodes"]:
        part = "hair" if "mesh" in node and toon_glb.part_of("", node.get("name")) == "hair" else "top" if str(node.get("name")).startswith("Outfit_Top") and "mesh" in node else None
        if part:
            found = [doc["accessors"][primitive["attributes"]["POSITION"]] for primitive in doc["meshes"][node["mesh"]]["primitives"]]
            ends.setdefault(part, []).extend(entry["min"][1] if part == "hair" else entry["max"][1] for entry in found)
    return len(ends) == 2 and min(ends["hair"]) < max(ends["top"]) + 0.02


def cast():
    """The folder with the characters the chain starts from, None if there is none."""
    named = [os.environ.get("TOON_CAST"), places.told().get("cast"), places.HOME.parent / "origem"]
    return next((Path(folder) for folder in named if folder and Path(folder).is_dir()), None)


def blender():
    places.tools()
    import toon_run
    found = Path(os.environ.get("TOON_BLENDER") or places.told().get("blender") or toon_run.BLENDER)
    return found if found.is_file() else None


def slot(seconds):
    """What goes before a Blender on a PC where only so many may run at once: a script that waits for room (`limiter.txt`, as in `tools/toon_run.py`). One that is written down
    and is not there any more holds nobody up."""
    if "TOON_SLOT" in os.environ:
        before = shlex.split(os.environ["TOON_SLOT"])
        return [*before, str(seconds)] if before else []
    for folder in (os.environ.get("TOON_OUT"), places.HOME.parent):
        file = Path(folder or ".") / "limiter.txt"
        if folder and file.is_file():
            script = Path(file.read_text(encoding="utf-8").strip())
            if script.is_file():
                import toon_run
                return [toon_run.bash(), script.as_posix(), str(seconds)]
    return []


def names_of(parts):
    """These parts in words: ("o cabelo e a roupa", "the hair and the clothes")."""
    pairs = list(dict.fromkeys(OF_PART[part] for part in OF_PART if part in parts))
    listed = lambda names, joint: f"{', '.join(names[:-1])} {joint} {names[-1]}" if len(names) > 1 else "".join(names)
    return listed([pair[0] for pair in pairs], "e"), listed([pair[1] for pair in pairs], "and")


def plan_of(person, found=None, whole=False):
    """What has to be done for a person: `steps` in their order, `parts` that are new, `chain` (whether that takes Blender now), `kept` (all that the chain makes of them, if they go
    through it as a whole) or `groups` ({one of GROUPS: what the chain makes of it}): what is there already is not made again; and `why` if it can not be done: (a word of SAID,
    what stands in it). `whole`: everything of them has to be made, for on the body of the file nothing new fits."""
    name, base = person.get("name") or str(person.get("base")), places.glb(person.get("base"))
    plan = SimpleNamespace(steps=[], parts=set(), chain=False, kept=None, groups={}, base=base, why=None)
    if base is None:
        plan.why = "no_base", {"name": name, "base": Path(str(person.get("base"))).name or "?"}
        return plan
    from core.toon.bring_in import parts_of
    start, (brought, taken) = Person.start(person.get("base")), parts_of(person)
    # What something from outside takes the place of needs nobody else to make it.
    own, can = touched(person, start) - taken, finest(found)
    plan.parts = own | brought | parts_of(start)[0]
    if not own <= set(can):
        tools, words = places.tools(), names_of(own - set(can))
        if Person.of_rio(Path(str(person.get("base"))).stem) is None and not {"sex", "tone", "eyes", "brows", "hair"} <= set(person.words):
            plan.why = "old_cast", {"name": name, "what": words, "can": names_of(set(can) or {"whole"})}
            return plan
        left, kept = own - set(can), OUT / "guardados"
        if "whole" in own or whole:
            plan.kept = kept / f"{key_of(person, base, tools)}.glb"
        else:
            wanted = [group for group in GROUPS if left & {*GROUPS[group][0]}]
            if "clothes" in wanted and "hair" not in wanted and "hair" not in can and hangs_on_them(base):
                wanted.append("hair")
            plan.groups = {group: kept / f"{group}-{key_of(person, base, tools, group)}.npz" for group in wanted}
        missing = missing_of(plan)
        if missing or plan.kept and not plan.kept.is_file():
            if blender() is None or cast() is None:
                plan.why = "no_blender" if blender() is None else "no_cast", {"what": words}
                return plan
            # A head that was kept after the skin serves whoever wants none of it anew; a body whoever changes nothing of the body.
            head = () if "head" not in missing and plan.kept is None and kept_scene(person, "skin") else ("eyes", "smile", "skin")
            body = ("body",) if head and ("whole" in own or not kept_scene(person, "body")) else ()
            rest = ("clothes", "worn", "hair", "save", "check") if plan.kept else (*(name for group in missing if group != "head" for name in (("worn", "hair") if group == "hair" else (group,))), "hand")
            plan.chain, plan.steps = True, [f"chain.{name}" for name in dict.fromkeys(("blender", *body, *head, *rest))]
    plan.steps += [f"straight.{name}" for name in ("read", "pieces", "write", "check")]
    return plan


def missing_of(plan):
    """Those of its groups that the chain has not made yet."""
    return [group for group, path in plan.groups.items() if not path.is_file()]


def kept_scene(person, step_):
    """Whether the chain has kept somebody after that step, as far as one can tell from outside Blender: by the name of the file."""
    who = Path(str(person.get("base"))).stem.rsplit("-", 1)[0]
    return any(True for folder in caches() for _ in folder.glob(f"*-{who}-{step_}-*.blend"))


def caches():
    """Where scenes may lie that a chain has kept: of this program first, then the folders `lugares.json` names as `kept`."""
    return [folder for folder in (OUT / "cadeia" / "cache", *map(Path, places.told().get("kept", ()))) if folder.is_dir()]


def borrowed(person):
    """Scenes of this person that somebody else's chain has kept are lent to ours: another name for the same file, which costs no room. Who changes one writes a new file."""
    who, mine = Path(str(person.get("base"))).stem.rsplit("-", 1)[0], OUT / "cadeia" / "cache"
    mine.mkdir(parents=True, exist_ok=True)
    for folder in caches():
        for path in folder.glob(f"*-{who}-*.blend") if folder != mine else ():
            if not (mine / path.name).exists():
                with contextlib.suppress(OSError):
                    os.link(path, mine / path.name)


# ---- how long it takes

class Times:
    """What each step took the last times, on this PC. Of a step nobody has measured it says None."""
    LAST = 9

    def __init__(self, path=None):
        self.path = Path(path or OUT / "tempos.json")
        try:
            self.known = {name: [float(one) for one in found] for name, found in json.loads(self.path.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError, AttributeError, TypeError):
            self.known = {}

    def of(self, name):
        found = sorted(self.known.get(name, ()))
        return found[len(found) // 2] if found else None

    def note(self, name, seconds):
        self.known[name] = [*self.known.get(name, ()), round(float(seconds), 2)][-self.LAST:]
        save(self.path, self.known)

    def together(self, steps):
        """How long all of these take, None if there is one among them that nobody knows."""
        found = [self.of(name) for name in steps]
        return None if None in found else sum(found)


def save(path, what):
    """A file of our own, whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f"{path.name}.new")
    half.write_text(json.dumps(what, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(half, path)


class Course:
    """How far a run is. It goes by what each step took before, and by how much slower or faster than that this run has been so far: a PC that does other things as well takes
    twice as long for all of it."""
    CALM = 3.0

    def __init__(self, steps, times, clock=time.time):
        self.steps, self.times, self.clock = list(steps), times, clock
        self.expected = {name: times.of(name) for name in self.steps}
        self.took, self.at, self.since, self.most = {}, None, clock(), 0.0

    def begin(self, name):
        if name == self.at:
            return
        if name not in self.expected:
            # Something that was not foreseen: a body that had to be made after all.
            self.expected[name] = self.times.of(name)
            self.steps.insert(self.steps.index(self.at) + 1 if self.at in self.steps else 0, name)
        # What lies before it and never came was not needed.
        for before in self.steps[:self.steps.index(name)]:
            self.took.setdefault(before, 0.0)
        self.at, self.since = name, self.clock()

    def end(self, skipped=False):
        """The step it is at is done. One that was `skipped` says nothing of how long it takes."""
        if self.at is None:
            return
        seconds = self.clock() - self.since
        self.took[self.at] = self.took.get(self.at, 0.0) + seconds
        if skipped:
            self.expected[self.at] = min(self.expected[self.at] or 0.0, self.took[self.at])
        self.at = None

    def pace(self):
        """How many times as long as before the steps take this time."""
        done = [(self.took[name], self.expected[name]) for name in self.took if self.expected.get(name) and self.took[name]]
        if self.at and self.expected.get(self.at) and self.clock() - self.since > self.expected[self.at]:
            done.append((self.clock() - self.since, self.expected[self.at]))
        return (sum(took for took, _ in done) + self.CALM) / (sum(wanted for _, wanted in done) + self.CALM)

    def now(self):
        """(the share that is done, the seconds that are left); None for what nobody can know."""
        left = [name for name in self.steps if name not in self.took and name != self.at]
        if any(self.expected[name] is None for name in [*left, *([self.at] if self.at else [])]):
            return None, None
        pace, here = self.pace(), self.clock() - self.since if self.at else 0.0
        whole = self.expected[self.at] * pace if self.at else 0.0
        rest = max(whole - here, 0.1 * whole) + pace * sum(self.expected[name] for name in left)
        done = sum(self.took.values()) + here
        self.most = max(self.most, done / max(done + rest, 1e-9))
        return min(self.most, 0.99), rest


# ---- a program beside this one

class Leash:
    """Holds a program and all that it starts: they end when they are told to, and when the program that started them is gone."""

    def __init__(self, process):
        self.process, self.hold = process, None
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes
        self.kernel = kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]

        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD), ("least", ctypes.c_size_t), ("most", ctypes.c_size_t), ("count", wintypes.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

        class Limits(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

        limits = Limits()
        limits.basic.flags = 0x2000  # they end when the last one who holds them lets go
        hold = kernel.CreateJobObjectW(None, None)
        if hold and kernel.SetInformationJobObject(hold, 9, ctypes.byref(limits), ctypes.sizeof(limits)) and kernel.AssignProcessToJobObject(hold, int(process._handle)):
            self.hold = hold
        elif hold:
            kernel.CloseHandle(hold)

    def end(self):
        """All of them, and nobody else."""
        if self.hold:
            self.kernel.TerminateJobObject(self.hold, 1)
        elif os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        else:
            import signal
            with contextlib.suppress(OSError):
                os.killpg(self.process.pid, signal.SIGKILL)

    def drop(self):
        if self.hold:
            self.kernel.CloseHandle(self.hold)
            self.hold = None


def run(command, env, heard, log, held=lambda leash: None, longest=900, behind=False, waits=False):
    """Runs a program without a window: every line it says goes to `heard` and into the file `log`. Gives back how it ended. `behind`: it takes what others leave of the
    processor. That is for work of minutes; on a PC that is busy all the time a short one would never come to its end that way. `waits`: it has to wait for room first, and
    the time it may take counts from the first line it says."""
    more = {"creationflags": subprocess.CREATE_NO_WINDOW | (subprocess.BELOW_NORMAL_PRIORITY_CLASS if behind else 0)} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(command, cwd=places.ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **more)
    leash, late = Leash(process), threading.Event()
    held(leash)

    def cut():
        late.set()
        leash.end()

    watch = threading.Timer(longest, cut)
    watch.daemon = True
    if not waits:
        watch.start()
    try:
        with open(log, "ab") as file:
            for line in process.stdout:
                if waits:
                    watch.start()
                    waits = False
                file.write(line)
                file.flush()
                heard(line.decode("utf-8", "replace").rstrip())
        code = process.wait()
    finally:
        watch.cancel()
        held(None)
        leash.end()
        leash.drop()
    return TOO_LONG if late.is_set() else code


# ---- one person, and many in a row

def belongs_to(folder):
    """The project a folder lies in (a game, a repository), None if it lies in none: what is made here is laid down where it does no harm, and who wants it in the game puts
    it there."""
    folder = Path(folder).absolute()
    for one in (folder, *folder.parents):
        if (one / "project.godot").exists() or (one / ".git").exists():
            return one.name
    return None


def choices(**new):
    """What was chosen last in the window, as it is still tomorrow: `folder`, `light`. With words of one's own these are chosen."""
    file = OUT / "escolhas.json"
    try:
        known = dict(json.loads(file.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        known = {}
    if new:
        known.update(new)
        save(file, known)
    return known


def chosen_folder(folder=None):
    """The folder the files go into, the one that was chosen last; with `folder` another one is chosen, and it may not belong to a project."""
    if folder is not None:
        if belongs_to(folder):
            raise ValueError(belongs_to(folder))
        choices(folder=str(Path(folder)))
        return Path(folder)
    told = choices().get("folder")
    return Path(told) if told and Path(told).is_dir() and not belongs_to(told) else places.HOME / "prontos"


class Job:
    """One person on their way into a file."""

    def __init__(self, person, name, folder, light=()):
        self.person, self.name, self.folder, self.light = person.copy(), name, Path(folder), tuple(light)
        self.state, self.step, self.why, self.report, self.log = "waiting", None, None, None, None
        self.course, self.leash, self.unwanted, self.fresh, self.ended, self.plan = None, None, False, True, None, None

    @property
    def title(self):
        return self.person.get("name") or self.name

    @property
    def result(self):
        return self.folder / f"{self.name}.glb"

    @property
    def share(self):
        return self.course.now()[0] if self.course and self.state == "running" else 1.0 if self.state == "done" else 0.0

    @property
    def left(self):
        """Seconds, None if nobody knows. While it waits for room on the PC the clock of the bar stands still."""
        return self.course.now()[1] if self.course and self.state == "running" and self.step != "place" else None

    def stop(self):
        """Ends it, whatever it is at."""
        self.unwanted = True
        if self.leash:
            self.leash.end()
        elif self.state == "waiting":
            self.state = "stopped"

    def told(self):
        """For the file of the list."""
        return {"name": self.name, "folder": str(self.folder), "light": list(self.light), "state": "waiting" if self.state == "running" else self.state, "why": self.why, "report": self.report,
                "log": str(self.log) if self.log else None, "ended": self.ended, "person": self.person.words}

    @classmethod
    def of(cls, told):
        job = cls(Person(told["person"]), told["name"], told["folder"], told.get("light", ()))
        job.state, job.why, job.report, job.ended = told["state"], tuple(told["why"]) if told.get("why") else None, told.get("report"), told.get("ended")
        job.log = Path(told["log"]) if told.get("log") else None
        return job

    def forecast(self, times, found=None):
        """How long it will take, None if one of its steps was never measured. What has to be done for them is looked up once."""
        self.plan = self.plan or plan_of(self.person, found)
        return 0.0 if self.plan.why else times.together([*self.plan.steps, *(["straight.light"] if self.light else [])])

    # ---- the work

    def make(self, times, found=None):
        """All of it; it comes back when the file is there or something went wrong. Who calls this is a thread of its own."""
        self.state, self.why, self.report, self.unwanted = "running", None, None, False
        work = OUT / "obra" / self.name
        try:
            self._make(work, times, found)
        except Failed as failed:
            self.state, self.why = "stopped" if self.unwanted else "failed", None if self.unwanted else failed.args
        except OSError as wrong:
            self._note(traceback.format_exc())
            self.state, self.why = "failed", ("no_disk", {}) if getattr(wrong, "errno", 0) == 28 or getattr(wrong, "winerror", 0) in (39, 112) else ("no_write", {"folder": str(self.folder)})
        except Exception:  # noqa: BLE001 - one that fails must not take the others with it
            self._note(traceback.format_exc())
            self.state, self.why = "failed", ("broken", {"step": STEPS.get(self.step, STEPS["read"])})
        finally:
            self.ended, self.course = time.time(), None
            shutil.rmtree(work, ignore_errors=True)

    def _note(self, text):
        if self.log:
            with contextlib.suppress(OSError), open(self.log, "a", encoding="utf-8") as file:
                file.write(text)

    def _make(self, work, times, found):
        if belongs_to(self.folder):
            raise Failed("project", {"folder": str(self.folder), "project": belongs_to(self.folder)})
        plan = self.plan = plan_of(self.person, found)
        (OUT / "registros").mkdir(parents=True, exist_ok=True)
        self.log = OUT / "registros" / f"{time.strftime('%Y-%m-%d-%H%M%S')}-{self.name}.txt"
        if plan.why:
            raise Failed(*plan.why)
        tools = places.tools()
        mark = hashlib.md5(json.dumps([self.person.words, stamp(plan.base), signature(tools), signature(HERE.parent), signature(HERE.parent / "parts"), list(self.light)], sort_keys=True).encode()).hexdigest()
        self.fresh = True
        done = known_results()
        if done.get(str(self.result), {}).get("key") == mark and self.result.is_file() and stamp(self.result) == done[str(self.result)]["stamp"]:
            # The same person, made in the same way, lies there already.
            self.report, self.state, self.fresh = done[str(self.result)]["report"], "done", False
            return
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        document, made = work / f"{self.name}.json", work / f"{self.name}.glb"
        self.person.write(document)
        self.course = Course([*plan.steps, *(["straight.light"] if self.light else [])], times)
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "TOON_EDITOR": str(places.HOME), "TOON_TOOLS": str(tools)}
        light = ["--light", ",".join(map(str, self.light))] if self.light else []
        while True:
            try:
                if missing_of(plan) or plan.kept and not plan.kept.is_file():
                    self._chain(plan, document, work, times, env)
                on = ["--on", str(plan.kept)] if plan.kept else ["--with", ",".join(map(str, plan.groups.values()))] if plan.groups else []
                self._run("straight", [sys.executable, str(HERE), str(document), str(made), *on, *light], {"OPENBLAS_NUM_THREADS": "2", **env}, times)
                break
            except Failed as failed:
                if failed.args[0] != "other_body" or plan.kept:
                    raise
                # The generators have changed since the file was made: nothing they make fits on its body, so all of the person is made anew.
                plan = self.plan = plan_of(self.person, found, True)
                if plan.why:
                    raise Failed(*plan.why) from None
                self.course = Course([*plan.steps, *(["straight.light"] if self.light else [])], times)
        self.report = json.loads(Path(f"{made}.report.json").read_text(encoding="utf-8"))
        if self.report["wrong"]:
            raise Failed("wrong", {"what": "; ".join(self.report["wrong"][:2])})
        self.folder.mkdir(parents=True, exist_ok=True)
        for path in sorted(work.glob(f"{self.name}*")):
            if path.suffix in (".glb", ".json") and not path.name.endswith(".report.json"):
                laid_down(path, self.folder / path.name)
        self.state = "done"
        save(OUT / "feitos.json", {**known_results(), str(self.result): {"key": mark, "stamp": stamp(self.result), "report": self.report}})

    def _chain(self, plan, document, work, times, env):
        """The person through the steps in Blender, without their sliders, or what is missing of their groups; what comes out is kept."""
        out, missing = OUT / "cadeia", missing_of(plan)
        borrowed(self.person)
        first = work / "cadeia" / "pessoa.glb"
        first.parent.mkdir(exist_ok=True)
        env = {**env, "TOON_CAST": str(cast()), "TOON_OUT": str(out), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}
        env.setdefault("TOON_LANE", "editor")
        # The step "own" of the chain would read the sliders there.
        env.pop("TOON_DOCUMENT", None)
        before = slot(LONGEST["chain"])
        command = [*before, str(blender()), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "-P", str(HERE), "--", str(first), "--as", str(document)]
        if missing:
            worn = plan.groups["clothes"].with_suffix(".glb") if "clothes" in plan.groups and "clothes" not in missing else plan.base
            command += ["--groups", ",".join(missing), "--garments", str(worn)]
        if before:
            self.step = "place"
        # Who gives it the room stops it in time; a minute later we do.
        self._run("chain", command, env, times, LONGEST["chain"] + (60 if before else 0), bool(before))
        kept = OUT / "guardados"
        kept.mkdir(parents=True, exist_ok=True)
        # What tells that something is there comes last: the GLB of a whole person, the numbers of a group.
        for name, path in {**{group: plan.groups[group] for group in missing}, **({"pessoa": plan.kept} if plan.kept else {})}.items():
            for one in sorted(first.parent.glob(f"{name}.*"), key=lambda one: one.name == f"{name}{path.suffix}"):
                # All that follows the name stays: the skin without the clothes is `<name>.bare.npz`.
                os.replace(one, path.with_name(path.stem + one.name[len(name):]))
        room_for(kept, KEPT_BYTES)

    def _run(self, way, command, env, times, longest=None, waits=False):
        """One of the two programs, with an ear on what it says."""
        heard = Heard(self, way, times)
        if self.unwanted:
            raise Failed("broken", {})
        self._note(f"$ {subprocess.list2cmdline(command)}\n")
        for _ in range(3):
            code = run(command, env, heard, self.log, self._held, longest or LONGEST[way], way == "chain", waits)
            # Once more if there was no room, or if it did not even begin: that happens on a PC that is full to the brim.
            if self.unwanted or code != NO_PLACE and (code == 0 or heard.last):
                break
        self._note(f"ended with {code}\n")
        if code:
            raise Failed(*heard.why(code))

    def _held(self, leash):
        self.leash = leash
        if leash and self.unwanted:
            leash.end()


class Failed(Exception):
    """(a word of SAID, what stands in it)."""


class Heard:
    """Makes the course of a run out of what it says: the words are those of `toon_pilot` and of `step`."""

    def __init__(self, job, way, times):
        self.job, self.way, self.times, self.skipped, self.last, self.wrong = job, way, times, False, [], []
        self.groups = bool(getattr(getattr(job, "plan", None), "groups", None))

    def __call__(self, line):
        course, way = self.job.course, self.way
        self.last = [*self.last[-60:], line]
        if line.startswith("  WRONG:"):
            self.wrong.append(line.split(":", 1)[1].strip())
        if way == "chain" and course.at is None and not any(name.startswith("chain") for name in course.took):
            # The first thing it says at all: there is room, and Blender has begun.
            self._begin("blender")
        begun, done = re.match(r"STEP (\w+)$", line), re.match(r"STEP (\w+) done in", line)
        if line.startswith("    opened as it was kept"):
            self.skipped = True
        elif begun:
            self._begin(CHAIN.get(begun[1], begun[1]) if way == "chain" else begun[1])
        elif done and way == "straight":
            self._end()
        elif done and done[1] == "hair" and not self.groups:
            self._begin("save")
        elif line.startswith("SAVED"):
            self._begin("check")
        elif line.startswith("PILOT"):
            self._end()

    def _begin(self, name):
        full = f"{self.way}.{name}"
        if self.job.course.at not in (None, full):
            self._end()
        self.job.course.begin(full)
        self.job.step = name

    def _end(self):
        course, name = self.job.course, self.job.course.at
        course.end(self.skipped)
        if name and not self.skipped:
            self.times.note(name, course.took[name])
        self.skipped = False

    def why(self, code):
        """The sentence for a run that did not end well."""
        said, at = "\n".join(self.last), {"step": STEPS.get(self.job.step, STEPS["read"])}
        if code == NO_PLACE:
            return "no_place", {}
        if code == TOO_LONG:
            return "too_long", at
        if code == OTHER_BODY and "OTHER BODY" in said:
            return "other_body", {}
        if re.search(r"No space left|\[Errno 28\]|not enough space|espaço", said):
            return "no_disk", {}
        if re.search(r"MemoryError|Unable to allocate|Calloc returns null|Malloc returns null|bad_alloc|Insufficient memory", said):
            return "no_memory", {}
        if self.wrong:
            return "wrong", {"what": "; ".join(self.wrong[:2])}
        return "broken", at


def laid_down(path, there):
    """Moves a file to its place, whole or not at all, from another disk too."""
    half = there.with_name(f"{there.name}.part")
    shutil.copyfile(path, half)
    os.replace(half, there)


def room_for(folder, bytes_):
    """Of what was kept the oldest goes, until the rest fits."""
    found = sorted((path for path in Path(folder).iterdir() if path.suffix in (".glb", ".npz")), key=lambda path: -path.stat().st_mtime)
    total = 0
    for path in found:
        total += path.stat().st_size
        if total > bytes_ and path != found[0]:
            for one in Path(folder).glob(f"{path.stem}.*"):
                one.unlink(missing_ok=True)


def known_results():
    try:
        told = json.loads((OUT / "feitos.json").read_text(encoding="utf-8"))
        return {path: entry for path, entry in told.items() if Path(path).is_file()}
    except (OSError, ValueError, AttributeError):
        return {}


class Line:
    """Those that are to be made, in their order, one at a time. It is written down after every change, so it is still there tomorrow; and whoever was being made when the program
    ended waits again."""
    DONE = 40

    def __init__(self, path=None, times=None, found=None):
        self.path, self.times, self.found = Path(path or OUT / "fila.json"), times or Times(), found
        self.lock, self.worker, self.going, self.next, self.changes = threading.RLock(), None, False, None, 0
        try:
            self.jobs = [Job.of(told) for told in json.loads(self.path.read_text(encoding="utf-8"))]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.jobs = []

    def _changed(self):
        self.changes += 1
        done = [job for job in self.jobs if job.state not in ("waiting", "running")]
        self.jobs = [job for job in self.jobs if job not in done[:-self.DONE]]
        with contextlib.suppress(OSError):
            save(self.path, [job.told() for job in self.jobs])

    @property
    def running(self):
        return next((job for job in self.jobs if job.state == "running"), None)

    @property
    def waiting(self):
        return [job for job in self.jobs if job.state == "waiting"]

    def add(self, person, name, folder=None, light=()):
        """One more, at the end. Who is waiting already under that name is made as they are now, at the place they have."""
        from core.toon.library import slug
        job = Job(person, slug(name), folder or chosen_folder(), light)
        with self.lock:
            same = next((one for one in self.waiting if one.result == job.result), None)
            if same:
                self.jobs[self.jobs.index(same)] = job
            else:
                self.jobs = [one for one in self.jobs if one.result != job.result or one.state == "running"] + [job]
            self._changed()
        return job

    def add_files(self, paths, folder=None, light=()):
        """People of one's own, by their files, or by a folder of them. Gives back (how many came in, the names of the files that are no person)."""
        found, wrong = [], []
        for path in map(Path, paths):
            found += sorted(path.glob("*.json")) if path.is_dir() else [path]
        for path in found:
            try:
                person = Person.read(path)
                if person.check():
                    raise ValueError(person.check()[0])
                self.add(person, path.stem, folder, light)
            except (OSError, ValueError, AttributeError, TypeError, KeyError):
                wrong.append(path.name)
        return len(found) - len(wrong), wrong

    def move(self, job, by):
        """Earlier (-1) or later (1) among those that wait."""
        with self.lock:
            some = self.waiting
            if job in some and 0 <= some.index(job) + by < len(some):
                other = some[some.index(job) + by]
                one, two = self.jobs.index(job), self.jobs.index(other)
                self.jobs[one], self.jobs[two] = other, job
                self._changed()

    def remove(self, job):
        with self.lock:
            job.stop()
            self.jobs = [one for one in self.jobs if one is not job]
            self._changed()

    def stop(self, job):
        with self.lock:
            job.stop()
            self._changed()

    def again(self, job):
        """Once more, at the end."""
        with self.lock:
            self.jobs = [one for one in self.jobs if one is not job]
            return self.add(job.person, job.name, job.folder, job.light)

    def clear(self):
        """Takes those out of the list that are done; their files stay."""
        with self.lock:
            self.jobs = [job for job in self.jobs if job.state in ("waiting", "running")]
            self._changed()

    def go(self, job=None):
        """All of them, one after the other. With `job` that one is made next, also while the others are halted."""
        with self.lock:
            if job is None:
                self.going = True
            elif job in self.waiting:
                self.next, first = job, self.waiting[0]
                if first is not job:
                    self.jobs.remove(job)
                    self.jobs.insert(self.jobs.index(first), job)
            if self._due() and not self.worker:
                self.worker = threading.Thread(target=self._work, daemon=True)
                self.worker.start()
            self._changed()

    def _due(self):
        """Who is to be made now."""
        return self.next if self.next in self.waiting else self.waiting[0] if self.going and self.waiting else None

    def halt(self):
        """Nobody new is begun; who is being made is finished."""
        with self.lock:
            self.going = False
            self._changed()

    def close(self, wait=5.0):
        """The program ends: whoever is being made is dropped, and waits for the next time."""
        with self.lock:
            self.going, self.next, job = False, None, self.running
            if job:
                job.stop()
        worker = self.worker
        if worker and worker is not threading.current_thread():
            worker.join(wait)
        with self.lock:
            if job and job.state == "stopped":
                job.state = "waiting"
            self._changed()

    def _work(self):
        while True:
            with self.lock:
                job = self._due()
                if job is None:
                    self.worker = None
                    self._changed()
                    return
                job.state = "running"
                self._changed()
            job.make(self.times, self.found)
            with self.lock:
                self._changed()

    def left(self):
        """Seconds until all of them are made, None if nobody knows."""
        found = [*([self.running.left] if self.running else []), *(job.forecast(self.times, self.found) for job in self.waiting)]
        return None if None in found else sum(found)


def main(words):
    words, options = taken_out(words, ("--on", "--with", "--light"))
    if len(words) != 2:
        raise SystemExit("wanted: <document.json> <result.glb> [--on finished.glb | --with clothes.npz,hair.npz] [--light 0.5,0.2]")
    try:
        told = straight(words[0], words[1], options.get("--on"), [path for path in options.get("--with", "").split(",") if path])
    except OtherBody as wrong:
        print("OTHER BODY:", wrong, flush=True)
        raise SystemExit(OTHER_BODY) from None
    if options.get("--light") and not told["wrong"]:
        from core.toon import light
        with step("light"):
            told["light"] = light.beside(words[1], [float(share) for share in options["--light"].split(",")])
        said(words[1], told)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        in_blender(sys.argv[sys.argv.index("--") + 1:])
    else:
        main(sys.argv[1:])
