"""
    License information: data/licenses/makehuman_license.txt

    Larger hands for sign language on a finished GLB, also one that was made elsewhere:

        doc, binary = toon_glb.read("avatar.glb")
        doc, binary = enlarge(doc, binary)                 # both hands 1.2 times as large; what was given stays as it was
        toon_glb.write("avatar-libras.glb", doc, binary)

    In the cartoon editor nobody needs this: there the word `libras_hands` of a person does it with the rules of the sliders (`shape.for_libras`), for the screen and the file alike.
    Either way the file says how large they are (`asset.extras.libras.hands`, 1.2; what was there already times that), so whoever is about to enlarge them can see that they are
    (`toon_glb.hands_told`): here they grow each time one asks.

    A hand is its bone and all that hangs on it, by the names of Mixamo (`mixamorig:LeftHand`) or of the rigs of MakeHuman (`wrist.L`, `hand.L`). It grows about its wrist, the joint of
    that bone: each point by as much as it follows the hand, so the skin goes over into the forearm as softly as it does when the wrist bends, and what follows the forearm alone stays
    where it is. No bone gets a size of its own, which some players and most retargeting would trip over: the joints of the fingers rest further out, the clips that say where they are
    say it so too, and every turn stays what it was.
"""
import copy
import re
from collections import Counter

import numpy as np

from core.toon.figure import Surface, toon_glb, turned
from core.toon.shape import HANDS

# The bone of a hand, with or without what stands before it: "mixamorig:LeftHand", "mixamorig1LeftHand", "wrist.L", "hand_r".
HAND = re.compile(r"(?:.*:)?(?:mixamorig\d*)?(?:(?P<word>Left|Right)Hand|(?:wrist|hand)[._]?(?P<letter>[LR]))", re.IGNORECASE)
# Two points nearer than this share of the figure are at one place: a file splits them along the seams of its map.
SAME = 1e-6
PACKED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression")


def hands(doc):
    """The nodes of the hands and what hangs on each: {"left": [the hand first, then all under it], "right": ...}."""
    out = {}
    for index, node in enumerate(doc["nodes"]):
        found = HAND.fullmatch(node.get("name", ""))
        # A mesh may be called so as well.
        if found and "mesh" not in node:
            under = [index]
            for one in under:
                under.extend(doc["nodes"][one].get("children", ()))
            side = (found["word"] or found["letter"])[0].upper()
            # Of a wrist with a hand under it, all is told by the wrist.
            out[side] = max(out.get(side, []), under, key=len)
    return {side: out[letter] for side, letter in (("left", "L"), ("right", "R")) if letter in out}


class Lists:
    """The lists of numbers of a file that is changed: a list is written over where it lies, or beside the others if something else reads the same bytes or it lies there otherwise."""

    def __init__(self, doc, binary):
        self.doc, self.binary, self.more, self.known = doc, bytearray(binary), bytearray(), {}
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        read = [index for mesh in doc["meshes"] for part in mesh["primitives"] for index in (*part["attributes"].values(), *([part["indices"]] if "indices" in part else ()),
                                                                                            *(index for target in part.get("targets", ()) for index in target.values()))]
        read += [skin["inverseBindMatrices"] for skin in doc.get("skins", ()) if "inverseBindMatrices" in skin]
        read += [sampler[word] for clip in doc.get("animations", ()) for sampler in clip["samplers"] for word in ("input", "output")]
        self.readers = Counter(self.place(index) for index in read)

    def place(self, index):
        entry = self.doc["accessors"][index]
        return (entry["bufferView"], entry.get("byteOffset", 0)) if "bufferView" in entry else index

    def _there(self, index):
        """The numbers where they lie (count x width), to be written over."""
        entry = self.doc["accessors"][index]
        layout, width = self.doc["bufferViews"][entry["bufferView"]], toon_glb.WIDTH[entry["type"]]
        return np.ndarray((entry["count"], width), np.float32, self.binary, layout.get("byteOffset", 0) + entry.get("byteOffset", 0), (layout.get("byteStride") or 4 * width, 4))

    def read(self, index):
        entry = self.doc["accessors"][index]
        if entry["componentType"] == 5126 and "bufferView" in entry and "sparse" not in entry:
            return self._there(index).astype(float)
        return toon_glb.accessor(self.doc, self.binary, index).astype(float)

    def change(self, holder, word, why, make):
        """What `holder[word]` names becomes `make()` of its numbers. For the same list and the same reason `why` it is done once."""
        index = holder[word]
        if (index, why) not in self.known:
            entry, values = self.doc["accessors"][index], make(self.read(index)).astype(np.float32)
            if self.readers[self.place(index)] == 1 and entry["componentType"] == 5126 and "bufferView" in entry and "sparse" not in entry:
                self._there(index)[:] = values
                new = index
            else:
                self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary) + len(self.more), "byteLength": values.nbytes})
                self.more.extend(values.tobytes())
                entry = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": 5126, "count": len(values), "type": entry["type"], **({"min": 0, "max": 0} if "min" in entry else {})}
                self.doc["accessors"].append(entry)
                new = len(self.doc["accessors"]) - 1
            if "min" in entry:
                entry["min"], entry["max"] = values.min(axis=0).astype(float).tolist(), values.max(axis=0).astype(float).tolist()
            self.known[index, why] = self.known[new, why] = new
        holder[word] = self.known[index, why]


def enlarge(doc, binary, factor=HANDS):
    """The same file with both hands `factor` times as large, as (its JSON, its bytes). ValueError if there is no hand in it, or its lists are packed in a way that is not read here."""
    if factor == 1:
        return doc, binary
    if not factor > 0:
        raise ValueError(f"a hand can not be {factor} times as large")
    packed = [word for word in PACKED if word in doc.get("extensionsUsed", ())]
    if packed:
        raise ValueError(f"the file is packed with {packed[0]}: unpack it first")
    found = hands(doc)
    if not found or not doc.get("skins"):
        raise ValueError("no hand was found: a bone called LeftHand, wrist.L or hand.L")
    doc = copy.deepcopy(doc)
    lists, nodes = Lists(doc, binary), doc["nodes"]
    parent = {child: index for index, node in enumerate(nodes) for child in node.get("children", ())}
    world = {}

    def placed(index):
        if index not in world:
            world[index] = (placed(parent[index]) if index in parent else np.eye(4)) @ toon_glb.local(nodes[index])
        return world[index]

    skins = [grown(lists, doc["skins"][number], number, found, placed, factor) for number in range(len(doc["skins"]))]
    of_skin = {}
    for node in nodes:
        if "mesh" in node and "skin" in node:
            of_skin.setdefault(node["mesh"], node["skin"])
    for number, skin in enumerate(skins):
        flesh(lists, [part for mesh, of in of_skin.items() if of == number for part in doc["meshes"][mesh]["primitives"]], number, skin, factor)
    # What hangs on the hand goes as much further out; a thing that is no skin and has no bones, a ring that is a mesh by itself, grows as a whole, with all that hangs on it.
    joints, fingers, things = {joint for skin in doc["skins"] for joint in skin["joints"]}, [], set()
    under = [under[0] for under in found.values()]
    for index in under:
        for child in nodes[index].get("children", ()):
            fingers.append(child)
            if "mesh" in nodes[child] and "skin" not in nodes[child] and child not in joints:
                things.add(child)
            else:
                under.append(child)
    for clip in doc.get("animations", ()):
        slides(lists, clip, {(index, "translation") for index in fingers} | {(index, "scale") for index in things}, factor)
    for index in fingers:
        node = nodes[index]
        if "matrix" in node:
            node["matrix"] = [factor * one if place in ((12, 13, 14) if index not in things else (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)) else one for place, one in enumerate(node["matrix"])]
            continue
        if "translation" in node:
            node["translation"] = [factor * one for one in node["translation"]]
        if index in things:
            node["scale"] = [factor * one for one in node.get("scale", (1, 1, 1))]
    toon_glb.tell_hands(doc, factor)
    out = lists.binary + lists.more
    doc["buffers"][0]["byteLength"] = len(out)
    return doc, out


def slides(lists, clip, which, factor):
    """What a clip says of the places and the sizes of these, {(node, path)}, `factor` times as large."""
    mine = lambda channel: (channel["target"].get("node"), channel["target"]["path"]) in which
    others = {channel["sampler"] for channel in clip["channels"] if not mine(channel)}
    for channel in filter(mine, clip["channels"]):
        sampler = clip["samplers"][channel["sampler"]]
        if channel["sampler"] in others:
            # Something that does not grow goes by the same numbers: this one gets a sampler of its own.
            sampler = dict(sampler)
            lists.readers[lists.place(sampler["output"])] += 1
            clip["samplers"].append(sampler)
            channel["sampler"] = len(clip["samplers"]) - 1
        lists.change(sampler, "output", "larger", lambda values: factor * values)


def grown(lists, skin, number, found, placed, factor):
    """Moves the joints of a skin in its bind pose. Gives back, for each hand, (which joints of the skin follow it, where its wrist is in that pose)."""
    if "inverseBindMatrices" not in skin:
        raise ValueError("a skin says nothing of its bind pose")
    binds = lists.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    lying, out = np.linalg.inv(binds), []
    for under in found.values():
        mine = np.isin(skin["joints"], under)
        if not mine.any():
            continue
        # Where the wrist is, told by the hand itself or, if no point follows that one, by a joint under it.
        first = min(np.flatnonzero(mine), key=lambda place: under.index(skin["joints"][place]))
        wrist = (lying[first] @ np.linalg.inv(placed(skin["joints"][first])) @ placed(under[0]))[:3, 3]
        lying[mine, :3, 3] = wrist + factor * (lying[mine, :3, 3] - wrist)
        out.append((mine, wrist))
    if out:
        lists.change(skin, "inverseBindMatrices", number, lambda _: np.linalg.inv(lying).transpose(0, 2, 1).reshape(-1, 16))
    return out


def flesh(lists, parts, number, hands_, factor):
    """Moves the points of all that hangs on a skin, turns the normals where the surface turns (between wrist and hand; on the hand it only grows), and lets a shape key go as much further."""
    parts = [part for part in parts if hands_ and "JOINTS_0" in part["attributes"]]
    # Parts of a mesh with other materials often share their points.
    keys = [tuple(sorted((word, index) for word, index in part["attributes"].items() if word == "POSITION" or word.startswith(("JOINTS", "WEIGHTS")))) for part in parts]
    seen, points, more, nets, first = {}, [], [], [], 0
    for part, key in zip(parts, keys):
        of = part["attributes"]
        if key not in seen:
            at = lists.read(of["POSITION"])
            joints, shares = (np.concatenate([lists.read(of[f"{word}_{layer}"]) for layer in range(8) if f"{word}_{layer}" in of], axis=1) for word in ("JOINTS", "WEIGHTS"))
            shares = shares / np.maximum(shares.sum(axis=1, keepdims=True), 1e-9)
            much = [(factor - 1) * (shares * mine[joints.astype(int)]).sum(axis=1, keepdims=True) for mine, _ in hands_]
            seen[key] = slice(first, first + len(at))
            first += len(at)
            points.append(np.concatenate([at, at + sum(one * (at - wrist) for one, (_, wrist) in zip(much, hands_))], axis=1))
            more.append(sum(much))
        part_net = lists.read(part["indices"]).astype(int).ravel() if "indices" in part else np.arange(seen[key].stop - seen[key].start)
        if part.get("mode", 4) == 4:
            nets.append(part_net.reshape(-1, 3) + seen[key].start)
    if not seen:
        return
    points, more = np.concatenate(points), np.concatenate(more)
    before, now = points[:, :3], points[:, 3:]
    size = max(np.ptp(before, axis=0).max(), 1e-9)
    place = np.unique(np.round(before / (SAME * size)), axis=0, return_inverse=True)[1].ravel()
    surface = Surface(np.concatenate(nets) if nets else np.zeros((0, 3), int), place)
    looked, looks = surface.facing(before / size), surface.facing(now / size)
    goes = (more != 0)[:, 0]
    for part, key in zip(parts, keys):
        of, mine, why = part["attributes"], seen[key], (number, key)
        on = goes[mine][:, None]
        if not on.any():
            continue
        lists.change(of, "POSITION", why, lambda _: now[mine])
        for word in ("NORMAL", "TANGENT"):
            if word in of:
                lists.change(of, word, why, lambda ways: np.where(on, np.concatenate([turned(ways[:, :3], looked[mine], looks[mine]), ways[:, 3:]], axis=1), ways))
        for target in part.get("targets", ()):
            if "POSITION" in target and np.abs(lists.read(target["POSITION"])[on[:, 0]]).max(initial=0.0) > 0:
                lists.change(target, "POSITION", why, lambda moves: moves * (1 + more[mine]))
