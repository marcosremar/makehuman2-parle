"""
    License information: data/licenses/makehuman_license.txt

    A finished person as the screen needs them. The GLB that goes into the game has everything in it (skin, eyes, hair, clothes, bones, expressions, clips), so
    the screen starts from one and never builds a person itself:

        figure = Figure.read("cast-lucia.glb")
        figure.pieces                        # what is drawn, one `Piece` a material
        figure.marks                         # where eyes, nose, chin, crown and joints are, for whoever changes a shape
        figure.put("hair", [piece, ...])     # another hair in the place of the one that was there; figure.back("hair") puts that one back
        figure.as_it_was(True)               # all as in the file, till it is told no: for who wants to compare
        bones = figure.pose("idle", 0.0)     # one matrix a joint; "stand": straight, as on a photograph (`core/toon/stand.py`)

    Everything is in metres and in Blender's axes, at rest: the face to -y, z up, the character's right at -x, as `toon_glb.character` gives it and as the steps
    in Blender see it. The floor is not at 0 there but at `figure.marks.floor`; at 0 it is in the clips.

    A shape is made of FIELDS (`core/toon/shape.py`): `field(points, marks)` says how far each place goes when its slider stands at 1. `Shaped` evaluates each
    once for all the points of a person, then only multiplies and adds. The normals of the file are kept and turned by as much as the surface under them turns:
    some were written with care (locks of hair that are lit as one volume), and worked out anew they would be lost.
"""
import sys
import threading
import zlib
from dataclasses import dataclass, field as made, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from core.toon import places

places.tools()
import toon_glb  # noqa: E402

# What a piece is, in the words of the document where it has one for it: "top" is what `outfit.top` says, "worn" all that is worn on head, neck and hands.
PARTS = ("skin", "eyes", "brows", "lashes", "mouth", "beard", "hair", "top", "bottom", "shoes", "worn")
OF_GLB = {"skin": "skin", "eye": "eyes", "brow": "brows", "lash": "lashes", "mouth": "mouth", "hair": "hair"}
OTHERS = (("beard", "beard"), ("turban", "hair"), ("footwear", "shoes"), ("shoes", "shoes"), ("bottom", "bottom"), ("roupa_top", "top"), ("outfit", "top"), ("apron", "top"), ("badge", "top"))
FPS = 24.0
SAME_M = 1e-5
# The expressions that keep their own moves whatever the face is like (`tools/parle_polish.py`, `MOUTH_MOVES`).
MOUTH_KEYS = ("viseme_", "jawOpen", "mouth", "tongue")
# From the axes of a GLB (y up, the face to +z) to Blender's (z up, the face to -y).
TO_BLENDER = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def part_of(name, material=""):
    """What a mesh of a finished person is (`PARTS`), by its name and that of its material."""
    words = f"{name} {material}".lower()
    if "beard" in words:
        return "beard"
    found = OF_GLB.get(toon_glb.part_of(material, name))
    return found or next((part for word, part in OTHERS if word in words), "worn")


def light_of(colour):
    """A colour as people name it (0..255, sRGB) as the shares of light it gives back, which is what `Piece.tint` holds: r, g, b, a."""
    value = np.append(np.asarray(colour, float)[:3] / 255, 1.0)
    value[:3] = np.where(value[:3] <= 0.04045, value[:3] / 12.92, ((value[:3] + 0.055) / 1.055) ** 2.4)
    return tuple(float(one) for one in value)


def factor(new, old):
    """What the light of a piece painted in the colour `old` is multiplied by to look painted in `new` (0..255 each): for a colour that is being chosen, while the
    map is not painted anew (`tinted` of a file in `core/toon/parts`)."""
    return tuple(one / max(other, 0.004) for one, other in zip(light_of(new)[:3], light_of(old)[:3]))


def colour_of(piece):
    """The colour a piece has on the whole (0..255 each), for a person of whom nobody wrote it down: the light of its map where its points lie, in the mean."""
    light = np.array(piece.tint[:3], float)
    if piece.image is not None and piece.uv is not None and len(piece.uv):
        high, wide = piece.image.shape[:2]
        across, down = ((piece.uv % 1.0) * (wide - 1, high - 1)).round().astype(int).T
        seen = piece.image[down, across].astype(float)
        seen = seen[seen[:, 3] > 127] if seen.shape[1] == 4 and (seen[:, 3] > 127).any() else seen
        share = seen[:, :3] / 255
        light = light * np.where(share <= 0.04045, share / 12.92, ((share + 0.055) / 1.055) ** 2.4).mean(axis=0)
    shown = np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055)
    return tuple(int(one) for one in (255 * np.clip(shown, 0, 1)).round())


@dataclass(eq=False)
class Piece:
    """One thing that is drawn with one map. What makes a piece (`core/toon/parts`) says the first six and what of the rest it knows."""
    name: str
    part: str                                  # one of PARTS
    points: np.ndarray                         # n x 3, metres, at rest, Blender's axes, on the figure as its GLB has it: no slider in it
    triangles: np.ndarray                      # t x 3, seen from the side they turn against the clock
    uv: np.ndarray = None                      # n x 2 as in a GLB: (0, 0) is the upper left corner of the image
    image: np.ndarray = None                   # h x w x 3 or 4, uint8, red first, rows from the top; a fourth value under 255 is seen through
    two_sided: bool = False
    seen_through: str = ""                     # "" not at all, "MASK" cut out at half, "BLEND" let through by as much as the image says
    tint: tuple = (1.0, 1.0, 1.0, 1.0)         # what the image is multiplied by, as light (`light_of`); without an image the colour itself
    rough: float = 0.85
    gloss: float = 1.0                         # how much of the light it throws back as a mirror does (`KHR_materials_specular` of a GLB): 0 not at all, as cloth and skin of ours
    glow: float = 0.0                          # so much of its colour shines by itself (teeth, that they are not black in an open mouth)
    relief: np.ndarray = None                  # a normal map as in a GLB, h x w x 3; a fourth value is what `rough` is multiplied by there
    normals: np.ndarray = None                 # n x 3; worked out if nobody says them
    bones: np.ndarray = None                   # n x 4 numbers of joints, and n x 4 shares; None: as the skin next to it (`follow.bound`)
    weights: np.ndarray = None
    keys: dict = made(default_factory=dict)    # {expression: (places k, moves k x 3, turns of the normals k x 3)}
    tucks: np.ndarray = None                   # of a garment: how far each point of the skin (`figure.own["skin"][0]`) goes in under it (metres, one x 3 a point)
    hides: np.ndarray = None                   # and where the skin is not drawn at all: yes or no for each of its points (a triangle goes when all three do), or for each triangle
    lift: float = 0.0                          # of a shoe: how much higher all of the figure stands in it than in the pair the file has (metres). It is made lower by so much: under the floor
    joints: dict = made(default_factory=dict)  # and {joint: how far it goes, x y z}, where the shoe wants one elsewhere: the toes in high heels. As the points: before all of it goes up


def places_of(points, normals=None):
    """The number of the place of each point: a GLB splits a point wherever the map has a seam, and a surface goes on over it. With `normals` two points at one
    place that look different ways stay two: the two sides of a sheet, a sharp edge."""
    rows = [np.round(np.asarray(points, float) / SAME_M)]
    if normals is not None:
        rows.append(np.round(np.asarray(normals, float) * 4 + 0.013))
    rows = np.concatenate(rows, axis=1).astype(np.int64)
    # Rows are told apart by a sum with random factors: a hundred times faster than sorting whole rows.
    key = (rows * np.random.default_rng(7).integers(1, 2 ** 40, rows.shape[1])).sum(axis=1)
    return np.unique(key, return_inverse=True)[1].ravel()


class Surface:
    """The way the surface looks at each point of a mesh, worked out from its triangles in a few milliseconds, however it is bent."""

    def __init__(self, triangles, place):
        self.triangles, self.place = np.asarray(triangles), place
        self.corners, count = np.ascontiguousarray(self.triangles.T, np.int64), len(self.triangles)
        corners = place[self.triangles].ravel()
        self.gather = sparse.csr_matrix((np.ones(3 * count, np.float32), (corners, np.repeat(np.arange(count), 3))), shape=(int(place.max()) + 1 if len(place) else 0, count))

    def sides(self, points):
        a, b, c = (points.take(self.corners[corner], axis=0) for corner in range(3))
        return b - a, c - a

    def summed(self, way):
        return (self.gather @ way.astype(np.float32, copy=False)).take(self.place, axis=0)

    def facing(self, points):
        """n x 3, not of length one: the larger the triangles round a point, the longer."""
        return self.summed(cross(*self.sides(points)))

    def bending(self, points, step):
        """How `facing` changes on the way from `points` to `points + much * step`: it is `facing(points) + much * first + much² * second`, exactly. So a slider
        that is dragged costs the processor nothing: the card works out both the points and the light from the one number that changes."""
        one, two = self.sides(points)
        move_one, move_two = self.sides(step)
        return self.summed(cross(one, move_two) + cross(move_one, two)), self.summed(cross(move_one, move_two))


def cross(one, two):
    """`np.cross` for rows of three, in a third of its time."""
    out = np.empty_like(one)
    for axis, (b, c) in enumerate(((1, 2), (2, 0), (0, 1))):
        np.subtract(one[:, b] * two[:, c], one[:, c] * two[:, b], out=out[:, axis])
    return out


def length_one(ways):
    return ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-12)


def turned(normals, before, now):
    """The normals turned by what the surface turned from `before` to `now` (n x 3 each, of any length)."""
    a, b = length_one(before), length_one(now)
    v, c = np.cross(a, b), (a * b).sum(axis=1, keepdims=True)
    out = normals * c + np.cross(v, normals) + v * ((v * normals).sum(axis=1, keepdims=True) / np.maximum(1 + c, 1e-3))
    return np.where((np.abs(now).sum(axis=1, keepdims=True) > 0) & (np.abs(before).sum(axis=1, keepdims=True) > 0), out, normals)


def picture_of(doc, binary, texture):
    """An image of a GLB: h x w x 3 or 4, red first."""
    layout = doc["bufferViews"][doc["images"][doc["textures"][texture]["source"]]["bufferView"]]
    start = layout.get("byteOffset", 0)
    found = cv2.imdecode(np.frombuffer(bytes(binary[start:start + layout["byteLength"]]), np.uint8), cv2.IMREAD_UNCHANGED)
    if found.dtype != np.uint8:
        found = (found / 257).astype(np.uint8)
    if found.ndim == 2:
        found = cv2.cvtColor(found, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(found, cv2.COLOR_BGRA2RGBA if found.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def rough_too(relief, rough):
    """A relief with how rough a thing is from place to place as its fourth value; a flat one where there is none."""
    if rough is None:
        return relief
    relief = np.full((*rough.shape[:2], 3), (128, 128, 255), np.uint8) if relief is None else relief[..., :3]
    return np.dstack([relief, cv2.resize(rough[..., 1], relief.shape[1::-1], interpolation=cv2.INTER_LINEAR)])


def serves(told, doc, binary, body):
    """Whether the skin without clothes that lies beside a GLB is of just this GLB (whoever writes one writes into it a sum over the skin of the file) and goes on under the
    clothes all round."""
    total = 0
    for mesh in body.meshes:
        if mesh.part == "skin":
            total = zlib.crc32(np.ascontiguousarray(toon_glb.accessor(doc, binary, mesh.primitive["attributes"]["POSITION"]), np.float32).tobytes(), total)
    return ("sum" not in told or int(told["sum"]) == total) and ("whole" not in told or bool(told["whole"]))


def matrices(turns, slides, sizes):
    """Turns (n x 4 as x, y, z, w), slides and sizes (n x 3) as matrices (n x 4 x 4)."""
    x, y, z, w = (turns / np.linalg.norm(turns, axis=1, keepdims=True)).T
    out = np.zeros((len(turns), 4, 4))
    out[:, 0, 0], out[:, 0, 1], out[:, 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    out[:, 1, 0], out[:, 1, 1], out[:, 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    out[:, 2, 0], out[:, 2, 1], out[:, 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    out[:, :3, :3] *= sizes[:, None, :]
    out[:, :3, 3], out[:, 3, 3] = slides, 1
    return out


class Clip:
    """A clip as a picture every 24th of a second: turns (frames x joints x 4), slides and sizes (frames x joints x 3) of each joint against its parent."""

    def __init__(self, name, table, joints, rest):
        self.name = name
        self.length = max((float(times[-1]) for times, _, _ in table.values()), default=0.0)
        frames = int(round(self.length * FPS)) + 1
        at = np.arange(frames) / FPS
        self.turns, self.slides, self.sizes = (np.repeat(values[None], frames, axis=0) for values in rest)
        for number, joint in enumerate(joints):
            for path, into in (("rotation", self.turns), ("translation", self.slides), ("scale", self.sizes)):
                if (joint, path) in table:
                    times, values, way = table[joint, path]
                    into[:, number] = sampled(times, values, at, way == "STEP", path == "rotation")

    def at(self, time):
        """Between two pictures it goes straight; past the end it begins again."""
        last = len(self.turns) - 1
        place = (time % self.length if self.length and time != self.length else min(time, self.length)) * FPS
        one = min(int(place), last)
        two, share = min(one + 1, last), place - one
        blend = [values[one] + share * (values[two] - values[one]) for values in (self.slides, self.sizes)]
        a, b = self.turns[one], self.turns[two]
        return a + share * (np.where((a * b).sum(axis=1, keepdims=True) < 0, -b, b) - a), *blend


def sampled(times, values, at, step, turns):
    if len(times) == 1 or np.ptp(values, axis=0).max() < 1e-9:
        return np.repeat(values[:1], len(at), axis=0)
    after = np.clip(np.searchsorted(times, at + 1e-5, side="right"), 1, len(times) - 1)
    before = after - 1
    share = np.clip((at - times[before]) / np.maximum(times[after] - times[before], 1e-9), 0, 1)[:, None]
    if step:
        share = (share >= 1).astype(float)
    one, two = values[before].astype(float), values[after].astype(float)
    if turns:
        two = np.where((one * two).sum(axis=1, keepdims=True) < 0, -two, two)
    return one + share * (two - one)


class Figure:
    """A person of a GLB. `stamp` is another number whenever other pieces are there: who holds something worked out from them looks at it. `tints` is what is only
    tried on a piece, by its name: what its light is multiplied by besides its own `tint` (three numbers), or another image in the place of its own. `bare` is the
    skin without what the garments of the file did to it; None where nobody kept it, and then no other garment can be put on (`undress`). `path`: the file it was read from."""

    def __init__(self, name, pieces, skeleton=None):
        self.name, self.stamp, self.bare, self.sex, self.path = name, 0, None, "female", None
        self.own = {part: [piece for piece in pieces if piece.part == part] for part in PARTS}
        self.worn, self.tints, self.aside = {}, {}, None
        self._whole, self._first, self._clips, self._stand = None, None, {}, None
        self.bones = skeleton
        self.joints = skeleton.places if skeleton else {}
        self.marks = self._marks()

    @classmethod
    def read(cls, path, images=True):
        """`images=False` leaves the maps out, for who only measures."""
        doc, binary = toon_glb.read(path)
        body = toon_glb.character((doc, binary))
        kept, pieces = {}, []

        def picture(told):
            if told is None or not images:
                return None
            if told["index"] not in kept:
                kept[told["index"]] = picture_of(doc, binary, told["index"])
            return kept[told["index"]]

        for mesh in body.meshes:
            found, material, paint = mesh.primitive["attributes"], mesh.material, mesh.material.get("pbrMetallicRoughness", {})
            turn = mesh.turn
            set_down = lambda index, places=None: toon_glb.to_blender(np.einsum("vab,vb->va", turn if places is None else turn[places], toon_glb.accessor(doc, binary, index).astype(float)
                                                                                if places is None else index)).astype(np.float32)
            keys = {}
            for number, key in enumerate(mesh.shapes):
                keys[key] = Key(doc, binary, mesh.primitive["targets"][number], turn)
            sides, more = [piece.name.split("+")[0] for piece in pieces].count(mesh.name), material.get("extensions", {})
            pieces.append(Piece(
                name=mesh.name if not sides else f"{mesh.name}+{sides}", part=part_of(mesh.name, material.get("name", "")), points=mesh.points.astype(np.float32),
                triangles=mesh.triangles.astype(np.int32), uv=None if mesh.uv is None else mesh.uv.astype(np.float32), image=picture(paint.get("baseColorTexture")),
                two_sided=bool(material.get("doubleSided")), seen_through={"MASK": "MASK", "BLEND": "BLEND"}.get(material.get("alphaMode"), ""),
                tint=tuple(paint.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))), rough=paint.get("roughnessFactor", 1.0),
                gloss=more.get("KHR_materials_specular", {}).get("specularFactor", 1.0), glow=float(max(material.get("emissiveFactor", (0.0,)))),
                relief=rough_too(picture(material.get("normalTexture")), picture(paint.get("metallicRoughnessTexture"))),
                normals=length_one(set_down(found["NORMAL"])), bones=toon_glb.accessor(doc, binary, found["JOINTS_0"]).astype(np.uint8),
                weights=evened(toon_glb.accessor(doc, binary, found["WEIGHTS_0"])), keys=keys))
        figure = cls(Path(path).stem, pieces, Skeleton(doc, binary, body.joints))
        figure.path = Path(path)
        beside = figure.path.with_suffix(".bare.npz")
        if beside.is_file():
            with np.load(beside) as told:
                if serves(told, doc, binary, body):
                    figure.undress(**{word: told[word] for word in ("points", "triangles", "uv", "bones", "weights")})
                else:
                    print(f"{beside.name} is of another state of {figure.path.name}, or its skin has holes under the clothes: nothing can be cut from it", file=sys.stderr)
        return figure

    # ---- pieces

    def undress(self, points, triangles, uv, bones, weights):
        """The skin as it was before the garments of the file (`<name>.bare.npz` beside the GLB): first the points of the skin of the GLB in their order, where they were
        before any garment, then those that the GLB has not because a garment lies over them; the triangles of all; and for each point its place on the map, its joints
        (their numbers in the GLB) and shares. What a garment of the file hides and takes in is told by which of them lies nearest, so each can be taken off alone."""
        skin, clothes = self.own["skin"][0], [part for part in ("top", "bottom", "shoes", "worn") if self.own[part]]
        count, points, triangles = len(skin.points), np.asarray(points, np.float32), np.asarray(triangles, np.int32)
        if len(points) < count or not clothes:
            return
        there = {tuple(sorted(corners)) for corners in skin.triangles.tolist()}
        gone, taken = np.array([tuple(sorted(corners)) not in there for corners in triangles.tolist()]), np.zeros_like(points)
        taken[:count] = skin.points - points[:count]
        still = (np.abs(taken) < 1e-5).all(axis=1)
        taken[still] = 0
        normals = length_one(Surface(triangles, places_of(points)).facing(points)).astype(np.float32)
        normals[:count][still[:count]] = skin.normals[still[:count]]
        self.bare = replace(skin, points=points, triangles=triangles, uv=np.asarray(uv, np.float32), normals=normals, bones=np.asarray(bones, np.uint8), weights=evened(weights))
        self.own["skin"][0] = self.bare
        trees = [cKDTree(np.concatenate([piece.points for piece in self.own[part]])) for part in clothes]
        nearest = lambda places: np.stack([tree.query(places)[0] for tree in trees]).argmin(axis=0)
        by_point, by_triangle = nearest(points), nearest(points[triangles].mean(axis=1))
        for number, part in enumerate(clothes):
            self.own[part][0].tucks, self.own[part][0].hides = taken * (by_point == number)[:, None], gone & (by_triangle == number)
        self._whole = None

    @property
    def pieces(self):
        return [piece for part in PARTS for piece in self.worn.get(part, self.own[part])]

    def put(self, part, pieces):
        """Other pieces in the place of all that is of that part; an empty list leaves it bare. None, as `back`, gives it back what the file had."""
        self.as_it_was(False)
        before = self.worn.get(part, self.own[part])
        now = self.own[part] if pieces is None else list(pieces)
        if any(piece.part != part for piece in now):
            raise ValueError(f"a piece of {part} says that it is {[piece.part for piece in now if piece.part != part][0]}")
        if not self.worn:
            # All as in the file, for `as_it_was`: it is there already.
            self._first = self._whole
        if pieces is None:
            self.worn.pop(part, None)
        else:
            self.worn[part] = now
        for piece in before:
            self.tints.pop(piece.name, None)
        self.stamp += 1
        body = lambda piece: (piece.lift, *(id(one) for one in (piece.points, piece.triangles, piece.uv, piece.normals, piece.bones, piece.hides, piece.tucks)))
        if not self.worn:
            self._whole = self._first
        elif self._whole is not None and len(before) == len(now) and all(new is old or new.normals is not None and body(new) == body(old) for new, old in zip(now, before)):
            # The same body with other paint: nothing has to be worked out anew.
            other = {id(old): new for old, new in zip(before, now)}
            self._whole = SimpleNamespace(**{**vars(self._whole), "spans": [(other.get(id(piece), piece), *span) for piece, *span in self._whole.spans]})
        else:
            self._whole = None

    def back(self, part):
        self.put(part, None)

    def as_it_was(self, yes):
        """Shows what the file has in the place of all that was put on or is only tried, till it is told no (or something is put on)."""
        if yes == (self.aside is not None) or yes and not self.worn and not self.tints:
            return
        self.stamp += 1
        if yes:
            self.aside, self.worn, self.tints, self._whole = (self.worn, self.tints, self._whole), {}, {}, self._first
        else:
            self._first = self._whole
            (self.worn, self.tints, self._whole), self.aside = self.aside, None

    @property
    def held(self):
        """The pieces that are shown, and those that come back when `as_it_was` ends."""
        return [*self.pieces, *(piece for pieces in (self.aside[0].values() if self.aside else ()) for piece in pieces)]

    def piece(self, part):
        """The first piece of a part, None if there is none: the body is `piece("skin")`."""
        return next((piece for piece in self.pieces if piece.part == part), None)

    @property
    def whole(self):
        """All pieces in one: `points`, `normals`, `triangles`, `uv`, `bones`, `weights`, the `surface`, `spans`: (piece, its points, its triangles) as slices, and `numbers`:
        which triangle of its piece each one is (the skin has more than are drawn). As long as `points` is the same array only the paint is another."""
        if self._whole is None:
            self._whole = gathered(self)
        return self._whole

    # ---- where things are

    def _marks(self):
        """The landmarks of the figure as its file has it (`toon_glb.marks`: right, left, middle, unit, nose, chin, crown, floor, head, stature, heads), `radius` of
        an eye, and `joints` by name. None where a figure has no face."""
        every = lambda part: np.concatenate([piece.points for piece in self.own[part]]) if self.own[part] else np.zeros((0, 3))
        skin, eyes = every("skin"), every("eyes")
        if not len(skin) or not len(eyes):
            return SimpleNamespace(joints=self.joints, floor=float(skin[:, 2].min()) if len(skin) else 0.0)
        lowest = min(float(piece.points[:, 2].min()) for piece in self.pieces if len(piece.points))
        try:
            found = toon_glb.marks(skin, eyes, lowest)
        except ValueError:
            return SimpleNamespace(joints=self.joints, floor=lowest)
        right = eyes[eyes[:, 0] < eyes[:, 0].mean()]
        found.radius, found.joints = float(np.ptp(right[:, 0]) / 2), self.joints
        return self._measured(found, eyes)

    def _measured(self, marks, eyes):
        """The same marks with what the rules of the sliders ask of a person besides (`core/toon/shape.py`, `measured`), where that file is there."""
        rules = shape_rules()
        if not hasattr(rules, "measured"):
            return marks
        body, opened = self.own["skin"][0], None
        if "jawOpen" in body.keys:
            there, moves, _ = body.keys["jawOpen"]
            opened = np.array(body.points, float)
            opened[there] += moves
        clothes = [piece.points for part in ("top", "bottom") for piece in self.own[part]]
        return rules.measured(marks, body.points, body.triangles, eyes, uv=body.uv, opened=opened, clothes=np.concatenate(clothes) if clothes else None, patches=True)

    # ---- how it moves

    @property
    def clips(self):
        return self.bones.clips if self.bones else []

    @property
    def expressions(self):
        """The names of all that a face can do in this file."""
        return list(dict.fromkeys(key for piece in self.pieces for key in piece.keys))

    def clip(self, name):
        """A clip, read when it is first asked for: all sixty would take a second."""
        if name not in self._clips:
            self._clips[name] = self.bones.clip(name)
        return self._clips[name]

    def standing(self):
        """Who says how this figure stands straight (`stand.Stand`), None for who cannot."""
        from core.toon import stand
        self._stand = self._stand or stand.Stand.of(self)
        return self._stand

    def room(self, points, joints=None, stride=1.0):
        """How many degrees farther out the arms hang in the straight stand, for the hands to be beside the hips and what is worn there (`Stand.room`)."""
        from core.toon import stand
        return self.standing().room(stand.STANDS[self.sex], points, joints, stride) if self.standing() else 0.0

    def crowds(self, step):
        """Whether a slider that goes that way asks for another `room`."""
        return bool(self.standing() and self.standing().crowds(step))

    def pose(self, clip, time=0.0, joints=None, stride=1.0, wide=0.0):
        """The matrix of each joint (joints x 4 x 4) that takes a point from the rest to where that clip has it at that time (seconds); no clip, or one the figure has
        not: as it rests. "stand" is no clip: straight, as somebody stands who is looked at, `sex` telling how. `joints` are their places under the sliders (joints x 3),
        if they are not those of the file, `stride` what the slide of the whole figure is multiplied by (`Shaped.stride`), and `wide` is for that stand alone (`room`)."""
        if clip == "stand" and clip not in self.clips:
            from core.toon import stand
            if self.standing():
                return self.standing().matrices(stand.STANDS[self.sex], joints, stride, wide)
            clip = "idle"
        return self.bones.matrices(self.clip(clip).at(time) if clip in self.clips else self.bones.rest, joints, stride)

    def posed(self, bones, points=None):
        """All the points (n x 3) where those matrices take them."""
        whole = self.whole
        points = whole.points if points is None else points
        out = np.zeros_like(points)
        for corner in range(4):
            share = whole.weights[:, corner:corner + 1]
            of = bones[whole.bones[:, corner]].astype(np.float32)
            out += share * (np.einsum("vab,vb->va", of[:, :3, :3], points) + of[:, :3, 3])
        return out


def shape_rules():
    """`core/toon/shape.py`, the rules of the sliders; None where it is not there. It is asked for when it is needed, for the tests have small rules of their own."""
    try:
        from core.toon import shape
    except ImportError:
        return None
    return shape


def evened(weights):
    weights = np.asarray(weights, np.float32)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)


class Key:
    """An expression of one piece, read when it is first shown: `places` (k), `moves` and `turns` of the normals (k x 3)."""

    def __init__(self, doc, binary, target, turn):
        self.told, self.read = (doc, binary, target, turn), None

    def __iter__(self):
        if self.read is None:
            doc, binary, target, turn = self.told
            move = toon_glb.accessor(doc, binary, target["POSITION"]).astype(float)
            way = toon_glb.accessor(doc, binary, target["NORMAL"]).astype(float) if "NORMAL" in target else np.zeros_like(move)
            there = np.flatnonzero((np.abs(move) > 1e-7).any(axis=1) | (np.abs(way) > 1e-4).any(axis=1))
            size = np.cbrt(np.abs(np.linalg.det(turn[there]))) if len(there) else np.ones(0)
            self.read = (there, *(toon_glb.to_blender(np.einsum("vab,vb->va", turn[there], values[there]) / by[:, None]).astype(np.float32) for values, by in ((move, np.ones(len(there))), (way, size))))
            self.told = None
        return iter(self.read)

    def __getstate__(self):
        """To another process goes what was read, not the whole file it was read from."""
        return {"told": None, "read": tuple(self)}


class Skeleton:
    """The joints of a GLB: their `names` in order, `places` by name (metres, at rest), and what a clip does to them."""

    def __init__(self, doc, binary, placed):
        self.doc, self.binary, skin = doc, binary, doc["skins"][0]
        nodes, parent = doc["nodes"], {child: index for index, node in enumerate(doc["nodes"]) for child in node.get("children", ())}
        self.order = skin["joints"]
        number = {joint: index for index, joint in enumerate(self.order)}
        self.names = [nodes[joint]["name"].split(":")[-1] for joint in self.order]
        self.full = [nodes[joint]["name"] for joint in self.order]
        self.places = {name: np.asarray(placed[name], float) for name in self.names}
        self.at_rest = np.array([self.places[name] for name in self.names])
        self.clips = [clip["name"] for clip in doc.get("animations", ())]
        self.parent = np.array([number.get(parent.get(joint), -1) for joint in self.order])
        # What stands over the first joint, and does not move: the node that gives the skeleton its size.
        self.over = np.repeat(np.eye(4)[None], len(self.order), axis=0)
        for index in np.flatnonzero(self.parent < 0):
            above = parent.get(self.order[index])
            while above is not None:
                self.over[index] = toon_glb.local(nodes[above]) @ self.over[index]
                above = parent.get(above)
        depth = np.zeros(len(self.order), int)
        for index in range(len(self.order)):
            at = index
            while self.parent[at] >= 0:
                at, depth[index] = self.parent[at], depth[index] + 1
        self.levels = [np.flatnonzero(depth == level) for level in range(int(depth.max()) + 1)]
        told = lambda word, silent: np.array([nodes[joint].get(word, silent) for joint in self.order], float)
        self.rest = told("rotation", (0, 0, 0, 1)), told("translation", (0, 0, 0)), told("scale", (1, 1, 1))
        self.lying = self.chained(matrices(*self.rest))

    def turns_of(self, moved):
        """How a clip turns each joint against the one before it: an axis times an angle (joints x 3), in Blender's axes, as the figure rests."""
        lying = self.lying[:, :3, :3]
        lying = TO_BLENDER[:3, :3] @ (lying / np.linalg.norm(lying, axis=1, keepdims=True))
        still, now = (matrices(turns, np.zeros((len(turns), 3)), np.ones((len(turns), 3)))[:, :3, :3] for turns in (self.rest[0], moved[0]))
        return np.array([cv2.Rodrigues(lie @ one.T @ two @ lie.T)[0].ravel() for lie, one, two in zip(lying, still, now)])

    def chained(self, local):
        out = np.empty_like(local)
        for number, level in enumerate(self.levels):
            above = self.over[level] if number == 0 else out[self.parent[level]]
            out[level] = above @ local[level]
        return out

    def clip(self, name):
        found = next((clip for clip in self.doc.get("animations", ()) if clip["name"] == name), None)
        if found is None:
            raise KeyError(f"no clip {name}")
        table = {(joint.split(":")[-1], path): entry for (joint, path), entry in toon_glb.clip_table(self.doc, self.binary, found).items()}
        return Clip(name, table, self.names, self.rest)

    def matrices(self, moved, joints=None, stride=1.0):
        """From (turns, slides, sizes) of every joint to the matrices that take the skin with them. A joint that a slider set elsewhere keeps the heading it rests with
        and what a clip slides it by, as `Scene.move_joints` leaves it in the file; what slides the whole figure is `stride` times as far."""
        turns, slides, sizes = moved
        lying = self.lying
        if stride != 1.0:
            slides = np.where((self.parent < 0)[:, None], self.rest[1] + stride * (slides - self.rest[1]), slides)
        if joints is not None:
            lying = self.lying.copy()
            lying[:, :3, 3] = np.asarray(joints, float) @ TO_BLENDER[:3, :3]
            over = np.where((self.parent < 0)[:, None, None], self.over, lying[self.parent])
            slides = slides - self.rest[1] + np.einsum("jab,jb->ja", np.linalg.inv(over[:, :3, :3]), lying[:, :3, 3] - over[:, :3, 3])
        return (TO_BLENDER @ self.chained(matrices(turns, slides, sizes)) @ np.linalg.inv(lying) @ TO_BLENDER.T).astype(np.float32)


def finished(piece, figure):
    """The piece, with what whoever made it left open written into it: the way its surface looks at each point, and the joints that take it along."""
    points, triangles = np.asarray(piece.points, np.float32), np.asarray(piece.triangles, np.int32)
    if piece.normals is None:
        piece.normals = length_one(Surface(triangles, places_of(points)).facing(points)) if len(triangles) else np.zeros_like(points)
    if piece.bones is None:
        from core.toon import follow
        piece.bones, piece.weights = follow.bound(points, figure)
    return piece


def gathered(figure):
    spans, first, start, parts = [], 0, 0, {word: [] for word in ("points", "normals", "triangles", "uv", "bones", "weights", "place", "numbers")}
    skin, far = figure.piece("skin"), 0
    count, corners = (len(skin.points), np.asarray(skin.triangles, np.int32)) if skin else (0, np.zeros((0, 3), np.int32))
    covered, lost, taken = np.zeros(count, bool), np.zeros(len(corners), bool), np.zeros((count, 3), np.float32)
    for piece in figure.pieces:
        if piece.hides is not None and len(piece.hides) == len(corners):
            lost |= piece.hides
        elif piece.hides is not None and len(piece.hides) == count:
            covered |= piece.hides
        if piece.tucks is not None and len(piece.tucks) == count:
            # Under two garments the one that takes the skin further in counts.
            more = np.square(piece.tucks).sum(axis=1) > np.square(taken).sum(axis=1)
            taken[more] = piece.tucks[more]
    for piece in figure.pieces:
        finished(piece, figure)
        points, triangles = np.asarray(piece.points, np.float32), np.asarray(piece.triangles, np.int32)
        numbers = np.arange(len(triangles))
        if piece is skin:
            points, numbers = points + taken, numbers[~(lost | covered[triangles].all(axis=1))]
            triangles = triangles[numbers]
        parts["points"].append(points)
        parts["normals"].append(np.asarray(piece.normals, np.float32))
        parts["triangles"].append(triangles + first)
        parts["numbers"].append(numbers)
        parts["uv"].append(np.zeros((len(points), 2), np.float32) if piece.uv is None else np.asarray(piece.uv, np.float32))
        parts["bones"].append(np.asarray(piece.bones, np.uint8))
        parts["weights"].append(np.asarray(piece.weights, np.float32))
        place = places_of(points, piece.normals)
        parts["place"].append(place + far)
        spans.append((piece, slice(first, first + len(points)), slice(start, start + len(triangles))))
        first, start, far = first + len(points), start + len(triangles), far + (int(place.max()) + 1 if len(place) else 0)
    whole = SimpleNamespace(**{word: np.concatenate(found) for word, found in parts.items()}, spans=spans)
    whole.surface = Surface(whole.triangles, whole.place)
    whole.facing = whole.surface.facing(whole.points)
    return whole


class Shaped:
    """A figure under sliders. `sliders` is {name: slider}, each with a `field(points, marks)`; a name nobody has is left alone, so a document of tomorrow opens."""

    def __init__(self, figure, sliders):
        self.figure, self.sliders, self.known = figure, sliders, {}
        self.waiting, self.worker, self.lock, self.reaches, self.faces = [], None, threading.Lock(), {}, None
        rules = shape_rules()
        self.own_rules = rules is not None and any(slider is rules.SLIDERS.get(name) for name, slider in sliders.items())

    def forget(self):
        """Drops what was worked out for pieces that are not there any more."""
        there = {id(piece.points) for piece in self.figure.held}
        with self.lock:
            self.known = {key: value for key, value in self.known.items() if key[1] is None or key[1] in there}

    def step(self, name):
        """How far that slider at 1 takes each point of the figure (n x 3) and each joint (joints x 3). Worked out once for each piece."""
        if name not in self.sliders:
            return np.zeros_like(self.figure.whole.points), np.zeros_like(self.figure.bones.at_rest if self.figure.bones else np.zeros((0, 3)))
        return np.concatenate([self.step_of(piece, name) for piece, _, _ in self.figure.whole.spans]), self.joints_of(name)

    def joints_of(self, name):
        """How far that slider at 1 takes each joint."""
        joints = self.known.get((name, None))
        if joints is None:
            rest = self.figure.bones.at_rest if self.figure.bones else np.zeros((0, 3))
            joints = np.asarray(self.sliders[name].field(rest, self.figure.marks), float) if len(rest) else rest
            with self.lock:
                self.known[name, None] = joints
        return joints

    def step_of(self, piece, name):
        """The same for one piece. Each is asked for alone: a rule may tell an eye by it that all of it is one. The lock is held only while something is put down: who drags a
        slider must not wait for the thread that works out others (at worst both do the same)."""
        key, thing = (name, id(piece.points)), self.thing(piece)
        found = self.known.get(key)
        if found is None or len(found[0]) != len(thing) or any(one.points is not points for one, points in zip(thing, found[0])):
            steps = [np.asarray(self.sliders[name].field(np.asarray(one.points, float), self.figure.marks), float) for one in thing]
            if len(thing) > 1 or thing[0].part == "worn" and self.own_rules:
                steps = shape_rules().unbent([(one.name, np.asarray(one.points, float)) for one in thing], steps)
            all_ = [one.points for one in thing]
            with self.lock:
                for one, step in zip(thing, steps):
                    self.known[name, id(one.points)] = all_, step.astype(np.float32)
            found = self.known[key]
        return found[1]

    def thing(self, piece):
        """The pieces that only go together: all of a thing that does not bend, as the frame of glasses and their lenses, which slide, turn and grow and stay what they are.
        Any other piece goes for itself."""
        rules = shape_rules()
        if piece.part != "worn" or not self.own_rules or not rules.is_stiff(rules.thing_of(piece.name)):
            return [piece]
        found = [one for one in self.figure.pieces if one.part == "worn" and rules.thing_of(one.name) == rules.thing_of(piece.name)]
        return found if any(one is piece for one in found) else [piece]

    def prepare(self, names):
        """Works these sliders out beside what else goes on, one after the other, so that they are there when somebody takes hold of one."""
        self.waiting = [name for name in names if name in self.sliders]
        if self.waiting and not (self.worker and self.worker.is_alive()):
            self.worker = threading.Thread(target=self._prepare)
            self.worker.start()

    def _prepare(self):
        while True:
            try:
                name = self.waiting.pop(0)
            except IndexError:
                return
            for piece, _, _ in self.figure.whole.spans:
                if not threading.main_thread().is_alive():
                    # The program ends, and waits for this thread: one that is cut off in the middle of a sum can hang it for good.
                    return
                self.step_of(piece, name)

    def reach(self, name):
        """How far that slider takes what it takes furthest (metres), and what share of the figure goes along."""
        if name not in self.reaches:
            skin = self.figure.piece("skin") or self.figure.pieces[0]
            far = np.linalg.norm(np.asarray(self.sliders[name].field(np.asarray(skin.points[::max(len(skin.points) // 1500, 1)], float), self.figure.marks), float), axis=1)
            self.reaches[name] = max(float(far.max()), 1e-6), float((far > 0.3 * far.max()).mean())
        return self.reaches[name]

    def belongs(self, place, names):
        """Which of these sliders one means who points at that place (at rest): the one that takes it furthest, against how far it takes anything, and of two like
        that the one that moves less of the rest. None if no one moves it."""
        best = (0.15, None)
        for name in names:
            most, broad = self.reach(name)
            share = float(np.linalg.norm(self.sliders[name].field(np.asarray(place, float).reshape(1, 3), self.figure.marks))) / most * (1 - 0.5 * broad)
            best = max(best, (share, name), key=lambda one: one[0])
        return best[1]

    def held(self, values):
        """The values as far as they go together on this figure: where they would turn skin over, the sliders that do it are let go of (`shape.held`). Of values it has given back it takes nothing more."""
        rules = shape_rules()
        return rules.held(self.figure.whole, self.figure.marks, values) if self.own_rules and hasattr(rules, "held") else values

    def at(self, values):
        """The points (n x 3) and the joints (joints x 3) with the sliders at `values`, {name: value}, as far as they go together; and no lid inside the eye behind it. In shoes with
        a thick sole all of it lies higher at rest already (`Piece.lift`), points and joints alike: so it does in every clip, on the screen as in the file."""
        points, joints, values = self.figure.whole.points.copy(), self.figure.bones.at_rest.copy() if self.figure.bones else np.zeros((0, 3)), self.held(values)
        for name, value in values.items():
            if value and name in self.sliders:
                step, places = self.step(name)
                points += np.float32(value) * step
                joints += value * places
        if self.own_rules and hasattr(shape_rules(), "off_globes"):
            points = shape_rules().off_globes(self.figure.whole.points, points, self.figure.marks, values)
        for piece in self.figure.pieces:
            for name, step in piece.joints.items():
                joints[self.figure.bones.names.index(name)] += step
            if piece.lift:
                points[:, 2] += np.float32(piece.lift)
                joints[:, 2] += piece.lift
        return points, joints

    def moves(self, piece, key, values):
        """What an expression does to a piece under the sliders: (places k, moves k x 3, turns of the normals k x 3). A place that goes from one point to another goes
        from where the sliders take the one to where they take the other: lids that shut still shut. A mouth keeps the moves it had, as in the file for the game."""
        there, moves, turns = piece.keys[key]
        values = {name: value for name, value in self.held(values).items() if value and name in self.sliders}
        if not len(there) or not values:
            return there, moves, turns
        rest, out = np.asarray(piece.points, float)[there], np.array(moves, float)
        if self.own_rules:
            return there, np.asarray(shape_rules().carried(key, rest, moves, self.figure.marks, values), np.float32), turns
        if key.startswith(MOUTH_KEYS):
            return there, moves, turns
        for name, value in values.items():
            out += value * (np.asarray(self.sliders[name].field(rest + moves, self.figure.marks), float) - self.step_of(piece, name)[there])
        return there, out.astype(np.float32), turns

    def face(self, weights, values):
        """What a face, {expression: 0 to 1}, does to the whole figure under the sliders: (the numbers of the points it moves, how far each goes, how its normal turns).
        What was worked out for these sliders is kept, for somebody who speaks asks for another face sixty times a second."""
        whole, kept = self.figure.whole, self.faces
        if kept is None or kept.points is not whole.points or kept.values != values:
            kept = self.faces = SimpleNamespace(points=whole.points, values=dict(values), there=np.zeros(0, int), ways={})
        new = {}
        for name in weights:
            if name not in kept.ways:
                found = [(span.start + there, np.hstack([moves, turns])) for piece, span, _ in whole.spans if name in piece.keys for there, moves, turns in [self.moves(piece, name, values)]]
                new[name] = [np.concatenate(one) for one in zip(*found)] if found else (np.zeros(0, int), np.zeros((0, 6), np.float32))
        if new:
            # All of them on the same points, one after the other in memory: then a face is a sum of a few plain rows.
            there = np.unique(np.concatenate([kept.there, *(numbers for numbers, _ in new.values())]))
            for name, (numbers, ways) in {**{name: (kept.there, ways) for name, ways in kept.ways.items()}, **new}.items():
                kept.ways[name] = np.zeros((len(there), 6), np.float32)
                kept.ways[name][np.searchsorted(there, numbers)] = ways
            kept.there = there
        out = np.zeros((len(kept.there), 6), np.float32)
        for name, much in weights.items():
            out += np.float32(much) * kept.ways[name]
        return kept.there, out[:, :3], out[:, 3:]

    def stride(self, values):
        """How far a clip slides the whole figure under the sliders, against what is in the file: with longer legs a step goes further."""
        return shape_rules().slide_times(self.figure.marks, self.held(values)) if self.own_rules and values and hasattr(shape_rules(), "slide_times") else 1.0
