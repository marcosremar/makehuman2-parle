#!/usr/bin/env python3
"""
    License information: data/licenses/makehuman_license.txt

    Photographs of heads, many of them fast: the figure as the editor has it (`core/toon/figure.py`, so what is seen is what the window shows), under any sliders and expressions, always in the
    same light. One Blender for all pictures of a batch; Cycles on the processor, about half a second for a picture of 200 pixels.

        from toon_face_photo import Sitter, shoot
        one = Sitter("mulher.glb")                                       # puts on a plain T-shirt and a cap of plain hair (`dressed`)
        shoot([one.shot({"nose_wide": 1.0}, {"jawOpen": 0.5}, "front")], size=(400, 440))     -> [rows x columns x 3, uint8]

    The shirt and the hair belong to the picture alone (`shirt`, `hair`): made by rule on whoever sits, and carried by the sliders as every other piece is.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Where the camera stands, seen from the middle between the eyes (aside, ahead as minus, up), how far under the eyes it looks (eye distances) and how much of the face it sees (eye distances wide).
VIEWS = {"front": ((0, -1, 0), 0.38, 3.9), "three": ((0.75, -1, 0.04), 0.38, 3.9), "side": ((1, 0, 0), 0.38, 4.4), "back": ((-0.3, 1, 0.1), 0.38, 4.4), "bust": ((0, -1, 0), 0.75, 6.2),
         "bust34": ((0.75, -1, 0.04), 0.75, 6.2), "eyes": ((0, -1, 0), 0.0, 2.2), "eyes34": ((0.75, -1, 0.04), 0.0, 2.2), "mouth": ((0, -1, 0), 0.9, 1.5), "ear": ((1, -0.25, 0), 0.1, 1.9),
         "below": ((0.35, -1, -0.45), 0.55, 3.0)}
SHIRT = {"female": (72, 118, 142), "male": (120, 132, 112)}
# The hair the two standard heads wear, a bun and a parting, and its colour at root and tip.
HAIR = {"female": ("helena", ((0.20, 0.12, 0.085), (0.52, 0.34, 0.24))), "male": ("paulo", ((0.12, 0.085, 0.07), (0.38, 0.27, 0.21)))}
# What is other for these heads than for who had that hair first: the edge lower over the forehead.
HAIRS = {"helena": {"forehead": 0.56}, "paulo": {"forehead": 0.60}, "vendedor-mate": {"forehead": 0.72}, "claudia": {"forehead": 0.62}, "heitor": {"forehead": 0.66}}
GROUND = (196, 204, 210)


# ---- in Blender

def render(folder):
    import bpy
    from mathutils import Vector
    told = json.loads((Path(folder) / "told.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    linear = lambda colour: [((c / 255 + 0.055) / 1.055) ** 2.4 if c > 10 else c / 255 / 12.92 for c in colour]
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", told["samples"], True
    scene.cycles.max_bounces, scene.cycles.diffuse_bounces, scene.cycles.transparent_max_bounces = 3, 2, 6
    scene.render.use_persistent_data = False
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = told["size"]
    scene.render.image_settings.file_format = "PNG"
    world = scene.world = bpy.data.worlds.new("w")
    world.use_nodes = True
    # What the camera sees behind is one plain colour, what lights the face from all round another.
    nodes, links = world.node_tree.nodes, world.node_tree.links
    seen, fill, mix, path = nodes["Background"], nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeMixShader"), nodes.new("ShaderNodeLightPath")
    seen.inputs[0].default_value, seen.inputs[1].default_value = (*linear(GROUND), 1), 1.0
    fill.inputs[0].default_value, fill.inputs[1].default_value = (0.86, 0.92, 1.0, 1), 0.42
    links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    links.new(fill.outputs[0], mix.inputs[1])
    links.new(seen.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["World Output"].inputs[0])
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.lens, camera.data.sensor_width, camera.data.sensor_fit = 85, 36, "HORIZONTAL"
    scene.collection.objects.link(camera)
    scene.camera = camera
    lamps = []
    for place, power, large, colour in (((-0.55, -1.0, 0.65), 13, 0.55, (1.0, 0.95, 0.88)), ((0.9, -0.8, 0.1), 3.6, 0.8, (0.9, 0.95, 1.0)), ((0.5, 0.9, 0.8), 9, 0.4, (1.0, 1.0, 1.0))):
        lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "AREA"))
        lamp.data.energy, lamp.data.size, lamp.data.color = power, large, colour
        scene.collection.objects.link(lamp)
        lamps.append((lamp, Vector(place)))
    sitters = {}
    for name, pieces in told["sitters"].items():
        kept = np.load(Path(folder) / f"{name}.npz")
        for number, piece in enumerate(pieces):
            key = f"{name}-{number}"
            faces, uv, count = kept[f"faces{number}"], kept[f"uv{number}"], int(kept[f"count{number}"])
            mesh = bpy.data.meshes.new(key)
            mesh.from_pydata(np.zeros((count, 3)).tolist(), [], faces.tolist())
            mesh.uv_layers.new(name="uv").data.foreach_set("uv", (uv * (1, -1) + (0, 1)).astype(np.float32).ravel())
            mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
            made = bpy.data.materials.new(key)
            made.use_nodes = True
            shader = made.node_tree.nodes["Principled BSDF"]
            shader.inputs["Roughness"].default_value, shader.inputs["Specular IOR Level"].default_value = piece["rough"], piece["gloss"]
            if piece["image"]:
                image = made.node_tree.nodes.new("ShaderNodeTexImage")
                image.image = bpy.data.images.load(str(Path(folder) / piece["image"]))
                made.node_tree.links.new(image.outputs["Color"], shader.inputs["Base Color"])
                if piece["through"]:
                    made.node_tree.links.new(image.outputs["Alpha"], shader.inputs["Alpha"])
            else:
                shader.inputs["Base Color"].default_value = (*linear(piece["colour"]), 1)
            mesh.materials.append(made)
            thing = bpy.data.objects.new(key, mesh)
            scene.collection.objects.link(thing)
            sitters.setdefault(name, []).append(thing)
    for number, shot in enumerate(told["shots"]):
        points = np.load(Path(folder) / f"shot{number}.npz")
        for name, things in sitters.items():
            for index, thing in enumerate(things):
                thing.hide_render = name != shot["who"]
                if name == shot["who"]:
                    thing.data.vertices.foreach_set("co", points[f"points{index}"].astype(np.float32).ravel())
                    thing.data.update()
        aim, way = Vector(shot["aim"]), Vector(shot["way"]).normalized()
        camera.location = aim + way * (shot["wide"] * camera.data.lens / camera.data.sensor_width)
        camera.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
        for lamp, place in lamps:
            lamp.location = Vector(shot["face"]) + place
            lamp.rotation_euler = (-place).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(Path(folder) / f"shot{number}.png")
        bpy.ops.render.render(write_still=True)


# ---- outside of it

if "bpy" not in sys.modules:
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def welded(points, normals=None):
    from core.toon.figure import places_of
    place = places_of(points, normals)
    _, first = np.unique(place, return_index=True)
    return place, first


def shirt(figure, colour):
    """A plain T-shirt with a crew neck: the skin of the trunk and the upper arms, half a centimetre further out, drawn to an even line at the neck and the sleeves."""
    from core.toon.figure import Piece, Surface, length_one, light_of, places_of
    skin, joints = figure.piece("skin"), figure.joints
    points = np.asarray(skin.points, float)
    looks = length_one(Surface(skin.triangles, places_of(points)).facing(points))
    neck, arm, elbow = joints["Neck"], joints["LeftArm"], joints["LeftForeArm"]
    aside, way = np.abs(points[:, 0]), elbow - arm
    line = neck[2] + 0.040 - 0.55 * np.clip(neck[1] + 0.03 - points[:, 1], -0.04, 0.11)
    along = ((np.c_[aside, points[:, 1:]] - arm) @ way) / (way @ way)
    some = (points[:, 2] < line + 3 * np.clip(aside - 0.10, 0, None)) & (along < 0.62) & (points[:, 2] > joints["Hips"][2])
    faces = skin.triangles[some[skin.triangles].any(axis=1)]
    faces = faces[(points[faces][:, :, 2] > joints["Hips"][2] - 0.02).all(axis=1) & (along[faces] < 0.8).all(axis=1)]
    used, faces = np.unique(faces, return_inverse=True)
    out = points + 0.006 * looks
    # What reaches past the neckline is laid down along it.
    over = (aside < 0.12) & (points[:, 2] > line)
    out[over, 2] = line[over]
    return Piece("Outfit_Top", "top", out[used].astype(np.float32), faces.reshape(-1, 3).astype(np.int32), tint=light_of(colour), two_sided=True, rough=0.95)


def hair(figure, name, tone=None):
    """One of the sculpted heads of hair of this repository (`toon_hair`), grown on whoever sits, by the name it has there; `tone`: its colour at root and tip (sRGB, 0 to 1)."""
    import importlib
    import toon_hair
    import toon_hair_base
    import toon_hair_short
    from core.toon.figure import Piece
    kind = toon_hair.STYLE_OF[name]
    module = importlib.import_module(f"toon_hair_{kind}")
    skin, marks, brows = figure.piece("skin"), figure.marks, figure.piece("brows")
    style = {**module.PEOPLE[name], **HAIRS.get(name, {})}
    if tone:
        style["palette"] = toon_hair_short.shades(*tone)
    points, faces = np.asarray(skin.points, float), np.asarray(skin.triangles)
    if kind == "locks":
        made = module.grow(toon_hair_base.Head(points, faces, marks.middle, marks.chin, marks.crown, down=style["down"]), style).made
        tones, wide = module.strips(style)
        colour = toon_hair_base.strand_maps(style["palette"], tones, seed=style["seed"], contrast=style["contrast"], bump=style["bump"], strips=wide)[0]
    else:
        made = module.grow(points, faces, (np.asarray(marks.middle, float), marks.unit), float(np.asarray(brows.points)[:, 2].max()), style).made
        colour = module.maps(style)[0]
    corners, faces = np.asarray(made.uv, float).reshape(-1, 2), made.faces
    start = np.cumsum([0] + [len(face) for face in faces])
    three = np.array([(face[0], face[step], face[step + 1]) for face in faces for step in range(1, len(face) - 1)])
    at = np.array([(start[row], start[row] + step, start[row] + step + 1) for row, face in enumerate(faces) for step in range(1, len(face) - 1)])
    image = np.clip(255 * np.asarray(colour)[::-1, :, :3], 0, 255).astype(np.uint8)
    head = figure.bones.names.index("Head")
    points = np.asarray(made.points)[three.ravel()].astype(np.float32)
    return [Piece("Hair", "hair", points, np.arange(len(points), dtype=np.int32).reshape(-1, 3), (corners[at.ravel()] * (1, -1) + (0, 1)).astype(np.float32), image, two_sided=True, rough=0.6,
                  bones=np.tile(np.array([head, 0, 0, 0], np.uint8), (len(points), 1)), weights=np.tile(np.array([1, 0, 0, 0], np.float32), (len(points), 1)))]


class Sitter:
    """A figure of a file with a shirt and hair that are only there for the picture."""

    def __init__(self, path, dressed=True, pose="idle", style=None, tone=None, cloth=None):
        from core.toon import shape
        from core.toon.figure import Figure, Shaped
        self.shape, self.path = shape, Path(path)
        self.figure = Figure.read(path)
        self.sex = "male" if "homem" in self.path.stem else "female"
        self.shaped = Shaped(self.figure, shape.SLIDERS)
        self.name = self.path.parent.name.replace("-", "_") + "_" + self.path.stem
        self.pose = pose
        if dressed:
            self.figure.put("top", [shirt(self.figure, cloth or SHIRT[self.sex])])
            self.figure.put("hair", hair(self.figure, *(HAIR[self.sex] if style is None else (style, tone))))
        self.pieces = []
        for piece, points, triangles in self.figure.whole.spans:
            place, first = welded(self.figure.whole.points[points])
            faces, light = self.figure.whole.triangles[triangles] - points.start, None if piece.image is not None else [int(255 * one ** (1 / 2.2)) for one in piece.tint[:3]]
            self.pieces.append(dict(slice=points, first=first, faces=place[faces], uv=np.zeros((3 * len(faces), 2)) if piece.uv is None else piece.uv[faces].reshape(-1, 2), image=piece.image,
                                    rough=piece.rough, gloss={"skin": 0.12, "top": 0.1, "hair": 0.3}.get(piece.part, 0.4), through=bool(piece.seen_through), colour=light))

    def points(self, values, keys, pose=True):
        """The points of the whole figure under sliders and expressions, posed: (points, where the middle between the eyes is, their distance)."""
        whole = self.figure.whole
        points, joints = self.shaped.at(values)
        if keys:
            there, moves, _ = self.shaped.face(keys, values)
            points = points.copy()
            points[there] += moves
        marks = self.figure.marks
        middle = np.array(marks.middle, float)
        if pose and self.pose:
            bones = self.figure.pose(self.pose, 0.0, joints)
            points = self.figure.posed(bones, points)
            head = bones[self.figure.bones.names.index("Head")]
            middle = head[:3, :3] @ middle + head[:3, 3]
        return points, middle, marks.unit

    def shot(self, values=None, keys=None, view="front", span=1.0):
        points, middle, unit = self.points(values or {}, keys or {})
        way, down, wide = VIEWS[view]
        out = [points[piece["slice"]][piece["first"]] for piece in self.pieces]
        back = 0.55 * unit if view in ("side", "ear", "back") else 0.0
        return dict(sitter=self, points=out, way=way, aim=(middle + (0, back, -down * unit)).tolist(), wide=wide * unit * span, face=(middle - (0, 0, 0.4 * unit)).tolist())


def shoot(shots, size=(300, 330), samples=24, processes=2):
    """The pictures of some shots (rows x columns x 3), in their order."""
    import cv2
    if processes > 1 and len(shots) > 3:
        from concurrent.futures import ThreadPoolExecutor
        parts = [shots[start::processes] for start in range(processes)]
        with ThreadPoolExecutor(processes) as pool:
            done = list(pool.map(lambda part: shoot(part, size, samples, 1), parts))
        return [done[number % processes][number // processes] for number in range(len(shots))]
    with tempfile.TemporaryDirectory(prefix="toon-face-") as folder:
        folder, sitters = Path(folder), {}
        for number, shot in enumerate(shots):
            one = shot["sitter"]
            if one.name not in sitters:
                rows, kept = [], {}
                for index, piece in enumerate(one.pieces):
                    kept |= {f"faces{index}": piece["faces"], f"uv{index}": piece["uv"], f"count{index}": len(piece["first"])}
                    image = None
                    if piece["image"] is not None:
                        image = f"{one.name}-{index}.png"
                        cv2.imwrite(str(folder / image), cv2.cvtColor(piece["image"], cv2.COLOR_RGBA2BGRA if piece["image"].shape[2] == 4 else cv2.COLOR_RGB2BGR))
                    rows.append({"image": image, "colour": piece["colour"], "rough": float(piece["rough"]), "gloss": piece["gloss"], "through": piece["through"]})
                np.savez(folder / f"{one.name}.npz", **kept)
                sitters[one.name] = rows
            np.savez(folder / f"shot{number}.npz", **{f"points{index}": points for index, points in enumerate(shot["points"])})
        told = {"samples": samples, "size": list(size), "sitters": sitters, "shots": [{"who": shot["sitter"].name, **{word: list(shot[word]) for word in ("way", "aim", "face")}, "wide": shot["wide"]} for shot in shots]}
        (folder / "told.json").write_text(json.dumps(told))
        done = subprocess.run([os.environ.get("TOON_BLENDER", "blender"), "-b", "--factory-startup", "-t", "2", "-P", __file__, "--", str(folder)], capture_output=True, text=True)
        out = [cv2.imread(str(folder / f"shot{number}.png")) for number in range(len(shots))]
        if any(one is None for one in out):
            raise RuntimeError(done.stdout[-3000:] + done.stderr[-3000:])
        return [one[:, :, ::-1] for one in out]


def numbered(picture, number):
    """The picture with its number on a yellow badge, top left: whoever looks at a sheet answers with it, so no photograph goes without and no number is there twice."""
    from PIL import Image, ImageDraw, ImageFont
    page = Image.fromarray(np.ascontiguousarray(picture))
    draw, size = ImageDraw.Draw(page), max(15, picture.shape[1] // 13)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    wide = draw.textlength(str(number), font)
    draw.rounded_rectangle((3, 3, 3 + wide + 0.7 * size, 3 + 1.35 * size), 0.25 * size, (255, 212, 0))
    draw.text((3 + 0.35 * size, 3 + 0.08 * size), str(number), (24, 24, 28), font)
    return np.array(page)


def tiled(pictures, columns):
    """Pictures of one size beside and under each other."""
    pictures = list(pictures) + [np.full_like(pictures[0], 255)] * (-len(pictures) % columns)
    return np.concatenate([np.concatenate(pictures[start:start + columns], axis=1) for start in range(0, len(pictures), columns)])


if __name__ == "__main__" and "--" in sys.argv:
    render(sys.argv[sys.argv.index("--") + 1])
