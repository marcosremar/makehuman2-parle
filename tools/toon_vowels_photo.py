"""Photographs of the mouths of our own heads, cut as `native_mouth.py photos` cuts those of the people, so that both can lie side by side: 480 pixels, 1.35 distances between the outer corners of the eyes
wide, the lips in the middle. Run in Blender, on a folder made by `toon_vowels.py heads`:

    blender -b --factory-startup -t 4 --python-exit-code 1 -P tools/toon_vowels_photo.py -- HEADS OUT RECIPES.json [--who larissa,bruno] [--kind clear] [--views front,side] [--only pt] [--span 1.35]

With "trials" in the place of RECIPES.json it takes `toon_vowels.TRIALS`. With `--span 2.6` the whole face is on them, for the landmarker (`toon_vowels.py check`), and one of the closed mouth with them.
RECIPES.json: {language: {vowel: {"all": {shape: weight}, "clear": {...}}}}. Writes OUT/<language>-<who>-<vowel in ascii>-<view>.jpg and OUT/index.json. The heads stand as they were made, in no clip: only the
mouth is seen. The same light as in all photographs of `toon_photo`.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_photo  # noqa: E402
import toon_vowels  # noqa: E402

SIZE, SPAN = 480, 1.35
WAYS = {"front": (0, -1, 0), "side": (0.7, -1, 0.05)}
# The names of the vowels in the names of files; an "n" behind makes the nasal one. No two differ by a capital alone: Windows takes those for one file.
ASCII = {"ɐ": "a2", "ɛ": "eh", "ɔ": "oh", "ɪ": "ih", "ʊ": "uh", "ə": "schwa", "ø": "eu", "œ": "oe", "æ": "ae", "ɑ": "ah", "ʌ": "wedge", "ɝ": "er", "ɚ": "schwar", "ɜ": "er", "ɒ": "oq", "ʉ": "uu", "ɹ": "r",
         "ː": "", "\u0303": "n"}


def in_ascii(vowel):
    import unicodedata
    return "".join(ASCII.get(letter, letter) for letter in unicodedata.normalize("NFD", vowel) if letter.isascii() or letter in ASCII)


def photographs(folder, out, shots, views=tuple(WAYS), span=SPAN):
    """`shots`: {who: [(name of the file, weights)]}. Gives the names of the files."""
    out, files = Path(out), []
    out.mkdir(parents=True, exist_ok=True)
    toon_photo.SIZE = SIZE
    for who, asked in shots.items():
        head = toon_vowels.fetched(Path(folder) / f"{who}.npz")
        eyes = float(np.linalg.norm(head.eyes[0] - head.eyes[1]))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(Path(folder) / f"{who}.glb"), disable_bone_shape=True)
        scene = bpy.context.scene
        rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
        rig.data.pose_position = "REST"
        meshes = [obj for obj in scene.objects if obj.type == "MESH" and obj.find_armature() is rig]
        for obj in scene.objects:
            obj.hide_render = obj.type == "MESH" and obj not in meshes
        for obj in meshes:
            if obj.data.shape_keys:
                obj.data.shape_keys.animation_data_clear()
        toon_photo.fronts_only(meshes)
        camera, _ = toon_photo.studio()
        camera.data.ortho_scale = span * eyes
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        scene.render.image_settings.file_format, scene.render.image_settings.quality = "JPEG", 90
        for name, weights in asked:
            toon_photo.set_keys(meshes, toon_vowels.whole(weights))
            now = head.rest + sum((much * head.steps[key] for key, much in toon_vowels.whole(weights).items()), np.zeros_like(head.rest))
            if span > SPAN:
                now = np.repeat(head.eyes.mean(axis=0)[None] - (0, 0.35 * eyes, 0), len(now), axis=0)
            lips = toon_vowels.toon_glb_axes((now[head.name == "top"][0] + now[head.name == "bottom"][0]) / 2)
            for view in views:
                way = Vector(WAYS[view]).normalized()
                camera.location, camera.rotation_euler = Vector(lips) + 6 * way, (-way).to_track_quat("-Z", "Y").to_euler()
                scene.render.filepath = str((out / f"{name}-{view}.jpg").resolve())
                bpy.ops.render.render(write_still=True)
                files.append(f"{name}-{view}.jpg")
    return files


def main(words):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("heads")
    parser.add_argument("out")
    parser.add_argument("recipes")
    parser.add_argument("--who", default="larissa,bruno")
    parser.add_argument("--kind", default="clear", choices=("all", "clear"))
    parser.add_argument("--views", default=",".join(WAYS))
    parser.add_argument("--only", default="")
    parser.add_argument("--span", type=float, default=SPAN)
    asked = parser.parse_args(words)
    asked.who = ",".join(toon_vowels.HEADS) if asked.who == "all" else asked.who
    if asked.recipes == "trials":
        told = {"trial": {name: {asked.kind: weights} for name, weights in toon_vowels.TRIALS.items()}}
    else:
        told = json.loads(Path(asked.recipes).read_text(encoding="utf-8")) | ({"trial": {"rest": {asked.kind: {}}}} if asked.span > SPAN else {})
    rows = [(language, vowel, kinds[asked.kind]) for language, vowels in told.items() if language == "trial" or asked.only in ("", language) for vowel, kinds in vowels.items() if asked.kind in kinds]
    names = [f"{language}-WHO-{in_ascii(vowel)}" for language, vowel, _ in rows]
    assert len({name.lower() for name in names}) == len(names), "two vowels of one name"
    files = photographs(asked.heads, asked.out, {who: [(name.replace("WHO", who), weights) for name, (_, _, weights) in zip(names, rows)] for who in asked.who.split(",")}, tuple(asked.views.split(",")), asked.span)
    index = Path(asked.out) / "index.json"
    listed = [row for row in json.loads(index.read_text(encoding="utf-8")) if row["file"] not in files and (Path(asked.out) / row["file"]).exists()] if index.exists() else []
    for name, (language, vowel, weights) in zip(names, rows):
        listed += [{"file": file, "language": language, "vowel": vowel, "who": who, "kind": asked.kind, "weights": weights} for who in asked.who.split(",") for view in asked.views.split(",")
                   for file in [f"{name.replace('WHO', who)}-{view}.jpg"]]
    index.write_text(json.dumps(sorted(listed, key=lambda row: row["file"]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(len(files), "photographs")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
