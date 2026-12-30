"""The step of the hair on a character in Blender (`toon_hair.apply`), each style of it: run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_hair_scene.py`.

What the numbers of `test_toon_hair_locks.py` and `test_toon_hair_short.py` cannot tell: that nothing of the old hair is left in the file
(the scalp of the cast wears the head map of a Character Creator body, whose licence keeps it out of a character generator), that the
new one hangs on the head and the neck, and that the rest of the character was not touched, not even glasses that belong up on the hair
as long as they are the old ones. On the small character of `toon_small`, whose old hair is given a picture here."""
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import toon_glb  # noqa: E402
import toon_hair  # noqa: E402
import toon_hair_locks  # noqa: E402
import toon_hair_short  # noqa: E402
import toon_pilot  # noqa: E402
import toon_worn  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-hair-"))
SOURCE = toon_small.write(FOLDER / "cast-small.glb")
STYLES = {"locks": "Acc_Hair_Locks", "short": "Acc_Hair_Short"}
toon_hair_locks.PEOPLE["small"] = toon_hair_locks.PEOPLE["lucia"]
toon_hair_short.PEOPLE["small"] = toon_hair_short.PEOPLE["carlos"]
toon_worn.PEOPLE["small"] = toon_worn.PEOPLE["lucia"]
# The small head has no ears, only the place for them.
toon_hair_short.ears = lambda points, faces, middle, apart: (np.zeros(len(points), bool), 0.0, 0.025, 1.545, 1.60)


def picture(material, name):
    """Gives a material a picture of its own, by a node nothing else has."""
    material.use_nodes = True
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.new(name, 8, 8)
    material.node_tree.links.new(node.outputs["Color"], next(one for one in material.node_tree.nodes if one.type == "BSDF_PRINCIPLED").inputs["Base Color"])


def grown(style, before=lambda scene: None):
    scene = toon_pilot.Scene(SOURCE)
    picture(scene.hair[0].data.materials[0], "Std_Skin_Head_Diffuse")
    before(scene)
    points = {obj.name: scene.points(obj) for obj in scene.meshes}
    toon_hair.STYLE_OF["small"] = style
    toon_hair.apply(scene)
    return scene, points


def test_the_old_hair_leaves_nothing(style, name):
    grown(style)
    assert "Acc_Hair_Long" not in bpy.data.objects and "Cabelo" not in bpy.data.materials and "Std_Skin_Head_Diffuse" not in bpy.data.images, (
        [one.name for one in bpy.data.objects], [one.name for one in bpy.data.materials], [one.name for one in bpy.data.images])


def test_what_the_old_hair_shares_stays(style, name):
    grown(style, lambda scene: scene.garments[0].data.materials.append(scene.hair[0].data.materials[0]))
    assert "Cabelo" in bpy.data.materials and "Std_Skin_Head_Diffuse" in bpy.data.images


def test_the_new_hair_hangs_on_the_head_and_the_neck(style, name):
    scene, before = grown(style)
    assert [obj.name for obj in scene.hair] == [name]
    hair = scene.hair[0]
    names = [group.name for group in hair.vertex_groups]
    shares = np.zeros((len(hair.data.vertices), len(names)))
    for vertex in hair.data.vertices:
        for group in vertex.groups:
            shares[vertex.index, group.group] = group.weight
    assert set(names) <= {"Head", "Neck"} and "Head" in names and np.abs(shares.sum(axis=1) - 1).max() < 2e-3, (names, shares.sum(axis=1).min())
    top = scene.points(hair)[:, 2].argmax()
    assert shares[top, names.index("Head")] > 0.999 and scene.points(hair)[top, 2] > toon_small.CROWN + 0.02
    assert scene.image(hair).size[0] == 1024 and scene.image(hair, "Normal").size[0] == 1024
    # Every mesh but the hair is where it was. (`toon_worn` lays the glasses it made on the hair, no others.)
    for obj in scene.meshes:
        if obj.name != name:
            assert np.array_equal(scene.points(obj), before[obj.name]), obj.name


def capped(scene):
    """Puts a cap on the character: half an egg round the crown, down to the eyes."""
    skin, at = scene.points(scene.body), scene.marks()
    skull = skin[skin[:, 2] > at.middle[2]]
    middle, half = (skull.max(axis=0) + skull.min(axis=0)) / 2, 1.2 * np.ptp(skull, axis=0) / 2
    middle[2], half[2] = at.middle[2], 1.15 * (at.crown[2] - at.middle[2])
    turn, fall = np.meshgrid(np.arange(24) * 2 * np.pi / 24, np.linspace(0, np.pi / 2, 10))
    points = middle + half * np.stack([np.sin(fall) * np.cos(turn), np.sin(fall) * np.sin(turn), np.cos(fall)], axis=-1).reshape(-1, 3)
    row, column = np.meshgrid(np.arange(9), np.arange(24), indexing="ij")
    a, b = row * 24 + column, row * 24 + (column + 1) % 24
    scene.add_mesh("Acc_Cap", points, np.stack([a, a + 24, b + 24, b], -1).reshape(-1, 4).tolist())


def test_a_cap_presses_the_hair_down(style, name):
    """Of the style that knows hats: the hair ends under the crown of the cap, and glasses are no hat."""
    if style != "short":
        return
    plain = grown(style)[0]
    free = plain.points(plain.hair[0])[:, 2].max()
    assert toon_hair_short.hat_of(plain, plain.marks().crown) is None
    scene = grown(style, capped)[0]
    cap = next(obj for obj in scene.worn if obj.name == "Acc_Cap")
    assert scene.points(scene.hair[0])[:, 2].max() < scene.points(cap)[:, 2].max() < free, (scene.points(scene.hair[0])[:, 2].max(), scene.points(cap)[:, 2].max(), free)


def test_the_file_read_back(style, name):
    scene, _ = grown(style)
    path = FOLDER / f"grown-{style}.glb"
    scene.save(path)
    wrong, said = toon_glb.check(SOURCE, path)
    assert not wrong, wrong
    doc, _ = toon_glb.read(path)
    pictures, meshes = [image.get("name", "") for image in doc.get("images", [])], [node["name"] for node in doc["nodes"] if "mesh" in node]
    assert not any("Std_Skin" in one for one in pictures) and all(any(f"hair-{style}-{map}" in one for one in pictures) for map in ("colour", "normal")), pictures
    assert name in meshes and "Acc_Hair_Long" not in meshes and "Cabelo" not in [material["name"] for material in doc["materials"]], meshes


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            for style, mesh in STYLES.items():
                test(style, mesh)
                print("ok", name, style, flush=True)
    print("test_toon_hair_scene: ok")
