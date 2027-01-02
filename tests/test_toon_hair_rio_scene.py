"""The hair of somebody of Rio put on a character in Blender (`toon_hair_rio.apply`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_hair_rio_scene.py`.

What the numbers of `test_toon_hair_rio.py` cannot tell: that nothing of the old hair is left in the file, that the new one has the bones it
needs and one picture, and that the rest of the character was not touched. On the small character of `toon_small`."""
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import toon_glb  # noqa: E402
import toon_hair  # noqa: E402
import toon_hair_short  # noqa: E402
import toon_pilot  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-hair-rio-"))
SOURCE = toon_small.write(FOLDER / "cast-small.glb")
LOOKS = {
    "box_braids": dict(style="box_braids", colour=(46, 34, 29), long=30, thick=0.46, locks=100, apart=1.75),
    "coils": dict(style="coils", colour=(46, 34, 29), tall=1.05, cut=160.4),
    "bald": dict(style="bald"),
}
# The small head has no ears, only the place for them.
toon_hair_short.ears = lambda points, faces, middle, apart, alone=False: (np.zeros(len(points), bool), 0.0, 0.025, 1.545, 1.60)


def grown(style):
    """The scene with the hair of that style on, and where the points of every mesh were."""
    scene = toon_pilot.Scene(SOURCE)
    material = scene.hair[0].data.materials[0]
    material.use_nodes = True
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.new("Std_Skin_Head_Diffuse", 8, 8)
    material.node_tree.links.new(node.outputs["Color"], next(one for one in material.node_tree.nodes if one.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    points = {obj.name: scene.points(obj) for obj in scene.meshes}
    scene.who = {"person": "rio-small", "look": "trabalho", "sex": "female", "scalp": {"line": "soft"}, "hair": LOOKS[style]}
    toon_hair.apply(scene)
    return scene, points


def test_the_old_hair_leaves_nothing(style):
    scene, _ = grown(style)
    assert "Acc_Hair_Long" not in bpy.data.objects and "Cabelo" not in bpy.data.materials and "Std_Skin_Head_Diffuse" not in bpy.data.images
    assert [obj.name for obj in scene.hair] == ([] if style == "bald" else ["Acc_Hair_Rio"])


def test_what_carries_the_new_one(style):
    scene, before = grown(style)
    for obj in scene.meshes:
        if obj.name in before:
            assert np.array_equal(scene.points(obj), before[obj.name]), obj.name
    if style == "bald":
        return
    hair = scene.hair[0]
    names, points = [group.name for group in hair.vertex_groups], scene.points(hair)
    shares = np.zeros((len(points), len(names)))
    for vertex in hair.data.vertices:
        for group in vertex.groups:
            shares[vertex.index, group.group] = group.weight
    assert np.abs(shares.sum(axis=1) - 1).max() < 3e-3 and not any(word in name for name in names for word in ("Arm", "Hand", "Leg")), (names, shares.sum(axis=1).min())
    assert set(names) <= {bone.name for bone in scene.rig.data.bones}, names
    top, end = points[:, 2].argmax(), points[:, 2].argmin()
    assert shares[top, names.index("Head")] > 0.999, shares[top]
    if style == "box_braids":
        assert shares[end, names.index("Head")] < 0.05, (names, shares[end])
    # Long hair falls down the back of a head that bows, by a key of its own; short hair has none.
    assert scene.keys(hair) == (["hairFalls"] if style == "box_braids" else []), scene.keys(hair)
    assert scene.image(hair).size[0] == 1024 and scene.image(hair, "Normal") is None and hair.data.materials[0].use_backface_culling


def test_the_file_read_back(style):
    scene, _ = grown(style)
    path = FOLDER / f"grown-{style}.glb"
    scene.save(path)
    wrong, _ = toon_glb.check(SOURCE, path)
    assert not wrong, wrong
    doc, _ = toon_glb.read(path)
    pictures, meshes = [image.get("name", "") for image in doc.get("images", [])], [node["name"] for node in doc["nodes"] if "mesh" in node]
    assert not any("Std_Skin" in one for one in pictures) and any("hair-rio-colour" in one for one in pictures) == (style != "bald"), pictures
    assert ("Acc_Hair_Rio" in meshes) == (style != "bald") and "Acc_Hair_Long" not in meshes, meshes


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            for style in LOOKS:
                test(style)
                print("ok", name, style, flush=True)
    print("test_toon_hair_rio_scene: ok")
