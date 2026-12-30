"""The towel over a shoulder of a character in Blender (`toon_worn.apply`, which asks `toon_towel`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_towel_scene.py`.

What the numbers of `test_toon_towel.py` cannot tell: that nothing of the old towel is left in the file, for its map shows the crest of a real club, that ours goes
with the trunk under it when that turns, and that the rest was not touched. On the small character of `toon_small`, whose box for glasses is taken for the old towel."""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import test_toon_hair_scene as same  # noqa: E402
import toon_glb  # noqa: E402
import toon_pilot  # noqa: E402
import toon_towel  # noqa: E402
import toon_worn  # noqa: E402

toon_worn.PEOPLE.pop("small", None)


def dressed():
    """The small character once it wears the towel, and where every mesh was before."""
    scene = toon_pilot.Scene(same.SOURCE)
    old = scene.worn[0]
    old.name = old.data.name = toon_towel.OLD + ".001"
    old.data.materials[0].name = "Old_Towel"
    same.picture(old.data.materials[0], "Old_Crest")
    before = {obj.name: scene.points(obj) for obj in scene.meshes}
    toon_towel.TOWELS["small"] = toon_towel.TOWEL
    toon_worn.apply(scene)
    return scene, before


def posed(scene, obj):
    """The points of a mesh as the skeleton stands now, in the world."""
    bpy.context.view_layer.update()
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    world = np.array(shown.matrix_world)
    return np.array([vertex.co[:] for vertex in shown.data.vertices]) @ world[:3, :3].T + world[:3, 3]


def test_the_old_towel_leaves_nothing(scene, before):
    assert [obj.name for obj in scene.worn] == [toon_towel.NAME], [obj.name for obj in scene.worn]
    left = {one.name for some in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images) for one in some}
    assert not {toon_towel.OLD + ".001", "Old_Towel", "Old_Crest"} & left, left


def test_ours_is_one_mesh_and_the_rest_is_as_it_was(scene, before):
    obj = scene.worn[0]
    assert len(obj.data.materials) == 1 and obj.data.materials[0].use_backface_culling and tuple(scene.image(obj).size) == (512, 512)
    assert len(scene.triangles(obj)[0]) <= toon_towel.TRIANGLES_MOST and scene.points(obj)[:, 0].min() > 0, "on the left shoulder"
    assert len(before) == len(scene.meshes)
    for other in scene.meshes:
        if other is not obj:
            assert np.array_equal(scene.points(other), before[other.name]), other.name


def test_every_point_is_held(scene, before):
    obj = scene.worn[0]
    held = [[group.weight for group in vertex.groups if group.weight > 0] for vertex in obj.data.vertices]
    assert all(len(some) <= 4 and abs(sum(some) - 1) < 1e-3 for some in held)


def test_it_goes_with_the_trunk_under_it(scene, before):
    obj, rest = scene.worn[0], posed(scene, scene.worn[0])
    pose = scene.rig.pose.bones["Spine"]
    pose.rotation_mode = "XYZ"
    pose.rotation_euler.x = np.radians(25)
    there, body = posed(scene, obj), posed(scene, scene.body)
    pose.rotation_euler.x = 0
    was = posed(scene, scene.body)
    # It moved, and as far from the skin next to it as it lay before.
    near = lambda points, skin: np.linalg.norm(points[:, None] - skin[None], axis=2).min(axis=1)
    assert np.linalg.norm(there - rest, axis=1).max() > 0.05
    assert np.abs(near(there, body) - near(rest, was)).max() < 0.02, np.abs(near(there, body) - near(rest, was)).max()


def test_the_file_read_back(scene, before):
    path = same.FOLDER / "towel.glb"
    scene.save(path)
    wrong, said = toon_glb.check(same.SOURCE, path)
    assert not wrong and not any(toon_towel.NAME in line and "BEHIND" in line for line in said), (wrong, said)
    doc, _ = toon_glb.read(path)
    assert [node["name"] for node in doc["nodes"] if "mesh" in node and node["name"].startswith("Prop_")] == [toon_towel.NAME]
    assert not any("Old_" in one.get("name", "") for one in doc["materials"] + doc["images"])


if __name__ == "__main__":
    made = dressed()
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test(*made)
            print("ok", name, flush=True)
    print("test_toon_towel_scene: ok")
