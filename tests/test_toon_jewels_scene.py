"""Jewels on a character in Blender (`toon_worn.apply`, which asks `toon_jewels`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_jewels_scene.py`.

What the numbers of `test_toon_jewels.py` cannot tell: that nothing of the old jewels is left in the file, that a pearl goes with the skin
under it when the head turns, and an earring with its own ear in a shape key, and that the rest of the character was not touched. On the
small character of `toon_small`, whose box for glasses is taken for the old jewel."""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import test_toon_hair_scene as same  # noqa: E402
import toon_glb  # noqa: E402
import toon_jewels  # noqa: E402
import toon_pilot  # noqa: E402
import toon_worn  # noqa: E402

WEARS = {"string": "ivone", "pearls": "bia", "hoops": "dona-marta"}
STEP = np.array([0.004, 0.0, 0.002])
toon_worn.PEOPLE.pop("small", None)


def lobe(face, hand, ahead=0.0):
    """The small head has no ears, only the place for them: a little over the chin at its side."""
    y, z = ((np.array((0.0125, 1.56)) - face.middle[1:]) / face.apart)
    far = toon_worn.first_hit(face.points, face.faces, [(hand * 4.0, y, z)], (-hand, 0, 0))[0]
    return np.array([hand * (4.0 - far), y, z]), np.array([hand, 0.0, 0.0])


toon_jewels.lobe = lobe
toon_worn.short.ears = lambda points, faces, middle, apart: (np.zeros(len(points), bool), 0.0, 1.0, -1.0, 0.0)


def dressed(kind):
    """The small character once it wears that jewel, and where every mesh was before."""
    scene = toon_pilot.Scene(same.SOURCE)
    old = scene.worn[0]
    old.name = old.data.name = toon_jewels.OLD[kind]
    same.picture(old.data.materials[0], "Old_Map")
    before = {obj.name: scene.points(obj) for obj in scene.meshes}
    # A smile that moves the left ear, as one of a person does a little.
    left = np.linalg.norm(before["Body"] - (0.075, 0.0125, 1.56), axis=1) < 0.05
    scene.reshape(scene.body, "mouthSmileLeft", scene.shape(scene.body, "mouthSmileLeft") + left[:, None] * STEP)
    toon_jewels.JEWELS["small"] = toon_jewels.JEWELS[WEARS[kind]]
    toon_worn.apply(scene)
    return scene, before, toon_jewels.NAMES[kind], kind


def held_by(obj):
    """How much each bone holds of each point: {bone: n shares}."""
    out = {group.name: np.zeros(len(obj.data.vertices)) for group in obj.vertex_groups}
    for vertex in obj.data.vertices:
        for group in vertex.groups:
            out[obj.vertex_groups[group.group].name][vertex.index] = group.weight
    return out


def parted(rows):
    """What belongs to the pearls of a string, and to the three points of the thread in each (pearls x points x ...)."""
    count = toon_jewels.JEWELS["small"]["pearls"]
    return rows[:-3 * count].reshape(count, -1, *rows.shape[1:]), rows[-3 * count:].reshape(count, 3, *rows.shape[1:])


def posed(scene, obj):
    """The points of a mesh as the skeleton stands now, in the world."""
    bpy.context.view_layer.update()
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    world = np.array(shown.matrix_world)
    return np.array([vertex.co[:] for vertex in shown.data.vertices]) @ world[:3, :3].T + world[:3, 3]


def test_the_old_jewel_leaves_nothing(scene, before, name, kind):
    assert [obj.name for obj in scene.worn] == [name], [obj.name for obj in scene.worn]
    left = [one.name for some in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images) for one in some]
    assert not {toon_jewels.OLD[kind], "Oculos", "Old_Map"} & set(left), left


def test_the_new_one_is_one_mesh_and_the_rest_is_as_it_was(scene, before, name, kind):
    obj = scene.worn[0]
    assert len(obj.data.materials) == 1 and obj.data.materials[0].use_backface_culling and tuple(scene.image(obj).size) == (128, 128)
    for other in scene.meshes:
        if other is not obj:
            assert np.array_equal(scene.points(other), before[other.name]), other.name
    assert len(before) == len(scene.meshes)


def test_what_holds_it(scene, before, name, kind):
    held = held_by(scene.worn[0])
    table = np.stack(list(held.values()))
    assert np.allclose(table.sum(axis=0), 1, atol=1e-3) and (table > 0).sum(axis=0).max() <= 4
    if kind != "string":
        assert list(held) == ["Head"]
        return
    # Each pearl goes whole, and the thread with the pearls.
    pearls, thread = parted(table.T)
    assert np.ptp(pearls, axis=1).max() < 1e-6 and np.allclose(thread, pearls[:, :3], atol=1e-6) and {"Neck", "Spine"} <= set(held)


def test_an_earring_goes_with_its_own_ear(scene, before, name, kind):
    obj = scene.worn[0]
    if kind == "string":
        assert not scene.keys(obj)
        return
    assert scene.keys(obj) == ["mouthSmileLeft"], scene.keys(obj)
    step, left = scene.shape(obj, "mouthSmileLeft"), scene.points(obj)[:, 0] > 0
    assert np.allclose(step[left], STEP, atol=2e-4) and np.abs(step[~left]).max() < 1e-6


def test_a_pearl_does_not_sink_in_when_the_head_turns(scene, before, name, kind):
    if kind != "string":
        return
    obj, faces = scene.worn[0], scene.triangles(scene.body)[0]
    middles = lambda: parted(posed(scene, obj))[0].mean(axis=1)
    room = lambda: toon_jewels.Surface(posed(scene, scene.body), faces).nearest(middles())[2]
    rest = room()
    size = np.linalg.norm(parted(scene.points(obj))[0] - middles()[:, None], axis=2).max(axis=1)
    for bone, axis, degrees in (("Neck", "Y", 30), ("Head", "Y", 30), ("Neck", "X", 20)):
        pose = scene.rig.pose.bones[bone]
        pose.rotation_mode = "XYZ"
        setattr(pose.rotation_euler, axis.lower(), np.radians(degrees))
        assert ((rest - room()) / size).max() < 0.35, (bone, axis, np.round((rest - room()) / size, 2))
        pose.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()


def test_the_file_read_back(scene, before, name, kind):
    path = same.FOLDER / f"jewel-{kind}.glb"
    scene.save(path)
    wrong, said = toon_glb.check(same.SOURCE, path)
    assert not wrong and not any(name in line and "BEHIND" in line for line in said), (wrong, said)
    doc, _ = toon_glb.read(path)
    assert [node["name"] for node in doc["nodes"] if "mesh" in node and node["name"].startswith("Acc_") and "Hair" not in node["name"]] == [name]


if __name__ == "__main__":
    for kind in WEARS:
        made = dressed(kind)
        for name, test in list(globals().items()):
            if name.startswith("test_"):
                test(*made)
                print("ok", name, kind, flush=True)
    print("test_toon_jewels_scene: ok")
