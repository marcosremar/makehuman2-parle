"""The step of what is worn on the head, on a character in Blender (`toon_worn.apply`, `toon_worn.lay_on_hair`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_worn_scene.py`. Whole it is a matter of minutes: `-- cap hat` behind it runs only
those of `WEARS`, `-- rest` what loads a character of its own.

What the numbers of `test_toon_worn.py` cannot tell: that nothing of the old things is left in the file, which nobody can say who made,
that the new one is one mesh by the old name, hangs from the head and is seen from its front only, that the rest of the character was not
touched, and that hair and what is worn on it know each other. On the small character of `toon_small`, who wears a box for glasses."""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import test_toon_hair_scene as same  # noqa: E402
import toon_glb  # noqa: E402
import toon_hair  # noqa: E402
import toon_hair_short  # noqa: E402
import toon_pilot  # noqa: E402
import toon_small  # noqa: E402
import toon_worn  # noqa: E402

MIDDLE, APART = np.array([0.0, toon_small.EYE[1], toon_small.EYE[2]]), 2 * toon_small.EYE[0]
SMILE = np.array([0.003, 0.0, 0.002])
WEARS = {"glasses": "seu-jorge", "sunglasses": "lucia", "cap": "tiao", "hat": "mariana", "band": "dona-marta", "stud": "ivone"}


def ears(points, faces, middle, apart):
    """The small head has no ears, only the place for them: front, back, low and top, counted as whoever asks counts."""
    front, back, low, top = (0.0 - MIDDLE[1]) / APART, (0.025 - MIDDLE[1]) / APART, (1.545 - MIDDLE[2]) / APART, (1.60 - MIDDLE[2]) / APART
    return np.zeros(len(points), bool), middle[1] + front * apart, middle[1] + back * apart, middle[2] + low * apart, middle[2] + top * apart


toon_hair_short.ears = ears


def dressed(what, hair="short"):
    """The small character once it wears that, and where every mesh was before: what it had on was of the same kind, in two meshes, each with a
    material and a picture of its own. `hair`: the style of ours that waits for them; None, they keep the old one."""
    style = toon_worn.PEOPLE[WEARS[what]]
    scene = toon_pilot.Scene(same.SOURCE)
    old, name = scene.worn[0], toon_worn.OLD[style["kind"]]
    old.name = old.data.name = name
    same.picture(old.data.materials[0], "Old_Map")
    part = scene.add_mesh(name + "_Brim", scene.points(old) + (0, 0, 0.05), [tuple(polygon.vertices) for polygon in old.data.polygons], material=scene.material("Old_Brim"))
    same.picture(part.data.materials[0], "Old_Brim_Map")
    before = {obj.name: scene.points(obj) for obj in scene.meshes}
    # Its smile moves the lips alone; one of a person widens the nose too.
    nose = (0, -0.12, 1.57)
    scene.reshape(scene.body, "mouthSmileLeft", scene.shape(scene.body, "mouthSmileLeft") + (np.linalg.norm(before["Body"] - nose, axis=1) < 0.04)[:, None] * SMILE)
    toon_worn.PEOPLE["small"], toon_hair.STYLE_OF["small"] = style, hair
    toon_worn.apply(scene)
    return scene, before, toon_worn.NAMES[style["kind"]], style


def called(name):
    """The meshes of what is worn by that name: glasses have their panes in one of their own."""
    return [name, name + toon_worn.LENS] if name == toon_worn.NAMES["glasses"] else [name]


# ---- each on the character that wears `what`, one after the other in this order: a scene takes a while to load

def test_the_old_things_leave_nothing(what, scene, before, name, style):
    assert [obj.name for obj in scene.worn] == called(name), [obj.name for obj in scene.worn]
    left = [one.name for some in (bpy.data.objects, bpy.data.materials, bpy.data.images) for one in some]
    assert not {"Old_Map", "Old_Brim_Map", "Old_Brim", "Oculos", toon_worn.OLD[style["kind"]] + "_Brim"} & set(left), left


def test_the_new_one_hangs_from_the_head_and_the_rest_is_as_it_was(what, scene, before, name, style):
    obj = scene.worn[0]
    for one in scene.worn:
        assert [group.name for group in one.vertex_groups] == ["Head"] and all(len(vertex.groups) == 1 and vertex.groups[0].weight == 1 for vertex in one.data.vertices)
        assert len(one.data.materials) == 1 and one.data.materials[0].name.startswith("Toon_") and one.data.materials[0].use_backface_culling
    if toon_worn.KINDS[style["kind"]][1]:
        assert scene.image(obj).size[0] in (512, 1024)
    for other in scene.meshes:
        if other not in scene.worn:
            assert np.array_equal(scene.points(other), before[other.name]), other.name
    assert len(before) == len(scene.meshes) + 2 - len(scene.worn)


def test_what_is_not_cloth_has_its_shine(what, scene, before, name, style):
    shader = next(node for node in scene.worn[0].data.materials[0].node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    assert abs(shader.inputs["Specular IOR Level"].default_value - style.get("shine", 0)) < 1e-6 and ("shine" in style) == (what not in ("cap", "band"))


def test_a_stud_goes_with_the_skin(what, scene, before, name, style):
    """It sits in the wing of the nose, which a smile widens: it has the same shape keys, by the same names, wherever its place moves."""
    obj = scene.worn[0]
    assert set(scene.keys(obj)) == ({"mouthSmileLeft"} if style["kind"] == "stud" else set()), scene.keys(obj)
    if scene.keys(obj):
        assert np.allclose(scene.shape(obj, "mouthSmileLeft"), SMILE, atol=2e-4), scene.shape(obj, "mouthSmileLeft")[0]


def test_a_ponytail_has_a_way_out(what, scene, before, name, style):
    way, at = toon_worn.opening_of(scene), scene.marks()
    assert (way is not None) == (style["kind"] == "cap")
    if way:
        assert way.middle[1] > at.middle[1] + at.unit and way.out[1] > 0.6 and way.wide > way.tall > 0.008, way


def test_the_file_read_back(what, scene, before, name, style):
    path = same.FOLDER / f"worn-{what}.glb"
    scene.save(path)
    wrong, said = toon_glb.check(same.SOURCE, path)
    assert not wrong and not any(name in line and "BEHIND" in line for line in said), (wrong, said)
    doc, _ = toon_glb.read(path)
    assert [node["name"] for node in doc["nodes"] if "mesh" in node and node["name"].startswith("Acc_") and "Hair" not in node["name"]] == called(name)
    material = next(one for one in doc["materials"] if one["name"].startswith("Toon_" + name.split("_", 1)[1]))
    assert not material.get("doubleSided") and material.get("alphaMode", "OPAQUE") == "OPAQUE", material
    if "Glasses" in name:
        glass = next(one for one in doc["materials"] if one["name"] == "Toon_Glasses+Lens")
        assert glass.get("alphaMode") == "BLEND" and not glass.get("doubleSided"), glass


def test_the_hair_and_what_is_worn_know_each_other(what, scene, before, name, style):
    obj = scene.worn[0]
    was, faces = scene.points(obj), len(obj.data.polygons)
    toon_worn.lay_on_hair(scene, *scene.hair)
    now = scene.points(obj)
    if what == "sunglasses":
        assert was[was[:, 1] < was[:, 1].min() + 0.02][:, 2].min() > scene.points(scene.brows)[:, 2].max(), "they wait for the hair before the eyes"
        assert len(obj.data.polygons) == faces and np.abs(now - was).max() > 0.002 and now[:, 2].max() > scene.points(scene.hair[0])[:, 2].max() - 0.05
    else:
        assert np.array_equal(now, was), "only glasses that are pushed up lie on the hair"
    if what == "cap":
        hat = toon_hair_short.hat_of(scene, scene.marks().crown)
        assert hat is not None and len(hat[0]) == len(obj.data.vertices)
        toon_hair_short.PEOPLE["small"] = toon_hair_short.PEOPLE["tiao"]
        toon_hair_short.apply(scene)
        assert scene.points(scene.hair[0])[:, 2].max() < now[:, 2].max() - 0.002


# ---- each loads its own

def test_a_cap_over_the_old_hair_has_no_opening():
    """The head is open under the cap a person came with: no hole to look in through while they keep their hair."""
    open_ = len(dressed("cap")[0].worn[0].data.polygons)
    shut = dressed("cap", None)[0]
    assert toon_worn.opening_of(shut) is None and len(shut.worn[0].data.polygons) < open_


def test_what_somebody_came_with_is_not_ours():
    """It has the same name. The hair is tried without this step before it, and who is not in the table keeps what they have."""
    scene = toon_pilot.Scene(same.SOURCE)
    toon_worn.PEOPLE["small"] = toon_worn.PEOPLE["lucia"]
    was = scene.points(scene.worn[0])
    toon_worn.lay_on_hair(scene, *scene.hair)
    assert np.array_equal(scene.points(scene.worn[0]), was) and toon_worn.opening_of(scene) is None
    del toon_worn.PEOPLE["small"]
    toon_worn.apply(scene)
    assert [obj.name for obj in scene.worn] == ["Acc_Glasses"] and "Oculos" in bpy.data.materials


def test_somebody_of_rio_wears_what_their_entry_says():
    """`scene.who` is asked, and no list by a name: glasses with a pane before each eye that one sees through."""
    scene = toon_pilot.Scene(same.SOURCE)
    toon_worn.PEOPLE["small"] = toon_worn.PEOPLE["tiao"]
    scene.who = {"worn": {"glasses": {"shape": "round", "colour": (150, 58, 52)}}}
    toon_worn.apply(scene)
    assert [obj.name for obj in scene.worn] == ["Acc_Glasses", "Acc_Glasses+Lens"], [obj.name for obj in scene.worn]
    path = same.FOLDER / "worn-of-rio.glb"
    scene.save(path)
    doc, _ = toon_glb.read(path)
    of = {one["name"]: one for one in doc["materials"]}
    assert of["Toon_Glasses"].get("alphaMode", "OPAQUE") == "OPAQUE" and not of["Toon_Glasses"].get("doubleSided")
    scene.who = {"worn": {}}
    was = [obj.name for obj in scene.worn]
    toon_worn.apply(scene)
    assert [obj.name for obj in scene.worn] == was, "who wears nothing gets nothing"
    del toon_worn.PEOPLE["small"]


def test_arms_are_straight_only_with_hair_over_their_ends():
    """Glasses of Rio go over the ears till the hair is there, and then only one that lies over the ends of straight arms gives them those: as a mesh in the place of the other."""
    scene = toon_pilot.Scene(same.SOURCE)
    scene.who = {"worn": {"glasses": {"shape": "round", "colour": (150, 58, 52)}}}
    toon_worn.apply(scene)
    over, crown = scene.points(scene.worn[0]), scene.points(scene.body)[:, 2].max()

    def box(name, low):
        corners = np.array([(x, y, z) for x in (-0.13, 0.13) for y in (MIDDLE[1] + 0.03, 0.20) for z in (low, crown + 0.03)])
        return scene.add_mesh(name, corners, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])

    toon_worn.lay_on_hair(scene, box("Acc_Hair_Top", crown - 0.01))
    assert np.array_equal(scene.points(scene.worn[0]), over), "hair on the top of the head alone changes nothing"
    toon_worn.lay_on_hair(scene, box("Acc_Hair_Round", MIDDLE[2] - 0.05))
    straight = scene.points(scene.worn[0])
    assert [obj.name for obj in scene.worn] == ["Acc_Glasses", "Acc_Glasses+Lens"] and straight[:, 1].max() < over[:, 1].max() - 0.01, (straight[:, 1].max(), over[:, 1].max())
    assert [group.name for group in scene.worn[0].vertex_groups] == ["Head"] and scene.image(scene.worn[0]).size[0] == 512
    for some in (bpy.data.materials, bpy.data.images):
        assert len([one for one in some if "lasses" in one.name]) == 2, [one.name for one in some]


if __name__ == "__main__":
    tests = [(name, test) for name, test in list(globals().items()) if name.startswith("test_")]
    asked = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [*WEARS, "rest"]
    for what in [what for what in WEARS if what in asked]:
        scene = dressed(what)
        for name, test in tests:
            if test.__code__.co_argcount:
                test(what, *scene)
                print("ok", name, what, flush=True)
    for name, test in tests if "rest" in asked else ():
        if not test.__code__.co_argcount:
            test()
            print("ok", name, flush=True)
    print("test_toon_worn_scene: ok")
