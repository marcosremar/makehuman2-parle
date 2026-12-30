"""A character as an avatar that signs Libras (`core/toon/libras_vrm.py`, `tools/libras_vrm.py`): what the tool promises of the file it writes, and whom it refuses. No Blender, no other file.

    python tests/test_libras_vrm.py
"""
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import libras_small
import toon_glb
from core.toon import libras_vrm
from core.toon.libras_hands import enlarge

ROOT, FOLDER = Path(__file__).resolve().parent.parent, Path(tempfile.mkdtemp(prefix="libras-vrm-"))
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
TOLD = {"name": "Ana", "licence": CC0, "authors": ["somebody"], "credit": "all of it by hand", "hands": 1}


def avatar(*file, **more):
    return libras_vrm.to_vrm(*(file or libras_small.small(**{word: more.pop(word) for word in list(more) if word not in (*TOLD, "version")})), **{**TOLD, **more})


def refused(said, *file, **more):
    try:
        avatar(*file, **more)
    except libras_vrm.Refused as error:
        assert all(word in str(error) for word in said), str(error)
        return
    raise AssertionError(f"was not refused: {said}")


def of(doc):
    vrm = doc["extensions"]["VRMC_vrm"]
    return vrm, {bone: one["node"] for bone, one in vrm["humanoid"]["humanBones"].items()}, {**vrm["expressions"]["preset"], **vrm["expressions"]["custom"]}


def test_any_rig_comes_out_as_the_contract_has_it():
    for way in ({}, {"names": "makehuman", "eyes": "bones", "keys": ()}, {"size": 0.01}, {"turned": 180}, {"turned": 90, "size": 100, "ring": True}, {"twice": True, "clip": True, "ring": True}):
        doc, binary, _ = avatar(**way)
        assert not libras_vrm.faults(doc, binary), (way, libras_vrm.faults(doc, binary))
        path = FOLDER / "one.vrm"
        toon_glb.write(path, doc, binary)
        assert not libras_vrm.faults(*toon_glb.read(path)), way


def test_the_arms_lie_as_the_signs_want_them_and_the_skin_with_them():
    before, _ = libras_small.small()
    doc, binary, _ = avatar()
    world, _ = libras_vrm.worlds(doc)
    _, bones, _ = of(doc)
    at = {bone: world[index, :3, 3] for bone, index in bones.items()}
    for side, x in (("left", 1), ("right", -1)):
        for one, two, way in ((side + "UpperArm", side + "Hand", (x, 0, 0)), (side + "IndexProximal", side + "IndexDistal", (x, 0, 0)), (side + "ThumbMetacarpal", side + "ThumbDistal", (x * 0.7071, 0, 0.7071))):
            assert np.linalg.norm(libras_vrm.unit(at[two] - at[one]) - way) < 1e-3, (one, at[two] - at[one])
        # The palm looks down: the first finger is in front of the last at the same height.
        row = libras_vrm.unit(at[side + "LittleProximal"] - at[side + "IndexProximal"])
        assert abs(row[1]) < 0.02 and row[2] < -0.9, row
    # Each box is still about its bone, as large as it was, and the lengths of the bones are the old ones.
    points = toon_glb.accessor(doc, binary, doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    middles = {node["name"]: points[8 * number:8 * number + 8] for number, node in enumerate(before["nodes"][1:1 + len(libras_small.joints())])}
    for bone, index in bones.items():
        if not bone.endswith("Eye"):
            box = middles[doc["nodes"][index]["name"]]
            assert np.linalg.norm(box.mean(axis=0) - at[bone]) < 1e-5, bone
            assert np.ptp(np.linalg.norm(box - box.mean(axis=0), axis=1)) < 1e-6, bone
    assert abs(np.linalg.norm(at["leftHand"] - at["leftUpperArm"]) - 0.5) < 1e-6
    normals = toon_glb.accessor(doc, binary, doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"])
    out = points - np.repeat(points.reshape(-1, 8, 3).mean(axis=1), 8, axis=0)
    assert np.abs(normals - out / np.linalg.norm(out, axis=1, keepdims=True)).max() < 1e-4


def test_the_legs_come_straight_down_and_the_feet_stay_as_they_stood():
    file = libras_small.small()
    bones = libras_vrm.humanoid(file[0])
    # Someone modelled with the feet apart: the ankles 6 and 9 cm farther out than the hips.
    straight, parent = libras_vrm.worlds(file[0])
    for side, far in (("left", 0.06), ("right", -0.09)):
        node, above = file[0]["nodes"][bones[side + "Foot"]], straight[parent[bones[side + "Foot"]], :3, :3]
        node["translation"] = (node["translation"] + np.linalg.inv(above) @ (far, 0, 0)).tolist()
    before, _ = libras_vrm.worlds(file[0])
    world = before.copy()
    far = libras_vrm.stood(world, parent, bones)
    for side in ("left", "right"):
        hip, foot = bones[side + "UpperLeg"], bones[side + "Foot"]
        assert far[side + "UpperLeg"] > 2 and abs(world[foot, 0, 3] - world[hip, 0, 3]) < 1e-9 and np.allclose(world[hip, :3, 3], before[hip, :3, 3])
        assert np.allclose(world[foot, :3, :3], before[foot, :3, :3]), "the foot stands as it stood"
        assert abs(np.linalg.norm(world[foot, :3, 3] - world[hip, :3, 3]) - np.linalg.norm(before[foot, :3, 3] - before[hip, :3, 3])) < 1e-9
    assert max(libras_vrm.stood(world, parent, bones).values()) < 1e-5
    doc, binary, _ = avatar(*file)
    assert not libras_vrm.faults(doc, binary)


def test_the_colours_give_back_as_much_light_as_asked_and_never_twice():
    colours = lambda doc: [one["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]) for one in doc["materials"]]
    file = libras_small.small()
    file[0]["materials"] = [{"name": "cloth", "pbrMetallicRoughness": {"baseColorFactor": [1, 0.5, 0.2, 0.7]}}, {"name": "skin"}]
    doc, binary, _ = avatar(*file, shade=0.5)
    assert np.allclose(colours(doc), [[0.5, 0.25, 0.1, 0.7], [0.5, 0.5, 0.5, 1]]) and doc["asset"]["extras"]["libras"]["shade"] == 0.5
    assert np.allclose(colours(avatar(doc, binary, shade=0.5)[0]), colours(doc)), "nor when the avatar itself comes back"
    assert "pbrMetallicRoughness" not in avatar(*file)[0]["materials"][1], "nothing asked, nothing changed"


def test_a_shape_key_turns_with_the_skin():
    file = libras_small.small()
    doc, binary, _ = avatar(*file)
    index, places, steps = list(libras_small.joints()).index("leftHand"), [], []
    for one, data in (file, (doc, binary)):
        mesh = one["meshes"][0]
        primitive = mesh["primitives"][0]
        places.append(toon_glb.accessor(one, data, primitive["attributes"]["POSITION"])[8 * index:8 * index + 8].astype(float))
        steps.append(toon_glb.accessor(one, data, primitive["targets"][mesh["extras"]["targetNames"].index("handSwells")]["POSITION"]).astype(float))
    # How the box of the hand was turned, told by its edges: by more than 40 degrees, and the step with it.
    before, now = (np.stack([box[number] - box[0] for number in (4, 2, 1)], axis=1) for box in places)
    turn = now @ np.linalg.inv(before)
    assert np.degrees(np.arccos((np.trace(turn) - 1) / 2)) > 40
    assert np.linalg.norm(steps[1][8 * index] - turn @ steps[0][8 * index]) < 1e-5 and np.count_nonzero(steps[1].any(axis=1)) == 8


def test_eyes_are_found_where_the_rig_has_none():
    for eyes in ("bones", "mesh", "lids"):
        doc, binary, _ = avatar(eyes=eyes)
        vrm, bones, _ = of(doc)
        world, parent = libras_vrm.worlds(doc)
        for bone, x in (("leftEye", 1), ("rightEye", -1)):
            # (The feet stood 4 cm over the ground.)
            assert np.linalg.norm(world[bones[bone], :3, 3] - libras_small.EYE * (x, 1, 1) + (0, 0.04, 0)) < 1e-6, (eyes, world[bones[bone], :3, 3])
            assert parent[bones[bone]] == bones["head"] and bones[bone] in doc["skins"][0]["joints"]
        assert ("lookAt" in vrm) == (eyes == "bones")
    refused(["eyes were not found", "LeftEye", "eye.L"], eyes="none", keys=())


def test_who_can_not_sign_is_told_what_is_missing():
    refused(["leftThumbMetacarpal (LeftHandThumb1 or finger1-1.L)"], without=["leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal"])
    for bone in ("chest", "upperChest", "neck", "leftShoulder", "rightFoot"):
        rig = libras_small.joints()
        doc, binary = libras_small.small()
        doc["nodes"][1 + list(rig).index(bone)]["name"] = "something"
        refused([bone], doc, binary)
    refused(["licence"], licence=None)
    refused(["metres"], tall=10)
    for change, said in (({"extensionsUsed": ["KHR_draco_mesh_compression"]}, "packed"), ({"images": [{"uri": "skin.png"}]}, "files of their own"), ({"images": [{"mimeType": "image/webp", "bufferView": 0}]}, "PNG or JPEG"), ({"skins": []}, "no skeleton")):
        doc, binary = libras_small.small()
        refused([said], {**doc, **change}, binary)


def test_what_an_expression_lacks_is_said_by_its_name():
    doc, binary, said = avatar()
    _, _, face = of(doc)
    assert any("cheekSuck" in line and "can not be made" in line for line in said), said
    assert any("surprised" in line and "without" in line and "eyeWideLeft" in line for line in said), said
    assert "cheekSuck" not in face and {"browUp", "browDown", "mouthPucker", "mouthPress", "cheekPuff", "aa", "blink"} <= face.keys()
    assert not any("mouthStretch" in line for line in said) and "mouthStretch" not in face
    mesh = doc["meshes"][doc["nodes"][face["browUp"]["morphTargetBinds"][0]["node"]]["mesh"]]
    assert {mesh["extras"]["targetNames"][bind["index"]] for bind in face["browUp"]["morphTargetBinds"]} == {"browInnerUp", "browOuterUpLeft", "browOuterUpRight"}
    doc, _, said = avatar(keys=(*libras_small.KEYS, "cheekSuck", "mouthStretchLeft", "mouthStretchRight"))
    assert {"cheekSuck", "mouthStretch"} <= of(doc)[2].keys() and not any("cheekSuck" in line for line in said)


def test_the_units_of_makehumans_face_become_shape_keys():
    doc, binary, said = avatar(names="makehuman", eyes="bones", keys=())
    face = of(doc)[2]
    assert set(libras_vrm.WANTED) <= face.keys(), set(libras_vrm.WANTED) - face.keys()
    mesh = doc["meshes"][0]
    step = toon_glb.accessor(doc, binary, mesh["primitives"][0]["targets"][mesh["extras"]["targetNames"].index("LeftUpperLidClosed")]["POSITION"])
    moved = {int(place) // 8 for place in np.flatnonzero(np.linalg.norm(step, axis=1) > 1e-4)}
    boxes = [node["name"] for node in doc["nodes"][1:1 + len(doc["skins"][0]["joints"])] if not node["name"].startswith("eye")]
    assert {boxes[number] for number in moved} == {"orbicularis03.L"}, moved


def test_a_thing_that_was_no_skin_hangs_on_its_finger():
    doc, binary, _ = avatar(ring=True, size=0.01)
    world, _ = libras_vrm.worlds(doc)
    node = next(node for node in doc["nodes"] if node["name"] == "Ring")
    primitive = doc["meshes"][node["mesh"]]["primitives"][0]
    points = toon_glb.accessor(doc, binary, primitive["attributes"]["POSITION"])
    assert np.linalg.norm(points.mean(axis=0) - world[of(doc)[1]["leftRingProximal"], :3, 3]) < 1e-5
    assert np.abs(np.linalg.norm(points - points.mean(axis=0), axis=1) - 0.012 * np.sqrt(3)).max() < 1e-5
    # It was mirrored, and its faces still look out.
    one, two, three = points[toon_glb.accessor(doc, binary, primitive["indices"]).astype(int).reshape(-1, 3)].transpose(1, 0, 2)
    body = doc["meshes"][0]["primitives"][0]
    skin = toon_glb.accessor(doc, binary, body["attributes"]["POSITION"])[:8]
    a, b, c = skin[toon_glb.accessor(doc, binary, body["indices"]).astype(int).reshape(-1, 3)[:12]].transpose(1, 0, 2)
    out = lambda one, two, three, middle: np.sign(np.einsum("va,va->v", np.cross(two - one, three - one), one - middle))
    assert (out(one, two, three, points.mean(axis=0)) == out(a, b, c, skin.mean(axis=0))).all()


def test_licence_author_and_size_go_along():
    meta = of(avatar()[0])[0]["meta"]
    assert meta["licenseUrl"] == libras_vrm.VRM_LICENCE and meta["otherLicenseUrl"] == CC0 and meta["avatarPermission"] == "everyone" and meta["copyrightInformation"] == TOLD["credit"]
    doc, binary = libras_small.small()
    doc["asset"]["extras"] = {"license": "CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/)"}
    made, _, said = avatar(doc, binary, licence=None, authors=None, credit=None)
    meta = of(made)[0]["meta"]
    assert meta["otherLicenseUrl"] == "http://creativecommons.org/licenses/by/4.0/" and "avatarPermission" not in meta and sum("nobody said" in line for line in said) == 2, (meta, said)
    size = made["asset"]["extras"]["libras"]
    assert 0.6 <= size["reach"] <= 1 and abs(size["bodyScale"] - 0.5 / libras_vrm.ARM_M) < 1e-3, size


def test_the_file_that_is_given_stays_and_a_second_time_changes_nothing():
    doc, binary = libras_small.small()
    before = copy.deepcopy(doc), bytes(binary)
    once = avatar(doc, binary)
    assert (doc, bytes(binary)) == before
    twice = avatar(once[0], once[1], licence=None, authors=None, credit=None)
    assert of(twice[0])[0]["meta"] == of(once[0])[0]["meta"]
    points = [toon_glb.accessor(one, data, one["meshes"][0]["primitives"][0]["attributes"]["POSITION"]) for one, data, _ in (once, twice)]
    assert np.abs(points[0] - points[1]).max() < 1e-5


def test_the_hands_are_as_large_as_asked_and_never_twice():
    lengths = lambda doc: [np.linalg.norm(libras_vrm.worlds(doc)[0][of(doc)[1][two], :3, 3] - libras_vrm.worlds(doc)[0][of(doc)[1][one], :3, 3])
                           for one, two in (("leftIndexProximal", "leftIndexDistal"), ("leftHand", "leftMiddleProximal"), ("rightThumbMetacarpal", "rightThumbDistal"), ("leftLowerArm", "leftHand"))]
    told = lambda doc: doc["asset"]["extras"]["libras"]["hands"]
    plain, large = avatar(hands=1), avatar(hands=1.2)
    assert np.allclose(np.divide(lengths(large[0]), lengths(plain[0])), (1.2, 1.2, 1.2, 1), atol=1e-4) and (told(plain[0]), told(large[0])) == (1, 1.2)
    assert not libras_vrm.faults(*large[:2]) and not any("hands" in line for line in plain[2] + large[2])
    # A file that says it has them, made by `enlarge` or by the editor: they stay, it is said once, and all else it says of itself goes along.
    file = libras_small.small()
    file[0]["asset"]["extras"] = {"mouth": 2, "libras": {"by": "hand"}}
    marked = enlarge(*file, 1.2)
    assert marked[0]["asset"]["extras"] == {"mouth": 2, "libras": {"by": "hand", "hands": 1.2}} and file[0]["asset"]["extras"] == {"mouth": 2, "libras": {"by": "hand"}}
    assert enlarge(*marked, 1.5)[0]["asset"]["extras"]["libras"]["hands"] == 1.8
    for hands, much in ((1.2, 1.2), (1, 1.2), (1.5, 1.5)):
        doc, binary, said = avatar(*marked, hands=hands)
        assert np.allclose(np.divide(lengths(doc), lengths(plain[0])), (much, much, much, 1), atol=1e-4) and told(doc) == much, (hands, lengths(doc))
        assert doc["asset"]["extras"]["mouth"] == 2 and doc["asset"]["extras"]["libras"]["by"] == "hand" and [line for line in said if "hands" in line] == [line for line in said if "1.2 times as large already" in line] != []
        assert avatar(doc, binary, hands=much)[0]["asset"]["extras"] == doc["asset"]["extras"], "nor when the avatar itself comes back"
    marked[0]["asset"]["extras"]["libras"]["hands"] = "large"
    try:
        avatar(*marked)
        raise AssertionError("was not refused")
    except ValueError as error:
        assert "asset.extras.libras.hands" in str(error)


def test_the_command_makes_a_whole_person_from_this_repository_alone():
    out = FOLDER / "mulher.vrm"
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "libras_vrm.py"), "--person", "female", str(out), "--licence", CC0, "--author", "somebody"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    doc, binary = toon_glb.read(out)
    assert not libras_vrm.faults(doc, binary)
    assert {*libras_vrm.WANTED, "mouthStretch"} <= of(doc)[2].keys() and "expression" not in done.stderr, done.stderr
    # What is no character says so, and writes nothing.
    broken = FOLDER / "broken.glb"
    toon_glb.write(broken, *libras_small.small(without=["leftLittleDistal"]))
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "libras_vrm.py"), str(broken), str(FOLDER / "no.vrm"), "--licence", CC0, "--hands", "1"], capture_output=True, text=True)
    assert done.returncode == 1 and "leftLittleDistal" in done.stderr and "Traceback" not in done.stderr and not (FOLDER / "no.vrm").exists(), done.stderr


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
