"""Hands for sign language: the word `libras_hands` of a person (`core/toon/shape.py`, `for_libras`) and the same for any GLB (`core/toon/libras_hands.py`). Run:
`python tests/test_editor_libras_hands.py`. The small person of `toon_small.py` gets fingers for it. The last test needs a card, as `test_editor_window.py` does."""
import copy
import json
import re

import editor_small
import numpy as np
import toon_small
from editor_small import FOLDER
from scipy.spatial import cKDTree

from core.toon import build, places, shape, workshop
from core.toon.figure import Figure
from core.toon.history import History
from core.toon.libras_hands import enlarge, hands
from core.toon.person import Person

places.tools()
import toon_glb  # noqa: E402

FINGERS = {"Thumb": ((0.648, -0.030), (0.030, -0.022)), "Index": ((0.70, -0.022), (0.030, 0.0)), "Middle": ((0.70, 0.0), (0.034, 0.0)), "Pinky": ((0.695, 0.022), (0.022, 0.0))}
SMALL_PARTS, RINGS = toon_small.parts, 6


def with_fingers():
    """The small person with four fingers of three bones on each hand, each a tube round its bones that follows them alone."""
    out = SMALL_PARTS()
    name, material, points, uv, faces, shares, steps = out[0]
    pieces, own = [(points, uv, faces)], [shares]
    for side, sign in (("Left", 1), ("Right", -1)):
        for finger, ((x, y), (long_, aside)) in FINGERS.items():
            at = lambda bone: np.array([sign * (x + bone * long_), y + bone * aside, 1.38])
            # Along x they are tubes as the arms are.
            tube = toon_small.tube(at(0), at(3), (0.008, 0.008), 9, turns=8, rows=RINGS)
            pieces.append(tube)
            own.append(toon_small.along(sign * tube[0][:, 0], [(x + (bone + 0.5) * long_, f"{side}Hand{finger}{bone + 1}") for bone in range(3)]))
    bones = dict.fromkeys(bone for share in own for bone in share)
    whole = {bone: np.concatenate([share.get(bone, np.zeros(len(piece[0]))) for share, piece in zip(own, pieces)]) for bone in bones}
    joined = toon_small.joined(pieces)
    more = len(joined[0]) - len(points)
    return [(name, material, *joined, whole, {key: np.concatenate([step, np.zeros((more, 3))]) for key, step in steps.items()}), *out[1:]]


for side_, sign_ in (("Left", 1), ("Right", -1)):
    for finger_, ((x_, y_), (long_, aside_)) in FINGERS.items():
        for bone_ in range(3):
            above = f"{side_}Hand{finger_}{bone_}" if bone_ else f"{side_}Hand"
            toon_small.BONES[f"{side_}Hand{finger_}{bone_ + 1}"] = (above, (sign_ * (x_ + bone_ * long_), y_ + bone_ * aside_, 1.38), (25, sign_ * 10, sign_ * -90))
toon_small.parts = with_fingers
toon_small.write(editor_small.GLB)
FIGURE, PAIR = Figure.read(editor_small.GLB), toon_glb.read(str(editor_small.GLB))
KNUCKLES = [f"Hand{finger}1" for finger in FINGERS]
# The names of the default rig of MakeHuman.
OF_MAKEHUMAN = {"Hand": "wrist", "ForeArm": "lowerarm01", "Arm": "upperarm01", "HandThumb1": "finger1-1", "HandThumb2": "finger1-2", "HandThumb3": "finger1-3",
                **{f"Hand{finger}{bone}": name for finger, number in (("Index", 2), ("Middle", 3), ("Pinky", 5)) for bone, name in ((1, f"metacarpal{number - 1}"), (2, f"finger{number}-1"), (3, f"finger{number}-2"))}}


def fails(call, *said):
    try:
        call()
    except ValueError as wrong:
        assert all(word in str(wrong) for word in said), wrong
    else:
        raise AssertionError("nothing was wrong with it")


def length(joints, one, two):
    return float(np.linalg.norm(np.asarray(joints[one]) - np.asarray(joints[two])))


def named(joints):
    return dict(zip(FIGURE.bones.names, joints))


# ---- in the editor

def larger(values):
    """The figure under those sliders without and with the word: (both as `build.laid` has them, by name the joints of both)."""
    person = Person({"shape": values})
    off = build.laid(FIGURE, person.drawn())
    person.set("libras_hands", True)
    on = build.laid(FIGURE, person.drawn())
    return off, on, named(off.joints), named(on.joints)


def test_a_hand_is_so_much_larger_than_it_would_be():
    """1.2 times, whatever the sliders say of the hands or of the height, and one side alone as well; the wrist stays, and so does all before it."""
    assert shape.HANDS == 1.2
    skin = next(span for piece, span, _ in FIGURE.whole.spans if piece.part == "skin")
    at = FIGURE.whole.points[skin]
    fore = length(FIGURE.joints, "LeftForeArm", "LeftHand")
    # Thick wrists and long arms reach a little into the hand, and arms that are opened wide turn it: there the last hair is missing.
    for values, close in (({}, 1e-6), ({"hands_big": 1.0}, 1e-6), ({"hands_big": -0.7}, 1e-6), ({"hands_big": 0.4, "hands_big_left": 0.5, "tall": 0.8}, 1e-6), ({"tall": -0.6, "belly": 0.5}, 1e-6),
                          ({"wrists": 1.0, "arms_long": 1.0, "arms_open": 1.0}, 0.009)):
        off, on, before, now = larger(values)
        for side in ("Left", "Right"):
            assert np.abs(now[f"{side}Hand"] - before[f"{side}Hand"]).max() < 1e-7, (values, "the wrist went")
            for finger in FINGERS:
                chain = [f"{side}Hand", *(f"{side}Hand{finger}{bone}" for bone in (1, 2, 3))]
                for one, two in zip(chain, chain[1:]):
                    # The root of the thumb lies where the hand only begins.
                    near = 0.02 if two.endswith("Thumb1") or one.endswith("Thumb1") else close
                    assert abs(length(now, one, two) / length(before, one, two) - 1.2) < near, (values, one, two, length(now, one, two) / length(before, one, two))
        for name in FIGURE.bones.names:
            assert "Hand" in name or np.abs(now[name] - before[name]).max() < 1e-7, (values, name)
        # The skin: of the hand all, of the forearm nothing, and nothing else at all.
        one, two, x = off.points[skin], on.points[skin], np.abs(at[:, 0])
        wrist = np.where(at[:, :1] < 0, before["RightHand"], before["LeftHand"])
        hand, arm = (x > 0.62 + 0.125 * fore) & (at[:, 2] > 1.3), x < 0.62 - 0.145 * fore
        assert hand.sum() > 200 and np.abs(two[hand] - wrist[hand] - 1.2 * (one[hand] - wrist[hand])).max() < (1e-6 if close < 1e-3 else 0.007), values
        assert np.abs(two[arm] - one[arm]).max() == 0, values
        # No crack: what lay at one place still does.
        place = np.unique(np.round(at, 5), axis=0, return_inverse=True)[1].ravel()
        for axis in range(3):
            most, least = np.full(place.max() + 1, -9.0), np.full(place.max() + 1, 9.0)
            np.maximum.at(most, place, two[:, axis]), np.minimum.at(least, place, two[:, axis])
            assert (most - least).max() < 1e-6, values


def test_left_is_the_mirror_of_right():
    _, _, _, now = larger({"hands_big": 0.3})
    for name in now:
        if name.startswith("Left"):
            assert np.abs(now[name] * (-1, 1, 1) - now[name.replace("Left", "Right")]).max() < 1e-6, name


def test_it_is_a_word_of_the_document():
    person = Person({"base": "cast-ana", "shape": {"nose_wide": 0.2}})
    before = person.copy()
    assert person.drawn() == person.shape() == {"nose_wide": 0.2}, "without it nothing is another"
    history = History(person)
    assert history.change({"libras_hands": True}, "libras_hands") == ["libras_hands"]
    assert person.shape() == {"nose_wide": 0.2} and person.drawn()["hands_big"] > 0.5 and not person.check(), "the sliders say what they said"
    person.write(FOLDER / "libras.json")
    assert json.loads((FOLDER / "libras.json").read_text(encoding="utf-8"))["libras_hands"] is True and Person.read(FOLDER / "libras.json").drawn() == person.drawn()
    assert history.undo() == ["libras_hands"] and person == before and "libras_hands" not in person.words
    assert history.redo() == ["libras_hands"] and person.get("libras_hands") is True
    history.change({"libras_hands": None})
    assert person == before
    person.write(FOLDER / "libras.json")
    assert "libras" not in (FOLDER / "libras.json").read_text(encoding="utf-8")
    assert Person({"libras_hands": "yes"}).check()
    assert build.touched(Person({"libras_hands": True}), Person()) == set(), "no step in Blender is needed for it"


def test_the_file_is_what_the_screen_shows():
    """Written, read again, and in every clip as on the screen; without the word byte for byte what it was."""
    person, files = Person({"shape": {"hands_big": 0.4, "legs_long": 0.5}}), {}
    for on in (None, True):
        person.set("libras_hands", on)
        figure, seen = Figure.read(editor_small.GLB), None
        seen = build.laid(figure, person.drawn())
        path = files[on] = FOLDER / f"hands-{on}.glb"
        _, most = build.far_off(path, build.written(path, figure, seen, PAIR), figure, seen)
        assert most < 0.01, (on, most)
    one, two = (Figure.read(path) for path in files.values())
    for clip in one.clips:
        wrist, middle = (one.bones.names.index(name) for name in ("LeftHand", "LeftHandMiddle3"))
        for at in (0.0, 0.3):
            reach = []
            for figure in (one, two):
                pose = figure.pose(clip, at)
                spots = np.einsum("jab,jb->ja", pose[:, :3, :3], figure.bones.at_rest) + pose[:, :3, 3]
                reach.append(np.linalg.norm(spots[middle] - spots[wrist]))
            assert abs(reach[1] / reach[0] - 1.2) < 1e-4, (clip, at, reach)
    seen = build.laid(FIGURE, person.shape())
    build.written(FOLDER / "hands-again.glb", FIGURE, seen, PAIR)
    assert (FOLDER / "hands-again.glb").read_bytes() == files[None].read_bytes()


def test_the_file_says_that_its_hands_are_larger():
    """So that nobody enlarges them once more (`tools/libras_vrm.py`): what the source says of itself goes along, and its hands, if they were larger already, count."""
    told = lambda path: toon_glb.read(str(path))[0]["asset"].get("extras")
    for on, had, wanted in ((None, None, None), (True, None, {"libras": {"hands": 1.2}}), (None, {"mouth": 2}, {"mouth": 2}), (True, {"mouth": 2, "libras": {"by": "hand", "hands": 1.5}}, {"mouth": 2, "libras": {"by": "hand", "hands": 1.8}})):
        doc = copy.deepcopy(PAIR[0])
        if had:
            doc["asset"]["extras"] = had
        source, person = FOLDER / "source.glb", Person({"libras_hands": True} if on else {})
        toon_glb.write(str(source), doc, PAIR[1])
        person.set("base", str(source))
        person.write(FOLDER / "said.json")
        build.straight(FOLDER / "said.json", FOLDER / "said.glb")
        assert told(FOLDER / "said.glb") == wanted, (on, had, told(FOLDER / "said.glb"))


def test_the_chain_puts_it_on_as_well():
    """The last step in Blender (`tools/toon_own.py`), on the scene of numbers of its own test."""
    import test_editor_own as own
    plain, signing, before = own.Scene({"shape": {"hands_big": 0.5}}), own.Scene({"shape": {"hands_big": 0.5}, "libras_hands": True}), own.Scene(None)
    for scene in (plain, signing):
        own.toon_own.apply(scene)
    assert (plain.hands, signing.hands) == (1, 1.2), "what `Scene.save` has the file say"
    for side in ("Left", "Right"):
        reach = [length(scene.places, f"{side}Hand", f"{side}HandMiddle1") for scene in (before, plain, signing)]
        assert abs(reach[1] / reach[0] - 1.16) < 1e-6 and abs(reach[2] / reach[1] - 1.2) < 1e-6, reach
    alone = own.Scene({"libras_hands": True})
    own.toon_own.apply(alone)
    assert abs(length(alone.places, "LeftHand", "LeftHandMiddle1") / length(before.places, "LeftHand", "LeftHandMiddle1") - 1.2) < 1e-6, "with no slider set"


# ---- any GLB

def rigged(kind):
    """The small person as a file with a finger that slides in a clip, by the names of one skeleton or another."""
    doc, binary = copy.deepcopy(toon_small.character(clips=False))
    rest = {node["name"]: node for node in doc["nodes"]}
    turn = lambda bone, degrees: [toon_glb.quaternion_times(np.array(rest[bone]["rotation"])[[3, 0, 1, 2]], toon_small.quaternion((0, 0, one))[[3, 0, 1, 2]][None])[0][[1, 2, 3, 0]] for one in degrees]
    slide = lambda bone, far: np.array(rest[bone]["translation"]) * np.array([1, far, 1])[:, None]
    times = np.array([0.0, 0.5, 1.0])
    toon_glb.add_clips(doc, binary, {"Sign": [("LeftForeArm", "rotation", times, turn("LeftForeArm", (0, 50, 80)), "LINEAR"), ("LeftHand", "rotation", times, turn("LeftHand", (0, -30, 20)), "LINEAR"),
                                              ("LeftHand", "translation", times, slide("LeftHand", 1.0), "LINEAR"), ("LeftHandIndex1", "translation", times, slide("LeftHandIndex1", 1.05), "LINEAR"),
                                              ("LeftHandIndex2", "rotation", times, turn("LeftHandIndex2", (0, 60, 90)), "LINEAR"), ("RightHandIndex2", "translation", times, slide("RightHandIndex2", 1.0), "LINEAR")]})
    for node in doc["nodes"]:
        name = node["name"]
        if kind == "mixamo" and name in toon_small.BONES:
            node["name"] = f"mixamorig:{name}"
        found = re.fullmatch("(Left|Right)(.*)", name)
        if kind == "makehuman" and found:
            node["name"] = f"{OF_MAKEHUMAN.get(found[2], found[2])}.{found[1][0]}"
    return doc, binary


def in_the_clip(pair, moment):
    """The character at the first, second or third moment of its clip."""
    doc, binary = copy.deepcopy(pair[0]), pair[1]
    where = {node["name"]: node for node in doc["nodes"]}
    for (bone, path), (_, values, _) in toon_glb.clip_table(doc, binary, doc["animations"][0]).items():
        where[bone][path] = values[moment].astype(float).tolist()
    return toon_glb.character((doc, binary))


def follows(mesh, doc, binary, under):
    """How much each point of a mesh follows these nodes."""
    of, joints = mesh.primitive["attributes"], doc["skins"][0]["joints"]
    return (toon_glb.accessor(doc, binary, of["WEIGHTS_0"]) * np.isin(joints, under)[toon_glb.accessor(doc, binary, of["JOINTS_0"]).astype(int)]).sum(axis=1)


def test_any_file():
    """Both rigs, at rest and in a clip that bends and slides the fingers: the hand is the same hand, 1.2 times as large about its wrist, and the rest of the body is the same."""
    for kind in ("plain", "mixamo", "makehuman"):
        pair = rigged(kind)
        words, data = json.dumps(pair[0]), bytes(pair[1])
        result = enlarge(*pair)
        assert json.dumps(pair[0]) == words and bytes(pair[1]) == data, "what was given stays as it was"
        assert result[0]["asset"]["extras"] == {"libras": {"hands": 1.2}} and "extras" not in pair[0]["asset"]
        assert len(result[1]) == len(data) and [node.get("scale") for node in result[0]["nodes"]] == [node.get("scale") for node in pair[0]["nodes"]], (kind, "a bone got a size of its own")
        toon_glb.write(str(FOLDER / f"{kind}.glb"), *result)
        result = toon_glb.read(str(FOLDER / f"{kind}.glb"))
        found = hands(pair[0])
        assert set(found) == {"left", "right"} and all(len(under) == 1 + 3 * len(FINGERS) for under in found.values()), (kind, found)
        for moment in (None, 0, 1, 2):
            one, two = (toon_glb.character(file) if moment is None else in_the_clip(file, moment) for file in (pair, result))
            for under in found.values():
                names = [pair[0]["nodes"][index]["name"].split(":")[-1] for index in under]
                wrist = one.joints[names[0]]
                for name in names:
                    assert np.abs(two.joints[name] - wrist - 1.2 * (one.joints[name] - wrist)).max() < 1e-6, (kind, moment, name)
                for mesh, other in zip(one.meshes, two.meshes):
                    much = follows(mesh, *pair, under)
                    assert np.abs((other.points - wrist - 1.2 * (mesh.points - wrist))[much > 0.9999]).max(initial=0.0) < 2e-6, (kind, moment, mesh.name)
            others = [index for index in range(len(pair[0]["nodes"])) if index not in sum(found.values(), [])]
            for index in others:
                name = pair[0]["nodes"][index]["name"].split(":")[-1]
                assert name not in one.joints or np.abs(two.joints[name] - one.joints[name]).max() < 1e-9, (kind, moment, name)
            for mesh, other in zip(one.meshes, two.meshes):
                still = follows(mesh, *pair, sum(found.values(), [])) == 0
                assert still.any() and np.abs((other.points - mesh.points)[still]).max() == 0, (kind, moment, mesh.name)
        # At rest: both sides alike, and where the file splits the skin it stays closed, at the wrist as elsewhere.
        body, was = toon_glb.character(result).meshes[0], toon_glb.character(pair).meshes[0]
        assert cKDTree(body.points).query(body.points * (-1, 1, 1))[0].max() < 1e-6, kind
        place = np.unique(np.round(was.points, 6), axis=0, return_inverse=True)[1].ravel()
        first = np.unique(place, return_index=True)[1][place]
        assert np.linalg.norm(body.points - body.points[first], axis=1).max() < 1e-6, kind
        # The normals are those the new surface has (they were those of the old one).
        now = toon_glb.accessor(*result, body.primitive["attributes"]["NORMAL"])
        mine = follows(was, *pair, sum(found.values(), [])) > 0
        wanted = toon_small.normals_of(toon_small.to_file(body.points), body.triangles)
        assert toon_glb.degrees_between(now[mine], wanted[mine]).max() < 0.5, kind


def test_a_shape_key_and_a_ring():
    """What a key does to a hand is as much larger, and so is a thing that hangs on it as a mesh by itself."""
    doc, binary = rigged("mixamo")
    body = doc["meshes"][0]["primitives"][0]
    points = toon_glb.accessor(doc, binary, body["attributes"]["POSITION"])
    entry = doc["accessors"][body["targets"][0]["POSITION"]]
    toon_glb.parle_close_normals.append_view(doc, binary, np.tile(np.float32([0, 0.01, 0]), (len(points), 1)).tobytes())
    entry.update(bufferView=len(doc["bufferViews"]) - 1, byteOffset=0)
    index = next(number for number, node in enumerate(doc["nodes"]) if node["name"] == "mixamorig:LeftHandIndex2")
    doc["meshes"].append({"primitives": [{"attributes": {"POSITION": body["attributes"]["POSITION"]}}]})
    doc["nodes"] += [{"name": "Ring", "mesh": len(doc["meshes"]) - 1, "translation": [0.0, 0.01, 0.0], "children": [len(doc["nodes"]) + 1]}, {"name": "Stone", "translation": [0.0, 0.0, 0.005]}]
    doc["nodes"][index]["children"].append(len(doc["nodes"]) - 2)
    new, data = enlarge(doc, binary)
    ring, stone = new["nodes"][-2:]
    assert np.allclose(ring["scale"], 1.2) and np.allclose(ring["translation"], (0, 0.012, 0)) and stone == doc["nodes"][-1], (ring, stone)
    assert np.array_equal(toon_glb.accessor(new, data, new["meshes"][-1]["primitives"][0]["attributes"]["POSITION"]), points), "the ring reads the points the body had"
    moves, much = toon_glb.accessor(new, data, new["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]), follows(toon_glb.character((doc, binary)).meshes[0], doc, binary, sum(hands(doc).values(), []))
    assert np.abs(moves[:, 1] - 0.01 * (1 + 0.2 * much)).max() < 1e-7


def test_numbers_that_others_read_too():
    """A finger and an arm that go by the same list of a clip, and two materials that share their points: each is moved once, and only what is of the hand."""
    doc, binary = rigged("plain")
    clip, node = doc["animations"][0], {one["name"]: number for number, one in enumerate(doc["nodes"])}
    channel = {(one["target"]["node"], one["target"]["path"]): one for one in clip["channels"]}
    channel[node["LeftHandIndex1"], "translation"]["sampler"] = channel[node["LeftHand"], "translation"]["sampler"]
    channel[node["RightHandIndex2"], "translation"]["sampler"] = channel[node["LeftHand"], "translation"]["sampler"]
    part = doc["meshes"][0]["primitives"][0]
    doc["meshes"][0]["primitives"].append({**part, "attributes": dict(part["attributes"]), "targets": [dict(target) for target in part["targets"]]})
    doc["skins"].append(dict(doc["skins"][0]))
    new, data = enlarge(doc, binary)
    was, now = toon_glb.clip_table(doc, binary, clip), toon_glb.clip_table(new, data, new["animations"][0])
    for bone, much in (("LeftHand", 1.0), ("LeftHandIndex1", 1.2), ("RightHandIndex2", 1.2)):
        assert np.allclose(now[bone, "translation"][1], much * was[bone, "translation"][1], atol=1e-7), bone
    one, two = toon_glb.character((new, data)).meshes[:2]
    alone = toon_glb.character(enlarge(*rigged("plain"))).meshes[0]
    assert np.array_equal(one.points, two.points) and np.abs(one.points - alone.points).max() < 1e-7
    binds = [toon_glb.accessor(new, data, skin["inverseBindMatrices"]) for skin in new["skins"]]
    assert np.array_equal(*binds)


def test_once_or_not_at_all():
    pair = rigged("mixamo")
    same = enlarge(*pair, factor=1)
    assert same[0] is pair[0] and same[1] is pair[1]
    there = enlarge(*enlarge(*pair, factor=1.5), factor=1 / 1.5)
    one, two = toon_glb.character(pair), toon_glb.character(there)
    assert max(np.abs(a.points - b.points)[(m := follows(a, *pair, sum(hands(pair[0]).values(), []))) * (1 - m) == 0].max() for a, b in zip(one.meshes, two.meshes)) < 1e-6, "and back again"
    fails(lambda: enlarge(*pair, factor=0), "0 times")
    for node in pair[0]["nodes"]:
        node["name"] = node["name"].replace("Hand", "Paw")
    fails(lambda: enlarge(*pair), "no hand")
    fails(lambda: enlarge({**rigged("plain")[0], "extensionsUsed": ["KHR_draco_mesh_compression"]}, b""), "unpack")


# ---- in the window

def test_the_switch():
    """On the page of the body, under the size of the hands: it shows at once, as one step back, and beside a slider that is dragged."""
    app = editor_small.application()
    from gui.toon import window
    from gui.toon.words import WORDS
    workshop.files, window.Desk._there = lambda: [], lambda desk, name: False
    whole = editor_small.hidden(window.ToonWindow(), 1000, 640)
    desk, editor = whole.desk, whole.desk.editor
    assert editor.open("cast-ana") and desk.open_tab("body")
    app.processEvents()
    rows = [row.path for row in desk.page.every()]
    row = desk.page.every()[rows.index("libras_hands")]
    assert rows[rows.index("libras_hands") - 1] == "shape.hands_big" and row.label.text() == "Mãos grandes para Libras" == WORDS["libras_hands"][0]
    reach = lambda: length(named(editor.view.joints + editor.view.much * editor.view.joint_step), "LeftHand", "LeftHandMiddle1")
    before = reach()
    row.knob.click()
    assert editor.person.get("libras_hands") is True and abs(reach() / before - 1.2) < 1e-5 and row.back.isVisibleTo(row)
    for value in (0.2, 0.5):
        editor.change("shape.hands_big", value, True)
        assert abs(reach() / before - 1.2 * (1 + 0.32 * value)) < 1e-5, value
    editor.change("shape.tall", 0.5)
    assert abs(reach() / before - 1.2 * (1 + 0.32 * 0.5 + 0.075 * 0.5)) < 1e-5
    editor.before(True)
    assert abs(reach() / before - 1) < 1e-6, "as it was at the start"
    editor.before(False)
    for _ in range(2):
        editor.undo()
    assert abs(reach() / before - 1.2) < 1e-5 and row.knob.isChecked()
    editor.undo()
    assert abs(reach() / before - 1) < 1e-6 and not row.knob.isChecked() and editor.person.get("libras_hands") is False


def test_the_person_who_signs():
    """`data/libras/ana.json`: the hands large, the hair off face and shoulders, one plain light cloth over a dark skin, nothing on the arms."""
    path = places.ROOT / "data/libras/ana.json"
    said, person = json.loads(path.read_text(encoding="utf-8")), Person.read(path)
    assert person.check() == [] and person.get("libras_hands") is True, person.check()
    hair, top = said["hair"], said["outfit"]["top"]
    assert hair["style"] == "cornrows" and hair["bun"] and not hair["ends"], "no braid hangs where the hands go"
    assert top["kind"] == "tee" and top["pattern"] == "plain" and "print" not in top and min(top["colours"]["cloth"]) > 140, "one plain light cloth behind dark hands"
    assert "over" not in said["outfit"], "and no jacket over the arms"


if __name__ == "__main__":
    editor_small.run(globals())
