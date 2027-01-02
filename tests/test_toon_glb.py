"""The files of the pilot without Blender (`tools/toon_glb.py`): run with `python tests/test_toon_glb.py`.

What the pilot stands on: a character measured the same way whoever wrote the file, the points a seam of the map splits taken as one
(a step that reads each seam as an open edge smooths the skin apart along it), the clips written without Blender's exporter, which
takes a minute and a half on them, and the check that a character that lost a bone, a shape key or a clip does not go by."""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import toon_glb  # noqa: E402

PAIR = toon_small.character()
FOLDER = Path(tempfile.mkdtemp(prefix="toon-glb-"))
SOURCE = toon_small.write(FOLDER / "source.glb", PAIR)


def changed(change):
    """The check of the character after `change(doc, binary)`: what it calls wrong, in one line."""
    doc, binary = copy.deepcopy(PAIR)
    change(doc, binary)
    return " | ".join(toon_glb.check(SOURCE, toon_small.write(FOLDER / "result.glb", (doc, binary)))[0])


def test_what_a_mesh_is():
    """By the names of both casts: ours and the ones the Character Creator export gives."""
    for material, name, part in (("Human.body", "Body", "skin"), ("Human.low-poly", "Human.low-poly", "eye"), ("Human.eyebrow005", "Human.eyebrow005", "brow"), ("Cabelo", "Acc_Hair_Long", "hair"), ("Coif_Cabelo", "Coif", "hair"), (None, "Coif", "hair"),
                                 ("Human.teeth_base", "x", "mouth"), ("Roupa_top", "Outfit_Top", "cloth"), ("Std_Skin_Head", "CC_Base_Body", "skin"), ("Std_Eyelash", "CC_Base_Body", "lash"),
                                 ("Std_Cornea_R", "CC_Base_Eye", "eye"), ("Std_Tongue", "CC_Base_Tongue", "mouth"), (None, None, "cloth")):
        assert toon_glb.part_of(material, name) == part, (material, name, toon_glb.part_of(material, name))


def test_the_character_stands_in_metres():
    """The skeleton carries a scale of its own and the bones rest turned: what comes back is in the world all the same."""
    body = toon_glb.character(PAIR)
    for bone, (_, place, _) in toon_small.BONES.items():
        assert np.allclose(body.joints[bone], place, atol=1e-6), (bone, body.joints[bone], place)
    eyes, skin = toon_glb.gathered(body.meshes, "eye"), toon_glb.gathered(body.meshes, "skin")
    at = toon_glb.marks(skin, eyes, 0.0)
    assert np.allclose(at.left, toon_small.EYE, atol=1e-6) and np.allclose(at.right, toon_small.EYE * (-1, 1, 1), atol=1e-6), "right is -x"
    assert abs(at.unit - 0.06) < 1e-6 and abs(at.crown[2] - toon_small.CROWN) < 1e-6
    assert abs(at.nose[2] - toon_small.NOSE) < 1e-3 and at.nose[1] < -0.115, f"the tip of the nose: {at.nose}"
    assert abs(at.chin[2] - toon_small.CHIN) < 1e-3, f"the chin: {at.chin}"
    assert abs(at.heads - toon_small.CROWN / (toon_small.CROWN - toon_small.CHIN)) < 0.01


def test_a_bust_is_no_chin():
    """Over a short neck a large bust is further down and to the front than the chin, and both within reach."""
    eyes = np.array([(side + dx, dy, dz) for side in (-0.5, 0.5) for dx in (-0.2, 0.2) for dy in (-0.2, 0.2) for dz in (-0.2, 0.2)])
    # The middle line from the nose down, in eye distances: ahead of the eyes, and under them.
    ups = np.arange(0.3, 2.3, 0.05)
    ahead = lambda *line: np.stack([0 * ups, -np.interp(ups, *zip(*line)), -ups], axis=1)
    face = ((0.3, 0.45), (0.55, 0.60), (0.75, 0.35), (0.85, 0.42), (1.0, 0.30), (1.15, 0.36), (1.3, 0.28))
    plain, large = ahead(*face, (1.45, -0.45), (2.3, -0.30)), ahead(*face, (1.45, -0.45), (1.75, -0.40), (2.2, 0.80))
    crown = np.array([(0, 0.8, 1.2)])
    for down in (1.0, 1.25):
        one, other = (toon_glb.marks(0.06 * np.concatenate([line, crown]), 0.06 * eyes, 0.0, down).chin / 0.06 for line in (plain, large))
        assert abs(one[2] + 1.3) < 0.06 and np.allclose(one, other), (down, one, other)


def test_a_shape_key_moves_the_measure():
    open_mouth = toon_glb.character(PAIR, {"viseme_aa": 0.5})
    shut = toon_glb.character(PAIR)
    step = toon_glb.gathered(open_mouth.meshes, "skin") - toon_glb.gathered(shut.meshes, "skin")
    assert abs(step[:, 2].min() + 0.01) < 1e-6 and (np.abs(step).max(axis=1) > 0).sum() == 4, "half of 20 mm on the four points of the lip, nothing else"


def test_the_proportions_are_the_ones_it_was_made_with():
    found = toon_glb.proportions(toon_glb.character(PAIR))
    unit, head = 0.06, toon_small.CROWN - toon_small.CHIN
    assert abs(found["altura"] - toon_small.CROWN) < 1e-5 and abs(found["cabeca_mm"] - 1000 * head) < 1
    # The ball of the eye comes 12 mm through the face, as wide as it is tall.
    assert abs(found["olho_forma"] - 1) < 0.08, found["olho_forma"]
    assert abs(found["olho_largo_sobre_entre"] - 2 * toon_small.EYE_RADIUS / unit) < 0.03, found["olho_largo_sobre_entre"]
    assert abs(found["cabelo_acima_pele_mm"] - 1000 * toon_small.HAIR_ABOVE_M) < 0.1, found["cabelo_acima_pele_mm"]
    assert abs(found["ombro_sobre_cabeca"] - 0.32 / head) < 0.01 and abs(found["braco_sobre_altura"] - 0.46 / toon_small.CROWN) < 1e-3
    assert 0.35 < found["nariz_sai_sobre_entre"] < 0.75, found["nariz_sai_sobre_entre"]


def test_a_blink_that_shuts_and_a_mouth_that_opens():
    found = toon_glb.moves(SOURCE)
    assert found["olho_piscando_pct"] < 1, f"both lids come down over the eyes and {found['olho_piscando_pct']} % of them is still seen"
    assert abs(found["boca_aa_mm"] - 1000 * toon_small.LIP_TALL_M) <= 1, f"the lip leaves a hole of its own height: {found}"
    doc, binary = copy.deepcopy(PAIR)
    names = doc["meshes"][0]["extras"]["targetNames"]
    names[names.index("eyeBlinkLeft")] = "gone"
    stuck = toon_glb.moves(toon_small.write(FOLDER / "stuck.glb", (doc, binary)))
    assert 40 < stuck["olho_piscando_pct"] < 60, f"one eye of the two stays open: {stuck}"


def test_a_seam_of_the_map_is_not_an_edge():
    """A strip rolled into a ring, its first column written twice: one ring to a step that looks at neighbours."""
    points, _, faces = toon_small.tube((0, 0, 1), (0, 0, 0), (0.1, 0.1), 0, turns=6, rows=3)
    place = toon_glb.places(points)
    assert len(points) == 28 and place.max() + 1 == 24, "each row has seven points at six places"
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    joined = toon_glb.joined_edges(edges, place)
    assert len(joined) == 4 * 6 + 3 * 6 + 3 * 6 and (joined[:, 0] != joined[:, 1]).all(), f"{len(joined)} edges: around, down and across, each once"
    rim = toon_glb.open_places(faces, place)[place]
    assert (rim == (points[:, 2] > 0.99) | (points[:, 2] < 0.01)).all(), "the two ends are open, the seam is not"


def test_lips_that_touch_are_two_places():
    rest = np.array([(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)], float)
    jaw = rest + [(0, 0, 0), (0, 0, -0.02), (0, 0, 0.001), (0, 0, 0.001)]
    place = toon_glb.places(rest, jaw)
    assert place[0] != place[1], "they part when the jaw opens"
    assert place[2] == place[3], "a point the map splits goes the same way in every shape"


def test_the_mean_of_a_place():
    place = np.array([0, 1, 0])
    assert np.allclose(toon_glb.by_place([1.0, 5.0, 3.0], place), [2, 5])
    assert np.allclose(toon_glb.by_place([[1, 0], [5, 5], [3, 2]], place), [[2, 1], [5, 5]])


def test_the_two_sides_of_a_sheet_keep_their_own_light():
    """Four points at one place, two of the upper side and two of the under one, and two more at a place of their own."""
    up, tilted = np.array([0, 0, 1.0]), np.array([0, np.sin(0.4), np.cos(0.4)])
    found = toon_glb.sided_normals([up, -up, tilted, -tilted, up, tilted], np.array([3, 3, 3, 3, 0, 1]))
    middle = (up + tilted) / np.linalg.norm(up + tilted)
    assert np.allclose(found[[0, 2]], middle) and np.allclose(found[[1, 3]], -middle), found
    assert np.allclose(found[4], up) and np.allclose(found[5], tilted), "a point alone keeps its own"


def test_turns():
    chance = np.random.default_rng(3)
    one, many = chance.normal(size=4), chance.normal(size=(5, 4))
    one, many = one / np.linalg.norm(one), many / np.linalg.norm(many, axis=1, keepdims=True)
    matrix = lambda turn: toon_glb.local({"rotation": turn[[1, 2, 3, 0]]})[:3, :3]
    for turn, result in zip(many, toon_glb.quaternion_times(one, many)):
        assert np.allclose(matrix(result), matrix(one) @ matrix(turn)), "one after the other, as their matrices"
    ten = np.array([[0, 0, np.sin(np.radians(5)), np.cos(np.radians(5))]])
    still = np.array([[0, 0, 0, 1.0]])
    assert abs(toon_glb.turned_by(still, ten)[0] - 10) < 1e-6 and abs(toon_glb.turned_by(still, -ten)[0] - 10) < 1e-6, "a turn and its opposite in sign are one turn"
    # The arc cosine of the product read 0.05 degrees here, out of the rounding of the file.
    assert toon_glb.turned_by(many, many.astype(np.float32)).max() < 1e-4


def test_accessors():
    binary = bytearray(np.array([0, 255, 51, 7], np.uint8).tobytes() + np.array([1, 2], np.uint8).tobytes() + b"\0\0" + np.array([5, 6, 7, 8, 9, 10], np.float32).tobytes())
    doc = {"bufferViews": [{"byteOffset": 0, "byteLength": 4}, {"byteOffset": 4, "byteLength": 2}, {"byteOffset": 8, "byteLength": 24}, {"byteOffset": 8, "byteLength": 24, "byteStride": 12}],
           "accessors": [{"bufferView": 0, "componentType": 5121, "count": 2, "type": "VEC2", "normalized": True},
                         {"componentType": 5126, "count": 4, "type": "VEC3", "sparse": {"count": 2, "indices": {"bufferView": 1, "componentType": 5121}, "values": {"bufferView": 2}}},
                         {"bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR"}]}
    assert np.allclose(toon_glb.accessor(doc, binary, 0), [[0, 1], [0.2, 7 / 255]]), "shares of the whole"
    assert np.allclose(toon_glb.accessor(doc, binary, 1), [[0, 0, 0], [5, 6, 7], [8, 9, 10], [0, 0, 0]]), "a sparse list: the rest is zero"
    assert np.allclose(toon_glb.accessor(doc, binary, 2)[:, 0], [5, 8]), "one of every three numbers"


def test_the_clips_are_written_and_read_back():
    doc, binary = toon_small.character(clips=False)
    assert "animations" not in doc
    views = len(doc["bufferViews"])
    times, turns = np.arange(4) / 24, np.tile([0, 0, 0, 1.0], (4, 1))
    slide = np.arange(12).reshape(4, 3) / 100
    toon_glb.add_clips(doc, binary, {"B": [("Hips", "translation", times, slide, "LINEAR"), ("Head", "rotation", times, turns, "STEP")], "A": [("Neck", "rotation", times, turns, "LINEAR")]})
    path = toon_small.write(FOLDER / "clips.glb", (doc, binary))
    doc, binary = toon_glb.read(path)
    assert [clip["name"] for clip in doc["animations"]] == ["B", "A"], "the order is the one they were given in"
    table = toon_glb.clip_table(doc, binary, doc["animations"][0])
    assert set(table) == {("Hips", "translation"), ("Head", "rotation")} and table["Head", "rotation"][2] == "STEP"
    assert np.allclose(table["Hips", "translation"][0], times) and np.allclose(table["Hips", "translation"][1], slide)
    # Times and turns that are the same twice are written once: the second clip adds nothing but its names.
    assert len(doc["bufferViews"]) == views + 1, len(doc["bufferViews"]) - views
    entry = doc["accessors"][doc["animations"][0]["samplers"][0]["input"]]
    assert np.allclose((entry["min"][0], entry["max"][0]), (0, 3 / 24)), "a player needs the ends of the times"
    toon_glb.add_clips(doc, binary, {})
    assert "animations" not in doc, "an empty list of clips is not a glTF"


def test_a_clip_that_speaks_with_the_head_or_both_hands_is_marked_for_the_game():
    doc, binary = toon_small.character(clips=False)
    nod = [("Head", "rotation", np.arange(2) / 24, np.tile([0, 0, 0, 1.0], (2, 1)), "LINEAR")]
    toon_glb.add_clips(doc, binary, {"parleYes": nod, "parleWave": nod})
    doc, _ = toon_glb.read(toon_small.write(FOLDER / "whole.glb", (doc, binary)))
    assert {clip["name"]: clip.get("extras") for clip in doc["animations"]} == {"parleYes": {"inteiro": True}, "parleWave": None}


def test_what_the_player_asks_of_a_file():
    """Its names on the teeth and the tongue, its key on every mesh that moves with the face; and nothing lost on the way."""
    doc, binary = copy.deepcopy(PAIR)
    before = toon_glb.character(copy.deepcopy(PAIR))
    size = len(binary)
    binary = toon_glb.for_the_player(doc, binary)
    path = toon_small.write(FOLDER / "player.glb", (doc, binary))
    doc, binary = toon_glb.read(path)
    names = [node["name"] for node in doc["nodes"] if "mesh" in node]
    assert "Base_Teeth" in names and "Base_Tongue" in names and not any(name in toon_glb.PLAYER_NODES for name in names), names
    for mesh in doc["meshes"]:
        keys = mesh.get("extras", {}).get("targetNames", [])
        assert not keys or toon_glb.PLAYER_KEY in keys and len(keys) == len(set(keys)), keys
        for primitive in mesh["primitives"]:
            assert len(primitive.get("targets", [])) == len(keys) == len(mesh.get("weights", keys)), "a move and a weight for every key"
            assert len({tuple(target) for target in primitive.get("targets", [])}) <= 1, "every key gives the same things: a player fills what one leaves out with the points themselves"
    assert len(binary) < size, f"{size} bytes before, {len(binary)} now"
    after = toon_glb.character((doc, binary))
    for one, two in zip(before.meshes, after.meshes):
        assert np.array_equal(one.points, two.points) and np.array_equal(one.triangles, two.triangles) and np.array_equal(one.uv, two.uv), one.name
        for key in one.shapes:
            for kind in one.primitive["targets"][0]:
                moves = [toon_glb.accessor(body.doc, body.binary, mesh.primitive["targets"][mesh.shapes.index(key)][kind]) for body, mesh in ((before, one), (after, two))]
                assert np.linalg.norm(moves[0] - moves[1], axis=1).max() < toon_glb.STILL[kind], (one.name, key, kind)
    wrong, said = toon_glb.check(SOURCE, path, exact=True)
    assert not wrong, wrong


def test_the_moves_are_written_short():
    """What moves alone is written; a move of rounding is none; a key that moves nothing needs no bytes; what moves everywhere stays whole."""
    count = 1000
    some, tiny, every = np.zeros((count, 3), np.float32), np.full((count, 3), 1e-4, np.float32), np.full((count, 3), 0.5, np.float32)
    some[[3, 700]] = [(0.1, 0, 0), (0, 0, -0.2)]
    binary = bytearray(b"".join(values.tobytes() for values in (every, some, tiny, every)))
    doc = {"bufferViews": [{"buffer": 0, "byteOffset": 12000 * k, "byteLength": 12000} for k in range(4)], "accessors": [{"bufferView": k, "componentType": 5126, "count": count, "type": "VEC3"} for k in range(4)],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "targets": [{"NORMAL": 1}, {"NORMAL": 2}, {"NORMAL": 3}]}]}]}
    out = toon_glb.slimmer(doc, binary)
    assert len(out) == 12000 + (4 + 24) + 0 + 12000, len(out)
    assert np.array_equal(toon_glb.accessor(doc, out, 0), every) and np.array_equal(toon_glb.accessor(doc, out, 1), some)
    assert not toon_glb.accessor(doc, out, 2).any() and "bufferView" not in doc["accessors"][2] and "sparse" not in doc["accessors"][2]
    assert np.array_equal(toon_glb.accessor(doc, out, 3), every) and all(view["byteOffset"] % 4 == 0 for view in doc["bufferViews"])


def test_the_check_lets_the_same_character_by():
    wrong, said = toon_glb.check(SOURCE, SOURCE, exact=True)
    assert not wrong, wrong
    assert any("2 clips, 7 shape keys, 19 bones" in line for line in said), said
    assert toon_glb.report(SOURCE, SOURCE, exact=True)


def test_the_check_sees_what_is_lost():
    def bone(doc, binary):
        next(node for node in doc["nodes"] if node["name"] == "LeftHand")["name"] = "LeftPalm"

    def parent(doc, binary):
        hand = next(index for index, node in enumerate(doc["nodes"]) if node["name"] == "LeftHand")
        for node in doc["nodes"]:
            if hand in node.get("children", ()):
                node["children"].remove(hand)
        doc["nodes"][1]["children"].append(hand)

    def key(doc, binary):
        mesh = doc["meshes"][0]
        mesh["extras"]["targetNames"].pop()
        mesh["primitives"][0]["targets"].pop()
        mesh["weights"].pop()

    def clip(doc, binary):
        doc["animations"].pop()

    def order(doc, binary):
        doc["animations"].reverse()

    def length(doc, binary):
        sampler = doc["animations"][1]["samplers"]
        for one in sampler:
            one["input"] = doc["animations"][0]["samplers"][0]["input"]

    def second_skin(doc, binary):
        doc["skins"].append(copy.deepcopy(doc["skins"][0]))
        doc["nodes"][-1]["skin"] = 1

    def not_a_number(doc, binary):
        entry = doc["accessors"][doc["meshes"][3]["primitives"][0]["attributes"]["NORMAL"]]
        start = doc["bufferViews"][entry["bufferView"]]["byteOffset"]
        binary[start:start + 4] = np.array([np.nan], np.float32).tobytes()

    def taller(doc, binary):
        doc["nodes"][0]["scale"] = [1.2 * toon_small.SCALE] * 3

    def turned_away(doc, binary):
        doc["nodes"][0]["rotation"] = [0, 1, 0, 0]

    for change, words in ((bone, "gone ['LeftHand']"), (parent, "the skeleton is another"), (key, "mouthSmileRight"), (clip, "clips: 2 before, 1 now, gone ['Walk']"), (order, "in another order"), (length, "another length: ['Walk']"),
                          (second_skin, "2 skins"), (not_a_number, "a number that is not one"), (taller, "the stature went"), (turned_away, "does not look to the front")):
        found = changed(change)
        assert words in found, f"{change.__name__}: {found or 'nothing wrong found'}"


def test_the_check_sees_what_shows_only_in_the_game():
    """A face lit from behind is dark there; weights that do not add up pull a point out of its place; an image of the other cast must
    not go on in a file of ours."""
    def written(doc, name):
        entry = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"][name]]
        start = doc["bufferViews"][entry["bufferView"]].get("byteOffset", 0) + entry.get("byteOffset", 0)
        return start, toon_glb.accessor(doc, binary, doc["meshes"][0]["primitives"][0]["attributes"][name]).astype(np.float32)

    doc, binary = copy.deepcopy(PAIR)
    who = toon_glb.character((doc, binary))
    assert max(toon_glb.lit_from_behind(who, mesh) for mesh in who.meshes) < 0.02, "the small character is lit right"
    start, normals = written(doc, "NORMAL")
    binary[start:start + normals.nbytes] = (-normals).tobytes()
    doc["images"] = [*doc.get("images", []), {"name": "Std_Skin_Head_Diffuse"}]
    wrong, said = toon_glb.check(SOURCE, toon_small.write(FOLDER / "dark.glb", (doc, binary)))
    assert not wrong and any("LIT FROM BEHIND: 100 % of Body, 0 % in the source" in line for line in said), (wrong, said)
    assert any("NOT OURS" in line and "Std_Skin_Head_Diffuse" in line for line in said), said
    assert not any("shape keys gone" in line for line in said), said

    # Some of the points at a seam of the map turned away from those they stand with.
    doc, binary = copy.deepcopy(PAIR)
    who = toon_glb.character((doc, binary))
    skin = next(mesh for mesh in who.meshes if mesh.part == "skin")
    assert toon_glb.seams(who, skin).max() < 1, "the small character has no seam that shows"
    _, place, count = np.unique(np.round(skin.points, 5), axis=0, return_inverse=True, return_counts=True)
    start, normals = written(doc, "NORMAL")
    # (One point of each place that has more than one.)
    some = np.unique(place.ravel(), return_index=True)[1][count > 1]
    for many, shows in ((3, False), (12, True)):
        turned = normals.copy()
        turned[some[:many]] += 0.4 * np.roll(normals[some[:many]], 1, axis=1)
        turned /= np.linalg.norm(turned, axis=1, keepdims=True)
        binary[start:start + normals.nbytes] = turned.tobytes()
        _, said = toon_glb.check(SOURCE, toon_small.write(FOLDER / "seam.glb", (doc, binary)))
        assert any("A SEAM SHOWS" in line for line in said) == shows, (many, said)

    doc, binary = copy.deepcopy(PAIR)
    start, weights = written(doc, "WEIGHTS_0")
    weights[60] *= 0.5
    binary[start:start + weights.nbytes] = weights.tobytes()
    wrong, _ = toon_glb.check(SOURCE, toon_small.write(FOLDER / "light.glb", (doc, binary)))
    assert any("Body: the weights of 1 points do not add up to one" in line for line in wrong), wrong


def test_the_check_asks_for_the_same_shape_only_of_an_empty_chain():
    doc, binary = copy.deepcopy(PAIR)
    entry = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    # Not one of the first: they are the crown, and the stature would change with it.
    start = doc["bufferViews"][entry["bufferView"]]["byteOffset"] + 12 * 60
    first = np.frombuffer(bytes(binary[start:start + 12]), np.float32).copy()
    binary[start:start + 12] = (first + np.float32(0.002)).tobytes()
    path = toon_small.write(FOLDER / "moved.glb", (doc, binary))
    wrong, said = toon_glb.check(SOURCE, path)
    assert not wrong and any("Body: moved up to" in line for line in said), (wrong, said)
    assert any("Body did not come back as it was" in line for line in toon_glb.check(SOURCE, path, exact=True)[0])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    print("test_toon_glb: ok")
