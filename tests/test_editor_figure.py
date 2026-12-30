"""A finished person as the screen needs them (`core/toon/figure.py`): run with `python tests/test_editor_figure.py`."""
import contextlib
import io
import zlib
from dataclasses import replace

import numpy as np

import editor_small
import toon_small
from editor_small import GLB, ROOT

from core.toon import figure as figures
from core.toon import simple_shape
from core.toon.figure import Figure, Piece, Shaped, Surface, length_one, part_of, places_of, turned
import toon_glb

FIGURE = Figure.read(GLB)
SLIDERS = {slider.name: slider for slider in (simple_shape.Slider("head_size", "head", {}, -1, 1, lambda points, marks: 0.2 * (points - [0, 0, 1.5]) * (points[:, 2:] > 1.45)),
                                              simple_shape.Slider("height", "body", {}, -1, 1, lambda points, marks: 0.1 * points * [0, 0, 1]))}


def test_what_a_mesh_is():
    for name, material, part in (("Body", "Human.body", "skin"), ("Human.low-poly", "Human.low-poly", "eyes"), ("Dress_Shift", "Roupa_top", "top"), ("shoes02", "Roupa_shoes", "shoes"),
                                 ("Footwear", "", "shoes"), ("Outfit_Bottom", "", "bottom"), ("Outfit_Top", "", "top"), ("Acc_Apron", "", "top"), ("Acc_Hair_Rio", "Cabelo", "hair"), ("Cap", "Cap_Visor", "worn"),
                                 ("Hair_Beard", "Hair", "beard"), ("Acc_Turban_Band", "Turban", "hair"), ("short04", "Coif_Cabelo", "hair"), ("twisty_hoops1", "Acessorio", "worn"), ("Base_Teeth", "", "mouth")):
        assert part_of(name, material) == part, (name, material, part_of(name, material))


def test_all_of_the_file_is_there():
    body = toon_glb.character(str(GLB))
    assert [piece.part for piece in FIGURE.pieces] == ["skin", "eyes", "brows", "mouth", "mouth", "hair", "top", "top", "shoes", "worn"], [piece.part for piece in FIGURE.pieces]
    assert len(FIGURE.whole.points) == sum(len(mesh.points) for mesh in body.meshes) and len(FIGURE.whole.triangles) == sum(len(mesh.triangles) for mesh in body.meshes)
    skin = FIGURE.piece("skin")
    assert np.abs(skin.points - body.meshes[0].points).max() < 1e-6 and skin.image.shape == (64, 64, 3) and tuple(skin.image[0, 0]) == toon_small.SKIN
    assert np.abs(np.linalg.norm(FIGURE.whole.normals, axis=1) - 1).max() < 1e-4
    assert FIGURE.piece("hair").tint == (0.5, 0.4, 0.3, 1) and FIGURE.piece("hair").image is None and abs(skin.rough - toon_small.ROUGH) < 1e-6
    assert FIGURE.clips == ["Idle", "Walk"] and set(FIGURE.expressions) == set(toon_small.KEYS)


def test_how_a_thing_shines():
    """What a GLB says of cloth and skin of ours: that they throw back nothing as a mirror does, how rough they are from place to place, and what shines by itself."""
    assert FIGURE.piece("skin").gloss == 1 and FIGURE.piece("skin").glow == 0, "what a file does not say is as the format has it"
    flat, rough = np.full((4, 6, 3), 90, np.uint8), np.zeros((2, 3, 3), np.uint8)
    rough[..., 1] = 170
    assert figures.rough_too(flat, None) is flat and figures.rough_too(None, None) is None
    both, alone = figures.rough_too(flat, rough), figures.rough_too(None, rough)
    assert both.shape == (4, 6, 4) and (both[..., :3] == 90).all() and (both[..., 3] == 170).all(), "the finer of the two stays as it is"
    assert alone.shape == (2, 3, 4) and tuple(alone[0, 0]) == (128, 128, 255, 170), "no relief: it is flat"


def test_the_colour_of_a_piece():
    assert figures.colour_of(FIGURE.piece("skin")) == toon_small.SKIN and figures.colour_of(FIGURE.piece("hair")) == (188, 170, 149), figures.colour_of(FIGURE.piece("hair"))
    half = replace(FIGURE.piece("skin"), image=np.dstack([np.full((4, 4, 3), 200, np.uint8), np.r_[np.full((2, 4), 255), np.zeros((2, 4))].astype(np.uint8)]))
    assert figures.colour_of(half) == (200, 200, 200)


def test_where_things_are():
    marks = FIGURE.marks
    assert np.abs(marks.left - toon_small.EYE).max() < 1e-4 and abs(marks.radius - toon_small.EYE_RADIUS) < 1e-3 and abs(marks.crown[2] - toon_small.CROWN) < 1e-3
    assert abs(marks.floor) < 1e-6 and np.abs(marks.joints["Neck"] - [0, 0, 1.44]).max() < 1e-6


def by_hand(clip, frame):
    """Every point of the file in a clip at one of its pictures, worked out from the file alone, as the format says it."""
    doc, binary = toon_glb.read(str(GLB))
    nodes = [dict(node) for node in doc["nodes"]]
    for channel in next(one for one in doc["animations"] if one["name"] == clip)["channels"]:
        sampler = next(one for one in doc["animations"] if one["name"] == clip)["samplers"][channel["sampler"]]
        times, values = toon_glb.accessor(doc, binary, sampler["input"])[:, 0], toon_glb.accessor(doc, binary, sampler["output"])
        nodes[channel["target"]["node"]][channel["target"]["path"]] = values[np.flatnonzero(times <= frame / 24 + 1e-6)[-1]].tolist()
    parent = {child: index for index, node in enumerate(nodes) for child in node.get("children", ())}
    world = lambda index: (world(parent[index]) if index in parent else np.eye(4)) @ toon_glb.local(nodes[index])
    binds = toon_glb.accessor(doc, binary, doc["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    bones = np.stack([world(joint) for joint in doc["skins"][0]["joints"]]) @ binds
    out = {}
    for node in nodes:
        if "mesh" in node:
            found = doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]
            points, joints, weights = (toon_glb.accessor(doc, binary, found[word]) for word in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
            blend = np.einsum("vk,vkab->vab", weights, bones[joints.astype(int)])
            out[node["name"]] = toon_glb.to_blender(np.einsum("vab,vb->va", blend[:, :3, :3], points) + blend[:, :3, 3])
    return out


def test_the_clips_stand_as_the_file_says():
    for clip, frame in (("Idle", 0), ("Idle", 7), ("Idle", 12), ("Walk", 5)):
        said, posed = by_hand(clip, frame), FIGURE.posed(FIGURE.pose(clip, frame / 24))
        for piece, span, _ in FIGURE.whole.spans:
            assert np.abs(posed[span] - said[piece.name]).max() < 2e-6, (clip, frame, piece.name, np.abs(posed[span] - said[piece.name]).max())


def test_at_rest_nothing_moves():
    assert np.abs(FIGURE.pose(None) - np.eye(4)).max() < 1e-6
    assert np.abs(FIGURE.pose("Idle", 0.3) - FIGURE.pose("Idle", 0.3, FIGURE.bones.at_rest)).max() < 1e-6


def test_a_joint_set_elsewhere_takes_its_skin_along():
    joints = FIGURE.bones.at_rest + [0.0, 0.0, 0.1]
    moved = FIGURE.pose("Walk", 0.2, joints)
    points = FIGURE.whole.points + np.float32([0, 0, 0.1])
    assert np.abs(FIGURE.posed(moved, points) - FIGURE.posed(FIGURE.pose("Walk", 0.2)) - [0, 0, 0.1]).max() < 1e-5, "all of it a hand higher: the same walk, a hand higher"
    twice = FIGURE.pose("Walk", 0.125, None, 2.0)[0][:3, 3] - FIGURE.pose(None)[0][:3, 3]
    once = FIGURE.pose("Walk", 0.125)[0][:3, 3] - FIGURE.pose(None)[0][:3, 3]
    assert np.linalg.norm(once) > 0.01 and np.abs(twice - 2 * once).max() < 1e-5, "a longer stride slides the whole figure further"


def test_sliders_add_up():
    shaped, rest = Shaped(FIGURE, SLIDERS), FIGURE.whole.points
    points, joints = shaped.at({"height": 0.5, "head_size": -1.0, "of_tomorrow": 1.0})
    one, two = shaped.step("height")[0], shaped.step("head_size")[0]
    assert np.abs(points - (rest + 0.5 * one - two)).max() < 1e-6
    head = FIGURE.bones.names.index("Head")
    assert abs(joints[head][2] - 1.05 * 1.50) < 1e-6 and shaped.at({})[0] is not rest
    assert np.abs(shaped.step("nobody_knows")[0]).max() == 0


def test_in_a_thick_sole_all_of_it_stands_higher():
    """A thicker sole than the one of the file is made lower, under the floor, and says by how much. All of the figure goes up by just that, joints and all: so the sole stands on the floor in every
    clip and under every slider, and a joint of the foot is where the shoe wants it."""
    figure = Figure.read(GLB)
    assert figure.path == GLB and Figure("nobody", []).path is None
    flat, names, rest = figure.piece("shoes"), figure.bones.names, FIGURE.whole.points
    low = flat.points - np.float32([0, 0, 0.04]) * (flat.points[:, 2:] < flat.points[:, 2:].mean())
    figure.put("shoes", [replace(flat, points=low, lift=0.04, joints={"LeftFoot": (0.0, 0.01, -0.02)})])
    shaped, foot = Shaped(figure, SLIDERS), names.index("LeftFoot")
    points, joints = shaped.at({})
    skin, others = figure.whole.spans[0][1], [index for index in range(len(names)) if index != foot]
    assert abs(points[:, 2].min() - rest[:, 2].min()) < 1e-6 and np.abs(points[skin] - rest[skin] - (0, 0, 0.04)).max() < 1e-6
    assert np.abs((joints - FIGURE.bones.at_rest)[others] - (0, 0, 0.04)).max() < 1e-9 and np.abs(joints[foot] - FIGURE.bones.at_rest[foot] - (0, 0.01, 0.02)).max() < 1e-9
    walks, walked = figure.posed(figure.pose("Walk", 0.2, joints), points)[skin], FIGURE.posed(FIGURE.pose("Walk", 0.2))[skin]
    free = ~((FIGURE.whole.bones[skin] == foot) & (FIGURE.whole.weights[skin] > 0)).any(axis=1)
    assert free.sum() > 100 and np.abs((walks - walked)[free] - (0, 0, 0.04)).max() < 1e-5, "the same walk, so much higher"
    taller, more = shaped.at({"height": 0.5}), shaped.step("height")
    assert np.abs(taller[0] - points - 0.5 * more[0]).max() < 1e-6 and np.abs(taller[1] - joints - 0.5 * more[1]).max() < 1e-9
    figure.as_it_was(True)
    assert np.abs(Shaped(figure, SLIDERS).at({})[0] - rest).max() == 0, "in the shoes of the file as in the file"


def test_made_ready_beside_the_window():
    shaped = Shaped(FIGURE, SLIDERS)
    shaped.prepare(["head_size", "of_tomorrow", "height"])
    shaped.worker.join(20)
    assert {name for name, piece in shaped.known if piece} == {"head_size", "height"} and np.abs(shaped.step("height")[0][:, 2] - 0.1 * FIGURE.whole.points[:, 2]).max() < 1e-6


def test_the_program_ends_while_it_works_beside():
    """A thread in the middle of a sum once held the closed window's program back for good."""
    import subprocess
    import sys
    code = ("import sys, time; sys.path[:0] = [%r, %r]; import numpy as np; from core.toon import simple_shape; from core.toon.figure import Figure, Shaped\n"
            "def slow(points, marks): time.sleep(0.05); return np.zeros_like(points)\n"
            "sliders = {str(n): simple_shape.Slider(str(n), '', {}, -1, 1, slow) for n in range(1000)}\n"
            "shaped = Shaped(Figure.read(%r, images=False), sliders); shaped.prepare(list(sliders)); time.sleep(0.2); assert shaped.worker.is_alive()") % (str(ROOT), str(ROOT / "tests"), str(GLB))
    assert subprocess.run([sys.executable, "-c", code], timeout=200).returncode == 0


def test_the_slider_that_belongs_to_a_place():
    local = {name: simple_shape.Slider(name, "", {}, -1, 1, lambda points, marks, z=z, wide=wide: 0.01 * np.exp(-((points[:, 2:] - z) / wide) ** 2) * [1, 0, 0])
             for name, z, wide in (("chin", 1.5, 0.03), ("brow", 1.66, 0.03), ("all_of_the_head", 1.6, 0.5))}
    shaped = Shaped(FIGURE, local)
    assert [shaped.belongs((0, -0.1, z), local) for z in (1.5, 1.66, 1.58)] == ["chin", "brow", "all_of_the_head"] and shaped.belongs((0, 0, -3), local) is None


def test_the_light_of_a_drag_is_exact():
    """What the card works out from one number is what one gets by measuring the bent surface anew."""
    shaped, whole = Shaped(FIGURE, SLIDERS), FIGURE.whole
    step = shaped.step("head_size")[0]
    first, second = whole.surface.bending(whole.points, step)
    for value in (-1.0, 0.3, 1.0):
        said, measured = whole.facing + value * first + value * value * second, whole.surface.facing(whole.points + np.float32(value) * step)
        assert np.abs(said - measured).max() < 1e-5 * np.abs(measured).max() + 1e-9
    # Across a seam of the map the surface goes on; the two sides of a sheet do not.
    place = places_of(whole.points[:200], whole.normals[:200])
    assert place.max() + 1 < 200
    sheet = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)] * 2, float)
    assert len(set(places_of(sheet, [(0, 0, 1)] * 3 + [(0, 0, -1)] * 3))) == 6 and len(set(places_of(sheet))) == 3


def test_normals_turn_with_the_surface():
    angle, before = np.radians(30), np.tile([0.0, 0, 1], (3, 1))
    now = np.tile([np.sin(angle), 0, np.cos(angle)], (3, 1))
    normals = length_one(np.array([(0.3, 0, 1), (0, 0.5, 1), (0, 0, 1)]))
    out = turned(normals, before, now)
    turn = np.array([(np.cos(angle), 0, np.sin(angle)), (0, 1, 0), (-np.sin(angle), 0, np.cos(angle))])
    assert np.abs(out - normals @ turn.T).max() < 1e-9
    assert np.abs(turned(normals, before * 0, now) - normals).max() == 0, "where the surface has no way it keeps what the file said"


def test_a_lid_that_shut_still_shuts():
    shaped, body = Shaped(FIGURE, SLIDERS), FIGURE.piece("skin")
    there, moves, _ = body.keys["eyeBlinkLeft"]
    assert len(there) == 4 and np.abs(moves - [0, 0, -0.035]).max() < 1e-6
    places, now, _ = shaped.moves(body, "eyeBlinkLeft", {"head_size": 1.0})
    ends = body.points[there] + moves
    ends = ends + SLIDERS["head_size"].field(ends, None)
    assert np.abs(shaped.at({"head_size": 1.0})[0][:len(body.points)][there] + now - ends).max() < 1e-6
    assert np.abs(shaped.moves(body, "jawOpen", {"head_size": 1.0})[1] - np.array(tuple(body.keys["jawOpen"])[1])).max() == 0, "a mouth keeps its own"


def test_a_face_is_the_sum_of_its_expressions():
    whole, face = FIGURE.whole, {"jawOpen": 0.6, "eyeBlinkLeft": 1.0, "mouthSmileLeft": 0.3, "nobody": 1.0}
    for values in ({}, {"head_size": 0.7}):
        shaped, moves, turns = Shaped(FIGURE, SLIDERS), np.zeros_like(whole.points), np.zeros_like(whole.points)
        for piece, span, _ in whole.spans:
            for name in set(face) & set(piece.keys):
                there, way, turn = shaped.moves(piece, name, values)
                moves[span.start + there] += np.float32(face[name]) * way
                turns[span.start + there] += np.float32(face[name]) * turn
        # One after the other, as somebody speaks: the later ones move points the first did not.
        for names in (["jawOpen"], ["eyeBlinkLeft", "nobody"], list(face)):
            there, way, turn = shaped.face({name: face[name] for name in names}, values)
        out = np.zeros((2, *moves.shape), np.float32)
        out[0][there], out[1][there] = way, turn
        assert np.abs(moves).max() > 0.01 and np.abs(out - [moves, turns]).max() < 1e-6, np.abs(out - [moves, turns]).max()
        shaped.moves = None
        assert np.abs(shaped.face({"jawOpen": 1.2}, dict(values))[1] - 2 * shaped.face({"jawOpen": 0.6}, dict(values))[1]).max() < 1e-6, "nothing is worked out twice"


def test_another_piece_in_the_place_of_one():
    figure = Figure.read(GLB)
    whole, stamp, hair = figure.whole, figure.stamp, figure.piece("hair")
    figure.tints["Acc_Hair_Long"] = (2, 1, 1)
    figure.put("hair", [replace(hair, tint=(1, 0, 0, 1))])
    assert all(getattr(figure.whole, word) is getattr(whole, word) for word in ("points", "normals", "surface", "facing", "uv")), "other paint on the same body: nothing to work out"
    assert figure.stamp == stamp + 1 and not figure.tints and figure.whole.spans[5][0].tint == (1, 0, 0, 1) and whole.spans[5][0] is hair
    points = np.array([(0, 0, 1.8), (0.1, 0, 1.8), (0, 0.1, 1.8), (0.1, 0.1, 1.8)], float)
    figure.put("hair", [Piece("flat", "hair", points, np.array([(0, 1, 2), (1, 3, 2)]))])
    assert figure.whole is not whole and len(figure.whole.points) == len(whole.points) - len(hair.points) + 4
    piece = figure.piece("hair")
    assert np.abs(piece.normals - [0, 0, 1]).max() < 1e-6 and np.abs(piece.weights.sum(axis=1) - 1).max() < 1e-6, "what it does not say is worked out"
    assert {figure.bones.names[bone] for bone in piece.bones[piece.weights > 0.2]} == {"Head"}
    figure.put("hair", [])
    assert figure.piece("hair") is None
    figure.back("hair")
    assert figure.piece("hair") is hair and figure.whole is whole, "all as in the file: that is there already"
    try:
        figure.put("top", [hair])
    except ValueError:
        pass
    else:
        raise AssertionError("hair is no shirt")


def test_as_it_was():
    figure = Figure.read(GLB)
    hair, skin, whole = figure.piece("hair"), figure.piece("skin"), figure.whole
    figure.as_it_was(True)
    assert figure.aside is None and figure.whole is whole, "nothing is another"
    red, other = replace(skin, tint=(1, 0, 0, 1)), replace(hair, points=hair.points * 1.1)
    figure.put("skin", [red]), figure.put("hair", [other])
    figure.tints[other.name] = (2, 1, 1)
    now, stamp = figure.whole, figure.stamp
    figure.as_it_was(True), figure.as_it_was(True)
    assert figure.piece("hair") is hair and figure.piece("skin") is skin and not figure.tints and figure.whole is whole and figure.stamp == stamp + 1
    assert any(piece is other for piece in figure.held) and any(piece is hair for piece in figure.held)
    figure.as_it_was(False)
    assert figure.piece("hair") is other and figure.piece("skin") is red and figure.tints == {other.name: (2, 1, 1)} and figure.whole is now
    figure.as_it_was(True)
    figure.put("top", [])
    assert figure.piece("hair") is other and figure.piece("top") is None and figure.aside is None, "who puts something on sees it"


def test_what_does_not_bend_stays_one_thing():
    """The frame of glasses and their lenses slide and turn together, whichever is asked for first, and other lenses in the same frame are looked at anew."""
    from core.toon import shape
    figure = Figure.read(GLB, images=False)
    turn = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ring = lambda far, wide: np.stack([far + wide * np.cos(turn), np.full(20, -0.12), 1.6 + wide * np.sin(turn)], axis=1)
    corners = np.array([(0, one, one + 1) for one in range(1, 19)])
    frame, lens = Piece("Acc_Glasses", "worn", np.concatenate([ring(-0.05, 0.04), ring(0.05, 0.04)]), corners), Piece("Acc_Glasses+Lens", "worn", ring(0.05, 0.03), corners)
    figure.put("worn", [frame, lens])
    bent = shape.Slider("bent", "head", {}, -1, 1, lambda points, marks: 0.3 * points[:, [0]] ** 2 * [[0, 0, 1.0]]) if hasattr(shape, "Slider") else None
    kept = shape.SLIDERS
    shape.SLIDERS = {"bent": bent}
    try:
        for first in (frame, lens):
            shaped = Shaped(figure, {"bent": bent})
            assert shaped.own_rules
            steps = {one.name: shaped.step_of(one, "bent") for one in (first, frame, lens)}
            together = shape.stiff(np.concatenate([frame.points, lens.points]), bent.field(np.concatenate([frame.points, lens.points]), None))
            assert np.abs(np.concatenate([steps["Acc_Glasses"], steps["Acc_Glasses+Lens"]]) - together).max() < 1e-7
        smaller = replace(lens, points=ring(0.05, 0.01))
        figure.put("worn", [frame, smaller])
        assert np.abs(shaped.step_of(frame, "bent") - steps["Acc_Glasses"]).max() > 1e-7, "it goes with what is there now"
    finally:
        shape.SLIDERS = kept


def test_the_skin_under_a_garment_is_not_drawn():
    figure = Figure.read(GLB)
    skin, shirt = figure.piece("skin"), figure.piece("top")
    under = (skin.points[:, 2] > 1.0) & (skin.points[:, 2] < 1.3) & (np.abs(skin.points[:, 0]) < 0.2)
    before = len(figure.whole.triangles)
    figure.put("top", [replace(shirt, hides=under)])
    gone = before - len(figure.whole.triangles) - len(figure.own["top"][1].triangles)
    assert gone == under[skin.triangles].all(axis=1).sum() > 0


def cut_figure():
    """The small person whose skin has gone where the shirt lies, and in by half a centimetre beside its neck, as a finished GLB has it; and that skin as it was before."""
    figure = Figure.read(GLB)
    skin, shirt = figure.own["skin"][0], figure.own["top"][0]
    low, high = shirt.points[:, 2].min() + 0.05, shirt.points[:, 2].max() - 0.02
    under = (skin.points[:, 2] > low) & (skin.points[:, 2] < high) & (np.abs(skin.points[:, 0]) < 0.25)
    order = np.r_[np.flatnonzero(~under), np.flatnonzero(under)]
    now, count = np.argsort(order), int((~under).sum())
    points, triangles = skin.points[order].copy(), now[skin.triangles].astype(np.int32)
    bare = dict(points=points, triangles=triangles, uv=skin.uv[order], bones=skin.bones[order], weights=skin.weights[order])
    beside = (points[:count, 2] >= high) & (points[:count, 2] < high + 0.06)
    worn = points[:count].copy()
    worn[beside] -= 0.005 * skin.normals[order][:count][beside]
    keys = {name: (now[there], moves, turns) for name, (there, moves, turns) in ((name, tuple(key)) for name, key in skin.keys.items())}
    dressed = replace(skin, points=worn, triangles=triangles[(triangles < count).all(axis=1)], uv=bare["uv"][:count], normals=skin.normals[order][:count], bones=bare["bones"][:count],
                      weights=bare["weights"][:count], keys=keys)
    others = [piece for piece in figure.pieces if piece is not skin]
    return Figure("ana", [dressed, *others], figure.bones), bare, beside, count


def test_the_skin_before_the_clothes():
    figure, bare, beside, count = cut_figure()
    before = figure.whole
    assert figure.bare is None and beside.sum() > 0 and count < len(bare["points"])
    marks = figure.marks
    figure.undress(**bare)
    whole, skin = figure.whole, figure.piece("skin")
    assert skin is figure.bare and len(skin.points) == len(bare["points"]) and figure.marks is marks
    assert np.abs(whole.points[:count] - before.points[:count]).max() < 1e-6 and len(whole.triangles) == len(before.triangles), "dressed as before it looks as before"
    assert np.abs(whole.normals[:count][~beside] - before.normals[:count][~beside]).max() < 1e-6
    figure.put("top", [])
    naked = figure.whole
    assert np.abs(naked.points[:len(skin.points)] - bare["points"]).max() < 1e-6 and (naked.numbers[:len(skin.triangles)] == np.arange(len(skin.triangles))).all(), "without the shirt all of it"
    shirt = figure.own["top"][0]
    figure.put("top", [replace(shirt, hides=np.zeros(len(skin.points), bool), tucks=np.tile(np.float32([0, 0.002, 0]), (len(skin.points), 1)))])
    assert np.abs(figure.whole.points[:len(skin.points)] - bare["points"] - [0, 0.002, 0]).max() < 1e-6, "another one takes it in as it says"
    figure.back("top")
    assert np.abs(figure.whole.points[:count] - before.points[:count]).max() < 1e-6


def test_it_lies_beside_the_file():
    import shutil
    other = GLB.with_name("cast-bia.glb")
    shutil.copy(GLB, other)
    beside, skin = other.with_suffix(".bare.npz"), FIGURE.piece("skin")
    doc, binary = toon_glb.read(str(GLB))
    raw = next(mesh.primitive["attributes"]["POSITION"] for mesh in toon_glb.character((doc, binary)).meshes if mesh.part == "skin")
    right = np.uint32(zlib.crc32(toon_glb.accessor(doc, binary, raw).astype(np.float32).tobytes()))

    def bare(**more):
        np.savez(beside, points=skin.points, triangles=skin.triangles, uv=skin.uv, bones=skin.bones, weights=skin.weights, **more)
        with contextlib.redirect_stderr(io.StringIO()) as told:
            found = Figure.read(other, images=False).bare
        assert (found is None) == (beside.name in told.getvalue()), "who starts the program reads why"
        return found

    assert bare() is not None and bare(sum=right, whole=True) is not None and Figure.read(GLB, images=False).bare is None
    assert bare(sum=right + np.uint32(1), whole=True) is None, "of another state of the file: a shirt cut from it would lie wrong"
    assert bare(sum=right, whole=False) is None, "the skin has holes under the clothes"
    beside.unlink(), other.unlink()


def test_a_surface_alone():
    corner = Surface(np.array([(0, 1, 2)]), np.arange(3)).facing(np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], float))
    assert np.abs(corner - [0, 0, 1]).max() < 1e-7
    assert figures.light_of((255, 0, 188))[0] == 1.0 and abs(figures.light_of((188, 188, 188))[1] - 0.5029) < 1e-3
    assert abs(figures.factor((255, 255, 255), (188, 188, 188))[0] - 1 / 0.5029) < 0.01


if __name__ == "__main__":
    editor_small.run(globals())
