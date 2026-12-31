"""The chain of the pilot and the helper its steps work with (`tools/toon_pilot.py`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_pilot.py`.

Four people write a step each on this helper, at the same time and without seeing one another: what it says of itself has to hold.
Everything in metres in the world though the skeleton carries a scale of its own, a change that takes every shape key along, a
seam of the map that is not an edge, bones that keep their heading so the clips go on turning them, and a file that comes out with
the bones, the shape keys and the clips it went in with. On the small character of `toon_small`, whose measures are known."""
import ast
import contextlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import parle_clips  # noqa: E402
import parle_mouth  # noqa: E402
import parle_polish  # noqa: E402
import parle_rig  # noqa: E402
import parle_style  # noqa: E402
import toon_glb  # noqa: E402
import toon_pilot  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-pilot-"))
SOURCE = toon_small.write(FOLDER / "cast-small.glb")
PARTS = {name: dict(points=points, faces=faces, shares=shares, steps=steps) for name, _, points, _, faces, shares, steps in toon_small.parts()}


def opened():
    return toon_pilot.Scene(SOURCE)


def fails(call, *words, kind=Exception):
    try:
        call()
    except kind as said:
        assert all(word in str(said) for word in words), said
        return
    raise AssertionError(f"went by without a word: {words}")


def test_the_parts_are_found():
    scene = opened()
    assert (scene.name, scene.sex, scene.old, scene.kind, scene.fps) == ("small", "male", False, "male", 24), (scene.name, scene.sex, scene.old, scene.kind, scene.fps)
    assert [obj.name for obj in (scene.body, scene.eyes, scene.brows, scene.teeth, scene.tongue)] == ["Body", "Human.low-poly", "Human.eyebrow005", "Human.teeth_base", "Human.tongue01"]
    assert [[obj.name for obj in part] for part in (scene.hair, scene.garments, scene.worn)] == [["Acc_Hair_Long"], ["Outfit_Top", "Outfit_Top.001", "Footwear"], ["Acc_Glasses"]]
    assert scene.clip_names == ["Idle", "Walk"] and [action.name for action in scene.actions()] == ["Idle", "Walk"]
    assert scene.body["parle_kind"] == "male" and toon_pilot.Scene(SOURCE, "female", True).kind == "female-old"
    other = FOLDER / "cast-lucia.glb"
    other.write_bytes(Path(SOURCE).read_bytes())
    assert toon_pilot.Scene(other).sex == "female", "Lúcia is a woman without being told"
    doc, binary = toon_small.character()
    next(node for node in doc["nodes"] if node["name"] == "Human.teeth_base")["name"] = "Something"
    fails(lambda: toon_pilot.Scene(toon_small.write(FOLDER / "cast-none.glb", (doc, binary))), "no teeth", kind=ValueError)


def test_who_is_a_woman_and_who_is_old():
    assert [toon_pilot.sex_of(name) for name in ("lucia", "carlos", "carioca-m12", "carioca-h05", "marcelo", "mariana")] == ["female", "male", "female", "male", "male", "female"]
    assert "seu-manoel" in toon_pilot.OLD and "ivone" not in toon_pilot.OLD


def test_the_mouth_is_found_in_a_finished_file_too():
    """The teeth change their name when a character is written ("Base_Teeth"). Not found, the inside of the mouth was taken for hair
    painted on the skin, and a woman went through the chain a second time with a big dark moustache (2026-12-22)."""
    scene, given, real = opened(), [], parle_mouth.mouth_piece
    parle_mouth.mouth_piece = lambda body, uv, teeth, triangles: given.append(len(teeth)) or np.ones(len(body), bool)
    try:
        for name in ("Human.teeth_base", "Base_Teeth"):
            scene.teeth.name = name
            assert scene.lining().all() and given.pop() == len(scene.teeth.data.vertices), name
    finally:
        parle_mouth.mouth_piece = real


def test_places_are_metres_in_the_world():
    scene = opened()
    assert abs(scene.rig.matrix_world.to_scale()[0] - toon_small.SCALE) < 1e-6, "the test needs a skeleton with a scale of its own"
    for obj in scene.meshes:
        assert np.allclose(scene.points(obj), PARTS[obj.name]["points"], atol=1e-6), obj.name
    for bone, place in scene.joints().items():
        assert np.allclose(place, toon_small.BONES[bone][1], atol=1e-6), bone
    at, balls = scene.marks(), scene.balls()
    assert np.allclose(balls[0][0], toon_small.EYE * (-1, 1, 1), atol=1e-5) and np.allclose(balls[1][0], toon_small.EYE, atol=1e-5), "the character's right eye, at -x, is the first"
    assert abs(at.radius - toon_small.EYE_RADIUS) < 1e-5 and abs(at.unit - 0.06) < 1e-5 and at.right[0] < 0 < at.left[0]
    assert abs(at.crown[2] - toon_small.CROWN) < 1e-5 and abs(at.floor) < 1e-5 and abs(at.stature - toon_small.CROWN) < 1e-5 and abs(at.chin[2] - toon_small.CHIN) < 1e-3
    tip, world = scene.face()
    assert np.allclose(tip, at.nose) and np.allclose(world[0][0], balls[0][0])
    inside, own = scene.face(local=True)
    # What the fork's paint reads: the points of the mesh as they are written in it.
    assert np.abs(np.array([vertex.co[:] for vertex in scene.body.data.vertices]) - inside).max(axis=1).min() < 1e-6, "the tip in the body's own axes is one of its points"
    assert abs(own[1][1] - toon_small.EYE_RADIUS / toon_small.SCALE) < 1e-5, "and the radius in its own measure"


def test_a_change_takes_every_shape_key_along():
    scene = opened()
    body = scene.body
    assert scene.keys(body) == list(toon_small.KEYS) and scene.keys(scene.garments[0]) == []
    blink, jaw = PARTS["Body"]["steps"]["eyeBlinkLeft"], PARTS["Body"]["steps"]["jawOpen"]
    assert np.allclose(scene.shape(body, "eyeBlinkLeft"), blink, atol=1e-6) and np.allclose(scene.points(body, "jawOpen") - scene.points(body), jaw, atol=1e-6)
    rest = scene.points(body)
    step = np.zeros_like(rest)
    step[:, 2] = 0.01
    scene.move(body, step)
    assert np.allclose(scene.points(body), rest + step, atol=1e-6) and np.allclose(scene.shape(body, "eyeBlinkLeft"), blink, atol=1e-6), "the blink goes as far as before"
    scene.move(body, step, only=lambda key: not key.startswith("eyeBlink"))
    assert np.allclose(scene.points(body, "eyeBlinkLeft"), rest + step + blink, atol=1e-6), "a key left out stays where it is in space"
    assert np.allclose(scene.shape(body, "jawOpen"), jaw, atol=1e-6)
    scene.reshape(body, "jawOpen", 2 * jaw)
    assert np.allclose(scene.shape(body, "jawOpen"), 2 * jaw, atol=1e-6) and np.allclose(scene.points(body), rest + 2 * step, atol=1e-6) and np.allclose(scene.shape(body, "viseme_aa"), PARTS["Body"]["steps"]["viseme_aa"], atol=1e-6)
    scene.move(scene.garments[0], np.full((len(PARTS["Outfit_Top"]["points"]), 3), 0.02))
    assert np.allclose(scene.points(scene.garments[0]), PARTS["Outfit_Top"]["points"] + 0.02, atol=1e-6), "a mesh with no shape keys moves too"


def test_a_rule_of_space_bends_the_keys_with_it():
    scene = opened()
    taller = lambda points: points * (1, 1, 1.5)
    scene.warp(taller, [scene.body])
    assert np.allclose(scene.points(scene.body), PARTS["Body"]["points"] * (1, 1, 1.5), atol=1e-6)
    assert np.allclose(scene.shape(scene.body, "eyeBlinkLeft"), PARTS["Body"]["steps"]["eyeBlinkLeft"] * 1.5, atol=1e-6), "on a face half as tall again the lid has as much further to go"
    assert np.allclose(scene.shape(scene.body, "jawOpen"), PARTS["Body"]["steps"]["jawOpen"], atol=1e-6), "the mouth opens as far as it did"
    assert np.allclose(scene.points(scene.eyes), PARTS["Human.low-poly"]["points"], atol=1e-6), "only the meshes that were asked for"
    scene.warp(lambda points: points + (0, 0, 0.1))
    assert np.allclose(scene.points(scene.eyes)[:, 2], PARTS["Human.low-poly"]["points"][:, 2] + 0.1, atol=1e-6), "every mesh when none is named"


def test_a_rule_is_asked_once_for_what_rests():
    """The rule of a face by measures is slow, and a body has 73 shape keys: it is asked for the points a key moves, and what comes out is the same."""
    scene, asked, bent = opened(), [], lambda points: points + 0.1 * np.sin(3 * points[:, [2, 0, 1]])
    many, moved = len(scene.points(scene.body)), {key: (scene.shape(scene.body, key) != 0).any(axis=1).sum() for key in scene.keys(scene.body)}
    scene.warp(lambda points: asked.append(len(points)) or bent(points), [scene.body], kept=lambda name: False)
    assert asked == [many] + [some for some in moved.values() if some] and max(moved.values()) < many
    every = lambda body: {"rest": toon_pilot.parle_polish.read(body.data.vertices), **{block.name: toon_pilot.parle_polish.read(block) for block in body.data.shape_keys.key_blocks}}
    once, whole = every(scene.body), opened()
    toon_pilot.parle_polish.warp(whole.body, bent)
    for name, places in every(whole.body).items():
        assert np.array_equal(once[name], places), name


def test_who_a_point_follows():
    scene = opened()
    share = scene.share(scene.body, "Head")
    assert np.allclose(share, PARTS["Body"]["shares"]["Head"], atol=1e-5)
    arm = sum(PARTS["Body"]["shares"][bone] for bone in ("LeftArm", "LeftForeArm", "LeftHand"))
    assert np.allclose(scene.share(scene.body, "LeftArm"), arm, atol=1e-5), "with all that hangs from it"
    assert np.allclose(scene.share(scene.body, "LeftArm", children=False), PARTS["Body"]["shares"]["LeftArm"], atol=1e-5)
    lining = scene.lining()
    assert lining.dtype == bool and lining.shape == share.shape


def test_a_seam_of_the_map_is_not_an_edge():
    scene = opened()
    body, points = scene.body, PARTS["Body"]["points"]
    place = scene.places(body)
    back = np.flatnonzero((np.abs(points[:, 0]) < 1e-9) & (points[:, 1] > 0.09) & (np.abs(points[:, 2] - 1.59) < 0.03) & (share_of("Head") == 1))
    assert len(back) == 2 * len(np.unique(place[back])) and len(back) >= 4, "the seam runs down the back of the head: two points at each place"
    border = scene.border(body)
    assert not border[back].any(), "the seam is no border"
    ends = (np.abs(points[:, 0]) > 0.699) | (np.abs(points[:, 2] - 0.06) < 1e-6)
    assert border[ends].all(), "the end of an arm and of a leg is one"
    edges = scene.edges(body)
    assert len(np.unique(edges, axis=0)) == len(edges) and (edges[:, 0] < edges[:, 1]).all()
    # A bump on the seam, evened out: both copies of a point stay together, or the skin would open there.
    bump = points + np.where((np.linalg.norm(points - points[back[0]], axis=1) < 0.03)[:, None], (0, 0.01, 0), 0)
    out = scene.smoothed(body, bump, np.ones(len(points)), rounds=20, keep_volume=False)
    assert np.abs(out[back, 1] - bump[back, 1]).max() > 0.002, "nothing was evened out"
    for number in np.unique(place[back]):
        pair = np.flatnonzero(place == number)
        assert np.ptp(out[pair], axis=0).max() < 1e-12, "the skin opens at the seam"
    assert np.allclose(out[border], bump[border]), "a border that moves comes out of what covers it"
    still = np.zeros(len(points))
    assert np.allclose(scene.smoothed(body, bump, still), bump, atol=1e-9), "a weight of nothing leaves the shape alone"
    calls = []
    scene.smoothed(body, points, still, 3, rule=lambda *given: calls.append(given) or given[0])
    assert len(calls) == 1 and calls[0][3] == 3 and len(calls[0][0]) == place.max() + 1, "another rule is given one point per place"


def share_of(bone):
    return PARTS["Body"]["shares"][bone]


def test_normals_triangles_and_rays():
    scene = opened()
    normals = scene.normals(scene.eyes)
    points = scene.points(scene.eyes)
    left = points[:, 0] > 0
    out = (points - np.where(left[:, None], toon_small.EYE, toon_small.EYE * (-1, 1, 1))) / toon_small.EYE_RADIUS
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5) and ((normals * out).sum(axis=1) > 0.97).all(), "the normals of a ball point away from its middle"
    faces, loops = scene.triangles(scene.body)
    assert sorted(map(tuple, np.sort(faces, axis=1).tolist())) == sorted(map(tuple, np.sort(PARTS["Body"]["faces"], axis=1).tolist())) and loops.shape == faces.shape
    hit, normal, _, far = scene.tree(scene.body).ray_cast((0, -1, toon_small.NOSE), (0, 1, 0))
    assert hit is not None and abs(hit[1] - scene.marks().nose[1]) < 1e-3 and normal[1] < 0, f"a ray from the front meets the tip of the nose: {hit}"
    both = scene.tree(scene.body, scene.hair[0]).ray_cast((0, 0, 3), (0, 0, -1))[0]
    assert abs(both[2] - toon_small.CROWN - toon_small.HAIR_ABOVE_M) < 1e-3, "a tree of two meshes: the hair is met before the skull"


def test_both_sides_of_a_brim_are_lit_from_the_front():
    """A sheet whose two sides share the points of its rim, as the brim of a cap."""
    scene = opened()
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 4), np.linspace(-0.25, -0.15, 4))
    points = np.stack([x.ravel(), y.ravel(), 1.75 - 3 * x.ravel() ** 2], axis=1)
    under = np.arange(16)
    under[[5, 6, 9, 10]] = 16, 17, 18, 19
    squares = [(row * 4 + k, row * 4 + k + 1, row * 4 + k + 5, row * 4 + k + 4) for row in range(3) for k in range(3)]
    faces = squares + [tuple(int(under[number]) for number in reversed(square)) for square in squares]
    points = np.concatenate([points, points[[5, 6, 9, 10]]])
    brim = scene.add_mesh("Acc_Brim", points, faces, [(0.5, 0.5) for face in faces for _ in face], scene.material("Aba"))
    scene.sided_normals(brim)
    normals = np.array([item.vector[:] for item in brim.data.corner_normals]).reshape(-1, 4, 3)
    own = np.array([polygon.normal[:] for polygon in brim.data.polygons])
    assert (np.einsum("fck,fk->fc", normals, own) > 0.9).all(), np.einsum("fck,fk->fc", normals, own).min()


def test_a_joint_moves_and_what_hangs_from_it():
    scene = opened()
    before = scene.joints()
    heading = {bone.name: np.array(bone.matrix_local)[:3, :3] for bone in scene.rig.data.bones}
    scene.move_joints({"LeftArm": before["LeftArm"] - (0.03, 0, 0), "Head": before["Head"] + (0, 0, 0.02), "HeadTop_End": before["HeadTop_End"] + (0, 0, 0.05)})
    after = scene.joints()
    for bone in before:
        step = (-0.03, 0, 0) if bone in ("LeftArm", "LeftForeArm", "LeftHand") else (0, 0, 0.02) if bone == "Head" else (0, 0, 0.05) if bone == "HeadTop_End" else (0, 0, 0)
        assert np.allclose(after[bone] - before[bone], step, atol=1e-5), (bone, after[bone] - before[bone])
    for bone in scene.rig.data.bones:
        assert np.allclose(np.array(bone.matrix_local)[:3, :3], heading[bone.name], atol=1e-4), f"{bone.name} rests turned another way: every clip would turn it from there"


def test_clips():
    scene = opened()
    idle, walk = scene.actions()
    table = scene.curves(idle)
    assert {("Hips", "location"), ("LeftArm", "rotation_quaternion"), ("Head", "rotation_quaternion")} == set(table), set(table)
    far = lambda action: max(np.ptp([key.co[1] for key in curve.keyframe_points]) for curve in scene.curves(action)["Hips", "location"].values())
    was, turns = (far(idle), far(walk)), [[key.co[1] for key in curve.keyframe_points] for curve in table["LeftArm", "rotation_quaternion"].values()]
    scene.scale_slide("Hips", 0.5)
    assert np.allclose((far(idle), far(walk)), np.array(was) / 2, rtol=1e-4), "half the slide, in every clip"
    assert turns == [[key.co[1] for key in curve.keyframe_points] for curve in scene.curves(idle)["LeftArm", "rotation_quaternion"].values()], "no other curve changed"
    scene.scale_slide("Neck", 0.5)
    clips = scene.clips()
    assert list(clips) == ["Idle", "Walk"]
    head = next(channel for channel in clips["Idle"] if channel[:2] == ("Head", "rotation"))
    assert head[4] == "STEP" and np.allclose(head[2], (0, 0.5, 1)), "a turn in steps stays one"
    hips = next(channel for channel in clips["Walk"] if channel[:2] == ("Hips", "translation"))
    assert hips[4] == "LINEAR" and len(hips[2]) == 13 and abs(np.ptp(hips[3][:, 2]) - 0.03) < 0.002, "half of 60 mm to and fro, along the file's own axis"


def test_the_arms_hang_beside_what_is_worn():
    """Who only stands holds the arms out of a wide shirt, both alike and no farther than need be; under a narrow one they stay as the clip has them, and no movement is changed."""
    def hanging(half):
        scene = opened()
        idle, walk = scene.actions()
        idle.name, scene.clip_names = "idle", ["idle", "Walk"]
        rig = scene.rig
        rig.animation_data.action = idle
        for side, sign in (("Left", 1), ("Right", -1)):
            bone = rig.pose.bones[side + "Arm"]
            lie = (rig.matrix_world @ bone.bone.matrix_local).to_quaternion()
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = lie.inverted() @ Quaternion((0, 1, 0), sign * np.radians(84)) @ lie
            for frame in (0, 24):
                bone.keyframe_insert("rotation_quaternion", frame=frame)
        rig.animation_data.action = None
        for top in [obj for obj in scene.garments if obj.name.startswith("Outfit_Top")]:
            scene.move(top, scene.points(top) * (half / 0.15 - 1, 0, 0))
        turns = lambda action, side: [[key.co[1] for key in curve.keyframe_points] for name, curves in scene.curves(action).items() if name == (side + "Arm", "rotation_quaternion") for curve in curves.values()]
        before = turns(idle, "Left"), scene.clips()["Walk"]
        wide = scene.arms_beside()
        after = turns(idle, "Left"), scene.clips()["Walk"]
        assert all(np.allclose(one[3], two[3]) for one, two in zip(before[1], after[1])), "a movement is not touched"
        left = scene.arms_in([idle], parle_clips.arm_parts(rig, False)[0])
        scene.rest()
        return wide, left, np.allclose(before[0], after[0])

    wide, left, same = hanging(0.13)
    assert wide == 0 and same, (wide, "they hang free")
    wide, left, same = hanging(0.175)
    assert 0.02 < wide < 0.2 and left < 0.004 and not same, (wide, left)
    assert abs(hanging(0.40)[0] - parle_rig.ARM_OPENING_MOST) < 1e-6, "nobody spreads their wings"


def test_a_curve_that_bends_is_read_at_every_frame():
    scene = opened()
    curve = next(iter(scene.curves(scene.actions()[1])["Hips", "location"].values()))
    while len(curve.keyframe_points) > 2:
        curve.keyframe_points.remove(curve.keyframe_points[1])
    for key in curve.keyframe_points:
        key.interpolation = "BEZIER"
    curve.update()
    frames, values, way = toon_pilot.curve_values({0: curve}, 3, 0.0)
    assert way == "LINEAR" and len(frames) == 13 and np.allclose(values[:, 1:], 0) and np.allclose(values[:, 0], [curve.evaluate(frame) for frame in frames], atol=1e-6)


def test_the_maps():
    scene = opened()
    body, hair = scene.body, scene.hair[0]
    assert scene.shader(body).type == "BSDF_PRINCIPLED" and abs(scene.shader(body).inputs["Roughness"].default_value - toon_small.ROUGH) < 1e-6
    old = scene.image(body)
    assert tuple(old.size) == (64, 64) and scene.image(hair) is None and scene.image(body, "Normal") is None
    pixels = scene.read_map(body)
    assert pixels.shape == (64, 64, 4) and np.allclose(pixels[40, 10, :3], np.array(toon_small.SKIN) / 255, atol=2 / 255), "the file's own values, and not the light they stand for"
    assert pixels[5, 60, 0] < 0.1, "rows from the bottom: the dark corner is the last one of the file"
    # Another material that shows the same map keeps it.
    twin = body.data.materials[0].copy()
    pixels[:, :, 1] = 0.25
    new = scene.write_map(body, pixels[:, :, :3])
    assert scene.image(body) == new and abs(scene.read_map(body)[40, 10, 1] - 0.25) < 0.01 and not scene.shader(body).inputs["Alpha"].links
    assert next(node for node in twin.node_tree.nodes if node.type == "TEX_IMAGE").image == old, "the other material lost its map"
    made = scene.write_map(hair, np.full((16, 16, 3), 0.5, np.float32), name="fios")
    assert scene.image(hair) == made and made.name == "fios" and made.colorspace_settings.name == "sRGB", "a mesh with no map gets one"
    bump = scene.write_map(hair, np.full((16, 16, 3), (0.5, 0.5, 1), np.float32), "Normal")
    assert scene.image(hair, "Normal") == bump and scene.image(hair) == made and bump.colorspace_settings.name == "Non-Color"
    assert scene.shader(hair).inputs["Normal"].links[0].from_node.type == "NORMAL_MAP"
    cards = np.ones((16, 16, 4), np.float32)
    cards[:, :8, 3] = 0
    scene.write_map(hair, cards)
    assert scene.shader(hair).inputs["Alpha"].links[0].from_node.type == "MATH" and np.allclose(scene.read_map(hair)[3, :, 3], cards[3, :, 3]), "a map one sees through has to say so to the shader"
    links = len(hair.material_slots[0].material.node_tree.links)
    scene.write_map(hair, cards)
    assert len(hair.material_slots[0].material.node_tree.links) == links, "said once"
    head = scene.canvas(body, share_of("Head"), 128)
    assert head.shape == (128, 128) and np.isnan(head[4:28, 100:124]).all() and np.isnan(head[36:60, 36:60]).all(), "nothing of the body lies in the empty cells"
    # The head is the first cell of the map (its rows from the top in the file, from the bottom in Blender), the trunk the first of the second row.
    assert np.nanmin(head[100:124, 4:28]) > 0.99, "the head follows the head"
    trunk = head[64:96, 16]
    trunk = trunk[np.isfinite(trunk)]
    assert trunk[0] < 0.01 and trunk[-1] > 0.7, f"the trunk follows it at the neck, the last of its rows from the bottom, and not at the hips: {trunk}"


def test_edges_are_kept_between_the_steps():
    """They were sorted anew for every step that evens something out. A step that moves points leaves them; one that cuts, or whose points are no longer one, does not."""
    scene, made, real = opened(), [], (toon_glb.joined_edges, toon_glb.open_places)
    toon_glb.joined_edges = lambda *words: made.append("edges") or real[0](*words)
    toon_glb.open_places = lambda *words: made.append("border") or real[1](*words)
    try:
        edges, border = scene.edges(scene.body), scene.border(scene.body)
        known = edges.copy(), border.copy()
        edges[:], border[:] = 0, False
        scene.move(scene.body, np.full((len(scene.body.data.vertices), 3), 0.01))
        assert np.array_equal(scene.edges(scene.body), known[0]) and np.array_equal(scene.border(scene.body), known[1]) and made == ["edges", "border"], "what one does with them is their own affair"
        scene.edges(scene.eyes)
        assert made == ["edges", "border", "edges"], "of another mesh there are others"
        scene._places.pop(scene.body.name)
        assert np.array_equal(scene.edges(scene.body), known[0]) and made[3:] == ["edges"]
        cut = bmesh.new()
        cut.from_mesh(scene.body.data)
        cut.faces.ensure_lookup_table()
        bmesh.ops.delete(cut, geom=[cut.faces[0]], context="FACES_ONLY")
        cut.to_mesh(scene.body.data)
        cut.free()
        assert scene.border(scene.body).sum() > known[1].sum() and made[4:] == ["border"], "a hole has a border"
    finally:
        toon_glb.joined_edges, toon_glb.open_places = real


def test_a_mesh_that_comes_and_one_that_goes():
    scene = opened()
    points, uv, faces = toon_small.ball((0, 0, 1.6), (0.1, 0.12, 0.13), 12, 6, 0, last=1.4)
    paint = scene.material("Cabelo novo", (0.05, 0.03, 0.02), 0.55)
    hair = scene.add_mesh("Acc_Hair_New", points, faces, uv, paint)
    assert hair in scene.hair and hair in scene.meshes and hair.find_armature() is scene.rig and np.allclose(scene.points(hair), points, atol=1e-6)
    assert np.allclose(scene.share(hair, "Head", children=False), 1) and scene.triangles(hair)[0].shape == faces.shape
    shine = lambda some: next(node for node in some.node_tree.nodes if node.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value
    assert shine(paint) == 0 and abs(shine(scene.material("Sola", shine=0.2)) - 0.2) < 1e-6, "no grey veil over a colour but where some is asked for"
    corner = np.empty(2 * len(hair.data.loops))
    hair.data.uv_layers.active.data.foreach_get("uv", corner)
    assert np.allclose(corner.reshape(-1, 2), uv[faces.ravel()], atol=1e-6), "one place on the map for each point"
    half = np.linspace(0, 1, len(points))
    ribbon = scene.add_mesh("Acc_Ribbon", points, faces, uv[faces.ravel()], paint, weights={"Head": half, "Neck": 1 - half})
    assert ribbon in scene.worn and np.allclose(scene.share(ribbon, "Head", children=False), half, atol=1e-3)
    ribbon.data.uv_layers.active.data.foreach_get("uv", corner)
    assert np.allclose(corner.reshape(-1, 2), uv[faces.ravel()], atol=1e-6), "or one for each corner"
    old = scene.hair[0]
    scene.remove(old)
    assert [obj.name for obj in scene.hair] == ["Acc_Hair_New"] and "Acc_Hair_Long" not in bpy.data.objects and len(scene.meshes) == len(PARTS) + 1


def test_what_is_read_in_one_go_is_what_stands_there():
    """Faces, edges, the map and the weights against the same read one by one: faces of three, four and five corners, points without a face, corners of one point
    at several places of the map, points in no group."""
    dice, mesh = np.random.default_rng(5), bpy.data.meshes.new("some")
    mesh.from_pydata(dice.normal(size=(9, 3)).tolist(), [(7, 8)], [(0, 1, 2), (2, 1, 3, 4), (4, 3, 5, 6, 0)])
    places = mesh.uv_layers.new(name="UVMap").data
    places.foreach_set("uv", dice.uniform(size=2 * len(mesh.loops)))
    assert parle_polish.faces_of(mesh) == [tuple(polygon.vertices) for polygon in mesh.polygons]
    assert np.array_equal(parle_polish.edges_of(mesh), [edge.vertices[:] for edge in mesh.edges]) and len(mesh.edges) == 11
    on_map = np.zeros((9, 2))
    for loop in mesh.loops:
        on_map[loop.vertex_index] = places[loop.index].uv[0], 1 - places[loop.index].uv[1]
    assert np.array_equal(parle_polish.map_of(mesh), on_map) and not on_map[7:].any() and on_map[:7].all()
    obj = bpy.data.objects.new("some", mesh)
    for name in ("Head", "Neck", "LeftArm", "LeftHand"):
        group = obj.vertex_groups.new(name=name)
        for index in range(1, 8):
            if dice.uniform() < 0.7:
                group.add([index], dice.uniform(), "REPLACE")
    for names in ({"Head"}, {"Neck", "LeftHand", "nobody"}, {"nobody"}, {"Head", "Neck", "LeftArm", "LeftHand"}):
        numbers = {group.index for group in obj.vertex_groups if group.name in names}
        share = [min(sum(item.weight for item in vertex.groups if item.group in numbers), 1) for vertex in mesh.vertices]
        assert np.array_equal(parle_polish.group_share(obj, names), share) and share[0] == share[8] == 0, names
    assert parle_polish.arm_share(obj, "Left").max() > 0 and not parle_polish.arm_share(obj, "Right").any()


def test_the_weights_of_a_mesh_that_comes():
    """A point has in each group what it was given, to four places; less than a ten-thousandth is no share, but where that rounds to a share somebody has."""
    scene, dice = opened(), np.random.default_rng(6)
    points, faces = dice.normal(size=(400, 3)), [(at, at + 1, at + 2) for at in range(398)]
    shares = {"Head": np.round(dice.uniform(size=400), 2) * (dice.uniform(size=400) < 0.8), "Neck": dice.uniform(size=400) ** 9}
    shares["Neck"][:3] = 0.0001049, 0.00006, 0.00004
    obj = scene.add_mesh("Outfit_Belt", points, faces, weights=shares)
    assert [group.name for group in obj.vertex_groups] == ["Head", "Neck"] and all(polygon.use_smooth for polygon in obj.data.polygons)
    for number, share in enumerate(shares.values()):
        there = [{item.group: item.weight for item in vertex.groups}.get(number, 0.0) for vertex in obj.data.vertices]
        asked = np.where(np.isin(np.round(share, 4), np.round(share[share > 1e-4], 4)), np.round(share, 4), 0)
        assert np.array_equal(there, asked.astype(np.float32).astype(float)), number
    assert there[0] == there[1] > 0 == there[2]


def test_the_nearest_skin_by_a_tree():
    """The follower that looks its points up in a tree moves everything as the one that measures to all of them, but for the last bit."""
    dice = np.random.default_rng(7)
    skin, points = dice.uniform(-0.2, 0.2, (4000, 3)), dice.uniform(-0.2, 0.2, (700, 3))
    moved = skin + 0.01 * np.sin(20 * skin[:, ::-1]) * (np.linalg.norm(skin, axis=1) < 0.12)[:, None]
    plain, by_tree = (parle_style.follow_field(skin, moved, tree)(points) for tree in (False, True))
    assert np.abs(plain - points).max() > 1e-3 and np.abs(by_tree - plain).max() < 1e-8, np.abs(by_tree - plain).max()
    assert np.array_equal(parle_style.follow_field(skin, skin, tree=True)(points), points)


def test_an_empty_chain_gives_the_character_back():
    result = FOLDER / "empty" / "cast-small.glb"
    toon_pilot.main([SOURCE, str(result), "--steps", "none", "--exact"])
    wrong, said = toon_glb.check(SOURCE, result, exact=True)
    assert not wrong, wrong
    doc, binary = toon_glb.read(result)
    assert abs(next(node for node in doc["nodes"] if node["name"] == "Armature")["scale"][0] - toon_small.SCALE) < 1e-6
    assert (result.with_suffix(".json")).exists()


def test_a_changed_character_is_written_whole():
    scene = opened()
    joints = scene.joints()
    step = np.array([-0.02, 0, 0])
    for obj in scene.meshes:
        scene.move(obj, scene.share(obj, "LeftArm")[:, None] * step)
    scene.move_joints({"LeftArm": joints["LeftArm"] + step})
    scene.scale_slide("Hips", 0.5)
    points, uv, faces = toon_small.ball((0, 0, 1.6), (0.1, 0.12, 0.13), 12, 6, 0, last=1.4)
    cards = np.full((16, 16, 4), 0.3, np.float32)
    cards[:, 8:, 3] = 1
    scene.write_map(scene.add_mesh("Acc_Hair_New", points, faces, uv, scene.material("Cabelo novo")), cards)
    scene.write_map(scene.add_mesh("Acc_Lashes", points * (1, 1, 0.99), faces, uv, scene.material("Cilios")), cards, seen_through="BLEND")
    scene.remove(scene.hair[0])
    scene.move(scene.garments[0], np.full((len(scene.points(scene.garments[0])), 3), (0, 0, 0.001)))
    assert scene.changed(scene.body) and scene.changed(scene.garments[0]) and not scene.changed(scene.eyes)
    scene.finish()
    assert [obj.name for obj in scene.garments] == ["Outfit_Top", "Footwear"], "the two pieces of the top are one object"
    path = FOLDER / "changed" / "cast-small.glb"
    scene.save(path)
    wrong, said = toon_glb.check(SOURCE, path)
    assert not wrong, wrong
    assert any("Acc_Hair_Long: 384 -> gone" in line or "Acc_Hair_Long" in line and "gone" in line for line in said) and any("Acc_Hair_New" in line for line in said), said
    body = toon_glb.character(path)
    assert np.allclose(body.joints["LeftHand"], joints["LeftHand"] + step, atol=1e-5) and np.allclose(body.joints["RightHand"], joints["RightHand"], atol=1e-5)
    hair = next(mesh for mesh in body.meshes if mesh.name == "Acc_Hair_New")
    assert hair.part == "hair" and abs(hair.points[:, 2].max() - 1.73) < 1e-5 and "baseColorTexture" in hair.material["pbrMetallicRoughness"]
    skin = next(mesh for mesh in body.meshes if mesh.name == "Body")
    assert abs(skin.points[:, 0].max() - 0.68) < 1e-5, "the skin of the arm went with its bone"
    doc, binary = toon_glb.read(path)
    modes = {material["name"]: material.get("alphaMode", "OPAQUE") for material in doc["materials"]}
    assert (modes["Cabelo novo"], modes["Cilios"], modes["Human.body"]) == ("MASK", "BLEND", "OPAQUE"), modes
    kinds = {mesh.name: doc["images"][doc["textures"][mesh.material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]["mimeType"] for mesh in body.meshes if mesh.name in ("Body", "Acc_Hair_New", "Acc_Lashes")}
    assert kinds == {"Body": "image/jpeg", "Acc_Hair_New": "image/png", "Acc_Lashes": "image/png"}, kinds
    assert toon_glb.seams(body, skin).max() < 1, "the light draws no line where the map of the skin has a seam"
    slide = toon_glb.clip_table(doc, binary, doc["animations"][0])["Hips", "translation"][1]
    assert abs(np.ptp(slide[:, 1]) - 0.02) < 1e-3, f"half the slide of the idle: {np.ptp(slide, axis=0)}"


def test_a_long_step_is_done_once():
    """The step of the body takes two minutes: a chain that begins with it opens the scene as it was left the last time, and goes on as if it had just run."""
    source, tools, runs = FOLDER / "cast" / "cast-small.glb", FOLDER / "tools", []
    for folder in (source.parent, tools):
        folder.mkdir()
    source.write_bytes(Path(SOURCE).read_bytes())
    (tools / "toon_body.py").write_text("def apply(scene):\n    import parle_way\n", encoding="utf-8")
    (tools / "parle_way.py").write_text("HOW = 1\n", encoding="utf-8")

    def apply(scene):
        runs.append(scene.name)
        scene.move(scene.body, scene.share(scene.body, "LeftArm")[:, None] * (-0.02, 0, 0))
        scene.scale_slide("Hips", 0.5)

    real = toon_pilot.step_module, toon_pilot.written_so, toon_pilot.toon_run.CAST, toon_pilot.toon_run.OUT
    loaded = sys.modules.pop("toon_body", None)
    toon_pilot.step_module = lambda name: types.SimpleNamespace(apply=apply if name == "body" else lambda scene: None)
    toon_pilot.written_so = lambda step, kind: real[1](step, kind, tools)
    toon_pilot.toon_run.CAST, toon_pilot.toon_run.OUT = source.parent, FOLDER
    kept = lambda: sorted((FOLDER / "cache").glob("*-body-*.blend"))
    try:
        files = []
        for number in range(3):
            result = FOLDER / f"long-{number}" / "cast-small.glb"
            toon_pilot.main([str(source), str(result), "--steps", "body,skin"])
            files.append(result.read_bytes())
            assert runs == ["small"] and len(kept()) == 1, (number, runs, kept())
        assert files[0] == files[1] == files[2] != Path(SOURCE).read_bytes(), "the same file, to the byte"
        scene = toon_pilot.Scene(source, begun=["body"])
        assert scene.begun == "body" and scene.changed(scene.body) and not scene.changed(scene.eyes), "and what moved is known: its normals are worked out again at the end"
        assert not toon_pilot.Scene(source).begun and not toon_pilot.Scene(SOURCE, begun=["body"]).begun, "only for a chain that begins with it, and for the finished cast"
        assert not toon_pilot.Scene(source, old=True, begun=["body"]).begun, "not for somebody else's age"
        for number in (2, 3, 4):
            (tools / "parle_way.py").write_text(f"HOW = {number}\n", encoding="utf-8")
            toon_pilot.main([str(source), str(result), "--steps", "body", "--no-export"])
            assert len(runs) == number and len(kept()) == 2, ("done again when a module it reaches is written another way, and the old ones go", number, runs, kept())
        toon_pilot.main([str(source), str(result), "--steps", "skin", "--no-export"])
        assert len(runs) == 4
        # The pilot lies beside its steps, as everywhere but in this folder of two.
        (tools / "toon_pilot.py").write_text("STEPS = ()\n", encoding="utf-8")
        # What is no other way to make a body is no other name for it: a comment in a module, and all that is written in the pilot itself until it says so (LAID).
        word, itself = toon_pilot.written_so("body", "male"), toon_pilot.__file__
        (tools / "parle_way.py").write_text("# As far as this.\nHOW = 4\n    # And no farther.\n", encoding="utf-8")
        assert toon_pilot.written_so("body", "male") == word
        other = FOLDER / "other" / "toon_pilot.py"
        other.parent.mkdir()
        other.write_text(Path(itself).read_text(encoding="utf-8") + "\n\ndef more():\n    return 1\n", encoding="utf-8")
        toon_pilot.__file__ = str(other)
        listed, sys.modules["toon_pilot"] = sys.modules.get("toon_pilot"), types.SimpleNamespace(__file__=str(other))
        try:
            assert toon_pilot.written_so("body", "male") == word
        finally:
            toon_pilot.__file__, sys.modules["toon_pilot"] = itself, listed
        toon_pilot.LAID += 1
        assert toon_pilot.written_so("body", "male") != word
        toon_pilot.LAID -= 1
        # Somebody tries the step out with a draft in its place: that must not be kept under the name of the step as it stands in the folder.
        draft, before = FOLDER / "draft.py", toon_pilot.written_so("body", "male")
        draft.write_text("def apply(scene):\n    return\n", encoding="utf-8")
        sys.modules["toon_body"] = types.SimpleNamespace(__file__=str(draft))
        assert toon_pilot.written_so("body", "male") != before
        del sys.modules["toon_body"]
        assert toon_pilot.written_so("body", "male") == before != toon_pilot.written_so("body", "female")
        assert b"toon_changed" not in files[0], "the mark stays in the kept scene"
    finally:
        if loaded:
            sys.modules["toon_body"] = loaded
        toon_pilot.step_module, toon_pilot.written_so, toon_pilot.toon_run.CAST, toon_pilot.toon_run.OUT = real


def test_the_imports_of_a_file():
    """The key of a kept scene goes by them: the lines say what Python itself finds, in the ways to write it and in the files of the chain."""
    def by_python(text):
        nodes = list(ast.walk(ast.parse(text)))
        return {alias.name.split(".")[0] for node in nodes if isinstance(node, ast.Import) for alias in node.names} | {
            node.module.split(".")[0] for node in nodes if isinstance(node, ast.ImportFrom) and node.module}

    text = b"import os, sys as system\nimport a.b as c  # why, when\nfrom d.e import (f,\n    g)\ntry:\n    import h; x = 1\nexcept ImportError:\n    from . import i\nimportant = 'import j'\n"
    assert toon_pilot.named(text) == by_python(text) == {"os", "sys", "a", "d", "h"}
    here = {path.stem for path in toon_pilot.TOOLS.glob("*.py")}
    for name in ("toon_pilot", "parle_polish", "parle_face", "toon_skin", "toon_whole"):
        text = (toon_pilot.TOOLS / f"{name}.py").read_bytes().replace(b"\r\n", b"\n")
        assert toon_pilot.named(text) & here == by_python(text) & here, name


somebody = toon_pilot.somebody


def rio(name="rio-ana-casa", /, **other):
    return {**somebody(name), **other}


def test_somebody_of_rio():
    """The entry says who they are, whatever file they are made from; what that one wore on the head goes at once, its clothes stay to be measured."""
    scene = toon_pilot.Scene(SOURCE, who=rio("rio-marta-praia"))
    assert (scene.name, scene.person, scene.sex, scene.old, scene.kind) == ("rio-marta-praia", "rio-marta", "female", True, "female-old")
    assert scene.who["outfit"]["top"]["front"] == "vovo-da-praia" and not scene.hair and not scene.worn
    assert [obj.name for obj in scene.garments] == ["Outfit_Top", "Outfit_Top.001", "Footwear"] and not {"Acc_Hair_Long", "Acc_Glasses"} & {obj.name for obj in scene.meshes}
    before = opened()
    assert before.who is None and before.person == before.name == "small" and before.hair and before.worn, "nothing of this for the cast of before"
    fails(lambda: toon_pilot.somebody("lucia"), "nobody of Rio", kind=KeyError)


def test_a_few_clips_for_pictures():
    scene = toon_pilot.Scene(SOURCE, clips=("idle",))
    assert scene.clip_names == ["Idle"] == [action.name for action in scene.actions()] and [action.name for action in bpy.data.actions] == ["Idle"]
    whole = opened()
    assert whole.clip_names == ["Idle", "Walk"] and whole.kept_word() != scene.kept_word(), "a body that lacks clips is never taken for a whole one"
    assert whole.kept_word() == f"-body-{toon_pilot.written_so('body', 'male')}", "and the whole ones keep the name they had"
    assert toon_pilot.options(["a.glb", "b.glb", "--no-export", "--clips", "idle,walk"])[2].clips == ["idle", "walk"]
    fails(lambda: toon_pilot.options(["a.glb", "b.glb", "--clips", "idle"]), "--clips", "--no-export", kind=SystemExit)


@contextlib.contextmanager
def people_of_rio(folder, **steps):
    """A place where somebody of Rio is made from the small character by steps that do nothing but tell that they ran, or what `steps` says of one. Gives
    `ran(look, steps, **other)` (the steps that were run for that look, of an entry with other words), `kept(step)` (the files there are), `bare` (the files beside which the skin
    without the clothes was asked for) and what the test may change."""
    source, tools, runs, measures, lent, bare = folder / "cast-small.glb", folder / "tools", [], {}, folder / "lent.npz", []
    tools.mkdir(parents=True)
    source.write_bytes(Path(SOURCE).read_bytes())
    for name in toon_pilot.OF_RIO:
        (tools / f"toon_{name}.py").write_text("def apply(scene):\n    return\n", encoding="utf-8")
    lent.write_bytes(b"a body")
    real = toon_pilot.step_module, toon_pilot.written_so, toon_pilot.toon_run.CAST, toon_pilot.toon_run.OUT, toon_pilot.somebody, toon_pilot.KEPT_RIO
    of_all = dict(table_of=lambda which, person: measures.get((which, person)), WHOLE=lent, keep_bare=lambda scene, path: bare.append((Path(path), Path(path).exists(), scene.tucked)))
    toon_pilot.step_module = lambda name: None if name == "stand_in" else types.SimpleNamespace(apply=lambda scene: runs.append(name) or steps.get(name, lambda scene: None)(scene), **of_all)
    toon_pilot.written_so = lambda step, kind: real[1](step, kind, tools)
    toon_pilot.toon_run.CAST, toon_pilot.toon_run.OUT = source.parent, folder / "out"

    def ran(name, /, steps=toon_pilot.OF_RIO, result=None, **other):
        toon_pilot.somebody = lambda name: rio(name, **{"base": "small", **other})
        runs.clear()
        toon_pilot.main([str(result or folder / "rio.glb"), "--as", name, *([] if result else ["--no-export"]), "--steps", ",".join(steps)])
        return list(runs)

    try:
        yield types.SimpleNamespace(ran=ran, kept=lambda step="body": sorted((folder / "out" / "cache").glob(f"*-{step}-*.blend")), tools=tools, measures=measures, lent=lent, bare=bare)
    finally:
        toon_pilot.step_module, toon_pilot.written_so, toon_pilot.toon_run.CAST, toon_pilot.toon_run.OUT, toon_pilot.somebody, toon_pilot.KEPT_RIO = real


def test_one_body_for_three_looks():
    """The body goes by the person: it is kept for all their looks, and made again when something is said of the person, not when a look changes."""
    some = ("whole", "body", "skin")
    with people_of_rio(FOLDER / "bodies") as at:
        ran, kept = lambda name, /, steps=some, **other: at.ran(name, steps, **other), at.kept
        assert ran("rio-ana-casa") == ["whole", "body", "skin"] and len(kept()) == 1 and "-rio-ana-body-" in kept()[0].name
        assert ran("rio-ana-praia") == ["skin"] and ran("rio-ana-casa", hair=dict(style="bald")) == ["skin"], "the same body in every look"
        assert not kept("skin"), "a head is only kept when all its steps ran"
        assert ran("rio-ana-casa", name="Ana 2", tone="dark", brows={}, freckles=9, makeup={"lips": 1}, begun="rio-ana-praia") == ["skin"], "nor does it go by her colours, or by what she is called"
        assert ran("rio-rosa-casa") == ["whole", "body", "skin"] and ran("rio-ana-casa", build="heavy") == ["whole", "body", "skin"], "another person, another body"
        assert ran("rio-ana-casa", ears="far") == ["whole", "body", "skin"] and ran("rio-ana-casa") == ["whole", "body", "skin"], "and so with a word nobody has told it of"
        assert ran("rio-ana-casa", shape={"nose_wide": 0.4}, mix={"rio-rosa": 0.5}) == ["skin"], "what the sliders of the editor say is put on her at the very end"
        assert ran("rio-ana-casa", ("body", "skin")) == ["body", "skin"] and len(kept()) == 2, "a body that is not whole is not kept, and of each person only the last one"
        (at.tools / "toon_whole.py").write_text("def apply(scene):\n    return 1\n", encoding="utf-8")
        assert ran("rio-ana-casa") == ["whole", "body", "skin"] and len(kept()) == 2, "made again when that step is written another way"
        at.measures["FACES", "rio-rosa"] = {"named": {"chin": [0.0, 1.0]}}
        assert ran("rio-ana-casa") == ["skin"], "what is measured of one does not touch the others"
        at.measures["FACES", "rio-ana"] = {"named": {"chin": [0.0, 1.0]}}
        assert ran("rio-ana-casa") == ["whole", "body", "skin"] and ran("rio-ana-casa") == ["skin"], "and their own body is made again"
        at.lent.write_bytes(b"another body")
        assert ran("rio-ana-casa") == ["whole", "body", "skin"], "as it is when the body that lends the skin is another"
        toon_pilot.KEPT_RIO = 3.5 * max(path.stat().st_size for path in kept())
        for name in ("rio-lia", "rio-bia", "rio-eva", "rio-ada"):
            ran("rio-ana-casa", person=name)
        assert len(kept()) == 3 and any("-rio-ada-" in path.name for path in kept()), "no more than the disk has room for"
        toon_pilot.KEPT_RIO = 1
        assert ran("rio-ana-casa", person="rio-ina") and len(kept()) == 1 and ran("rio-ana-casa", person="rio-ina") == ["skin"], "the last one always"


def test_one_head_for_three_looks():
    """What somebody of Rio wears comes last. All before it is made once: the scene is kept after the skin, with the maps that were painted and the meshes that were
    made till then, and the next look goes on from there as if nothing had been between."""
    seen, paint = [], np.random.default_rng(5).integers(0, 256, (8, 8, 3)) / 255

    def eyes(scene):
        scene.move(scene.body, scene.share(scene.body, "LeftArm")[:, None] * (-0.02, 0, 0))
        points, faces = np.array([[0.0, -0.2, 1.6], [0.02, -0.2, 1.6], [0.0, -0.2, 1.62], [0.02, -0.2, 1.62]]), np.array([[0, 1, 2], [2, 1, 3]])
        scene.add_mesh("Acc_Lashes", points, faces, material=scene.material("Lashes"), weights={"Head": np.ones(4)})

    def clothes(scene):
        lashes = next(obj for obj in scene.meshes if obj.name == "Acc_Lashes")
        seen.append((scene.begun, [obj.name for obj in scene.garments], np.array(scene.read_map(scene.body))[..., :3], lashes.name in scene._was, scene.changed(scene.body), scene.changed(scene.eyes)))

    head, rest = ["marks", "eyes", "smile", "skin"], ["clothes", "worn", "hair", "own"]
    with people_of_rio(FOLDER / "heads", eyes=eyes, skin=lambda scene: scene.write_map(scene.body, paint, name="skin of Ana"), clothes=clothes) as at:
        ran, files = at.ran, [FOLDER / f"head-{number}.glb" for number in range(2)]
        assert ran("rio-ana-casa", result=files[0]) == ["whole", "body", *head, *rest] == list(toon_pilot.OF_RIO) and len(at.kept("skin")) == len(at.kept()) == 1
        assert ran("rio-ana-casa", result=files[1]) == rest and files[0].read_bytes() == files[1].read_bytes(), "the same file, to the byte"
        assert ran("rio-ana-praia") == rest == ran("rio-ana-trabalho", outfit={}, worn={}), "one head in every look, and whatever it wears"
        for begun, garments, map_, was_there, body, globes in seen:
            assert np.abs(map_ - paint).max() < 0.003 and garments == ["Outfit_Top", "Outfit_Top.001", "Footwear"], "painted, and the clothes of the file still there to be measured"
            assert (was_there, body, globes) == (False, True, False), "what a step made keeps the normals it was given; of the others it is known which moved"
        assert [entry[0] for entry in seen] == ["", "skin", "skin", "skin"]
        assert ran("rio-ana-casa", hair=dict(style="bald")) == ["skin", *rest], "the skin has the scalp in the colour of the hair; the body, the eyes and the mouth know nothing of it"
        assert ran("rio-ana-casa", wrinkles=0.5, freckles=9) == ["skin", *rest] and ran("rio-ana-casa", brows=dict(thick=1.5)) == [*head, *rest], "her brows are made with the eyes"
        assert ran("rio-ana-casa", hair=dict(style="bald")) == [*head, *rest], "and only the last of her is kept"
        assert ran("rio-ana-casa", hair=dict(style="bald"), job="cook", code="M99", begun="rio-ana-praia") == rest, "what she does and where she comes from is on no skin"
        assert ran("rio-ana-casa", hair=dict(style="bald"), shape={"nose_wide": 0.4}, mix={"rio-rosa": 0.5}) == rest, "nor is what the sliders say: that comes last"
        assert len(at.kept("skin")) == len(at.kept("smile")) == len(at.kept()) == 1, "of a person the last head, the last face and the last body"
        ran("rio-ana-casa")
        (at.tools / "toon_eyes.py").write_text("import toon_people\nimport toon_worn\n", encoding="utf-8")
        assert ran("rio-ana-casa") == [*head, *rest], "a step of the head written another way"
        for name in ("people", "worn"):
            (at.tools / f"toon_{name}.py").write_text("HATS = 3\n", encoding="utf-8")
        assert ran("rio-ana-casa") == rest, "a head does not go by a hat, nor by what the table says of others"
        import toon_people
        tone, before = rio()["tone"], dict(toon_people.TONES)
        toon_people.TONES[tone] = (1, 2, 3)
        try:
            assert ran("rio-ana-casa") == [*head, *rest], "but by the colour its words mean"
        finally:
            toon_people.TONES.update(before)


def test_what_lies_beside_a_file():
    """With somebody of Rio goes what the editor needs of them: the person themselves, and the skin without the clothes, which `toon_clothes` writes once the file is there."""
    def clothes(scene):
        scene.tucked = np.full((3, 3), 0.01)

    with people_of_rio(FOLDER / "beside", clothes=clothes) as at:
        own, result = FOLDER / "beside" / "ana-2.json", FOLDER / "beside" / "made" / "rio-ana-casa.glb"
        at.ran("rio-ana-casa")
        assert not at.bare and not result.exists(), "a picture leaves nothing"
        at.ran("rio-ana-casa", result=result)
        told = json.loads(result.with_suffix(".json").read_text(encoding="utf-8"))
        assert (told["kind"], told["base"], told["name"]) == ("toon-person", "rio-ana-casa", "Ana") and not {"source", "steps", "code"} & set(told), told
        assert somebody(str(result.with_suffix(".json")))["outfit"] == rio()["outfit"], "and is read again as she is"
        (path, there, tucked), = at.bare
        assert path == result and there and tucked.shape == (3, 3)
        at.ran("rio-ana-casa", ("whole", "body", "skin"), result=result)
        assert len(at.bare) == 1, "who was not dressed has no skin under anything"
        # Made from a document of the editor into the folder where it lies, under its name: that one is somebody's own work and stays as it was.
        own.write_text(json.dumps({"kind": "toon-person", "base": "rio-ana-casa", "name": "Ana 2"}), encoding="utf-8")
        before = own.read_bytes()
        at.ran(str(own), result=own.with_suffix(".glb"))
        assert own.read_bytes() == before and own.with_suffix(".glb").exists()
        at.ran(str(own), result=result)
        told = json.loads(result.with_suffix(".json").read_text(encoding="utf-8"))
        assert (told["name"], told["base"], told["tone"]) == ("Ana 2", "rio-ana-casa", rio()["tone"]), "whole, whatever the document left to her she began from"
    path = FOLDER / "beside" / "small.glb"
    toon_pilot.main([str(SOURCE), str(path), "--steps", "none"])
    assert json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) == {"source": str(SOURCE), "steps": [], "ok": True}, "of the cast of before what was done with it"


def test_nothing_of_the_file_stays_in_silence():
    """What cannot be made is said before the first step; what a step decided about an entry is what the skin goes by; and what was kept to compare stands in the file beside."""
    seen, lacks = [], {}
    module = types.SimpleNamespace(settled=lambda who: ({**who, "hair": {**who["hair"], "style": "curls"}}, "curls, since nobody said"), missing=lambda name, who: seen.append((name, who and who["hair"]["style"])) or lacks.get("hair"))
    clothes = types.SimpleNamespace(missing=lambda name, who: lacks.get("clothes"))
    real, before = toon_pilot.step_module, os.environ.pop("TOON_KEEP_OLD", None)
    toon_pilot.step_module = lambda name: {"hair": module, "clothes": clothes}.get(name)
    try:
        who = rio("rio-ana-casa")
        assert toon_pilot.settle("rio-ana-casa", who, toon_pilot.OF_RIO)["hair"]["style"] == "curls" != who["hair"]["style"] and seen == [("rio-ana-casa", "curls")]
        assert toon_pilot.settle("lucia", None, toon_pilot.STEPS) is None and seen[-1] == ("lucia", None)
        lacks.update(hair="nobody makes a mohawk", clothes="there is no skirt")
        fails(lambda: toon_pilot.settle("rio-ana-casa", who, toon_pilot.OF_RIO), "mohawk", "skirt", kind=SystemExit)
        assert toon_pilot.settle("rio-ana-casa", who, ["whole", "body"]) == who, "who is not dressed yet lacks no skirt"
        os.environ["TOON_KEEP_OLD"] = "hair"
        fails(lambda: toon_pilot.settle("rio-ana-casa", who, toon_pilot.OF_RIO), "skirt", kind=SystemExit)
        os.environ["TOON_KEEP_OLD"] = "clothes, hair"
        assert toon_pilot.settle("rio-ana-casa", who, toon_pilot.OF_RIO)["hair"]["style"] == "curls"
    finally:
        toon_pilot.step_module = real
        os.environ.pop("TOON_KEEP_OLD", None)
        if before is not None:
            os.environ["TOON_KEEP_OLD"] = before
    with people_of_rio(FOLDER / "silence", hair=lambda scene: scene.kept_old.append("hair")) as at:
        result = FOLDER / "silence" / "made" / "rio-ana-casa.glb"
        at.ran("rio-ana-casa", result=result)
        beside = result.with_suffix(".json")
        assert json.loads(beside.read_text(encoding="utf-8"))["kept_old"] == ["hair"]
        assert "kept_old" not in somebody(str(beside)), "that is of the file, not of the person"


def test_a_document_names_the_file_it_starts_from():
    folder = FOLDER / "start"
    (folder / "cast").mkdir(parents=True)
    for path in ("cast/cast-ivone.glb", "cast/standard.glb", "own.glb"):
        (folder / path).write_bytes(b"glb")
    real, toon_pilot.toon_run.CAST = toon_pilot.toon_run.CAST, folder / "cast"
    try:
        named = str(folder / "ana-2.json")
        for start, path in ((None, "cast/cast-ivone.glb"), ("standard", "cast/standard.glb"), ("own.glb", "own.glb"), (str(folder / "own.glb"), "own.glb")):
            assert Path(toon_pilot.start_of({"base": "ivone", "start": start}, named)) == folder / path, start
        fails(lambda: toon_pilot.start_of({"base": "ivone", "start": "nobody"}, named), "nobody", kind=SystemExit)
        (folder / "ana-2.json").write_text(json.dumps({"kind": "toon-person", "base": "rio-ana-casa", "start": "standard"}), encoding="utf-8")
        assert Path(toon_pilot.options(["b.glb", "--as", named])[0]) == folder / "cast/standard.glb" and toon_pilot.options(["a.glb", "b.glb", "--as", named])[0] == "a.glb"
    finally:
        toon_pilot.toon_run.CAST = real


def test_who_has_no_shape_stays_as_they_are():
    """The last step of all bends the finished figure as somebody set the sliders of the editor (`toon_own`). Whoever has nothing set there comes out of it to the byte as they went in."""
    assert toon_pilot.STEPS[-1] == toon_pilot.OF_RIO[-1] == "own", "after the clothes and the hair: what the editor shows and moves is a finished person"
    files = [FOLDER / "own" / f"{steps}.glb" for steps in ("none", "own")]
    for path in files:
        toon_pilot.main([str(SOURCE), str(path), "--steps", path.stem])
    assert json.loads(files[1].with_suffix(".json").read_text(encoding="utf-8"))["steps"] == ["own"] and files[0].read_bytes() == files[1].read_bytes()


def test_the_steps_of_the_chain():
    assert toon_pilot.options(["a.glb", "b.glb"])[2].steps == list(toon_pilot.STEPS)
    source, result, asked = toon_pilot.options(["a.glb", "b.glb", "--steps", "hair,body", "--photos", "P", "--views", "frente,perfil", "--sex", "female", "--old", "--no-export", "--exact"])
    assert (source, result, asked.steps, asked.photos, asked.views) == ("a.glb", "b.glb", ["body", "hair"], "P", ["frente", "perfil"]), "in the order of the chain, not of the asking"
    assert (asked.sex, asked.old, asked.export, asked.exact) == ("female", True, False, True)
    assert toon_pilot.options(["a.glb", "b.glb", "--steps", "none"])[2].steps == []
    for words, said in ((["a.glb"], "wanted"), (["a.glb", "b.glb", "--steps", "nose"], "nose"), (["a.glb", "b.glb", "--fast"], "--fast")):
        fails(lambda: toon_pilot.options(words), said, kind=SystemExit)
    # Somebody of Rio: with one step more, and from the file of their base if none is named.
    source, result, asked = toon_pilot.options(["b.glb", "--as", "rio-ana-casa"])
    assert source.endswith("cast-ivone.glb") and result == "b.glb" and asked.steps == list(toon_pilot.OF_RIO) and asked.who["look"] == "casa"
    assert toon_pilot.options(["a.glb", "b.glb", "--as", "rio-ana-casa", "--steps", "skin,whole"])[2].steps == ["whole", "skin"]
    for words, said in ((["b.glb", "--as", "rio-ana-festa"], "rio-ana-festa"), (["b.glb", "--as", "lucia"], "nobody of Rio"), (["a.glb", "b.glb", "--steps", "whole"], "whole")):
        fails(lambda: toon_pilot.options(words), said, kind=SystemExit)
    assert sorted(toon_pilot.OF_RIO) == sorted((toon_pilot.WHOLE, *toon_pilot.STEPS)), "the same steps and one more, in another order"
    stages = lambda steps, who=None: toon_pilot.stages(steps.split(","), who)
    assert stages("body,skin") == ["body"] and stages("skin") == [] and stages("body,marks,clothes,eyes,smile,skin") == ["body"], "of the cast of before only the body is kept"
    assert stages("body", asked.who) == [] and stages("whole,body", asked.who) == stages("whole,body,skin", asked.who) == ["body"]
    assert stages("whole,body,marks,eyes,smile,skin", asked.who) == stages(",".join(toon_pilot.OF_RIO), asked.who) == ["body", "smile", "skin"]
    assert toon_pilot.step_module("body", FOLDER) is None, "a step that is not written yet is no error"
    ran = []
    written = {name: types.SimpleNamespace(apply=lambda scene, name=name: ran.append((name, scene))) for name in ("eyes", "hair")}
    real, toon_pilot.step_module = toon_pilot.step_module, lambda name: written.get(name)
    try:
        assert toon_pilot.chain("the scene", ["body", "eyes", "skin", "hair"]) == ["eyes", "hair"] and ran == [("eyes", "the scene"), ("hair", "the scene")]
    finally:
        toon_pilot.step_module = real


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_pilot: ok")
