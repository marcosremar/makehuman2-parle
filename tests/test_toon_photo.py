"""The photographs of the pilot (`tools/toon_photo.py`): run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_photo.py`.

Two photographs laid side by side are only worth something at the same scale, in the same pose and with nothing left over from the one
before: a blink that stayed on, a trait of the face put out by the shape keys of the smile, a lamp that adds up."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Euler

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import toon_photo  # noqa: E402

toon_photo.SIZE, toon_photo.SAMPLES = 80, 1
FOLDER = Path(tempfile.mkdtemp(prefix="toon-photo-"))
SOURCE = toon_small.write(FOLDER / "cast-small.glb")


def seen(path):
    """The photograph as rows from the bottom x columns x 3, and where it is not background (the colour of its corner)."""
    image = bpy.data.images.load(str(path))
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(image.size[1], image.size[0], -1)[:, :, :3]
    return pixels, np.abs(pixels - pixels[-1, 0]).max(axis=2) > 0.06


def test_the_views():
    assert toon_photo.SHEET == ("frente", "tresquartos", "perfil", "corpo", "sorriso", "aa", "U", "piscar"), "the eight of the sheet"
    try:
        toon_photo.shoot(FOLDER, "x", ["frente", "de lado"])
    except SystemExit as said:
        assert "de lado" in str(said) and "perfil" in str(said), "it says which there are"
    else:
        raise AssertionError("a view that does not exist went by")


def test_a_clip_by_its_name():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name in ("walk_Carlos", "Idle", "idle_phone", "walkBack", "talking"):
        bpy.data.actions.new(name)
    named = lambda word: toon_photo.clip_named(word).name
    assert (named("walk"), named("idle"), named("talk")) == ("walk_Carlos", "Idle", "talking"), "the clip itself before one whose name only starts so"
    assert named("dance") == "Idle", "a clip the character does not have is its idle"


def test_photographs():
    files = toon_photo.shoot_file(SOURCE, FOLDER / "out", "small", ["frente", "piscar", "aa", "perfil", "corpo", "argila", "frente"])
    assert [Path(file).name for file in files] == [f"small-{view}.png" for view in ("frente", "piscar", "aa", "perfil", "corpo", "argila", "frente")]
    front, body = seen(files[0])
    # 0.40 m across 80 pixels, the middle of the picture 15 mm under the eyes: how wide the ball of the hair is at that height.
    row = 55
    height = toon_small.EYE[2] - 0.015 + (row + 0.5 - 40) * 0.005
    wide = np.flatnonzero(body[row])
    assert abs(len(wide) - 2 * 0.095 * np.sqrt(1 - ((height - 1.59) / 0.135) ** 2) / 0.005) <= 2, f"the scale of the front: {wide.min()} to {wide.max()}"
    assert abs(wide.min() + wide.max() - 79) <= 2, "and the face in the middle"
    blink, _ = seen(files[1])
    middle, eye = 40, round(toon_small.EYE[0] / 0.40 * 80)
    lids = np.s_[41:46, middle + eye - 2:middle + eye + 2]
    assert np.abs(blink[lids] - front[lids]).max() > 0.08, "the lids do not come down over the eyes in the photograph of the blink"
    whole, tall = seen(files[4])
    rows = np.flatnonzero(tall.any(axis=1))
    assert abs((rows.max() - rows.min() + 1) - 1.725 / 1.95 * 80) <= 3, f"the whole body in the picture: {rows.min()} to {rows.max()}"
    clay, _ = seen(files[5])
    assert np.ptp(clay[35:45, 35:45].mean(axis=(0, 1))) < 0.08 < np.ptp(front[35:45, 35:45].mean(axis=(0, 1))), "the clay is grey and the skin is not"
    assert not [obj for obj in bpy.data.objects if obj.type in ("LIGHT", "CAMERA")] and "clay" not in bpy.data.materials, "the lamps and the camera stayed in the scene"


def test_the_studio_of_the_owner():
    """Laid beside the owner's pictures: as high and as wide, the soles, the crown and the eyes at the same places, the same ground behind; and no other photograph changes for it."""
    toon_photo.OWNER.size = wide, high = (143, 174)
    files = toon_photo.shoot_file(SOURCE, FOLDER / "dark", "small", ["frente", "donocorpo", "donobusto", "donocostas", "frente"])
    before, body, bust, behind, after = [seen(file)[0] for file in files]
    assert body.shape == bust.shape == (high, wide, 3) and before.shape == (80, 80, 3)
    assert np.abs(before - after).max() < 0.02, "the light of the one studio is gone when the other is lit"
    ground = toon_photo.ground_of(wide, high)
    for picture in (body, bust, behind):
        # Not the outermost pixels: the denoiser, which knows only one side of them, puts them up to 7 of 255 off in a picture as small as this one (3 in one of the full size).
        assert np.abs(picture[-20:-1, 1:20] - ground[-20:-1, 1:20]).max() < 0.02, "dark at the top"
        assert abs((picture[-1] - ground[-1])[np.r_[:20, -20:0]].mean()) < 0.008, "the light of the lowest row has come in over the highest"
    assert np.abs(body[1:20, 1:20] - ground[1:20, 1:20]).max() < 0.02 and (ground[40, wide // 2] > ground[-1, 0] + 0.1).all()
    figures = [np.abs(picture - ground).max(axis=2) > 0.06 for picture in (body, behind)]
    for figure in figures:
        rows = high - 1 - np.flatnonzero(figure.any(axis=1))
        assert abs(rows.min() / high - toon_photo.OWNER.crown) < 0.02 and abs(rows.max() / high - toon_photo.OWNER.soles) < 0.02, f"from {rows.min() / high:.3f} to {rows.max() / high:.3f}"
    legs = np.s_[int(0.1 * high):int(0.4 * high)]
    lit = [picture[legs][figure[legs]].mean() for picture, figure in zip((body, behind), figures)]
    assert lit[1] < 0.75 * lit[0], f"from behind one sees the side the lamps are not on: {lit}"
    # The middle between the irises, which lie half a globe before the middle between the eyes, through the lens: where it is on the owner's pictures.
    lens, way = np.tan(np.radians(toon_photo.OWNER.lens) / 2), np.array([0.52, -0.85]) / np.hypot(0.52, 0.85)
    back, up = toon_photo.OWNER.bust + np.array([0.0125, 0])
    far = 0.505 / 2 / lens + back * way[1]
    across, over = -back * way[0] / far / lens / 2 * high / wide, -up / far / lens / 2
    assert abs(0.5 + across - 0.384) < 0.012 and abs(0.5 - over - 0.467) < 0.006, (0.5 + across, 0.5 - over)


# The joints of somebody standing with the arms and the legs apart, as our figures rest: (its parent, where it is).
HALF = {"Shoulder": ("Spine2", (0.04, 0.0, 1.33)), "Arm": ("Shoulder", (0.14, 0.02, 1.30)), "ForeArm": ("Arm", (0.30, 0.05, 1.10)), "Hand": ("ForeArm", (0.42, -0.10, 1.00)),
        "HandIndex1": ("Hand", (0.44, -0.19, 0.97)), "HandIndex2": ("HandIndex1", (0.44, -0.22, 0.95)), "HandPinky1": ("Hand", (0.46, -0.15, 0.94)), "HandMiddle1": ("Hand", (0.45, -0.18, 0.96)),
        "HandThumb1": ("Hand", (0.41, -0.13, 0.99)), "HandThumb2": ("HandThumb1", (0.41, -0.16, 0.975)), "UpLeg": ("Hips", (0.10, 0.02, 0.90)),
        "Leg": ("UpLeg", (0.14, 0.0, 0.50)), "Foot": ("Leg", (0.19, 0.01, 0.09)), "ToeBase": ("Foot", (0.19, -0.12, 0.05))}
JOINTS = {"Hips": (None, (0, 0.02, 0.95)), "Spine2": ("Hips", (0, 0.01, 1.15)), "Neck": ("Spine2", (0, 0.05, 1.42)), "Head": ("Neck", (0, 0.03, 1.48)),
          **{side + name: (parent if parent in ("Hips", "Spine2") else side + parent, (sign * x, y, z)) for side, sign in (("Left", 1), ("Right", -1)) for name, (parent, (x, y, z)) in HALF.items()}}
# How the bones are turned in the first frame of its idle, on no side as on the other (degrees about their own axes).
LEANS = {"Hips": (4, -3, 5), "Spine2": (3, 2, -4), "Neck": (-6, 3, 2), "Head": (2, 4, -3), "LeftShoulder": (6, 0, 3), "LeftArm": (20, 8, -12), "RightArm": (12, -4, 9), "LeftForeArm": (25, 5, 0),
         "RightHand": (0, 10, 4), "LeftUpLeg": (-14, 5, 3), "RightUpLeg": (6, -12, 2), "LeftLeg": (10, 0, 0), "RightFoot": (0, 18, 5), "LeftHandIndex1": (9, 0, 0)}


def somebody():
    """A skeleton at rest under a scale of its own, with an idle that moves."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    bpy.context.scene.collection.objects.link(rig)
    rig.scale = (0.85,) * 3
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, place) in JOINTS.items():
        bone = rig.data.edit_bones.new("mixamorig:" + name)
        bone.head, bone.tail, bone.roll = place, np.array(place) + (0.01, -0.02, 0.05), 0.3
        bone.parent = rig.data.edit_bones["mixamorig:" + parent] if parent else None
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.animation_data_create().action = bpy.data.actions.new("Idle")
    for frame, much in ((1, 1.0), (30, -0.5)):
        for name, angles in LEANS.items():
            bone = rig.pose.bones["mixamorig:" + name]
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = Euler(np.radians(angles) * much).to_quaternion()
            bone.keyframe_insert("rotation_quaternion", frame=frame)
        rig.pose.bones["mixamorig:Hips"].location = (0.02 * much, 0.03, -0.01)
        rig.pose.bones["mixamorig:Hips"].keyframe_insert("location", frame=frame)
    return rig


def test_the_stance_of_the_owner():
    """In the owner's studio somebody stands as the owner's people do: the same on both sides, the knees and the feet as far apart as told, the feet ahead, the arms at their angles, the head
    level. A pose and no clip: idle is as it was before, and the bones stay where they are when the frame changes."""
    rig = somebody()
    joints = lambda: {bone.name[10:]: np.array(rig.matrix_world @ bone.head) for bone in rig.pose.bones}
    toon_photo.pose(rig)
    idle, curves = joints(), [[tuple(key.co) for key in curve.keyframe_points] for curve in bpy.data.actions["Idle"].fcurves]
    for sex, how in toon_photo.STANDS.items():
        toon_photo.stand(rig, how)
        bpy.context.scene.frame_set(17)
        bpy.context.view_layer.update()
        at = joints()
        for name in HALF:
            assert np.abs(at["Left" + name] - at["Right" + name] * (-1, 1, 1)).max() < 1e-4, f"{sex}: {name} is not on both sides the same"
        assert max(abs(at[name][0]) for name in ("Hips", "Spine2", "Neck", "Head")) < 1e-4, "and what is in the middle stands in the middle"
        assert abs(at["LeftLeg"][0] - how.apart[0]) < 1e-4 and abs(at["LeftFoot"][0] - how.apart[1]) < 1e-4, f"{sex}: knee and ankle at {at['LeftLeg'][0]:.3f} and {at['LeftFoot'][0]:.3f}"
        for start, end in (("UpLeg", "Leg"), ("Leg", "Foot")):
            rest = np.subtract(HALF[end][1], HALF[start][1])
            now = at["Left" + end] - at["Left" + start]
            assert abs(np.linalg.norm(now) - 0.85 * np.linalg.norm(rest)) < 1e-4 and abs(now[1] / now[2] - rest[1] / rest[2]) < 0.01, "no leg grows, and seen from beside it is as at rest"
        ahead = at["LeftToeBase"] - at["LeftFoot"]
        assert abs(np.degrees(np.arctan2(ahead[0], -ahead[1])) - how.toes) < 0.1 and abs(ahead[2] + 0.85 * 0.04) < 1e-4, "the feet lie as at rest and point ahead"
        for start, end, (aside, forward) in (("Arm", "ForeArm", how.upper), ("ForeArm", "Hand", how.fore)):
            down = at["Left" + end] - at["Left" + start]
            assert np.abs(np.degrees(np.arctan2([down[0], -down[1]], -down[2])) - (aside, forward)).max() < 0.1, f"{sex}: {start} hangs {np.degrees(np.arctan2([down[0], -down[1]], -down[2]))}"
        edge = at["LeftHandIndex1"] - at["LeftHandPinky1"]
        assert abs(np.degrees(np.arctan2(-edge[0], -edge[1])) - how.palm) < 12, f"{sex}: the edge with the thumb looks {np.degrees(np.arctan2(-edge[0], -edge[1])):.0f} degrees in from ahead"
        # The thumb against the hand, before it is laid open and after: how far it is off the way of the fingers, in the flat of the hand, to the side the first finger is on.
        def opened(at, side):
            fingers, across = at[side + "HandMiddle1"] - at[side + "Hand"], at[side + "HandIndex1"] - at[side + "HandPinky1"]
            flat = np.cross(across, fingers)
            thumb = at[side + "HandThumb2"] - at[side + "HandThumb1"]
            thumb = thumb - flat * np.dot(thumb, flat) / np.dot(flat, flat)
            off = np.degrees(np.arccos(np.dot(thumb, fingers) / np.linalg.norm(thumb) / np.linalg.norm(fingers)))
            return off if np.dot(thumb, across - fingers * np.dot(across, fingers) / np.dot(fingers, fingers)) > 0 else -off
        toon_photo.stand(rig, SimpleNamespace(**{**vars(how), "thumb": 0}))
        closed = joints()
        for side in ("Left", "Right"):
            assert abs(opened(at, side) - opened(closed, side) - how.thumb) < 0.5, f"{sex}: the {side.lower()} thumb is opened by {opened(at, side) - opened(closed, side):.1f} degrees"
        head = rig.pose.bones["mixamorig:Head"]
        assert np.degrees((head.matrix.to_quaternion().rotation_difference(head.bone.matrix_local.to_quaternion())).angle) < 0.1, "the head is level and straight"
        rest = [rig.matrix_world @ rig.data.bones[f"mixamorig:{side}Foot"].head_local for side in ("Left", "Right")]
        assert abs(at["LeftFoot"][2] - (rest[0].z + rest[1].z) / 2) < 1e-4, "nobody floats, whatever the clip does"
        assert abs(at["LeftFoot"][1] - toon_photo.ANKLES) < 1e-4, "everybody stands at one place before the lamps"
    for sex, how in toon_photo.OURS.items():
        # (This one has no third joints of the fingers to close them by.)
        told = {**vars(how), "together": 0}
        toon_photo.stand(rig, SimpleNamespace(**told))
        open_ = joints()
        toon_photo.stand(rig, SimpleNamespace(**{**told, "trunk": (0, 0, 0, 0, 0)}))
        straight = joints()
        back = open_["Head"][1] - straight["Head"][1]
        assert 0.01 < back < 0.05 and abs(open_["Head"][0]) < 1e-4, f"{sex}: with the chest open the head goes back by {back:.3f}"
        assert np.abs(open_["LeftFoot"] - straight["LeftFoot"]).max() < 1e-4, "and the feet stay"
    toon_photo.pose(rig)
    assert max(np.abs(place - idle[name]).max() for name, place in joints().items()) < 1e-6, "idle is as before"
    assert curves == [[tuple(key.co) for key in curve.keyframe_points] for curve in bpy.data.actions["Idle"].fcurves], "the clip was changed"


def hung(rig, name, points, bone):
    """A mesh of points that go with one bone, three to a face."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(point) for point in points], [], [(first, first + 1, first + 2) for first in range(0, len(points) - 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    obj.modifiers.new("rig", "ARMATURE").object = rig
    obj.vertex_groups.new(name="mixamorig:" + bone).add(range(len(points)), 1.0, "REPLACE")
    return obj


def test_hands_beside_a_wide_hem():
    """Who wears something wide holds the arms wider, both alike and no farther than need be; who does not stands as before."""
    rig = somebody()
    how = toon_photo.STANDS["female"]
    at = lambda name: np.array(rig.matrix_world @ rig.pose.bones["mixamorig:" + name].head)
    arms = []
    for side, sign in (("Left", 1), ("Right", -1)):
        for start, end in (("ForeArm", "Hand"), ("Hand", "HandMiddle1")):
            a, b = (np.array(JOINTS[side + name][1]) for name in (start, end))
            arms.append(hung(rig, side + start + " skin", [a + share * (b - a) + spread for share in np.linspace(0, 1, 9) for spread in ((0.02, 0, 0), (-0.02, 0, 0), (0, 0.02, 0))], side + start))
    turns = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    hem = lambda half: [(half * np.sin(turn), 0.02 + 0.8 * half * np.cos(turn), height) for height in np.linspace(0.75, 1.05, 12) for turn in turns]
    narrow = hung(rig, "Outfit_Bottom", hem(0.08), "Hips")
    assert toon_photo.stand(rig, how, [*arms, narrow]) == 0.0
    closed = at("LeftHand")
    toon_photo.stand(rig, how)
    assert np.abs(at("LeftHand") - closed).max() < 1e-6, "nobody else stands otherwise"
    tee = hung(rig, "Outfit_Top", hem(0.17), "Hips")
    wide = toon_photo.stand(rig, how, [*arms, narrow, tee])
    assert 2 < wide < toon_photo.AWAY, f"the arms hang {wide:.1f} degrees wider"
    assert toon_photo.in_the_clothes(rig, [*arms, narrow, tee]) < 0.2 and np.abs(at("LeftHand") - at("RightHand") * (-1, 1, 1)).max() < 1e-4
    far = hung(rig, "Outfit_Skirt", hem(0.60), "Hips")
    assert abs(toon_photo.stand(rig, how, [*arms, far]) - toon_photo.AWAY) < 1e-6, "nobody spreads their wings for a crinoline"


def test_only_somebody_of_rio_stands_for_the_owner():
    """The stance and the scale of the owner's pictures are for the people who are on them; whoever is taller in the game than there is seen from as much farther away."""
    stood, before = [], (toon_photo.stand, toon_photo.grown)
    toon_photo.OWNER.size = wide, high = (143, 174)
    toon_photo.stand, toon_photo.grown = lambda rig, how, meshes=(): (stood.append(how), toon_photo.pose(rig)), lambda person: 1.25 if person == "rio-camila" else 1.0
    try:
        found = {}
        for tag in ("rio-camila-trabalho", "rio-tiao-casa", "small"):
            picture = seen(toon_photo.shoot_file(SOURCE, FOLDER / "rio", tag, ["donobusto"])[0])[0]
            found[tag] = (np.abs(picture - toon_photo.ground_of(wide, high)).max(axis=2) > 0.06)[high * 3 // 5:].any(axis=0).sum()
    finally:
        toon_photo.stand, toon_photo.grown = before
    assert stood == [toon_photo.STANDS["female"], toon_photo.STANDS["male"]], "who is of the old cast stands in idle"
    assert found["rio-tiao-casa"] == found["small"] and abs(found["small"] / found["rio-camila-trabalho"] - 1.25 * toon_photo.STANDS["female"].near) < 0.06, f"how wide the head is on them: {found}"
    assert before[1]("rio-nobody") == 1.0


def linear(value):
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def test_the_film_of_the_owner():
    """Things that shine in known colours come out as the film says, as cloth does that stands in the light of white: white a little darker and cooler, the others nearly as they are; without the
    dark studio there is no film."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # White, black, red and navy cloth, and what the film makes of them.
    cloth = {(244, 242, 236): (237, 236, 248), (32, 32, 36): (31, 31, 35), (206, 38, 48): (207, 37, 46), (28, 40, 78): (27, 38, 77)}
    for i, colour in enumerate(cloth):
        mesh, paint = bpy.data.meshes.new("cloth"), bpy.data.materials.new("cloth")
        mesh.from_pydata([(x, 0, z) for x, z in ((i - 2, -2), (i - 1, -2), (i - 1, 2), (i - 2, 2))], [], [(0, 1, 2, 3)])
        paint.use_nodes = True
        tree = paint.node_tree
        shine = tree.nodes.new("ShaderNodeEmission")
        shine.inputs[0].default_value = (*linear(np.array(colour) / 255), 1)
        tree.links.new(shine.outputs[0], next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL").inputs["Surface"])
        mesh.materials.append(paint)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new("cloth", mesh))
    toon_photo.OWNER.size = wide, high = (80, 97)
    camera, _ = toon_photo.studio(dark=True)
    # What shines has no noise, and the denoiser puts single points of a picture as small as this one up to 7 of 255 off.
    bpy.context.scene.cycles.use_denoising = False
    camera.data.type, camera.data.ortho_scale, camera.data.sensor_fit = "ORTHO", 4.0, "HORIZONTAL"
    camera.location, camera.rotation_euler = (0, -5, 0), (np.pi / 2, 0, 0)
    bpy.context.scene.render.filepath = str(FOLDER / "film.png")
    bpy.ops.render.render(write_still=True)
    picture = 255 * seen(FOLDER / "film.png")[0]
    for i, (colour, wanted) in enumerate(cloth.items()):
        got = picture[high // 2 - 5:high // 2 + 5, i * wide // 4 + 6:(i + 1) * wide // 4 - 6].mean(axis=(0, 1))
        assert np.abs(got - wanted).max() < 4, f"{colour} comes out as {got.round(1)} and not as {wanted}"
        by_hand = toon_photo.on_film(linear(np.array(colour) / 255))
        assert np.abs(linear(got / 255) - by_hand).max() < 0.02, f"{colour}: Blender's curve gives {linear(got / 255).round(3)}, the table {by_hand.round(3)}"
    values = np.linspace(0.01, 0.9, 12)[:, None].repeat(3, axis=1)
    assert np.abs(toon_photo.on_film(toon_photo.on_film(values), back=True) - values).max() < 1e-6
    toon_photo.studio()
    assert not bpy.context.scene.view_settings.use_curve_mapping, "the other studio has no film"


def test_the_legs_stand_in_more_light_than_the_chest():
    """As in the owner's studio, where the trousers of a white suit are brighter than its jacket: a grey wall where the front of a body is, seen square on."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    front, grey, how = -toon_photo.TOES, 0.4, toon_photo.OWNER
    mesh, paint = bpy.data.meshes.new("wall"), bpy.data.materials.new("wall")
    mesh.from_pydata([(-2, front, -2), (2, front, -2), (2, front, 4), (-2, front, 4)], [], [(0, 1, 2, 3)])
    paint.use_nodes = True
    shader = next(node for node in paint.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value, shader.inputs["Roughness"].default_value, shader.inputs["Specular IOR Level"].default_value = (grey, grey, grey, 1), 1, 0
    mesh.materials.append(paint)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("wall", mesh))
    toon_photo.OWNER.size = wide, high = (57, 87)
    camera, _ = toon_photo.studio(dark=True)
    # Seven soft lamps, of which a ray asks one: with the single ray of these tests a row was a tenth off.
    bpy.context.scene.cycles.samples, bpy.context.scene.cycles.use_denoising = 128, False
    far, tall = 6.0, 2 * (6.0 + front) * np.tan(np.radians(how.lens) / 2)
    camera.location, camera.rotation_euler = (0, -far, 0.9), (np.pi / 2, 0, 0)
    bpy.context.scene.render.filepath = str(FOLDER / "wall.png")
    bpy.ops.render.render(write_still=True)
    picture = linear(seen(FOLDER / "wall.png")[0][:, wide // 2 - 2:wide // 2 + 3].mean(axis=1))
    picture = toon_photo.on_film(picture, back=True)[:, 1]
    square = sum(share * max(np.cos(np.radians(aside)), 0) * np.cos(np.radians(up)) for share, aside, up, _ in how.suns)
    lights = []
    for height in (0.1, 0.35, 0.8, 1.3):
        row = int(round((0.5 + (height - 0.9) / tall) * high))
        lights.append(how.sky + square + sum(share * (1 + ((height - up) ** 2 + aside ** 2) / ahead ** 2) ** -1.5 for share, aside, ahead, up, _ in how.lamps))
        assert abs(picture[row] / grey / lights[-1] - 1) < 0.08, f"at {height} m {picture[row] / grey:.3f}, not {lights[-1]:.3f}"
    assert lights[1] > 1.3 * lights[3], f"the shin stands in {lights[1]:.2f} and the chest in {lights[3]:.2f}"


def test_glasses_throw_no_shadow_in_the_studio_of_the_owner():
    """What is worn before the eyes is seen there, and the face behind it stands in its light as without; the hair of the small character stands in for them."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=SOURCE, disable_bone_shape=True)
    hair = next(obj for obj in bpy.data.objects if obj.name.startswith("Acc_Hair_Long"))
    few, toon_photo.SAMPLES, toon_photo.OWNER.size = toon_photo.SAMPLES, 64, (100, 122)
    # The hair lies so close that near shadows off (`NEAR`, larger since noses are) takes most of its shadow already: here it must have one, to see that glasses have none.
    near, toon_photo.NEAR = toon_photo.NEAR, 0.025
    look = lambda name: seen(toon_photo.shoot(FOLDER / "glasses", name, ["donobusto"])[0])[0]
    shaded = look("hair")
    hair.name = "Acc_Glasses"
    lit = look("glasses") - shaded
    toon_photo.SAMPLES, toon_photo.NEAR = few, near
    assert (lit.max(axis=2) > 0.08).mean() > 0.01, f"nothing is lighter without their shadow: {lit.max():.3f}"
    assert np.percentile(lit, 0.5) > -0.03, f"something is darker without it: {np.percentile(lit, 0.5):.3f}"
    assert hair.visible_shadow, "afterwards they are as they were"


def test_faces_are_seen_from_their_front_only():
    """As the game draws them: hair that is inside out has to look so here too."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=SOURCE, disable_bone_shape=True)
    hair = next(obj for obj in bpy.data.objects if obj.name.startswith("Acc_Hair_Long"))
    material = hair.material_slots[0].material
    tree, material.use_backface_culling = material.node_tree, True
    nodes, links = len(tree.nodes), len(tree.links)
    # A band of the forehead that the hair covers, in the middle of the picture.
    look = lambda name: seen(toon_photo.shoot(FOLDER / "sides", name, ["frente"])[0])[0][57:60, 36:44].mean(axis=(0, 1))
    whole = look("whole")
    hair.data.flip_normals()
    turned = look("turned")
    assert np.abs(turned - whole).max() > 0.08, f"hair that is inside out is drawn as if it was not: {turned} {whole}"
    material.use_backface_culling = False
    assert np.abs(look("both") - whole).max() < 0.05, "a material with two sides shows both"
    assert (len(tree.nodes), len(tree.links)) == (nodes, links), "the materials are left as they were"


def floor_under(high, sheet_up=True, near_off=False, cloth=False):
    """How light a floor is under a sheet that hangs so high over it (metres), lit from straight above and seen from between the two. `cloth`: the sheet is a garment, which has two sides."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    made = []
    for name, half, height, order in (("floor", 1.0, 0.0, (0, 1, 2, 3)), ("sheet", 0.5, high, (0, 1, 2, 3) if sheet_up else (3, 2, 1, 0))):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(-half, -half, height), (half, -half, height), (half, half, height), (-half, half, height)], [], [order])
        made.append(bpy.data.objects.new(name, mesh))
        bpy.context.scene.collection.objects.link(made[-1])
        worn = cloth and name == "sheet"
        material = bpy.data.materials.new("Roupa_top" if worn else name)
        material.use_nodes, material.use_backface_culling = True, not worn
        mesh.materials.append(material)
    camera, lamps = toon_photo.studio()
    for lamp in lamps[:-1]:
        lamp.rotation_euler = (0, 0, 0)
    camera.location, camera.rotation_euler, camera.data.ortho_scale, camera.data.clip_start = (0, 0, high * 2 / 3), (0, 0, 0), 0.2, high / 30
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = 16
    changed = toon_photo.fronts_only(made) + (toon_photo.near_shadows_off(toon_photo.materials_of(made)) if near_off else [])
    if cloth == "thin":
        changed += toon_photo.cloth_lets_light_in(toon_photo.materials_of(made))
    scene.render.filepath = str(FOLDER / f"sheet-{high}-{sheet_up}-{near_off}-{cloth}.png")
    bpy.ops.render.render(write_still=True)
    toon_photo.both_sides(changed)
    assert all(len(material.node_tree.nodes) == 2 and len(material.node_tree.links) == 1 for material in toon_photo.materials_of(made)), "the materials are left as they were"
    return float(seen(scene.render.filepath)[0].mean())


def test_only_the_front_of_a_face_throws_a_shadow():
    """As in the game, whose shadows are drawn from the light: a sheet over the floor darkens it when it faces the light and not when it
    faces the floor."""
    under, free = floor_under(0.3), floor_under(0.3, sheet_up=False)
    assert free > under + 0.2, f"the floor is {free:.2f} light under the back of the sheet and {under:.2f} under its front"


def test_some_light_comes_through_cloth_to_what_is_under_it():
    """Into a wide sleeve on an arm that is held up one looked as into a black hole. Under the inner side of it alone: the shadow that it throws on all else stays."""
    tight, thin = floor_under(0.3, cloth=True), floor_under(0.3, cloth="thin")
    other, same = (floor_under(0.3, sheet_up=False, cloth=cloth) for cloth in (True, "thin"))
    assert thin > tight + 0.1 and abs(same - other) < 0.01, (tight, thin, other, same)


def test_nothing_near_throws_a_shadow_in_the_studio_of_the_owner():
    """A nose on the lip under it, that is, for there is none on the owner's pictures; a chin on its neck does. In the two views that are laid beside theirs, and in no other."""
    under, near, far = floor_under(0.015), floor_under(0.015, near_off=True), floor_under(0.3, near_off=True)
    assert near > under + 0.2 and near > far + 0.2, f"the floor is {under:.2f} light under a near sheet, {near:.2f} without its shadow and {far:.2f} under one that hangs high"
    taken, before = [], toon_photo.taken
    lit = lambda: any(node.type == "LIGHT_PATH" for material in bpy.data.materials if material.name == "clay" for node in material.node_tree.nodes)
    toon_photo.taken = lambda note=None, **how: taken.append(lit())
    try:
        toon_photo.shoot_file(SOURCE, FOLDER / "near", "small", ["frente", "donobusto", "donocorpo", "frente"])
    finally:
        toon_photo.taken = before
    assert taken == [False, True, True, False]


def test_the_keys_of_one_photograph_are_not_the_next_ones():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata([(0, 0, 0)], [], [])
    obj = bpy.data.objects.new("Body", mesh)
    bpy.context.scene.collection.objects.link(obj)
    for name in ("Basis", "faceJaw", "eyeBlinkLeft", "mouthSmileLeft"):
        obj.shape_key_add(name=name)
    keys = mesh.shape_keys.key_blocks
    keys["faceJaw"].value, keys["eyeBlinkLeft"].value = 0.4, 1.0
    toon_photo.set_keys([obj], {"mouthSmileLeft": 0.8})
    assert np.allclose([keys[name].value for name in ("faceJaw", "eyeBlinkLeft", "mouthSmileLeft")], (0.4, 0, 0.8)), "the blink is over, the smile is on, and the jaw is who the person is"


def test_the_pose_of_a_clip():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=SOURCE, disable_bone_shape=True)
    rig = next(obj for obj in bpy.data.objects if obj.type == "ARMATURE")
    foot = lambda: (rig.matrix_world @ rig.pose.bones["LeftFoot"].head).y
    toon_photo.pose(rig, "idle")
    still = foot()
    toon_photo.pose(rig, "walk", 0.25)
    assert abs(foot() - still) > 0.1, "a quarter of the way into the walk the foot is away from where it stands"
    toon_photo.pose(rig, "idle")
    assert abs(foot() - still) < 1e-4, "back in the idle nothing of the walk is left"


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_photo: ok")
