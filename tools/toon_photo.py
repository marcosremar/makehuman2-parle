"""
    License information: data/licenses/makehuman_license.txt

    Photographs of a character, always in the same light, from the same camera and at the same scale, so that two of them can be laid
    side by side. In the first frame of its own idle clip, as the game shows it, and not in the pose of the bind; faces are seen from their
    front only, as there. Run in Blender:

      blender -b --factory-startup -t 4 -P tools/toon_photo.py -- <folder> [--views frente,perfil] <tag>=<file.glb> [...]

    writes <folder>/<tag>-<view>.png. `tools/toon_pilot.py --photos` calls `shoot` on the file it has just written.

    Rendered by Cycles on the processor, some four seconds a photograph: on the card of this machine EEVEE hangs. With TOON_ENGINE=workbench
    in the environment Blender's plain engine takes them instead, in a fraction of a second: enough to see a shape, a fold or a hole while
    working, and nothing to judge a colour, a gloss or a likeness by. The card stops answering now and then: a run that waited CARD_WAIT
    seconds for a picture ends in an error ("Timeout"), and for the next CARD_REST seconds the runs that ask for that engine get Cycles.
"""
import faulthandler
import importlib.util
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toon_glb  # noqa: E402
import toon_people  # noqa: E402
import toon_run  # noqa: E402

SIZE = 440
SAMPLES = 8
ENGINE = os.environ.get("TOON_ENGINE", "cycles").lower()
CARD_WAIT, CARD_REST = 20, 1200
SMILE = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "cheekSquintLeft": 0.4, "cheekSquintRight": 0.4}
BLINK = {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}


def view(aim, way, span, keys=None, clay=False, clip="idle", at=0.0, dark=False):
    """`aim` is what the camera looks at, `way` where it stands from there, `span` how many metres the photograph is wide; `clip` is the
    clip it is taken in and `at` how far into it (0 its first frame, 1 its last). `dark` is the other studio (`OWNER`), where `span` is how many it is high."""
    return SimpleNamespace(aim=aim, way=way, span=span, keys=keys or {}, clay=clay, clip=clip, at=at, dark=dark)


# The studio of the owner's own photographs of the people of Rio (`-body.jpg`, `-busto.jpg`, `-back.jpg`), for ours to be laid beside them. All of it measured on those
# pictures: `size` in pixels; `lens`, how far the camera opens up and down (degrees); the soles stand at `soles` of the height and the highest hair at `crown`;
# of a bust the eyes are seen where they are in the middle of all 43 if one aims `bust` metres from the middle between them (back, up). Theirs is aimed at the middle of the head,
# so one stands up to 5 pixels higher or lower there than another. Those metres and the height of the picture are as many times as large as somebody is larger here than there (`grown`).
# `ground` is where its light comes from, as shares of the height and the width, how far it reaches up, down and aside, how it falls off, and its two colours.
# The light was read off what the 43 wear in their three looks: where a garment is plain, the picture back through the `film` and over the colour of the cloth is the light it stands in there.
# Seven lamps fitted to that were right for cloth and wrong for bare skin: they lit a leg from both sides, and theirs is dark along its edge towards the character's right (a tenth of the light of
# its middle), brightest a little to the left of the middle and still at 0.6 along the other edge. So the skin was asked as well (2026-12-23): legs, arms and heads from edge to edge, 113 of their
# pictures with bare legs, 83 with bare arms, 31 heads. What the light has to be at each place is what our lamps gave there times theirs over ours in the pictures; three grey figures under
# 141 lamps, each by itself, and the least squares gave the seven that come nearest (off by 0.15 of the light of white on legs, 0.30 before; 0.15 on the garments of the body, 0.18 before; 0.10 on
# those of the busts, 0.08 on heads and 0.11 on arms, a hundredth less than before; all 141 would do no better than that). In the finished pictures of two people the light on legs and arms is
# now 20 % off theirs instead of 37, on the heads 12 as before.
# `suns`, the share of light, degrees towards the character's left and up, how soft: two from the front above and one from behind on the left; `lamps`, two before the legs and two over the head,
# those of the left the stronger: the share of light on a wall square to them, metres towards the character's left, ahead of the toes and up, how large. By the squares there would be hardly any
# light from all round, but then hair that hangs behind a neck is black (1 of 255), where the owner's is dark brown and has its shape: so a tenth of the light of white comes from everywhere (`sky`).
# What floor and cloth throw back belongs to it (`studio`): without it necks and the undersides of jaws are half as light as theirs.
# A chest lies in shade towards the character's right (0.4 to 0.7) and stands in 0.9 to 1.0 towards the left, the thighs in 1.2 to 1.4, a forehead in 1.1, a jaw in 0.6 and a neck in 0.4.
# `film` is what the picture makes of the light that comes from a thing (its first row): the second row for red and green, the third for blue. The dark is a little darker,
# the middle brighter, white never brighter than 246 of 255, and blue comes out a sixth stronger from the middle up: so white cloth looks cool there and black does not.
# From 146 plain garments of the 43 people, whose colours `toon_people` tells: 80 % of them are within 7 of 255 by it. With a cool light in its place, as it was before, white
# cloth burnt out, black was blue, and a skin that looked right beside theirs was painted too yellow.
OWNER = SimpleNamespace(size=(713, 870), lens=18.0, soles=0.925, crown=0.055, bust=(0.077, -0.018), ground=(0.742, 0.5, 0.829, 0.655, 0.694, 2.53), dark=(4, 9, 16), light=(64, 67, 76),
                        film=((0, 0.03, 0.08, 0.2, 0.4, 0.65, 0.9, 1.2, 1.7),
                              (0, 0.028, 0.071, 0.2, 0.42, 0.655, 0.843, 0.913, 0.925), (0, 0.028, 0.077, 0.225, 0.465, 0.785, 0.975, 0.988, 0.992)),
                        sky=0.10, suns=((0.224, 0, 45, 20), (0.165, 60, 45, 20), (0.367, 130, 45, 20)),
                        lamps=((1.282, 0.25, 0.62, 0.20, 0.15), (0.374, 0.0, 0.62, 0.45, 0.15), (0.74, -0.50, 0.70, 2.35, 0.15), (1.688, 0.50, 0.70, 2.35, 0.15)))
# (All four lamps are 15 cm lower than they were till 2026-12-25: they had been set by the owner's people while these floated as high over the ground. Ours, who stood on it, had more light from
# below and less from above than theirs: under a jaw and on a throat twice as much.)
# How far ahead of the middle of a body its toes are, and how far behind it the ankles.
TOES, ANKLES = 0.17, 0.017
# How the owner's people stand there: in no clip, but straight and the same on both sides, the feet side by side, the head level. In our idle one foot stands ahead of the other and both
# point aside, and beside theirs our legs looked bent (2026-12-23); the head nods by 2 degrees there, is turned away from the camera of the busts by 2, and a man's leans aside by 3, where
# of theirs none is off by more than one (ten heads, from the corners of the eyes and the mouth and the ears).
# `apart`, how far from the middle each knee is and each ankle (metres). In all 129 pictures the middle of a leg is, from the ankle to the shorts, at 0.050 of the height of a man and at 0.040 of
# a woman's, give or take 0.003. That is of what one sees, and the middle of our legs lies outside of their joints, 6 mm at the ankle and 15 at the knee: with the joints of all the leg at 0.085
# and 0.065 the knees of Diego, Tião and Larissa stood 9 to 11 thousandths of their height too far out, and the legs looked bowed (2026-12-23);
# `toes`, how far the feet turn out; `upper` and `fore`, how the two halves of an arm hang, degrees aside and ahead (a woman's forearms 2 and 6 more than theirs: the hips of ours
# are broader, and hid the hands). The hands are open and half turned, so that one sees their backs and all of the thumb: `palm`, how far the edge with the thumb turns in from straight
# ahead; `curl`, how far the three joints of each finger close more than in idle; `thumb`, how far it stands off the first finger. Drawn by eye: with a palm of 15 and fingers bent at the
# knuckles, as it was, a hand was a fist from the front, and the thumb lay on it.
# `near`, how high the picture of a bust is against a man's: the eyes of 17 women are 1.647 pixels apart there for each millimetre they are apart on the body, give or take 0.008, those of
# 23 men 1.617, give or take 0.007, as if the women's heads stood 3 cm nearer to the camera.
STANDS = {"male": SimpleNamespace(near=1.0, apart=(0.070, 0.078), toes=4, upper=(13.0, -5.0), fore=(9.0, 16.0), palm=45, curl=(5, 20, 12), thumb=20),
          "female": SimpleNamespace(near=0.981, apart=(0.047, 0.057), toes=3, upper=(6.6, -5.0), fore=(12.0, 16.0), palm=45, curl=(5, 18, 12), thumb=20)}
# How our own people (`parle-...`) stand: the feet under the hips and nearly side by side, the arms hanging, the hands relaxed, the fingers half closed, each more than
# the one before, the thumb beside them. `trunk`: how far Hips, Spine, Spine1, Spine2 and Neck bend ahead of the one below (degrees), whatever the clip does: the chest is open and the head
# goes back over it. `most`: with less the hands of a woman with broad hips stood in her jacket and in her skirt, as they do in none of the clips. (Straight as they are at rest they had the head 3 cm farther ahead, and the lamps before the legs shone up over the chest under every chin, 2026-12-25.)
OURS = {"male": SimpleNamespace(near=1.0, apart=(0.086, 0.089), toes=6, upper=(5.0, -5.0), fore=(4.5, 14.0), palm=22, curl=(24, 38, 24), most=9.0, thumb=-65, together=1.0, trunk=(-4, 1, -1, -1, 6)),
        "female": SimpleNamespace(near=1.0, apart=(0.060, 0.064), toes=5, upper=(0.0, -5.0), fore=(3.0, 15.0), palm=20, curl=(20, 34, 22), most=16.0, thumb=-65, together=1.0, trunk=(-4, 1, -1, -1, 6))}

TRUNK = ("Hips", "Spine", "Spine1", "Spine2", "Neck")

# How many degrees farther out than that the arms may hang where hips or a wide hem would have the hands in them, and the air there is between them then (metres).
AWAY, AIR = 12.0, 0.004


FRONT = (0, -1, 0)
VIEWS = {
    "frente": view("face", FRONT, 0.40), "tresquartos": view("face", (0.7, -1, 0.05), 0.40), "perfil": view("face", (1, 0, 0), 0.44), "corpo": view("body", (0.25, -1, 0.05), 1.95),
    "sorriso": view("face", FRONT, 0.40, SMILE), "aa": view("face", FRONT, 0.40, {"viseme_aa": 1.0}), "U": view("face", FRONT, 0.40, {"viseme_U": 1.0}), "piscar": view("face", FRONT, 0.40, BLINK),
    # The ones above are the sheet; these are there for whoever asks.
    "costas": view("face", (0, 1, 0.1), 0.44), "alto": view("face", (0, -0.6, 1), 0.44), "outrolado": view("face", (-0.7, -1, 0.05), 0.40),
    "olhos": view("eyes", FRONT, 0.17), "olhos34": view("eyes", (0.7, -1, 0.05), 0.17), "boca": view("mouth", FRONT, 0.11), "bocaaa": view("mouth", FRONT, 0.11, {"viseme_aa": 1.0}),
    "bocasorriso": view("mouth", FRONT, 0.13, SMILE), "corpofrente": view("body", FRONT, 1.95), "corpolado": view("body", (1, 0, 0), 1.95), "corpocostas": view("body", (0, 1, 0), 1.95),
    # With room for the highest hair and the shoulders: to show somebody, not to measure.
    "busto": view("face", FRONT, 0.52), "busto34": view("face", (0.7, -1, 0.05), 0.52),
    # As the owner's: through a lens, in the dark studio, 713 x 870. From behind the camera stands as far off on the other side and the lamps stay where they are, before the character:
    # of the 43 the soles are 3 pixels higher there and the crown 4, since heels and the back of a head are nearer to it, and the ground is the same to the last point.
    "donocorpo": view("whole", FRONT, None, dark=True), "donobusto": view("bust", (0.52, -0.85, 0), 0.505, dark=True), "donocostas": view("whole", (0, 1, 0), None, dark=True),
    "donocorpo34": view("whole", (0.7, -1, 0), None, dark=True), "donocorpolado": view("whole", (1, 0, 0), None, dark=True),
    # The middle of a face, brows to chin, in that studio, 900 high (`toon_face_target.py --middle`).
    "meio34": view("mid", (0.52, -0.85, 0), 0.20, dark=True), "meiofrente": view("mid", FRONT, 0.20, dark=True), "meiolado": view("mid", (1, 0, 0), 0.20, dark=True), "meiobaixo": view("mid", (0.35, -0.9, -0.45), 0.20, dark=True),
    # Head and shoulders to their ends, the head two fifths of the breadth: how collar, neck and shoulders go over into each other.
    "donoombros": view("bust", FRONT, 0.76, dark=True), "donoombros34": view("bust", (0.52, -0.85, 0), 0.76, dark=True),
    # A head in that studio from the front and from its left side.
    "donofrente": view("bust", FRONT, 0.505, dark=True), "donolado": view("bust", (1, 0, 0), 0.505, dark=True), "donoatras": view("bust", (0, 1, 0), 0.505, dark=True),
    # The body in its clips: a joint out of its place shows when it turns.
    "andando": view("body", (0.7, -1, 0.05), 1.95, clip="walk", at=0.25), "andando2": view("body", (1, 0, 0), 1.95, clip="walk", at=0.75),
    "sentado": view("body", (0.7, -1, 0.05), 1.95, clip="sit", at=0.5), "falando": view("body", (0.25, -1, 0.05), 1.95, clip="talking", at=0.5),
    # The bare shape, in one grey: a map hides a fold, and a fold is taken for a map.
    "argila": view("face", FRONT, 0.40, clay=True), "argila34": view("face", (0.7, -1, 0.05), 0.40, clay=True), "argilaperfil": view("face", (1, 0, 0), 0.44, clay=True)}
SHEET = tuple(VIEWS)[:8]
# What a face does, each at its full weight as the game can ask for it (`toon_face_looks`): the keys by the name of the look; as views "cara-<name>" from the front and "cara34-<name>" in three quarters, "olho-<name>" the left eye alone from its side.
PAIR = lambda name, much=1.0: {f"{name}Left": much, f"{name}Right": much}
# Down as the game shows it: it lowers the lids with the gaze (LID_FOLLOW_PER_RAD in its idle-eyes.ts), the key turns the globes alone.
FACES = {"calmo": {}, "fechados": BLINK, "pisca": {"eyeBlinkLeft": 1.0}, "meio": PAIR("eyeBlink", 0.5), "esquerda": {"eyeLookOutLeft": 1.0, "eyeLookInRight": 1.0}, "direita": {"eyeLookInLeft": 1.0, "eyeLookOutRight": 1.0},
         "cima": PAIR("eyeLookUp"), "baixo": {**PAIR("eyeLookDown", 0.6), **PAIR("eyeBlink", 0.44)}, "sorriso": PAIR("mouthSmile"), "aberta": {"jawOpen": 1.0}, "o": {"viseme_O": 1.0}, "u": {"viseme_U": 1.0}, "ch": {"viseme_CH": 1.0}, "bico": {"mouthPucker": 1.0}, "bravo": {**PAIR("browDown"), **PAIR("mouthFrown", 0.5), **PAIR("eyeSquint", 0.4)}}
for name_, keys_ in FACES.items():
    VIEWS[f"cara-{name_}"], VIEWS[f"cara34-{name_}"] = view("face", FRONT, 0.27, keys_, dark=True), view("face", (0.7, -1, 0.05), 0.27, keys_, dark=True)
    VIEWS[f"olho-{name_}"] = view("eyes", (0.75, -1, 0.10), 0.13, keys_, dark=True)


def points_of(obj, graph):
    """The points of a mesh as the scene shows them now (n x 3, in the world), each with the part it is of (`toon_glb.part_of`)."""
    shown = obj.evaluated_get(graph)
    mesh = shown.to_mesh()
    points = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", points)
    kinds = [toon_glb.part_of(slot.material.name if slot.material else "", obj.name) for slot in obj.material_slots] or [toon_glb.part_of("", obj.name)]
    part = np.full(len(mesh.vertices), kinds[0], dtype=object)
    for polygon in mesh.polygons if len(set(kinds)) > 1 else ():
        part[list(polygon.vertices)] = kinds[min(polygon.material_index, len(kinds) - 1)]
    world = np.array(shown.matrix_world)
    shown.to_mesh_clear()
    return points.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3], part


def clip_named(word):
    """The clip of that name, else the first whose name starts with it, else the plain idle, the one a character stands about in."""
    clips = sorted(bpy.data.actions, key=lambda action: action.name.lower())
    short = lambda action: action.name.lower().split("_")[0]
    for wanted in (word.lower(), "idle"):
        for fits in (lambda action: short(action) == wanted, lambda action: short(action).startswith(wanted), lambda action: wanted in short(action)):
            found = [action for action in clips if fits(action)]
            if found:
                return found[0]
    return None


def pose(rig, word="idle", at=0.0):
    """The character in a clip, `at` of the way into it, from its rest: a bone the clip does not turn would keep the turn of the one before."""
    clip = clip_named(word)
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    if rig.animation_data is None:
        rig.animation_data_create()
    for track in rig.animation_data.nla_tracks:
        track.mute = True
    rig.animation_data.action = clip
    if clip and clip.slots:
        rig.animation_data.action_slot = clip.slots[0]
    first, last = clip.frame_range if clip else (1, 1)
    # Frame 1 and not 0 for the first: it is the one the comparison of the two casts was made in.
    bpy.context.scene.frame_set(max(1, round(first + at * (last - first))))
    bpy.context.view_layer.update()


def closed_fingers(now, place, limb, much=0.85):
    """The fingers of a hand beside each other: each turned by `much` of what it stands aside from the middle one."""
    way = lambda finger: now[limb + "Hand"] @ (place[f"{limb}Hand{finger}3"] - place[f"{limb}Hand{finger}1"]).normalized()
    aim, across = way("Middle"), now[limb + "Hand"] @ (place[limb + "HandIndex1"] - place[limb + "HandPinky1"]).normalized()
    out = {}
    for finger in ("Index", "Ring", "Pinky"):
        own = way(finger)
        off = across * ((own - aim).dot(across) * much)
        out[finger] = own.rotation_difference((own - off).normalized())
    return out


def stand(rig, how, meshes=()):
    """Stands somebody as the owner's people stand for their photographs (`STANDS`), the head as it is at rest: level and straight. What the numbers do not say (the back, the neck, the
    shoulders, the bend of the wrists) is as in the first frame of idle, evened out between the two sides. A pose for the picture alone: no clip is changed, and the one the rig was in
    is let go of, or it would have the bones back as soon as a picture is rendered.

    With the `meshes` of somebody the arms hang as far out as their hips and their clothes ask for, as everybody holds them: the hem of a wide tee had the forearms in it, a full skirt the
    hands (2026-12-23)."""
    stood(rig, how)
    wide = 0.0
    for _ in range(4):
        more = min(in_the_clothes(rig, meshes), getattr(how, "most", AWAY) - wide) if meshes else 0.0
        if more < 0.2:
            break
        wide += more
        stood(rig, SimpleNamespace(**{**vars(how), "upper": (how.upper[0] + wide, how.upper[1]), "fore": (how.fore[0] + wide, how.fore[1])}))
    return wide


def in_the_clothes(rig, meshes):
    """How many degrees farther out the arms would have to hang for all of the forearms and hands to be beside the hips and what is worn over them; 0 if they are."""
    graph, need = bpy.context.evaluated_depsgraph_get(), 0.0
    arm = lambda name: next((side for side in ("Left", "Right") if name.startswith(side) and name[len(side):].startswith(("Arm", "ForeArm", "Hand"))), None)
    lower, rest = {"Left": [], "Right": []}, []
    for obj in meshes:
        points = points_of(obj, graph)[0]
        if len(points) != len(obj.data.vertices) or not obj.vertex_groups:
            continue
        names = [group.name.split(":")[-1] for group in obj.vertex_groups]
        shares = {word: np.zeros(len(points)) for word in ("Left", "Right", "arms")}
        for vertex in obj.data.vertices:
            for group in vertex.groups:
                name = names[group.group]
                side = arm(name)
                if side:
                    shares["arms"][vertex.index] += group.weight
                    if not name.startswith(side + "Arm"):
                        shares[side][vertex.index] += group.weight
        rest.append(points[shares["arms"] < 0.5])
        for side in lower:
            lower[side].append(points[shares[side] > 0.5])
    if not rest or not all(sum(map(len, found)) for found in lower.values()):
        return 0.0
    rest = np.concatenate(rest)
    for side, sign in (("Left", 1), ("Right", -1)):
        points, shoulder = np.concatenate(lower[side]), rig.matrix_world @ rig.pose.bones[next(bone.name for bone in rig.pose.bones if bone.name.endswith(side + "Arm"))].head
        for low in np.arange(points[:, 2].min(), min(points[:, 2].max(), shoulder.z - 0.10), 0.01):
            mine = points[np.abs(points[:, 2] - low - 0.005) < 0.010]
            if not len(mine):
                continue
            beside = (np.abs(rest[:, 2] - low - 0.005) < 0.015) & (rest[:, 1] > mine[:, 1].min() - 0.01) & (rest[:, 1] < mine[:, 1].max() + 0.01) & (sign * rest[:, 0] > 0)
            if beside.any():
                need = max(need, math.degrees(((sign * rest[beside, 0]).max() + AIR - (sign * mine[:, 0]).min()) / (shoulder.z - low)))
    return need


def stood(rig, how):
    """`stand` without a look at what is worn."""
    pose(rig)
    world, bones = rig.matrix_world, {bone.name.split(":")[-1]: bone for bone in rig.pose.bones}
    parent = {name: bone.parent.name.split(":")[-1] if bone.parent else None for name, bone in bones.items()}
    lie = {name: (world @ bone.bone.matrix_local).to_quaternion() for name, bone in bones.items()}
    place = {name: world @ bone.bone.head_local for name, bone in bones.items()}
    # (As high as they are at rest: in the clips of the owner's files whoever stands is lifted 15 cm off the ground.)
    ankles = sum(place[side + "Foot"].z for side in ("Left", "Right")) / 2
    # How idle turns each bone against its parent, as an axis of the world times an angle: evened out with the other side as a mirror shows it.
    turns = {name: Vector((lie[name] @ bone.matrix_basis.to_quaternion() @ lie[name].inverted()).to_exponential_map()) for name, bone in bones.items()}
    twin = {name: name.replace("Left", "Right") if "Left" in name else name.replace("Right", "Left") for name in bones}
    even = {name: (turn + Vector((1, -1, -1)) * turns.get(twin[name], turn)) / 2 for name, turn in turns.items()}
    now, twist, order = {}, {}, sorted(bones, key=lambda name: len(bones[name].parent_recursive))
    along = lambda name, end: (place[end] - place[name]).normalized()
    slanted = lambda side, angles: Vector((side * math.tan(math.radians(angles[0])), -math.tan(math.radians(angles[1])), -1)).normalized()
    # Of a hand as it is turned, the way between two of its joints: along the knuckles to the first finger, or down the fingers.
    way_of = lambda limb, name, end: (now[limb + "Hand"] @ (place[limb + end] - place[limb + name])).normalized()

    for name in order:
        turned = now[name] = now.get(parent[name], Quaternion()) @ Quaternion(even[name])
        side, part = (1, name[4:]) if name.startswith("Left") else (-1, name[5:]) if name.startswith("Right") else (0, name)
        limb = name[:len(name) - len(part)]
        if part == "Head":
            now[name] = Quaternion()
        elif part in TRUNK and getattr(how, "trunk", None):
            now[name] = now.get(parent[name], Quaternion()) @ Quaternion((1, 0, 0), math.radians(how.trunk[TRUNK.index(part)]))
        elif part in ("UpLeg", "Leg"):
            end = limb + {"UpLeg": "Leg", "Leg": "Foot"}[part]
            rest = along(name, end)
            knee, ankle = how.apart
            aside = side * (knee - side * place[name].x if part == "UpLeg" else ankle - knee) / (place[end] - place[name]).length
            lean = math.sqrt((1 - aside ** 2) / (1 - rest.x ** 2))
            now[name] = rest.rotation_difference(Vector((aside, rest.y * lean, rest.z * lean)))
        elif part == "Foot":
            now[name] = Quaternion((0, 0, 1), math.radians(side * how.toes))
        elif part in ("Arm", "ForeArm"):
            way = slanted(side, how.upper if part == "Arm" else how.fore)
            now[name] = (turned @ along(name, limb + {"Arm": "ForeArm", "ForeArm": "Hand"}[part])).rotation_difference(way) @ turned
            if part == "ForeArm":
                edge = now[name] @ Quaternion(even[limb + "Hand"]) @ (place[limb + "HandIndex1"] - place[limb + "HandPinky1"])
                palm = Vector((-side * math.sin(math.radians(how.palm)), -math.cos(math.radians(how.palm)), 0))
                edge, palm = (seen - way * seen.dot(way) for seen in (edge, palm))
                whole = edge.rotation_difference(palm)
                # The turn of the palm runs down the forearm: all of it at the elbow wrung the skin there.
                now[name], twist[limb] = Quaternion().slerp(whole, 0.4) @ now[name], whole.slerp(Quaternion(), 0.4)
        elif part == "Hand":
            now[name] = twist[limb] @ turned
        elif part == "HandThumb1":
            # From the first finger to the way the fingers go is ahead about this axis, on the right hand as on the left: the other way opens it.
            flat = way_of(limb, "HandPinky1", "HandIndex1").cross(way_of(limb, "Hand", "HandMiddle1")).normalized()
            now[name] = Quaternion(flat, math.radians(-how.thumb)) @ turned
        elif part.startswith("Hand") and part[-1] in "123" and "Thumb" not in part:
            now[name] = Quaternion(way_of(limb, "HandPinky1", "HandIndex1"), math.radians(-side * how.curl[int(part[-1]) - 1])) @ turned
            if part[-1] == "1" and part[4:-1] != "Middle" and getattr(how, "together", 0):
                now[name] = now[name] @ (turned.inverted() @ closed_fingers(now, place, limb, how.together)[part[4:-1]] @ turned)
    # A helper turns half as far as the bone below it.
    for name in order:
        for helper, above, below in (("ShoulderHelper", "Shoulder", "Arm"), ("ElbowHelper", "Arm", "ForeArm"), ("WristHelper", "ForeArm", "Hand")):
            limb = name.removesuffix(helper)
            if name.endswith(helper) and limb + below in now:
                now[name] = now[limb + above].slerp(now[limb + below], 0.5)
    foot = place["Hips"].copy()
    for name, end in (("Hips", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot")):
        foot += now[name] @ (place[end] - place[name])
    rig.animation_data.action = None
    for name in order:
        bone, over = bones[name], now.get(parent[name], Quaternion())
        turn = lie[name].inverted() @ over.inverted() @ now[name] @ lie[name]
        bone.matrix_basis = Matrix.LocRotScale(bone.matrix_basis.to_translation(), turn, None)
    # Everybody has the ankles at one place before the lamps: ours stood 4 to 5 cm nearer to them.
    up = world.inverted().to_3x3() @ Vector((0, ANKLES - foot.y, ankles - foot.z))
    bones["Hips"].location = bones["Hips"].bone.matrix_local.to_3x3().inverted() @ up
    bpy.context.view_layer.update()


def grown(person):
    """How many times as large somebody of Rio stands here as on the owner's pictures. The camera of the busts is as near to everybody there, and whoever is under 1.58 m goes up to 1.62 m
    in the game, the whole figure evenly: Camila by a sixth. 1 where the private table that says it is not there."""
    told = importlib.import_module("toon_face").table_of("BODIES", person) if importlib.util.find_spec("toon_face") else None
    return told["stature"] / told["stature own"] if told else 1.0


def ground_of(width, height):
    """The ground of the owner's studio (rows from the bottom x columns x 3, 0..1 as a screen shows it): dark at the top and the edges, lighter behind the knees."""
    middle, across, up, down, aside, fall = OWNER.ground
    y, x = 1 - (np.arange(height)[:, None] + 0.5) / height, (np.arange(width) + 0.5) / width
    far = np.hypot((x - across) / aside, np.where(y < middle, (y - middle) / up, (y - middle) / down))
    return (np.array(OWNER.dark) + np.exp(-far ** fall)[..., None] * (np.array(OWNER.light) - OWNER.dark)) / 255


def on_film(values, back=False):
    """What the owner's pictures show (... x 3, as light) of the light that comes from things; `back`: the light that shows so."""
    light, *shown = OWNER.film
    return np.stack([np.interp(values[..., i], *((of, light) if back else (light, of))) for i, of in enumerate((shown[0], shown[0], shown[1]))], axis=-1)


def put_in(film):
    """Has the scene develop its pictures on that film (`OWNER.film`), or on none."""
    seen = bpy.context.scene.view_settings
    seen.use_curve_mapping = film is not None
    if film is None:
        return
    light, *shown = film
    mapping = seen.curve_mapping
    mapping.use_clip, mapping.extend = False, "HORIZONTAL"
    for curve, of in zip(mapping.curves, (shown[0], shown[0], shown[1])):
        while len(curve.points) > 2:
            curve.points.remove(curve.points[1])
        for point, place in zip(curve.points, ((light[0], of[0]), (light[-1], of[-1]))):
            point.location = place
        for place in zip(light[1:-1], of[1:-1]):
            curve.points.new(*place)
        for point in curve.points:
            point.handle_type = "AUTO_CLAMPED"
    mapping.update()


def dark_studio():
    """The camera and the light of the owner's photographs (`OWNER`)."""
    scene, made = bpy.context.scene, []
    scene.world = bpy.data.worlds.new("dark studio")
    scene.world.use_nodes = True
    tree, linear = scene.world.node_tree, lambda value: np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    width, height = (max(int(size), 1) for size in OWNER.size)
    image = bpy.data.images.new("ground", width, height, float_buffer=True, is_data=True)
    image.pixels.foreach_set(np.concatenate([on_film(linear(ground_of(width, height)), back=True), np.ones((height, width, 1))], axis=2).astype(np.float32).ravel())
    sky, end = tree.nodes["Background"], next(node for node in tree.nodes if node.type == "OUTPUT_WORLD")
    sky.inputs[0].default_value, sky.inputs[1].default_value = (1, 1, 1, 1), OWNER.sky
    # What the camera sees past the character is the picture of the ground, laid on the whole photograph; what lights it is the even sky.
    place, picture, seen, ray, mix = (tree.nodes.new("ShaderNode" + kind) for kind in ("TexCoord", "TexImage", "Background", "LightPath", "MixShader"))
    # Not repeated: the light of its lowest row came in over its highest.
    picture.image, picture.extension = image, "EXTEND"
    for out, into in ((place.outputs["Window"], picture.inputs[0]), (picture.outputs[0], seen.inputs[0]), (ray.outputs["Is Camera Ray"], mix.inputs[0]),
                      (sky.outputs[0], mix.inputs[1]), (seen.outputs[0], mix.inputs[2]), (mix.outputs[0], end.inputs["Surface"])):
        tree.links.new(out, into)
    for share, aside, up, soft in OWNER.suns:
        lamp = bpy.data.lights.new("sun", "SUN")
        # A white wall square to a sun of the energy pi is as bright as white can be.
        lamp.energy, lamp.angle = math.pi * share, math.radians(soft)
        made.append(bpy.data.objects.new("sun", lamp))
        aside, up = math.radians(aside), math.radians(up)
        made[-1].rotation_euler = Vector((math.sin(aside) * math.cos(up), -math.cos(aside) * math.cos(up), math.sin(up))).to_track_quat("Z", "Y").to_euler()
    for share, aside, ahead, up, large in OWNER.lamps:
        lamp = bpy.data.lights.new("lamp", "POINT")
        # What a lamp of so many watts throws on a wall square to it: them over the ball of that size.
        lamp.energy, lamp.shadow_soft_size = math.pi * share * 4 * math.pi * ahead ** 2, large
        made.append(bpy.data.objects.new("lamp", lamp))
        made[-1].location = (aside, -TOES - ahead, up)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type, camera.data.sensor_fit, camera.data.angle_y = "PERSP", "VERTICAL", math.radians(OWNER.lens)
    made.append(camera)
    return camera, made, OWNER.size


def light_studio():
    """The camera and the light of every other photograph: a clear sky and three soft suns, one from the front right, one that fills, one from behind."""
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("studio")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs[0].default_value, sky.inputs[1].default_value = (0.62, 0.66, 0.72, 1), 0.55
    made = []
    for name, energy, turn in (("key", 2.6, (52, 0, -35)), ("fill", 0.8, (65, 0, 50)), ("rim", 1.2, (-60, 0, 20))):
        lamp = bpy.data.lights.new(name, "SUN")
        lamp.energy, lamp.angle = energy, math.radians(12)
        made.append(bpy.data.objects.new(name, lamp))
        made[-1].rotation_euler = [math.radians(angle) for angle in turn]
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type = "ORTHO"
    made.append(camera)
    return camera, made, (SIZE, SIZE)


def studio(card=False, dark=False):
    """The camera, all that was put in the scene for the photographs, and how they are rendered."""
    scene = bpy.context.scene
    camera, made, size = (dark_studio if dark else light_studio)()
    for obj in made:
        scene.collection.objects.link(obj)
    scene.camera = camera
    render = scene.render
    if card:
        render.engine = "BLENDER_WORKBENCH"
        shade = scene.display.shading
        shade.light, shade.color_type, shade.single_color = "STUDIO", "TEXTURE", (0.55, 0.55, 0.55)
        shade.show_cavity, shade.show_shadows, shade.shadow_intensity, shade.background_type = True, True, 0.35, "WORLD"
        scene.world.color = (0.34, 0.37, 0.40)
        scene.display.render_aa = "8"
    else:
        render.engine, scene.cycles.device = "CYCLES", "CPU"
        scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces, scene.cycles.transparent_max_bounces = SAMPLES, True, 3, 12
        # What tells the denoiser the edges (colour and normals) is taken as it comes and not cleaned first: of smooth paint nobody sees it (0.1 % of the pixels differ
        # by more than 10 of 255), and two pictures of a person take 35 s instead of 79 (2026-12-23).
        scene.cycles.denoising_prefilter = "FAST"
        render.use_persistent_data = True
    render.resolution_x, render.resolution_y = size
    render.resolution_percentage = 100
    render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    put_in(OWNER.film if dark else None)
    return camera, made


def card_hung(folder, now):
    """Whether a run was given up on the card a short while ago: the note it wrote before it asked for a picture is still there. A note
    younger than CARD_WAIT is of a run that is still asking."""
    ages = []
    for note in Path(folder).glob("card-*.txt"):
        try:
            ages.append(now - note.stat().st_mtime)
        except OSError:
            # The run it was of has just taken it away.
            continue
    return any(CARD_WAIT < age < CARD_REST for age in ages)


def taken(note=None, **how):
    """One picture. On the card (`note` is the file that says so) the run ends if it does not come: nothing else gets Blender out of it."""
    if note:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text("waiting for a picture of the card", encoding="utf-8")
        faulthandler.dump_traceback_later(CARD_WAIT, exit=True)
    bpy.ops.render.render(**how)
    if note:
        faulthandler.cancel_dump_traceback_later()


def warmed(note):
    """One picture of 32 pixels before the character is put in a pose. The card of this PC hangs more often when the first picture of a
    run shows a pose than when another one came before."""
    render = bpy.context.scene.render
    was, render.resolution_x, render.resolution_y = (render.resolution_x, render.resolution_y), 32, 32
    taken(note)
    render.resolution_x, render.resolution_y = was


def set_keys(meshes, values):
    """Those shape keys at those weights and the rest at none, the traits of the face apart: they are who the person is."""
    for obj in meshes:
        for block in obj.data.shape_keys.key_blocks[1:] if obj.data.shape_keys else ():
            if block.name in values or not block.name.startswith(("face", "nose")):
                block.value = values.get(block.name, 0.0)


def materials_of(meshes):
    return list(dict.fromkeys(slot.material for obj in meshes for slot in obj.material_slots if slot.material))


def let_through(materials, share):
    """Has rays go through these materials by as much as `share` says (0 to 1). It is given what is known of the ray and of the side of the face it meets, and what makes a sum of
    such things. Gives what `both_sides` undoes."""
    changed = []
    for material in materials:
        tree = material.node_tree
        end = next((node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output), None) if tree else None
        if end is None or not end.inputs["Surface"].links:
            continue
        shown = end.inputs["Surface"].links[0].from_socket
        ray, side, clear, mix = added = [tree.nodes.new("ShaderNode" + kind) for kind in ("LightPath", "NewGeometry", "BsdfTransparent", "MixShader")]

        def sum_of(operation, *terms):
            node = tree.nodes.new("ShaderNodeMath")
            added.append(node)
            node.operation = operation
            for socket, term in zip(node.inputs, terms):
                if isinstance(term, bpy.types.NodeSocket):
                    tree.links.new(term, socket)
                else:
                    socket.default_value = term
            return node.outputs[0]

        for out, into in ((share(ray.outputs, side.outputs, sum_of), mix.inputs[0]), (shown, mix.inputs[1]), (clear.outputs[0], mix.inputs[2]), (mix.outputs[0], end.inputs["Surface"])):
            tree.links.new(out, into)
        changed.append((tree, shown, end, added))
    return changed


def fronts_only(meshes):
    """Leaves out the back of every face whose material has one side only, as the game does and Cycles does not: broad locks of hair that
    were inside out looked whole in all our photographs, and dark and torn to a player (2026-12-22). In the shadows too: the game draws
    them from the light, so a face that turns its back to it throws none, and the under side of a lock that lies on another does not
    leave that one black. Gives what `both_sides` undoes."""
    # A ray to the light meets from behind what turns its front to the light: for it the two sides change places.
    turned = lambda ray, side, sum_of: sum_of("ABSOLUTE", sum_of("SUBTRACT", side["Backfacing"], ray["Is Shadow Ray"]))
    return let_through([material for material in materials_of(meshes) if material.use_backface_culling], turned)


# What stands nearer than this over what it would shade throws no shadow on it in the owner's studio (metres).
NEAR = 0.036


def near_shadows_off(materials):
    """Takes away the shadows of what lies close over something. On the owner's pictures a nose throws none on the lip, a lid none on the eye and a hem none on what hangs under it, only a
    chin does on its neck. Ours made a dark patch over the mouth and drew the line between the lips straight and black, and a face that is the same looked older and sad. Gives what
    `both_sides` undoes."""
    return let_through(materials, lambda ray, side, sum_of: sum_of("MULTIPLY", ray["Is Shadow Ray"], sum_of("LESS_THAN", ray["Ray Length"], NEAR)))


# The share of the light on it that thin cotton lets through.
THROUGH = 0.35


def cloth_lets_light_in(materials):
    """Has the light come through what the clothes are made of to what lies inside: no cloth is as tight as the sheet of a shape, and into a wide sleeve on an arm that is held up one looked as
    into a black hole (2027-01-01). Only what lies under its inner side gets that light; its shadow on all else is what it was. Gives what `both_sides` undoes."""
    worn = [material for material in materials if material.name.startswith("Roupa_") and not material.use_backface_culling]
    return let_through(worn, lambda ray, side, sum_of: sum_of("MULTIPLY", sum_of("MULTIPLY", ray["Is Shadow Ray"], side["Backfacing"]), THROUGH))


def both_sides(changed):
    """Puts materials back as they were, the last change first."""
    for tree, shown, end, added in reversed(changed):
        for node in added:
            tree.nodes.remove(node)
        tree.links.new(shown, end.inputs["Surface"])


def shoot(folder, tag, views=None):
    """Photographs the character that is in the scene: the names of the files. The scene is left as it was found, but for the pose."""
    names = list(views or SHEET)
    unknown = [name for name in names if name not in VIEWS]
    if unknown:
        raise SystemExit(f"no view {', '.join(unknown)}; there are {', '.join(VIEWS)}")
    Path(folder).mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
    meshes = [obj for obj in scene.objects if obj.type == "MESH" and obj.find_armature() is rig]
    for obj in scene.objects:
        obj.hide_render = obj.type == "MESH" and obj not in meshes
    for obj in meshes:
        if obj.data.shape_keys:
            obj.data.shape_keys.animation_data_clear()
    card = ENGINE == "workbench"
    if card and card_hung(toon_run.OUT / "cache", time.time()):
        print("PHOTO the card hung a short while ago: by Cycles this time", flush=True)
        card = False
    note = toon_run.OUT / "cache" / f"card-{os.getpid()}.txt" if card else None
    changed = [] if card else fronts_only(meshes)
    dark = VIEWS[names[0]].dark
    # Those of the owner throw no shadow in their studio; ours drew dark lines under the eyes and over the brows, and they read as wrinkles.
    # (Nor does the brim of a cap: it lay between the brows like a smear.)
    glasses = [obj for obj in meshes if obj.name.startswith(("Acc_Glasses", "Acc_Cap"))]
    camera, made = studio(card, dark)
    if card:
        warmed(note)
    clay = bpy.data.materials.new("clay")
    clay.use_nodes = True
    next(node for node in clay.node_tree.nodes if node.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.55, 0.55, 0.55, 1)
    posed, lit, thin = {}, [], []
    # Only who is of Rio has a picture of the owner's to be laid beside.
    person = tag.rsplit("-", 1)[0]
    one = toon_people.PEOPLE.get(person.replace("parle-", "rio-"))
    stance = (OURS if person.startswith("parle-") else STANDS)[one["sex"]] if one else None
    # Over a belly the arms hang farther out.
    out = (toon_people.person(tag) or {}).get("arms_out") if stance and person.startswith("parle-") else None
    if out:
        stance = SimpleNamespace(**{**vars(stance), "most": max(out, stance.most)})
    larger = grown(person) * stance.near if stance else 1.0

    def aims(clip, at, dark):
        """Where the camera looks, by name, with the character in that clip, or standing for the owner's studio."""
        if posed.get("in") != (clip, at, dark):
            if dark and stance:
                stand(rig, stance, meshes)
            else:
                pose(rig, clip, at)
            graph = bpy.context.evaluated_depsgraph_get()
            found = [points_of(obj, graph) for obj in meshes if len(obj.data.vertices)]
            points, part = np.concatenate([entry[0] for entry in found]), np.concatenate([entry[1] for entry in found])
            middle, mouth = points[part == "eye"].mean(axis=0), points[part == "mouth"]
            low, high = points[:, 2].min(), points[:, 2].max()
            tall = (high - low) / (OWNER.soles - OWNER.crown)
            posed.update({"in": (clip, at, dark), "mid": middle - (0, 0, 0.040), "face": middle - (0, 0, 0.015), "eyes": middle, "body": np.array([middle[0], middle[1], (high + low) / 2]),
                          "tall": tall, "whole": np.array([0.0, points[:, 1].mean(), low + (OWNER.soles - 0.5) * tall]), "bust": middle + larger * np.array((0, *OWNER.bust)),
                          "mouth": np.array([middle[0], middle[1], np.median(mouth[:, 2]) if len(mouth) else middle[2] - 0.07])})
        return posed

    files = []
    for name in names:
        shot, start = VIEWS[name], time.time()
        if shot.dark != dark:
            for obj in made:
                bpy.data.objects.remove(obj, do_unlink=True)
            camera, made = studio(card, shot.dark)
            dark = shot.dark
        if dark and not lit and not card:
            both_sides(thin)
            thin, lit = [], near_shadows_off(materials_of(meshes) + [clay])
        elif lit and not dark:
            both_sides(lit)
            lit = []
        if not dark and not thin and not card:
            thin = cloth_lets_light_in(materials_of(meshes))
        set_keys(meshes, {})
        aim = aims(shot.clip, shot.at, shot.dark)[shot.aim]
        set_keys(meshes, shot.keys)
        bpy.context.view_layer.material_override = clay if shot.clay else None
        # The plain engine knows no material put over the others: it is told to paint with one colour.
        scene.display.shading.color_type = "SINGLE" if shot.clay else "TEXTURE"
        way = Vector(shot.way).normalized()
        far = (larger * shot.span if shot.span else posed["tall"]) / 2 / math.tan(math.radians(OWNER.lens) / 2) if dark else 6
        camera.location = Vector(aim) + way * far
        camera.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = shot.span or 1.0
        for obj in glasses:
            obj.visible_shadow = not dark
        scene.render.filepath = str(Path(folder).resolve() / f"{tag}-{name}.png")
        taken(note, write_still=True)
        files.append(scene.render.filepath)
        print("PHOTO", Path(files[-1]).name, f"{time.time() - start:.1f} s", flush=True)
    if note:
        note.unlink(missing_ok=True)
    bpy.context.view_layer.material_override = None
    both_sides(changed + thin + lit)
    set_keys(meshes, {})
    for obj in glasses:
        obj.visible_shadow = True
    for obj in made:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.materials.remove(clay)
    return files


def shoot_file(path, folder, tag, views=None):
    """Photographs a GLB."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
    return shoot(folder, tag, views)


def main(words):
    left, plain, views = list(words), [], None
    while left:
        word = left.pop(0)
        if word == "--views":
            views = left.pop(0).split(",")
        else:
            plain.append(word)
    if len(plain) < 2 or any("=" not in item for item in plain[1:]):
        raise SystemExit("wanted: <folder> [--views a,b] <tag>=<file.glb> [...]")
    for item in plain[1:]:
        tag, path = item.split("=", 1)
        shoot_file(path, plain[0], tag, views)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
