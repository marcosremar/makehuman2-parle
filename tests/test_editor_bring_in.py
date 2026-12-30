"""Things from outside (`core/toon/bring_in.py`): what is no good is refused in a sentence and nothing of it is run or opened, and what is good is brought to size and place, lies off
the skin, and goes along with the sliders and the clips. The files are made here."""
import json
import struct
import warnings

import editor_small
import numpy as np
import toon_small
from editor_small import FOLDER as OUT

from core.toon import bring_in, build, places
from core.toon.bring_in import Refused
from core.toon.figure import Figure, Shaped, shape_rules
from core.toon.person import Person
from core.toon.workshop import Workshop

places.tools()

FROM = OUT / "de-fora"
FROM.mkdir()
# Somebody else's body, larger than the small person, who holds the arms half down: where the joints are, under the names of another program.
OTHER = {"Bip01": (0, 0, 1.05), "Bip01_Spine1": (0, 0, 1.3), "Bip01_Neck": (0, 0, 1.6), "Bip01_Head": (0, 0, 1.68), "Bip01_L_Clavicle": (0.04, 0, 1.52), "Bip01_L_UpperArm": (0.21, 0, 1.52),
         "Bip01_L_Forearm": (0.41, 0, 1.32), "Bip01_L_Hand": (0.60, 0, 1.13), "Bip01_R_Clavicle": (-0.04, 0, 1.52), "Bip01_R_UpperArm": (-0.21, 0, 1.52), "Bip01_R_Forearm": (-0.41, 0, 1.32),
         "Bip01_R_Hand": (-0.60, 0, 1.13), "Bip01_L_Thigh": (0.11, 0, 1.0), "Bip01_L_Calf": (0.11, 0, 0.54), "Bip01_L_Foot": (0.11, 0, 0.09), "Bip01_R_Thigh": (-0.11, 0, 1.0),
         "Bip01_R_Calf": (-0.11, 0, 0.54), "Bip01_R_Foot": (-0.11, 0, 0.09)}


def shirt():
    """A shirt with short sleeves for that body: (points, map, triangles, the joint each point follows)."""
    trunk = toon_small.tube((0, 0, 1.56), (0, 0, 1.0), (0.17, 0.13), 0, turns=20, rows=10)
    trunk[0][:, :2] *= np.interp(trunk[0][:, 2], (1.40, 1.52, 1.56), (1.0, 0.9, 0.55))[:, None]
    pieces, of = [trunk], [np.where(trunk[0][:, 2] > 1.2, "Bip01_Spine1", "Bip01")]
    for side, sign in (("L", 1), ("R", -1)):
        points, uv, faces = toon_small.tube((sign * 0.13, 0, 0), (sign * 0.38, 0, 0), (0.065, 0.065), 1, turns=12, rows=6)
        # The sleeve hangs half down from the shoulder, as the arm does.
        turn = np.radians(45) * sign
        x, z = points[:, 0] - sign * 0.21, points[:, 2]
        points = np.stack([sign * 0.21 + x * np.cos(turn) + z * np.sin(turn), points[:, 1], 1.52 - x * np.sin(turn) + z * np.cos(turn)], axis=1)
        pieces.append((points, uv, faces)), of.append(np.where(x * sign > -0.02, f"Bip01_{side}_UpperArm", f"Bip01_{side}_Clavicle"))
    return *toon_small.joined(pieces), np.concatenate(of)


def cloth(colour=(40, 90, 200)):
    pixels = np.zeros((32, 32, 3), np.uint8)
    pixels[:] = colour
    pixels[::8] = 255
    return toon_small.png(pixels)


def glb(path, points, uv, triangles, name="Shirt", of=None, joints=None, scale=1.0, image=None, change=None):
    """A GLB as other programs write one: y up, whatever `scale` it counts in, with a skeleton (`joints`, `of`: which one each point follows) or without. `change` spoils its JSON."""
    binary, doc = bytearray(), {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0}], "meshes": [], "accessors": [], "bufferViews": [],
                                "materials": [{"name": "Cloth", "pbrMetallicRoughness": {"roughnessFactor": 0.7}}], "buffers": [{}]}

    def stored(values, kind, code):
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": code, "count": len(values), "type": kind})
        binary.extend(values.tobytes())
        return len(doc["accessors"]) - 1

    file = lambda places_: (scale * toon_small.to_file(places_)).astype(np.float32)
    stroke = {"attributes": {"POSITION": stored(file(points), "VEC3", 5126), "TEXCOORD_0": stored(np.float32(uv), "VEC2", 5126)}, "indices": stored(np.uint16(triangles).reshape(-1, 1), "SCALAR", 5123), "material": 0}
    if joints:
        names = list(joints)
        numbers = np.zeros((len(points), 4), np.uint8)
        numbers[:, 0] = [names.index(one) for one in of]
        stroke["attributes"].update(JOINTS_0=stored(numbers, "VEC4", 5121), WEIGHTS_0=stored(np.float32(np.eye(4)[np.zeros(len(points), int)]), "VEC4", 5126))
        at = file(np.array(list(joints.values())))
        binds = np.tile(np.eye(4, dtype=np.float32), (len(at), 1, 1))
        binds[:, 3, :3] = -at
        doc["skins"] = [{"joints": list(range(1, len(at) + 1)), "inverseBindMatrices": stored(binds.reshape(-1, 16), "MAT4", 5126)}]
        doc["nodes"][0]["skin"] = 0
        doc["nodes"] += [{"name": name_, "translation": place.tolist()} for name_, place in zip(names, at.astype(float))]
        doc["scenes"][0]["nodes"] = list(range(len(doc["nodes"])))
    doc["meshes"].append({"primitives": [stroke]})
    if image:
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(image)})
        binary.extend(image)
        doc.update(images=[{"bufferView": len(doc["bufferViews"]) - 1, "mimeType": "image/png"}], textures=[{"source": 0}])
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    binary.extend(b"\0" * (-len(binary) % 4))
    doc["buffers"][0]["byteLength"] = len(binary)
    if change:
        change(doc)
    told = json.dumps(doc).encode()
    told += b" " * (-len(told) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(told) + len(binary)) + struct.pack("<I4s", len(told), b"JSON") + told + struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    return path


def obj(path, points, uv, triangles, name="shirt", scale=1.0, more=""):
    lines = [more, f"o {name}", *(f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in scale * toon_small.to_file(points)), *(f"vt {u:.5f} {1 - v:.5f}" for u, v in uv)]
    path.write_text("\n".join([*lines, *(f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in np.asarray(triangles) + 1)]), encoding="utf-8")
    return path


def bare():
    """The small person, of whom the skin under the clothes is known."""
    figure = Figure.read(editor_small.GLB)
    figure.bare = skin = figure.own["skin"][0]
    # Their left arm is drawn inside out: here it matters where the outside is.
    arm = (skin.points[skin.triangles][:, :, 0] > 0.15).all(axis=1) & (np.abs(skin.points[skin.triangles][:, :, 2] - 1.38) < 0.05).all(axis=1)
    skin.triangles[arm] = skin.triangles[arm][:, ::-1].copy()
    # They have no fingers: where those would begin.
    for side, sign in (("Left", 1), ("Right", -1)):
        for finger, y in (("Index", -0.03), ("Middle", -0.01), ("Pinky", 0.03)):
            figure.joints[f"{side}Hand{finger}1"] = np.array([sign * 0.70, y, 1.38])
    return figure


def refused(path):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bring_in.read(path)
    except Refused as why:
        assert why.why[0] in bring_in.SAID and bring_in.SAID[why.why[0]][0].format(**why.why[1])
        return why.why[0]
    raise AssertionError(f"{path.name} was taken")


def off_the_skin(figure, piece):
    """How far each point of a piece stands off the skin, on whatever limb: less than nothing inside of it. (Not where the arm begins: there a sleeve goes into the shirt.)"""
    body, points = bring_in.body_of(figure), np.asarray(piece.points, float)
    points = points[np.abs(np.abs(points[:, 0]) - 0.17) > 0.04]
    return bring_in.Skin(body).under(points, np.ones((len(points), len(bring_in.NAMES_OF))))[0]


def test_what_is_read():
    points, uv, faces, of = shirt()
    thing = bring_in.read(glb(FROM / "Blue Shirt.glb", points, uv, faces, "Outfit", of, OTHER, 100.0, cloth()))
    assert len(thing.parts) == 1 and thing.kind == "top" and thing.parts[0].kind is None, "the file says that it is a shirt, its mesh does not"
    part = thing.parts[0]
    assert np.abs(part.points - 100 * points).max() < 0.01 and len(part.triangles) == len(faces) and part.image.shape == (32, 32, 3) and part.rough == 0.7
    assert np.abs(thing.joints["Bip01_L_Forearm"] - 100 * np.array(OTHER["Bip01_L_Forearm"])).max() < 0.01
    words = {bring_in.joint_of(name) for name in ("mixamorig:LeftForeArm", "forearm.L", "lowerarm_l", "J_Bip_L_LowerArm", "Bip01_L_Forearm", "Left elbow")}
    assert words == {"LeftForeArm"}, words
    assert [bring_in.joint_of(name) for name in ("Pelvis", "spine_02", "calf_r", "RightToeBase", "Head", "HeadTop_End", "thumb_01_l", "Wing")] == ["Hips", "Spine", "RightLeg", "RightToe", "Head", "HeadTop", "other", "other"]
    assert [bring_in.kind_of(name) for name in ("Wolf3D_Outfit_Bottom", "RunningShoes", "Chapéu de palha", "Cube.001", "Wolf3D_Head")] == ["bottom", "shoes", "hat", None, "person"]
    # An OBJ with its materials beside it: the picture is found by its name, wherever it is said to lie.
    (FROM / "cor.png").write_bytes(cloth())
    (FROM / "camisa.mtl").write_text("newmtl pano\nKd 0.5 0.5 0.5\nmap_Kd C:\\Users\\somebody\\textures\\cor.png\n", encoding="utf-8")
    other = bring_in.read(obj(FROM / "camisa.obj", points, uv, faces, "camisa", 100.0, "mtllib camisa.mtl\nusemtl pano"))
    assert other.kind == "top" and np.abs(np.sort(other.parts[0].points, axis=0) - np.sort(100 * points, axis=0)).max() < 0.01 and other.parts[0].image is not None
    # What is kept is the same thing, and the file is not needed any more.
    name = bring_in.keep(thing)
    (FROM / "Blue Shirt.glb").unlink()
    back = bring_in.kept(name)
    assert name.startswith("blue-shirt-") and np.abs(back.parts[0].points - part.points).max() < 0.01 and (back.parts[0].image == part.image).all() and back.joints.keys() == thing.joints.keys()
    assert bring_in.keep(thing) == name


def test_a_file_from_outside_is_not_trusted():
    points, uv, faces, of = shirt()
    good = lambda name, change=None, **more: glb(FROM / f"{name}.glb", points, uv, faces, change=change, **more)

    def said(path, *way, value):
        def change(doc):
            for step in way[:-1]:
                doc = doc[step]
            doc[way[-1]] = value
        return good(path, change)

    broken = {"ends early": lambda path: path.write_bytes(good("ends").read_bytes()[:900]), "no glb": lambda path: path.write_bytes(b"MZ" + bytes(200)), "empty file": lambda path: path.write_bytes(b""),
              "longer than it is": lambda path: path.write_bytes(good("longer").read_bytes()[:8] + struct.pack("<I", 2 ** 31) + good("longer").read_bytes()[12:])}
    for name, write in broken.items():
        path = FROM / f"{name}.glb"
        write(path)
        assert refused(path) == "broken", name
    assert refused(said("far off", "accessors", 0, "byteOffset", value=10 ** 9)) == "broken"
    assert refused(said("before the start", "bufferViews", 0, "byteOffset", value=-64)) == "broken"
    assert refused(said("too many", "accessors", 0, "count", value=2 ** 40)) == "too_many"
    assert refused(said("more than there are", "accessors", 2, "count", value=3 * len(faces) + 9000)) == "broken"
    assert refused(said("another kind", "accessors", 0, "componentType", value=9)) == "broken"
    assert refused(said("no such mesh", "nodes", 0, "mesh", value=7)) == "broken"
    assert refused(said("its own child", "nodes", 0, "children", value=[0])) == "broken"
    assert refused(good("round and round", lambda doc: doc["nodes"].extend([{"children": [2]}, {"children": [1]}]))) == "broken"
    assert refused(said("packed", "extensionsRequired", value=["KHR_draco_mesh_compression"])) == "packed"
    assert refused(said("elsewhere", "buffers", 0, "uri", value="file:///C:/Windows/win.ini")) == "elsewhere"
    assert refused(good("no numbers", None, scale=float("nan"))) == "broken"
    assert refused(good("nothing in it", lambda doc: doc.update(nodes=[{}]))) == "empty"
    wrong = np.array(faces)
    wrong[0, 0] = 60000
    assert refused(glb(FROM / "points at nothing.glb", points, uv, wrong)) == "broken"
    (FROM / "run.py").write_text("raise SystemExit('it was run')")
    assert refused(FROM / "run.py") == "other_kind"
    # A picture that says it is as large as a town is not unpacked, and one that is none is left out; the shirt comes all the same.
    town = bytearray(cloth())
    town[16:24] = struct.pack(">II", 60000, 60000)
    for image in (bytes(town), b"\x89PNG\r\n\x1a\n" + bytes(40), b"<svg onload=x>"):
        assert bring_in.read(glb(FROM / "picture.glb", points, uv, faces, image=image)).parts[0].image is None
    # An OBJ opens nothing outside of its own folder, and says no number of a point that is not there.
    (OUT / "secret.png").write_bytes(cloth())
    (FROM / "fora.mtl").write_text("newmtl pano\nmap_Kd ../secret.png\n", encoding="utf-8")
    assert bring_in.read(obj(FROM / "fora.obj", points, uv, faces, more="mtllib fora.mtl\nusemtl pano")).parts[0].image is None
    for text, why in (("v 1 2 3\nf 1 2 3", "broken"), ("v 1 2 x\nf 1 1 1", "broken"), ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -9 1 2", "broken"), ("", "empty"), ("v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3", "broken")):
        (FROM / "estranho.obj").write_text(text, encoding="utf-8")
        assert refused(FROM / "estranho.obj") == why, text
    before = bring_in.MOST_TRIANGLES, bring_in.MOST_BYTES
    try:
        bring_in.MOST_TRIANGLES = 100
        assert refused(good("large")) == "too_many" and refused(obj(FROM / "large.obj", points, uv, faces)) == "too_many"
        bring_in.MOST_BYTES = 1000
        assert refused(good("large")) == "too_big"
    finally:
        bring_in.MOST_TRIANGLES, bring_in.MOST_BYTES = before
    # A document asks for what is kept, and for nothing else on this computer.
    for name in ("../secret", "C:/Windows/win", "", "nobody-knows-it", None, "x" * 300):
        try:
            bring_in.kept(name)
            raise AssertionError(f"{name} was opened")
        except Refused as why:
            assert why.why[0] == "gone"


def test_a_shirt_made_for_somebody_else():
    """With its skeleton: from arms half down to arms held out, from a large body to a small one; and it stays on whatever that one does."""
    points, uv, faces, of = shirt()
    figure = bare()
    name = bring_in.keep(bring_in.read(glb(FROM / "shirt.glb", points, uv, faces, "Shirt", of, OTHER, 100.0, cloth())))
    pieces, notes = bring_in.worn_on("top", {"thing": name}, figure)
    top = pieces[0]
    low, high = top.points.min(axis=0), top.points.max(axis=0)
    # The shoulders of the small person are at 1.38 and the arms go straight out; their trunk is 12 cm wide to each side.
    assert 1.38 < high[2] < 1.52 and 0.8 < low[2] < 1.1 and np.abs(low[0] + high[0]) < 0.01 and 0.22 < high[0] < 0.45, (low, high)
    sleeve = top.points[top.points[:, 0] > 0.24]
    assert np.abs(sleeve[:, 2].mean() - 1.38) < 0.02 and np.ptp(sleeve[:, 2]) < 0.2, "the sleeve goes along the arm"
    assert off_the_skin(figure, top).min() > 0.002, off_the_skin(figure, top).min()
    assert bring_in.Worn(name, "top", {"thing": name}, figure).made_for(top.points)[0], "its own joints were not found"
    assert not {"loose_fit", "no_picture"} & {word for word, _ in notes}
    skin = figure.own["skin"][0].points
    hidden = np.asarray(top.hides)
    assert hidden[(np.abs(skin[:, 2] - 1.2) < 0.05) & (np.abs(skin[:, 0]) < 0.2)].all(), "nobody sees the skin of the belly under it"
    assert not hidden[(skin[:, 2] > 1.55) | (np.abs(skin[:, 0]) > 0.5) | (skin[:, 2] < 0.6)].any(), "head, hands and legs are to be seen"
    figure.put("top", pieces)
    # In the clips, and with sliders: it goes along, and no skin comes through.
    shaped = Shaped(figure, shape_rules().SLIDERS)
    span, start = next((span, piece) for piece, span, _ in figure.whole.spans if piece is top)
    for values in ({}, {"belly": 1.0}, {"legs_long": 0.8, "shoulders_wide": 0.8}):
        seen = build.laid(figure, values)
        told = build.through_in(figure, seen, build.moments(figure, 4))
        assert told["part"] != "top" or told["cm2"] < 1.5, (values, told)
        if values:
            assert np.abs(shaped.at(values)[0][span] - top.points).max() > 0.004, "it did not follow"
    # Wider, higher and in another colour, as somebody wants it.
    wide = bring_in.worn_on("top", {"thing": name, "size": 1.2, "up": 3, "colour": [200, 40, 40]}, figure)[0][0]
    assert np.ptp(wide.points[:, 1]) > 1.1 * np.ptp(top.points[:, 1]) and abs(wide.points[:, 2].max() - top.points[:, 2].max() - 0.03) < 0.02, (np.ptp(wide.points, axis=0), np.ptp(top.points, axis=0), wide.points[:, 2].max(), top.points[:, 2].max())
    assert wide.image[4, 4, 0] > 2 * wide.image[4, 4, 2] and top.image[4, 4, 2] > 2 * top.image[4, 4, 0]


def test_a_shirt_without_a_skeleton():
    """An OBJ that counts in inches: nobody says where its shoulders are, so the figure is put into it."""
    points, uv, faces, _ = shirt()
    figure = bare()
    name = bring_in.keep(bring_in.read(obj(FROM / "jumper.obj", points, uv, faces, "pullover", 39.37)))
    top = bring_in.worn_on("top", {"thing": name}, figure)[0][0]
    low, high = top.points.min(axis=0), top.points.max(axis=0)
    assert 1.36 < high[2] < 1.54 and 0.8 < low[2] < 1.15 and 0.2 < high[0] < 0.5, (low, high)
    sleeve = top.points[top.points[:, 0] > 0.25]
    assert len(sleeve) and np.abs(sleeve[:, 2].mean() - 1.38) < 0.03 and off_the_skin(figure, top).min() > 0.002


def test_what_goes_on_the_head_and_into_the_hand():
    figure = bare()
    marks = figure.marks
    # A cap: half a ball with a peak, half a metre large, somewhere in space.
    crown = toon_small.ball((3, 2, 1), (0.25, 0.29, 0.22), 20, 8, 0, last=np.pi / 2)
    name = bring_in.keep(bring_in.read(glb(FROM / "cap.glb", *crown[:2], crown[2], "Cap")))
    hat = bring_in.worn_on("hat", {"thing": name}, figure)[0][0]
    skin = figure.own["skin"][0].points
    skull = skin[skin[:, 2] > marks.middle[2] + 0.9 * marks.unit]
    assert hat.name == "Acc_Hat" and hat.part == "worn" and 0 < hat.points[:, 2].max() - marks.crown[2] < 0.035
    assert np.ptp(hat.points[:, 0]) > np.ptp(skull[:, 0]) and hat.points[:, 2].min() > marks.middle[2] and abs(hat.points[:, 0].mean() - marks.middle[0]) < 0.006
    head = figure.bones.names.index("Head")
    assert (hat.bones[np.arange(len(hat.bones)), hat.weights.argmax(axis=1)] == head).all()
    hair = [piece for piece in figure.pieces if piece.part == "hair"]
    pressed = bring_in.under_the_hat(hair, [hat], figure)
    assert max(piece.points[:, 2].max() for piece in pressed) < hat.points[:, 2].max() < max(piece.points[:, 2].max() for piece in hair)
    # Glasses: before the eyes, as wide as the head.
    frame = toon_small.box((-7, -0.5, -2), (7, 0.5, 2), 0)
    name = bring_in.keep(bring_in.read(glb(FROM / "oculos.glb", *frame[:2], frame[2], "Glasses")))
    glasses = bring_in.worn_on("glasses", {"thing": name}, figure)[0][0]
    assert abs(glasses.points[:, 2].mean() - marks.middle[2]) < 0.02 and glasses.points[:, 1].max() < marks.middle[1] and 0.1 < np.ptp(glasses.points[:, 0]) < 0.2
    # A stick, counted in millimetres, in the left hand; it goes where the hand goes.
    stick = toon_small.box((0, 0, 0), (24, 24, 900), 0)
    name = bring_in.keep(bring_in.read(obj(FROM / "stick.obj", *stick[:2], stick[2], "stick")))
    held = bring_in.worn_on("held", {"thing": name, "side": "Left"}, figure)[0][0]
    hand = figure.joints["LeftHand"]
    long = np.linalg.norm(held.points.max(axis=0) - held.points.min(axis=0))
    assert 0.5 < long < 1.2 and np.linalg.norm(held.points.min(axis=0) / 2 + held.points.max(axis=0) / 2 - hand) < 0.6
    figure.put("worn", [held])
    clip = next(clip for clip in figure.clips)
    span = next(span for piece, span, _ in figure.whole.spans if piece is held)
    of = figure.bones.names.index("LeftHand")
    for at in (0.0, 0.4):
        pose = figure.pose(clip, at)
        there = figure.posed(pose)[span]
        back = (np.linalg.inv(pose[of]) @ np.vstack([there.T, np.ones(len(there))]))[:3].T
        assert np.abs(back - held.points).max() < 1e-4


def test_in_the_document():
    """Said in the document of a person, made by the workshop as any other piece: a dress takes the trousers away, and who can not wear a thing keeps what they have on."""
    points, uv, faces, of = shirt()
    figure = bare()
    name = bring_in.keep(bring_in.read(glb(FROM / "vestido.glb", points, uv, faces, "Dress", of, OTHER)))

    class Shirts:
        READS = {"top": ("outfit.top",), "bottom": ("outfit.bottom",)}

        @staticmethod
        def make(part, person, figure, quick=True):
            return list(figure.own[part])

    makers = bring_in.along({"top": Shirts, "bottom": Shirts})
    start = Person.start("cast-ana")
    shop, person = Workshop(figure, start, makers), start.copy()
    assert set(shop.makers) == {"top", "bottom", "shoes", "hair", "worn"} and not shop.wanted(person)
    person.set("brought.top", {"thing": name, "kind": "dress"})
    assert set(shop.wanted(person)) == {"top", "bottom"}
    for part in shop.wanted(person):
        shop.put(part, person, shop.make(part, person))
    assert [piece.name for piece in figure.worn["top"]] == ["Outfit_Top"] and figure.worn["bottom"] == [] and figure.worn["top"][0].hides is not None
    assert isinstance(bring_in.notes(person, figure).get("top"), list)
    person.set("brought.top", None)
    assert all(shop.ready(part, person) for part in shop.wanted(person)) and not figure.worn
    # Of this one nobody knows the skin under the clothes, and of a thing that is gone nobody knows anything: they keep what they have on, and the window says why.
    old = Figure.read(editor_small.GLB)
    shop = Workshop(old, start, makers)
    for told, why in (({"thing": name}, "no_bare"), ({"thing": "gone-0000000000"}, "gone")):
        person.set("brought.top", told)
        assert [piece.name for piece in shop.make("top", person)] == [piece.name for piece in old.own["top"]]
        assert bring_in.notes(person, old)["top"][0][0] == why, bring_in.notes(person, old)
    assert all(len(pair) == 2 and all(pair) for pair in (*bring_in.SAID.values(), *bring_in.KINDS.values()))


if __name__ == "__main__":
    editor_small.run(globals())
