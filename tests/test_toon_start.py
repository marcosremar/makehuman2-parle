"""The clean start (`tools/toon_start.py`): nothing in it came from outside this repository.

    python tests/test_toon_start.py                              what is read while the two are built, and that they are whole
    TOON_COMPARE=<folder> python tests/test_toon_start.py        also: no picture and no mesh of theirs is in that folder

The folder is named by hand on the owner's PC and holds files that must have given nothing (finished characters of others, old bodies, sources): .glb, .obj, .png, .jpg, .webp,
also in folders below it. Without it that part says "skipped". Numpy, scipy and Pillow; no Blender.
"""
import io
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(tempfile.mkdtemp(prefix="toon-start-"))
for word in ("TOON_CLIPS", "TOON_DATA"):
    os.environ.pop(word, None)

# Every file that is opened from here on, the imports of the module among them.
OPENED, LISTENING = set(), [True]
sys.addaudithook(lambda event, args: event == "open" and LISTENING[0] and isinstance(args[0], (str, bytes, os.PathLike)) and OPENED.add(os.fsdecode(args[0])))
sys.path.insert(0, str(ROOT / "tools"))
import toon_start  # noqa: E402

toon_start.main([str(OUT)])
LISTENING[0] = False

import parle_teeth  # noqa: E402
import toon_glb  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

MADE = [OUT / "mulher.glb", OUT / "homem.glb"]
CLOSE, MOST_SHARED = 1e-3, 0.5          # of a mesh brought to size one: how near two points are the same, and how many of ours may be theirs


def meshes(path):
    """[(name, points)] of a .glb or an .obj."""
    if path.suffix.lower() == ".obj":
        rows = [line.split()[1:4] for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.startswith("v ")]
        return [(path.name, np.array(rows, float))] if rows else []
    doc, binary = toon_glb.read(path)
    return [(f"{path.name}:{mesh.get('name', number)}", toon_glb.accessor(doc, binary, one["attributes"]["POSITION"]))
            for number, mesh in enumerate(doc.get("meshes", [])) for one in mesh["primitives"]]


def pictures(path):
    """[(name, RGBA pixels)] of a .glb or a picture."""
    if path.suffix.lower() != ".glb":
        return [(path.name, np.array(Image.open(path).convert("RGBA")))]
    doc, binary = toon_glb.read(path)
    out = []
    for number, image in enumerate(doc.get("images", [])):
        where = doc["bufferViews"][image["bufferView"]]
        data = bytes(binary[where.get("byteOffset", 0):where.get("byteOffset", 0) + where["byteLength"]])
        out.append((f"{path.name}:{image.get('name', number)}", np.array(Image.open(io.BytesIO(data)).convert("RGBA"))))
    return out


def sized(points):
    points = points - points.mean(axis=0)
    return points / np.sqrt((points ** 2).sum(axis=1).mean())


def small(pixels):
    return np.array(Image.fromarray(pixels).resize((64, 64), Image.BILINEAR), float)


def compared(ours, folder):
    """What of the files `ours` is found in the files of `folder`: (what is theirs too, what is the same but made here by rule, how many files were read)."""
    files = sorted(path for path in Path(folder).rglob("*") if path.suffix.lower() in (".glb", ".obj", ".png", ".jpg", ".jpeg", ".webp"))
    teeth = small(np.array(Image.fromarray(np.round(parle_teeth.tooth_map()[..., ::-1] * 255).astype(np.uint8)).convert("RGBA")))
    mine_meshes = [(name, sized(points)) for path in ours for name, points in meshes(path)]
    # A picture of one single colour says nothing about where it came from.
    mine_pictures = [(name, small(pixels)) for path in ours for name, pixels in pictures(path) if pixels.reshape(-1, 4).std(axis=0).max() > 1]
    found, by_rule = [], []
    for path in files:
        if path.suffix.lower() in (".glb", ".obj"):
            for theirs, points in meshes(path):
                tree = cKDTree(sized(points))
                for name, mine in mine_meshes:
                    share = float((tree.query(mine, distance_upper_bound=CLOSE)[0] < CLOSE).mean())
                    if share >= MOST_SHARED:
                        found.append(f"mesh {name}: {share:.0%} of its points are in {theirs}")
        if path.suffix.lower() != ".obj":
            for theirs, pixels in pictures(path):
                other = small(pixels)
                for name, mine in mine_pictures:
                    if np.abs(mine - other).mean() < 2:
                        (by_rule if np.abs(mine - teeth).mean() < 2 else found).append(f"picture {name} is in {theirs}")
    return found, by_rule, len(files)


def test_only_the_repository_is_read():
    ours, python = (str(ROOT) + os.sep, str(OUT) + os.sep), (sys.prefix, sys.base_prefix, sysconfig.get_paths()["stdlib"], "/proc", "/sys", "/etc", "/dev")
    read = {str(Path(path).resolve()) for path in OPENED}
    strange = sorted(path for path in read if not path.startswith(ours) and not path.startswith(python))
    assert not strange, strange
    data = sorted(os.path.relpath(path, ROOT) for path in read if path.startswith(str(ROOT / "data") + os.sep))
    assert data, "nothing of data/ was seen being read: the listener does not hear"
    if (ROOT / ".git").exists():
        kept = set(subprocess.run(["git", "ls-files", "data"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines())
        assert not [path for path in data if path.replace(os.sep, "/") not in kept], "read and not part of the repository"


def test_both_are_whole_with_no_clips_folder():
    for path in MADE:
        doc = toon_glb.read(path)[0]
        assert [clip["name"] for clip in doc["animations"]] == ["idle"], path.name
        assert len(doc["meshes"]) == 5 and len(doc["images"]) == 5 and len(doc["skins"][0]["joints"]) == 71, path.name


def test_the_trunk_stands_over_the_knees():
    # With the joints of the hips at the back of the body every movement carried the trunk 3 cm ahead of the feet.
    for path in MADE:
        body = toon_glb.character(str(path)); at = {name.split(":")[-1]: place for name, place in body.joints.items()}
        behind = {name: at[name][1] - at["LeftLeg"][1] for name in ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "Spine1", "Spine2")}
        assert all(0 < far < 0.015 for far in behind.values()), (path.name, behind)
        assert at["Hips"][2] < at["Spine"][2] < at["Spine1"][2] < at["Spine2"][2] < at["Neck"][2], path.name


def test_the_fingers_of_both_hands_close_to_the_palm():
    # The game puts the turns of the fingers on as they are in the clip: about x, and more than 0 to the palm. With the axes of the left hand the other way round its fingers bent back and the thumb went through the hand.
    for sex in ("male", "female"):
        joints = toon_start.joints_of(toon_start.shaped(sex, True))
        rest, _ = toon_start.rest_of(joints)
        for side, out in (("Left", 1), ("Right", -1)):
            hand = rest[side + "Hand"]
            assert hand[1, 2] < -0.5, (sex, side, "z looks out of the palm")
            for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                bone = f"{side}Hand{finger}1"
                turn = hand.T @ rest[bone]
                assert np.arctan2(turn[2, 1], turn[2, 2]) > 0, (sex, bone)
        for name in rest:
            if name.startswith("LeftHand"):
                mirrored = np.diag((-1, 1, 1)) @ rest[name] @ np.diag((-1, 1, 1))
                assert np.allclose(mirrored, rest[name.replace("Left", "Right")], atol=0.02), (sex, name)


def test_both_eyes_have_a_light():
    """One clear light in the iris of each eye, up on the same side of both. It is painted, so the material must not have a name on which the game lays another one over it."""
    for path in MADE:
        names = [one["name"] for one in toon_glb.read(path)[0]["materials"]]
        assert "Human.low-poly" in names and not set(toon_start.toon_eyes.EYE_NAMES.values()) & set(names), (path.name, names)
        picture = next(pixels for name, pixels in pictures(path) if name.endswith(":start-low-poly"))[..., :3] / 255
        size, middles = picture.shape[0], []
        down, across = (np.mgrid[:size, :size] + 0.5) / size - 0.5
        inside = np.hypot(down, across) < 0.85 * toon_start.toon_eyes.IRIS_UV
        for eye in (picture[:, :size], picture[:, size:]):
            light = inside & (eye.min(axis=2) > 0.9)
            assert 0.004 < light.sum() / inside.sum() < 0.05, (path.name, light.sum() / inside.sum())
            middles.append((across[light].mean(), down[light].mean()))
        assert all(aside < 0 and low < 0 for aside, low in middles) and np.allclose(*middles, atol=0.005), (path.name, middles)


def test_an_oh_is_round():
    for path in MADE:
        at = lambda key: next(mesh.points for mesh in toon_glb.character(str(path), {key: 1.0} if key else None).meshes if mesh.name == "Body")
        eyes = next(mesh.points for mesh in toon_glb.character(str(path)).meshes if mesh.name == "Human.low-poly")
        rest, jaw = at(""), at("jawOpen")
        unit = np.ptp(eyes[:, 0]) - np.ptp(eyes[eyes[:, 0] > 0][:, 0])
        place, fall = (rest - (eyes.min(axis=0) + eyes.max(axis=0)) / 2) / unit, rest[:, 2] - jaw[:, 2]
        # The two lips where they meet: what lies together at rest and the jaw takes apart.
        near = np.flatnonzero((np.abs(place[:, 0]) < 0.6) & (np.abs(place[:, 2] + 0.95) < 0.35) & (rest[:, 1] < rest[np.abs(place[:, 0]) < 0.6][:, 1].min() + 0.6 * unit))
        above, below = np.nonzero((np.linalg.norm(place[near][:, None] - place[near][None], axis=2) < 0.045) & (fall[near][None] - fall[near][:, None] > 0.3 * fall.max()))
        above, below = near[above], near[below]
        wide = np.ptp(place[above, 0])

        def hole(key):
            now = at(key) / unit
            tall = now[above, 2] - now[below, 2]
            return np.ptp(now[above, 0][tall > 0.03]) / wide, np.median(tall[np.abs(place[above, 0]) < 0.06]) / wide

        (oh, high), (oo, low), (ah, _) = hole("viseme_O"), hole("viseme_U"), hole("jawOpen")
        assert oh < 0.6 and high > 0.55 * oh, (path.name, oh, high, "narrow, and nearly as tall as wide: it was a slit of 0.8 by 0.4")
        assert oo < 0.5 and 0.05 < low < high and ah > 0.8, (path.name, oo, low, ah, "and an oo smaller still")


def test_no_teeth_across_an_oo():
    """The hole of an "oo" is small and wants to be dark: the upper row stood right across it. In the middle, where the lips part, no tooth hangs lower than the upper lip."""
    for path in MADE:
        meshes = lambda keys: {"Base_Teeth" if "teeth" in mesh.name else mesh.name: mesh.points for mesh in toon_glb.character(str(path), keys).meshes}
        rest, jaw, now = meshes({}), meshes({"jawOpen": 1.0}), meshes({"viseme_U": 1.0})
        upper = np.abs(jaw["Base_Teeth"] - rest["Base_Teeth"]).max(axis=1) < 1e-5
        assert 0 < upper.sum() < len(upper), path.name
        # The upper lip where it meets the lower one: together at rest, and the jaw takes only the lower one along.
        skin, fall = rest["Body"], rest["Body"][:, 2] - jaw["Body"][:, 2]
        near = np.flatnonzero((np.abs(skin[:, 0]) < 0.006) & (np.abs(skin[:, 2] - rest["Base_Teeth"][:, 2].mean()) < 0.025) & (skin[:, 1] < rest["Base_Teeth"][:, 1].min() + 0.004))
        above, below = np.nonzero((np.linalg.norm(skin[near][:, None] - skin[near][None], axis=2) < 0.003) & (fall[near][None] - fall[near][:, None] > 0.3 * fall.max()))
        lip = now["Body"][near[above], 2].min()
        low = now["Base_Teeth"][upper & (np.abs(rest["Base_Teeth"][:, 0]) < 0.006), 2].min()
        assert low > lip - 0.0005, (path.name, low, lip, "teeth in the hole")


def test_a_mouth_moves_as_the_game_takes_it():
    """The game's own test of an avatar: a shape of the mouth goes 3 to 20 mm, what lies in one place goes one way, no point goes 1.5 mm another way than those beside it, and
    `mouthClose` takes the jaw back and nothing more."""
    for path in MADE:
        doc, binary = toon_glb.read(path)
        mesh = next(mesh for mesh in doc["meshes"] if mesh["name"] == "Body")
        names, one = mesh["extras"]["targetNames"], mesh["primitives"][0]
        rest, faces = toon_glb.accessor(doc, binary, one["attributes"]["POSITION"]), toon_glb.accessor(doc, binary, one["indices"]).astype(int).reshape(-1, 3)
        move = lambda key: toon_glb.accessor(doc, binary, one["targets"][names.index(key)]["POSITION"]).astype(float)
        first, place = np.unique(np.round(rest / 1e-7), axis=0, return_index=True, return_inverse=True)[1:]
        place = place.ravel()
        sides = np.sort(np.concatenate([place[faces[:, [0, 1]]], place[faces[:, [1, 2]]], place[faces[:, [2, 0]]]]), axis=1)
        sides = np.unique(sides[sides[:, 0] != sides[:, 1]], axis=0)
        beside = np.maximum(np.bincount(sides.ravel(), minlength=len(first)), 1)
        for key in ("mouthClose", "mouthPucker", "mouthFunnel", "mouthPressLeft", "mouthPressRight", "mouthRollLower", "mouthRollUpper", "mouthStretchLeft", "mouthStretchRight"):
            step = move(key)
            own, far = step[first], np.linalg.norm(step, axis=1).max()
            assert np.linalg.norm(step - own[place], axis=1).max() < 2e-4, (path.name, key, "tears a seam")
            assert far > 0.003, (path.name, key, far, "too little to be seen")
            if key != "mouthClose":
                mean = np.stack([np.bincount(sides.ravel(), own[sides[:, ::-1].ravel(), part], len(first)) for part in range(3)], axis=1) / beside[:, None]
                stray = np.linalg.norm(own - mean, axis=1).max()
                assert far < 0.02 and stray < 0.0015, (path.name, key, far, stray, "a point goes another way than those beside it")
        close, jaw = move("mouthClose"), move("jawOpen")
        assert (np.linalg.norm(close + jaw, axis=1) < np.linalg.norm(jaw, axis=1) + 1e-4).all() and (np.linalg.norm(close, axis=1) < np.linalg.norm(jaw, axis=1) + 1e-4).all(), path.name


def test_the_back_of_a_mouth_is_dark():
    """The game's own test of a mouth: front teeth and their gum light (over 150 of 255, here 160), molars 4 cm behind them dark (under 75), and nothing black."""
    for path in MADE:
        doc, binary = toon_glb.read(path)
        one = next(mesh for mesh in doc["meshes"] if mesh["name"] == "Base_Teeth" or "teeth" in mesh["name"])["primitives"][0]
        points, spots = toon_glb.accessor(doc, binary, one["attributes"]["POSITION"]), toon_glb.accessor(doc, binary, one["attributes"]["TEXCOORD_0"])
        image = doc["textures"][doc["materials"][one["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
        picture = pictures(path)[image][1][..., :3].astype(float) @ (0.2126, 0.7152, 0.0722)
        high, wide = picture.shape
        light = picture[np.clip((spots[:, 1] * high).astype(int), 0, high - 1), np.clip((spots[:, 0] * wide).astype(int), 0, wide - 1)]
        behind = points[:, 2].max() - points[:, 2]
        front = (behind < 0.004) & (np.abs(points[:, 0]) < 0.008)
        assert front.any() and (behind > 0.04).any(), path.name
        assert light[front].mean() > 160 and light[behind > 0.04].mean() < 75 and light.min() > 12, (path.name, light[front].mean(), light[behind > 0.04].mean(), light.min())


def test_a_copy_is_caught():
    folder = Path(tempfile.mkdtemp(prefix="toon-start-copy-"))
    (folder / "somebody.glb").write_bytes(MADE[0].read_bytes())
    found = compared(MADE[:1], folder)[0]
    assert any(line.startswith("mesh ") for line in found) and any(line.startswith("picture ") for line in found), found


def test_nothing_of_the_folder_to_compare_with():
    folder = os.environ.get("TOON_COMPARE")
    if not folder:
        print("skipped test_nothing_of_the_folder_to_compare_with: TOON_COMPARE names no folder; on the owner's PC give the one with the files that must have given nothing", flush=True)
        return
    assert Path(folder).is_dir(), f"no folder {folder}"
    found, by_rule, many = compared(MADE, folder)
    assert many, f"nothing to compare with in {folder}"
    for line in by_rule:
        print("    the same, but made here by rule (parle_teeth.tooth_map):", line)
    assert not found, "\n  " + "\n  ".join(found)
    print(f"    compared with {many} files", flush=True)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
