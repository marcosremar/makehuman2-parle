"""The smile step (`tools/toon_smile.py`) on the small character of `toon_small`: run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_smile_scene.py`.

The small character's mouth is one pane, with no lips to find: there the step says so and leaves the keys alone. With the made-up mouth
of `test_toon_smile.py` before its face and its two rows of teeth behind it, the corners go as far as the table says, in metres and under
the scale of the skeleton, the keys of the step and those with the open jaw in them are the only ones that change, the teeth and the tongue come out in their colours with
their shapes, and the file keeps what the game asks for. The rules themselves are in `test_toon_smile.py`."""
import sys
import tempfile
from pathlib import Path

import bpy  # noqa: F401  (toon_tests runs in Blender what loads it)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import test_toon_smile as made  # noqa: E402
import toon_small  # noqa: E402
import toon_glb  # noqa: E402
import toon_pilot  # noqa: E402
import toon_smile  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-smile-"))
PLAIN = toon_small.write(FOLDER / "cast-plain.glb")

# The same character with lips: the made-up face where its own is, its shapes with it, the pane that was its mouth out of the way and still:
# the jaw of a face is one.
UNIT = 2 * toon_small.EYE[0]
FACE = made.made_face(UNIT, toon_small.EYE * (0, 1, 1))
JAW, KITS = FACE.moves["jawOpen"], np.tile((0.0, 0.0, 0.3 * UNIT), (len(FACE.points), 1))
RENEWED = ("mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "viseme_U", "viseme_PP", "mouthFrownLeft", "viseme_aa")
OPENED = {"jawOpen": 1.0, "mouthClose": -1.0, "viseme_kk": 0.8}
SHAPES = {**{key: much * JAW for key, much in OPENED.items()}, **{key: KITS for key in RENEWED}}
TEETH, TEETH_FACES, TEETH_JAW, KIND = made.made_teeth(FACE)
_pane, _parts = toon_small.pane, toon_small.parts


def parts():
    out = []
    for name, material, points, uv, faces, shares, steps in _parts():
        if name == "Body":
            old = len(points)
            flat = toon_small.island(0.5 + 0.4 * made.at(FACE)[:, [0, 2]] / 1.4, 9)
            points, uv, faces = np.concatenate([points, FACE.points]), np.concatenate([uv, flat]), np.concatenate([faces, FACE.triangles + old])
            shares = {bone: np.concatenate([much, np.full(len(FACE.points), float(bone == "Head"))]) for bone, much in shares.items()}
            steps = {key: np.concatenate([np.zeros((old, 3)) if key in SHAPES else steps[key], SHAPES.get(key, 0 * JAW)]) for key in list(steps) + [key for key in SHAPES if key not in steps]}
        if "teeth" in name:
            # Each tooth and each gum has a square of its own on the map, as the kit's have.
            uv, points, faces, shares = np.zeros((len(TEETH), 2)), TEETH, TEETH_FACES, {"Head": np.ones(len(TEETH))}
            for cell, one in enumerate(np.unique(KIND)):
                piece = made.at(FACE, TEETH)[KIND == one][:, [0, 2]]
                uv[KIND == one] = (np.array([cell % 8, cell // 8]) + 0.1 + 0.8 * (piece - piece.min(axis=0)) / np.ptp(piece, axis=0)) / 8
            steps = {"jawOpen": TEETH_JAW, "viseme_aa": 1.2 * TEETH_JAW, "viseme_kk": 0.8 * TEETH_JAW}
        out.append((name, material, points, uv, faces, shares, steps))
    return out


toon_small.pane = lambda across, up, at, cell: _pane(across, up, 0.0 if cell == 3 else at, cell)
toon_small.parts = parts
SOURCE = toon_small.write(FOLDER / "cast-lips.glb")


def opened(path, sex):
    """The character in Blender, with the lining of the made-up mouth, which has no place of its own on the map."""
    scene = toon_pilot.Scene(path, sex)
    inside = FACE.points[FACE.lining]
    far = np.linalg.norm(scene.points(scene.body)[:, None] - inside[None], axis=2).min(axis=1)
    scene.lining = lambda: far < 1e-5
    return scene


def nearest(points, place):
    return int(np.linalg.norm(points - place, axis=1).argmin())


def corner(side):
    return FACE.points[made.corner(FACE, side)]


def test_the_step_on_a_whole_character():
    for sex in ("female", "male"):
        scene = opened(SOURCE, sex)
        was = {(obj.name, key): scene.shape(obj, key) for obj in scene.meshes for key in scene.keys(obj)}
        rest = {obj.name: scene.points(obj) for obj in scene.meshes}
        teeth, tongue = scene.teeth.name, scene.tongue.name
        assert abs(scene.marks().unit - UNIT) < 1e-4
        toon_smile.apply(scene)
        now = {(obj.name, key): scene.shape(obj, key) for obj in scene.meshes for key in scene.keys(obj)}
        added = {(teeth, key) for key in toon_smile.TEETH_AWAY}
        assert [key for key in now if key not in added] == list(was) and added < set(now), "the same keys in the same order, and those the teeth lacked"
        for name, key in was:
            changed = np.abs(now[name, key] - was[name, key]).max() > 1e-6
            assert changed == (key in ((*RENEWED, *OPENED) if name == "Body" else ("viseme_aa",) if name in (teeth, tongue) else ())), f"{sex}: {name} {key} {'changed' if changed else 'is as it was'}"
        cure = now["Body", "jawOpen"] - was["Body", "jawOpen"]
        assert all(np.allclose(now["Body", key] - was["Body", key], much * cure, atol=1e-6) for key, much in OPENED.items() if key != "mouthClose"), "each shape with the jaw in it has its part of the cure of the corners"
        # That one takes the opening back at the lips and leaves the chin where the jaw has it: each place gives back as much of the cure as it takes back of the jaw.
        jaw, back = was["Body", "jawOpen"], was["Body", "mouthClose"]
        taken = np.clip((jaw * back).sum(axis=1) / np.maximum((jaw ** 2).sum(axis=1), (0.01 * np.linalg.norm(jaw, axis=1).max()) ** 2), -1, 0)[:, None]
        given = now["Body", "mouthClose"] - was["Body", "mouthClose"]
        assert np.allclose(given, taken * cure, atol=1e-6), "mouthClose has the cure where it closes, and none on the chin"
        assert all(np.abs(scene.points(obj) - rest[obj.name]).max() < 1e-7 for obj in scene.meshes if obj.name != teeth), "only the teeth have another place at rest"
        for name in (teeth, tongue):
            assert np.allclose(now[name, "viseme_aa"], toon_smile.ROUND["viseme_aa"]["jaw"] * was[name, "jawOpen"], atol=1e-6), "the teeth and the tongue follow the jaw that is in the shape"
        front = np.isin(KIND[[nearest(TEETH, point) for point in rest[teeth]]], (6, 7))
        bite = scene.points(scene.teeth)[front, 2].min() - FACE.middle[2] - UNIT * made.HIGH
        assert abs(bite - UNIT * toon_smile.UPPER_ROW[sex]) < 0.015 * UNIT, f"{sex}: the upper row bites {1000 * bite:.1f} mm over the line of the lips"
        out, _, up = np.array(toon_smile.PULL[sex]) * UNIT
        for side, key in ((-1, "mouthSmileRight"), (1, "mouthSmileLeft")):
            step = now["Body", key][nearest(rest["Body"], corner(side))]
            assert abs(side * step[0] - out) < 0.25 * out and abs(step[2] - up) < 0.25 * up, f"{sex}: the corner goes by {1000 * step} mm, not {1000 * out:.1f} out and {1000 * up:.1f} up"
        scene.finish()
        result = str(FOLDER / f"cast-lips-{sex}.glb")
        scene.save(result)
        assert toon_glb.report(SOURCE, result), "the file lost something on the way"
        # And what the game reads is that smile, on teeth of that colour.
        still, smiling = (toon_glb.gathered(toon_glb.character(result, shapes).meshes, "skin") for shapes in (None, {"mouthSmileLeft": 1.0}))
        step = (smiling - still)[nearest(still, corner(1))]
        assert abs(step[0] - out) < 0.25 * out and abs(step[2] - up) < 0.25 * up, f"{sex}: in the file the corner goes by {1000 * step} mm"
        written = toon_pilot.Scene(result, sex)
        assert set(toon_smile.TEETH_AWAY) < set(written.keys(written.teeth))
        for obj, colour in ((written.teeth, toon_smile.TOOTH), (written.tongue, toon_smile.TONGUE)):
            # The front of each, which is what the light falls on; both get darker towards the throat.
            texels = written.read_map(obj)[:, :, :3].reshape(-1, 3)
            lightest = texels[texels.sum(axis=1) >= np.quantile(texels.sum(axis=1), 0.99)]
            assert np.abs(np.median(lightest, axis=0) - colour).max() < 0.04, f"{obj.name} is {np.median(lightest, axis=0)}, not {colour}"
        lit = [material for material in toon_glb.read(result)[0]["materials"] if "emissiveTexture" in material]
        assert len(lit) == 2 and all(np.allclose(material["emissiveFactor"], toon_smile.GLOW, atol=1e-3) for material in lit), "a little light of their own, by their own maps"


def test_a_bigger_head_has_a_bigger_smile():
    steps = []
    for size in (1.0, 1.15):
        scene = opened(SOURCE, "female")
        at = scene.marks()
        grown = lambda points: np.where(points[:, 2:] > at.chin[2], at.chin + (points - at.chin) * size, points)
        scene.warp(grown)
        toon_smile.apply(scene)
        steps.append(scene.shape(scene.body, "mouthSmileLeft")[nearest(scene.points(scene.body), grown(corner(1)[None])[0])])
    assert np.allclose(steps[1], 1.15 * steps[0], atol=0.06 * np.linalg.norm(steps[0])), f"{1000 * steps[0]} mm, and on the bigger head {1000 * steps[1]}"


def test_a_face_with_no_lips_is_left_as_it_is():
    scene = toon_pilot.Scene(PLAIN, "male")
    was = {key: scene.shape(scene.body, key) for key in scene.keys(scene.body)}
    toon_smile.apply(scene)
    assert all(np.array_equal(scene.shape(scene.body, key), step) for key, step in was.items())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("test_toon_smile_scene: ok")
