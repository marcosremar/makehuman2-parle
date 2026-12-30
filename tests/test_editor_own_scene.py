"""What of the step `tools/toon_own.py` needs Blender, and the promise it is there for: the file has what the screen showed, to a millimetre. Run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_editor_own_scene.py -- <a finished person.glb> [<result.glb>]`; without a person there is nothing to try and it says so.

The person is opened as the pilot opens it, gets a shape, is written, and read again as a file. Beside it stands what the screen makes of the same file: its points moved by the fields.
Every point of the one has to have one of the other within a millimetre, at rest and in some of its shape keys, and the joints too."""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import toon_glb  # noqa: E402
import toon_own  # noqa: E402

VALUES = {"nose_wide": 0.8, "eyes_big": 0.7, "eyes_high": -0.6, "face_long": 0.5, "legs_long": 1.0, "belly": 0.8, "shoulders_wide": -0.5, "mouth_wide": 0.6, "head_big": 0.4, "thighs": 0.7, "ears_big_left": 0.8,
          "arms_open": 0.5, "feet_big": 0.6, "nose_long": -0.7, "nose_tip_up": 1.0, "mouth_up": 1.0, "lip_upper": 0.9}
KEYS = ("eyeBlinkLeft", "jawOpen", "mouthSmileLeft", "browInnerUp", "eyeLookOutLeft")


def key_of(figure, mesh, name):
    target = mesh.primitive["targets"][mesh.shapes.index(name)]["POSITION"]
    return toon_glb.to_blender(np.einsum("vab,vb->va", mesh.turn, toon_glb.accessor(figure.doc, figure.binary, target).astype(float)))


def on_screen(path, shape, values):
    """{name of a thing: [(points, {key: points}) of each of its pieces]} and the joints, as the editor shows them. Saving joins the pieces of a thing, so they are told apart no further."""
    figure = toon_glb.character(str(path))
    skin, eyes = next(mesh for mesh in figure.meshes if mesh.part == "skin"), toon_glb.gathered(figure.meshes, "eye")
    marks = toon_glb.marks(skin.points, eyes, min(mesh.points[:, 2].min() for mesh in figure.meshes))
    marks.joints = {name: np.asarray(place, float) for name, place in figure.joints.items()}
    clothes = [mesh.points for mesh in figure.meshes if mesh.name.startswith("Outfit")]
    marks = shape.measured(marks, skin.points, skin.triangles, eyes, skin.uv, skin.points + key_of(figure, skin, "jawOpen"), np.concatenate(clothes) if clothes else None, patches=True)
    pieces, out = [(mesh.name, np.asarray(mesh.points, float)) for mesh in figure.meshes], {}
    parts = {"eye": "eyes", "brow": "brows", "lash": "lashes", "cloth": ""}
    part = lambda name, found: parts.get(found, found) or ("top" if "outfit_top" in name.lower() else "bottom" if "bottom" in name.lower() else "worn")
    asked, values = values, shape.held(shape.figure_of([(part(mesh.name, mesh.part), mesh.points, mesh.triangles) for mesh in figure.meshes]), marks, values)
    print("   held back:", {name: round(values[name], 3) for name, value in asked.items() if abs(values[name] - value) > 0.0005} or "nothing")
    steps = [np.zeros_like(points) for _, points in pieces]
    for name, value in values.items():
        for step, more in zip(steps, shape.of_pieces(shape.SLIDERS[name], pieces, marks)):
            step += value * more
    for mesh, (name, points), step in zip(figure.meshes, pieces, steps):
        step = shape.off_globes(points, points + step, marks, values) - points
        keys = {key: points + step + shape.carried(key, points, key_of(figure, mesh, key), marks, values) for key in KEYS if key in mesh.shapes}
        out.setdefault(shape.thing_of(name), []).append((points + step, keys))
    names, at = zip(*marks.joints.items())
    at = np.array(at)
    return out, dict(zip(names, at + shape.step(at, marks, values, "any")))


def far(some, others):
    """How far each of `some` is from the nearest of `others`."""
    from mathutils.kdtree import KDTree
    tree = KDTree(len(others))
    for number, point in enumerate(others):
        tree.insert(point, number)
    tree.balance()
    return np.array([tree.find(point)[2] for point in some])


def main(words):
    if not words:
        print("ok nothing to try: no person was named")
        return
    import toon_pilot
    shape, source = toon_own.fields(), words[0]
    scene = toon_pilot.Scene(source)
    scene.who = {"shape": VALUES}
    toon_own.apply(scene)
    scene.who = None
    scene.finish()
    result = words[1] if len(words) > 1 else str(Path(tempfile.gettempdir()) / "toon-own-test.glb")
    scene.save(result)
    wanted, joints = on_screen(source, shape, VALUES)
    figure = toon_glb.character(result)
    every, there = [], {}
    for mesh in figure.meshes:
        there.setdefault(shape.thing_of(mesh.name), []).append(mesh.points)
    assert set(there) == set(wanted), (sorted(there), sorted(wanted))
    # Nothing of what the screen shows may be missing in the file, and nothing else may be there.
    for name, pieces in wanted.items():
        every.append(far(np.concatenate([points for points, _ in pieces]), np.concatenate(there[name])))
    for mesh in figure.meshes:
        mine = wanted[shape.thing_of(mesh.name)]
        off = np.min([far(mesh.points, points) for points, _ in mine], axis=0)
        every.append(off)
        said = f"{mesh.name}: {1000 * off.mean():.3f} mm, at most {1000 * off.max():.3f}"
        for key in KEYS:
            if key in mesh.shapes:
                now = mesh.points + key_of(figure, mesh, key)
                keyed = np.min([far(now, keys[key]) for _, keys in mine if key in keys], axis=0)
                every.append(keyed)
                said += f"; {key} {1000 * keyed.max():.3f}"
        print("  ", said, flush=True)
    every = np.concatenate(every)
    joint = max(np.linalg.norm(np.asarray(figure.joints[name]) - place) for name, place in joints.items())
    print(f"  all points: {1000 * every.mean():.4f} mm on average, at most {1000 * every.max():.3f}; joints at most {1000 * joint:.4f}")
    assert every.mean() < 0.0002 and every.max() < 0.001 and joint < 0.0005
    print("ok the file has what the screen showed")
    if len(words) < 2:
        Path(result).unlink()


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
