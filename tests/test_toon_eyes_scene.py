"""The eyes step (`tools/toon_eyes.py`) on the small character of `toon_small`: run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_eyes_scene.py`.

What the game asks of the file, eyes that shut one by one, and the same eyes on a head that the body step made bigger. The rules
themselves are in `test_toon_eyes.py`."""
import sys
import tempfile
from pathlib import Path

import bpy  # noqa: F401  (toon_tests runs in Blender what loads it)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_small  # noqa: E402
import toon_eyes  # noqa: E402
import toon_glb  # noqa: E402
import toon_pilot  # noqa: E402

# The small character has a point of the skin every two centimetres, eyes that stand out of its face, two loose panes for lids and no gaze.
# This step is about the skin by the eye: here it gets a skin nearly as fine as the cast's, eyes as deep and as large, the panes inside
# the head, and the keys of the gaze, which the step makes anew.
GAZES = ("eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookOutRight")
_ball, _pane, _parts = toon_small.ball, toon_small.pane, toon_small.parts
toon_small.ball = lambda middle, sizes, around, high, cell, **more: _ball(middle, sizes, 3 * around, 3 * high, cell, **more)
toon_small.pane = lambda across, up, at, cell: _pane(across, up, -0.02 if cell in (1, 2) else at, cell)
toon_small.parts = lambda: [part[:6] + ({name: np.full(part[2].shape, 0.001) for name in GAZES},) if part[0] == "Human.low-poly" else part for part in _parts()]
toon_small.EYE, toon_small.EYE_RADIUS = np.array([0.03, -0.069, 1.60]), 0.0175

FOLDER = Path(tempfile.mkdtemp(prefix="toon-eyes-"))
SOURCE = toon_small.write(FOLDER / "cast-small.glb")


def seen(scene, values):
    """How much of each globe is seen from the front with those shape keys, as the area of the places where a ray meets it first (mm2)."""
    def shape(obj):
        rest = scene.points(obj)
        return rest + sum((much * (scene.points(obj, name) - rest) for name, much in values.items() if name in scene.keys(obj)), np.zeros(3))

    out = []
    for centre, radius in scene.balls():
        line = np.arange(-1.1 * radius, 1.1 * radius, 0.001)
        flat = np.stack([part.ravel() for part in np.meshgrid(centre[0] + line, centre[2] + line)], axis=1)
        deep = [toon_eyes.Front(shape(obj)[:, [0, 2, 1]] * (1, 1, -1), scene.triangles(obj)[0]).look(flat)[2] for obj in (scene.eyes, scene.body, scene.brows)]
        out.append(float((deep[0] > np.maximum(deep[1], deep[2])).sum()))
    return np.array(out)


def opening(look, unit):
    """How large the opening of an eye is by its look, seen from the front (mm2)."""
    share = np.linspace(0, 1, 300)
    aside, up = np.concatenate([toon_eyes.edge(look, unit, share, True), toon_eyes.edge(look, unit, share[::-1], False)]).T
    return abs(np.sum(aside * np.roll(up, -1) - np.roll(aside, -1) * up)) / 2 * 1e6


def test_the_step_on_a_whole_character():
    for sex in ("female", "male"):
        scene = toon_pilot.Scene(SOURCE, sex)
        before = {obj.name: scene.keys(obj) for obj in scene.meshes}
        unit = scene.marks().unit
        toon_eyes.apply(scene)
        look = toon_eyes.look_of(sex)
        for obj in scene.meshes:
            assert scene.keys(obj)[:len(before[obj.name])] == before[obj.name], f"{obj.name}: its shape keys in their order, new ones after them"
            assert np.isfinite(scene.points(obj)).all()
        assert abs(scene.marks().unit - unit) < 1e-4 and all(abs(radius - look["ball"] * unit) < 2e-4 for _, radius in scene.balls()), "the steps after this one find the globes"
        open_, shut = seen(scene, {}), seen(scene, {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0})
        whole = opening(look, unit)
        assert np.allclose(open_, whole, rtol=0.05), f"{sex}: {open_} mm2 of the eyes are seen, not {whole:.0f}"
        assert shut.max() < 0.01 * whole, f"{sex}: shut, {shut} mm2 of the globes come through"
        left = seen(scene, {"eyeBlinkLeft": 1.0})
        assert left[1] < 0.01 * whole and abs(left[0] - open_[0]) < 0.02 * whole, "one eye shuts and the other does not"
        rest = scene.points(scene.eyes)
        for ways, axis, sign in ((GAZES[0:2], 2, 1), (GAZES[2:4], 2, -1), (GAZES[4:6], 0, -1)):
            assert np.allclose(seen(scene, {name: 1.0 for name in ways}), open_, atol=0.02 * whole), f"{sex}: {ways} brings a globe out of its lids"
            for name, mine in zip(ways, (rest[:, 0] > 0, rest[:, 0] < 0)):
                front = np.flatnonzero(mine)[rest[mine][:, 1].argmin()]
                step = scene.points(scene.eyes, name) - rest
                assert sign * step[front][axis] > 0.3 * look["ball"] * unit and not np.abs(step[~mine]).max() > 1e-6, f"{sex}: {name} turns its own eye that way"
        faces, middles = scene.eyes.data.polygons, scene.points(scene.eyes)
        for face in faces:
            assert scene.eyes.data.materials[face.material_index].name == ("Eye_L" if middles[list(face.vertices)][:, 0].mean() > 0 else "Eye_R"), "each eye has the material the game knows it by"
        scene.finish()
        result = str(FOLDER / f"cast-small-{sex}.glb")
        scene.save(result)
        assert toon_glb.report(SOURCE, result), "the file lost something on the way"
        doc, _ = toon_glb.read(result)
        eyes = next(mesh for mesh in doc["meshes"] for node in doc["nodes"] if node.get("mesh") == doc["meshes"].index(mesh) and "low-poly" in node["name"])
        assert sorted(doc["materials"][part["material"]]["name"] for part in eyes["primitives"]) == ["Eye_L", "Eye_R"], "and keeps it in the file"


def test_a_bigger_head_has_the_same_eyes():
    scene = toon_pilot.Scene(SOURCE, "female")
    at = scene.marks()
    scene.warp(lambda points: np.where(points[:, 2:] > at.chin[2], at.chin + (points - at.chin) * 1.15, points))
    unit = scene.marks().unit
    assert abs(unit / at.unit - 1.15) < 0.01
    toon_eyes.apply(scene)
    open_, whole = seen(scene, {}), opening(toon_eyes.look_of("female"), unit)
    assert np.allclose(open_, whole, rtol=0.05), f"the eyes are counted in the face they are on: {open_} mm2, not {whole:.0f}"


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name, flush=True)
print("test_toon_eyes_scene: ok")
