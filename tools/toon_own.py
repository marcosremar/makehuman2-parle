"""
    License information: data/licenses/makehuman_license.txt

    The last step of the pilot (`toon_pilot`): the shape somebody gave a person with the sliders of the editor, put on the finished figure in Blender. The document of the person
    has it as `shape`, {slider: value from -1 to 1}, and `libras_hands` if the hands are the larger ones for sign language; without either the step does nothing.

    It is the same thing the screen does, by the same rules (`core/toon/shape.py`): the same fields on the same points, with the marks read off the same figure. So the file has what
    the screen showed, and there is no second set of rules to keep in step.

    It comes LAST, after the hair. The screen starts from a finished person, clothes and hair and all, and moves everything by one field. Were the shape there before the steps of the
    clothes, the hair and what is worn, these would make other pieces: a shirt is cut to the body it finds, a lock starts where the skin is. They would fit, but they would not be what the
    screen showed, and the marks that the sliders go by would be read off a figure that is half finished. The price is that a piece is stretched with the body instead of cut anew; the
    fields are made for that (what lies over the skin stays over it).

    Where many sliders stand far out some are held back a little, so that no skin turns over (`shape.held`), and no lid goes into its eye (`shape.off_globes`): here as on the screen.

    What goes: every mesh at rest; every shape key, so that a lid still shuts and a mouth opens as far as before (`shape.carried`); the joints, each bone keeping its heading, so every
    clip turns it as before; the slide of the hips in the clips, for longer legs take longer steps. Glasses, hats and the like are not bent but moved, turned and sized as a whole.
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

import toon_glb

HERE = Path(__file__).resolve()


def fields():
    """`core/toon/shape.py`, beside the folder of the tools (or where TOON_CORE says): loaded by its path, for the package round it is the window's and not for Blender."""
    places = [Path(os.environ["TOON_CORE"])] if os.environ.get("TOON_CORE") else []
    path = next(root / "core" / "toon" / "shape.py" for root in (*places, HERE.parents[1]) if (root / "core" / "toon" / "shape.py").exists())
    spec = importlib.util.spec_from_file_location("fields_of_the_editor", path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def values_of(scene, shape):
    """{slider: value} of this person: the word `shape` of their entry, or of the document (JSON) that TOON_DOCUMENT names, with the larger hands if it says `libras_hands`."""
    who = getattr(scene, "who", None) or {}
    if not who.get("shape") and not who.get("libras_hands") and os.environ.get("TOON_DOCUMENT"):
        who = json.loads(Path(os.environ["TOON_DOCUMENT"]).read_text(encoding="utf-8"))
    # `Scene.save` has the file say it.
    scene.hands = shape.HANDS if who.get("libras_hands") else 1.0
    values = {name: float(value) for name, value in (who.get("shape") or {}).items() if value}
    return shape.for_libras(values) if who.get("libras_hands") else values


def whole_of(scene, shape):
    """The figure as `shape.held` looks at it: the meshes with what each is, as the screen names them (`core/toon/figure.py`, `part_of`)."""
    words = (("footwear", "shoes"), ("shoes", "shoes"), ("bottom", "bottom"), ("outfit", "top"), ("apron", "top"), ("badge", "top"))
    def part(obj):
        found = "skin" if obj is scene.body else toon_glb.part_of("", obj.name)
        return found if found != "cloth" else next((part for word, part in words if word in obj.name.lower()), "worn")
    return shape.figure_of([(part(obj), scene.points(obj), scene.triangles(obj)[0]) for obj in scene.meshes if len(scene.points(obj))])


def marks_of(scene, shape):
    """The marks as the screen has them (`Figure.marks`): read off the points by the same functions."""
    body = scene.points(scene.body)
    lowest = min(scene.points(obj)[:, 2].min() for obj in scene.meshes if len(scene.points(obj)))
    at = toon_glb.marks(body, scene.points(scene.eyes), lowest)
    at.joints = scene.joints()
    triangles, corners = scene.triangles(scene.body)
    opened = scene.points(scene.body, "jawOpen") if "jawOpen" in scene.keys(scene.body) else None
    clothes = [scene.points(obj) for obj in scene.garments if obj.name.startswith("Outfit")]
    return shape.measured(at, body, triangles, scene.points(scene.eyes), map_of(scene, corners), opened, np.concatenate(clothes) if clothes else None, patches=True)


def map_of(scene, corners):
    """Where each corner of each triangle of the body lies on the map (t x 3 x 2, as the file has it: v from above)."""
    if hasattr(scene, "map_of"):
        return scene.map_of(corners)
    layer = scene.body.data.uv_layers.active
    flat = np.empty(2 * len(layer.uv), np.float32)
    layer.uv.foreach_get("vector", flat)
    return (flat.reshape(-1, 2)[corners] * (1, -1) + (0, 1)).astype(float)


def apply(scene):
    shape = fields()
    values = values_of(scene, shape)
    if not values:
        scene.say("no slider is set")
        return
    unknown = [name for name in values if name not in shape.SLIDERS]
    if unknown:
        scene.say("nobody knows the sliders", ", ".join(unknown), "(left out)")
    marks = marks_of(scene, shape)
    values = shape.held(whole_of(scene, shape), marks, {name: value for name, value in values.items() if name not in unknown})
    objects = [obj for obj in scene.meshes if len(scene.points(obj))]
    pieces = [(obj.name, scene.points(obj)) for obj in objects]
    kinds = [shape.spot_of(points, marks).kind for _, points in pieces]
    steps = shape.unbent(pieces, [shape.step(points, marks, values, kind) for (_, points), kind in zip(pieces, kinds)])
    for obj, (name, points), kind, step in zip(objects, pieces, kinds, steps):
        step = shape.off_globes(points, points + step, marks, values) - points
        moves = {} if shape.is_stiff(shape.thing_of(name)) else {key: shape.carried(key, points, scene.shape(obj, key), marks, values, kind) for key in scene.keys(obj)}
        scene.move(obj, step)
        for key, move in moves.items():
            scene.reshape(obj, key, move)
    names, at = zip(*marks.joints.items())
    at = np.array(at, float)
    scene.move_joints(dict(zip(names, at + shape.step(at, marks, values, "any"))))
    times = shape.slide_times(marks, values)
    if abs(times - 1) > 1e-6:
        scene.scale_slide("Hips", times)
    scene.say(f"{len(values)} sliders; the hips slide {times:.3f} times as far")
