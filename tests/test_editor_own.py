#!/usr/bin/env python3
"""
    Tests for tools/toon_own.py, the step that puts the sliders of the editor into the file, without Blender: a scene of numpy arrays with the words the step uses.
    What it leaves is what the screen shows, though the mesh in Blender has its points in another order and once each, and the file has them split at the seams of the map.
    Run: python tests/test_editor_own.py        (with Blender: tests/test_editor_own_scene.py)
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests")]
import test_editor_shape as small  # noqa: E402
import toon_glb  # noqa: E402
import toon_own  # noqa: E402

VALUES = {"nose_wide": 0.8, "eyes_big": 0.6, "eyes_high": -0.7, "face_long": 0.5, "legs_long": 1.0, "belly": 0.7, "shoulders_wide": -0.4, "mouth_wide_left": 0.5, "head_big": 0.3, "of_tomorrow": 0.5}
# So far out that some have to be held back.
FAR = {**VALUES, "nose_long": -1.0, "nose_root": 1.0, "nose_tip_up": 1.0, "mouth_up": 1.0, "lip_upper": 1.0, "chin_long": -1.0, "eyes_apart": -1.0, "nose_bridge_wide": 1.0, "waist_wide": -1.0}


class Scene:
    """As much of `toon_pilot.Scene` as the step asks for."""

    def __init__(self, who):
        marks = small.figure_marks()
        nets, first, triangles = small.pieces(marks), 0, []
        for place, net in nets:
            triangles.append(net + first); first += len(place)
        skin, self.net = np.concatenate([place for place, _ in nets]), np.concatenate(triangles)
        # The jaw takes what is under the lips down; a lid comes down over an eye.
        local = (skin - small.MIDDLE) / small.UNIT
        jaw, lid = np.zeros_like(skin), np.zeros_like(skin)
        jaw[(local[:, 2] < -0.85) & (local[:, 2] > -1.4) & (local[:, 1] < 0.4), 2] = -0.02
        near = (np.abs(local[:, 0] - 0.5) < 0.3) & (np.abs(local[:, 2] - 0.12) < 0.1) & (local[:, 1] < 0.2)
        lid[near, 2] = -0.015
        lot = np.random.default_rng(2)
        glasses = lot.normal(size=(60, 3)) * (0.06, 0.03, 0.01) + small.MIDDLE - (0, 0.05, 0)
        self.table = {"Body": {None: skin, "jawOpen": skin + jaw, "eyeBlinkLeft": skin + lid}, "Human.low-poly": {None: np.concatenate([small.globe(1), small.globe(-1)])}, "Acc_Glasses": {None: glasses[:40]}, "Acc_Glasses.001": {None: glasses[40:]},
                      "Outfit_Top": {None: nets[1][0] * (1.08, 1.08, 1)}}
        self.nets = {"Outfit_Top": nets[1][1]}
        self.meshes = [SimpleNamespace(name=name) for name in self.table]
        self.body, self.eyes, self.garments = self.meshes[0], self.meshes[1], [self.meshes[4]]
        self.who, self.places, self.slid, self.said = who, dict(marks.joints), None, []

    def points(self, obj, key=None): return self.table[obj.name][key].copy()

    def keys(self, obj): return [key for key in self.table[obj.name] if key]

    def shape(self, obj, key): return self.points(obj, key) - self.points(obj)

    def reshape(self, obj, key, step): self.table[obj.name][key] = self.points(obj) + step

    def move(self, obj, step):
        self.table[obj.name] = {key: points + step for key, points in self.table[obj.name].items()}

    def joints(self): return dict(self.places)

    def move_joints(self, places): self.places.update(places)

    def scale_slide(self, bone, times): self.slid = bone, times

    def triangles(self, obj):
        net = self.net if obj.name == "Body" else self.nets.get(obj.name, np.zeros((0, 3), int))
        return net, net

    def map_of(self, corners): return np.zeros((len(corners), 3, 2)) + 0.5

    def say(self, *words): self.said.append(" ".join(map(str, words)))


def on_screen(scene, shape):
    """The same figure as a file has it, split at a hundred seams and in another order, with the marks and the steps of the screen."""
    skin, lot = scene.points(scene.body), np.random.default_rng(9)
    order = lot.permutation(np.r_[np.arange(len(skin)), lot.integers(0, len(skin), 900)])
    back = np.empty(len(skin), int); back[order[::-1]] = np.arange(len(order))[::-1]
    split, net = skin[order], back[scene.net]
    eyes, opened = scene.points(scene.eyes), scene.points(scene.body, "jawOpen")[order]
    lowest = min(scene.points(obj)[:, 2].min() for obj in scene.meshes)
    marks = toon_glb.marks(split, eyes, lowest)
    marks.joints = scene.joints()
    marks = shape.measured(marks, split, net, eyes, np.zeros((len(split), 2)) + 0.5, opened, scene.points(scene.garments[0]), patches=True)
    top = scene.garments[0]
    return marks, order, shape.figure_of([("skin", split, net), ("top", scene.points(top), scene.triangles(top)[0])])


def test_the_file_has_what_the_screen_showed():
    for asked in (VALUES, FAR):
        as_on_screen(asked)


def as_on_screen(asked):
    scene, shape = Scene({"shape": asked}), toon_own.fields()
    before = Scene(None)
    marks, order, whole = on_screen(before, shape)
    toon_own.apply(scene)
    VALUES = shape.held(whole, marks, {name: value for name, value in asked.items() if name in shape.SLIDERS})
    assert (VALUES == {name: value for name, value in asked.items() if name in shape.SLIDERS}) == (asked is not FAR)
    # Two materials, two objects, and one pair of glasses: the lens stays in its frame.
    frame, lens = (before.points(obj) for obj in before.meshes if "Glasses" in obj.name)
    both = np.concatenate([frame, lens])
    worn = np.split(both + shape.stiff(both, shape.step(both, marks, VALUES)), [len(frame)])
    for obj in scene.meshes:
        points = before.points(obj)
        wanted = worn[obj.name.endswith(".001")] if "Glasses" in obj.name else points + shape.step(points, marks, VALUES)
        wanted = shape.off_globes(points, wanted, marks, VALUES)
        assert np.abs(scene.points(obj) - wanted).max() < 1e-6, (obj.name, np.abs(scene.points(obj) - wanted).max())
    assert np.abs(lens + shape.stiff(lens, shape.step(lens, marks, VALUES)) - worn[1]).max() > 1e-4, "each by itself would have gone elsewhere"
    assert np.abs(scene.points(scene.body) - before.points(scene.body)).max() > 0.03
    for key in ("jawOpen", "eyeBlinkLeft"):
        move = shape.carried(key, before.points(scene.body), before.shape(scene.body, key), marks, VALUES)
        assert np.abs(scene.shape(scene.body, key) - move).max() < 1e-6, key
    names = list(scene.places)
    rest = np.array([before.places[name] for name in names])
    assert np.abs(np.array([scene.places[name] for name in names]) - rest - shape.step(rest, marks, VALUES, "any")).max() < 1e-6
    assert scene.slid[0] == "Hips" and scene.slid[1] > 1.05 and any("of_tomorrow" in line for line in scene.said)


def test_nothing_set_nothing_done():
    for who in (None, {}, {"shape": {}}, {"shape": {"nose_wide": 0}}):
        scene, before = Scene(who), Scene(None)
        toon_own.apply(scene)
        assert all(np.array_equal(scene.points(obj), before.points(obj)) for obj in scene.meshes) and scene.slid is None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
