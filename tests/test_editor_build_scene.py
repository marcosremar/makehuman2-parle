"""What of `core/toon/build.py` needs Blender: that only some of what a person has is made there, on the head that was kept, and handed over by itself (`some_groups`).

    python tests/test_editor_build_scene.py                                                                  # starts Blender itself (`build.blender`), then reads what came out
    blender -b --factory-startup --python-exit-code 1 -P tests/test_editor_build_scene.py -- <folder>        # its first half alone

The small person of `toon_small.py` goes through the pilot, whose steps are stand-ins here: a skin of another colour, a shirt that takes the skin in and opens it, shoes in which all of
them stands higher, a curl. The second half reads that as the editor does, on the same person as their file has them."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), os.environ.setdefault("TOON_TOOLS", str(ROOT / "tools"))]
import toon_small  # noqa: E402

try:
    import bpy  # noqa: F401
    INSIDE = True
except ImportError:
    INSIDE = False
WHO = {"person": "rio-ana", "look": "casa", "name": "Ana", "base": "ana", "sex": "female", "old": False, "tone": "golden-brown", "eyes": "dark", "brows": {"thick": 1.0}, "beard": None, "hair": {"style": "waves"},
       "worn": {}, "outfit": {"top": {"kind": "tee"}}, "scalp": None}
HIGHER, WAIST = 0.03, 1.2


# ---- in Blender

def stand_ins(ran):
    """The steps, {name: module}: each writes down that it ran."""
    def step(name, does=lambda scene: None):
        return SimpleNamespace(apply=lambda scene: (ran.append(name), does(scene)))

    def skin(scene):
        scene.write_map(scene.body, np.tile(np.float32((0.2, 0.55, 0.3)), (16, 16, 1)))

    def clothes(scene):
        for obj in list(scene.garments):
            scene.remove(obj)
        points = scene.points(scene.body)
        scene.move(scene.body, (np.abs(points[:, 2] - WAIST) < 0.08)[:, None] * np.array((0, 0.006, 0)))
        around, uv, faces = toon_small.tube((0, 0, 1.36), (0, 0, 1.0), (0.17, 0.14), 0)
        cloth = scene.material("Roupa_top", (0.1, 0.3, 0.8))
        scene.add_mesh("Outfit_Top", around, faces.tolist(), uv, cloth, {name: share for name, share in toon_small.along(around[:, 2], [(0.95, "Hips"), (1.25, "Spine")]).items()})
        sole, uv, faces = toon_small.joined([toon_small.box((side * 0.09 - 0.05, -0.13, -HIGHER), (side * 0.09 + 0.05, 0.06, 0.05), 0) for side in (-1, 1)])
        left = (sole[:, 0] > 0).astype(float)
        scene.add_mesh("Footwear", sole, faces.tolist(), uv, cloth, {"LeftFoot": left, "RightFoot": 1 - left})
        # What nobody sees under the shirt goes; the points stay.
        import bmesh
        inside = bmesh.new()
        inside.from_mesh(scene.body.data)
        gone = [face for face in inside.faces if abs((scene.body.matrix_world @ face.calc_center_median()).z - WAIST) < 0.03]
        bmesh.ops.delete(inside, geom=gone, context="FACES_ONLY")
        inside.to_mesh(scene.body.data)
        inside.free()
        for obj in scene.meshes:
            scene.move(obj, np.tile((0.0, 0.0, HIGHER), (len(obj.data.vertices), 1)))
        scene.move_joints({name: place + (0, 0, HIGHER) for name, place in scene.joints().items()})

    def hair(scene):
        # It lies on what is worn: whoever makes it has to find that there.
        top = max(scene.points(obj)[:, 2].max() for obj in scene.garments if obj.name.startswith("Outfit_Top"))
        points, uv, faces = toon_small.ball(scene.marks().crown + (0, 0, 0.02), (0.05, 0.05, 0.04), 12, 8, 0)
        scene.add_mesh("Acc_Hair_Curl", points, faces.tolist(), uv, scene.material("Cabelo", (0.05, 0.03, 0.02)))
        scene.say(f"the shirt ends at {top:.3f}")

    return {"whole": step("whole"), "body": step("body"), "marks": step("marks"), "eyes": step("eyes"), "smile": step("smile"), "skin": step("skin", skin), "clothes": step("clothes", clothes),
            "worn": step("worn"), "hair": step("hair", hair)}


def make(folder):
    import toon_pilot as pilot
    import toon_run
    from core.toon import build
    folder.mkdir(parents=True, exist_ok=True)
    toon_run.CAST, toon_run.OUT, ran = folder, folder / "cadeia", []
    source = Path(toon_small.write(folder / "cast-ana.glb"))
    steps, pilot.somebody = stand_ins(ran), lambda name: dict(WHO)
    pilot.step_module = lambda name, folder=None: steps.get(name)
    times = {}
    for name, groups in (("all", ("head", "clothes", "hair")), ("shirt", ("clothes",)), ("curl", ("hair",))):
        (folder / name).mkdir(exist_ok=True)
        ran.clear()
        began = time.time()
        build.some_groups(pilot, [str(folder / name / "pessoa.glb"), "--as", "ana"], list(groups), str(source))
        times[name] = round(time.time() - began, 1)
        wanted = {"all": ["whole", "body", "marks", "eyes", "smile", "skin", "clothes", "worn", "hair"], "shirt": ["clothes"], "curl": ["worn", "hair"]}[name]
        assert ran == wanted, (name, ran)
        for group in groups:
            assert (folder / name / f"{group}.glb").is_file() and (folder / name / f"{group}.npz").is_file(), (name, group)
    kept = sorted(path.name for path in (folder / "cadeia" / "cache").glob("*-rio-*"))
    assert len(kept) == 4, kept
    # Somebody of another tone, but with the same head: a shirt may be made on this one, a skin not.
    pilot.somebody = lambda name: {**WHO, "tone": "deep", "hair": {"style": "coils"}}
    for groups, wanted in ((["clothes"], ["clothes"]), (["head"], ["eyes", "smile", "skin"])):
        ran.clear()
        (folder / "outra").mkdir(exist_ok=True)
        build.some_groups(pilot, [str(folder / "outra" / "pessoa.glb"), "--as", "ana"], groups, str(source))
        assert [name for name in ran if name not in ("whole", "body", "marks")] == wanted, (groups, ran)
    (folder / "tempos.json").write_text(json.dumps(times), encoding="utf-8")
    print("ok only what was asked for was made", times)


# ---- and what the editor reads

def check(folder):
    from core.toon import build
    build.readily()
    import toon_glb
    from core.toon.figure import Figure
    figure, source = Figure.read(folder / "cast-ana.glb"), toon_glb.read(str(folder / "cast-ana.glb"))
    skin, before = figure.own["skin"][0], figure.own["skin"][0].points.copy()
    out = build.handed(figure, folder / "all" / "clothes.npz")
    top, shoes = out["top"][0], out["shoes"][0]
    # On the figure of the file the pieces stand lower, by what the shoes lift; the shoe says how much that is.
    assert abs(shoes.lift - HIGHER) < 1e-5 and abs(top.points[:, 2].max() - 1.36) < 1e-4 and abs(shoes.points[:, 2].min() + HIGHER) < 1e-4, (shoes.lift, top.points[:, 2].max())
    waist = np.abs(before[:, 2] - WAIST) < 0.08
    tucks, hides = sum(piece.tucks for piece in (top, shoes)), top.hides | shoes.hides
    assert np.abs(tucks - waist[:, None] * (0, 0.006, 0)).max() < 1e-5, np.abs(tucks - waist[:, None] * (0, 0.006, 0)).max()
    assert hides.sum() == (np.abs(before[skin.triangles].mean(axis=1)[:, 2] - WAIST) < 0.03).sum() > 0 and not shoes.hides.any()
    # By itself, on the head that was kept, it is the same shirt.
    again = build.handed(figure, folder / "shirt" / "clothes.npz")["top"][0]
    assert np.abs(again.points - top.points).max() < 1e-5 and np.abs(again.normals - top.normals).max() < 1e-3
    head = build.handed(figure, folder / "all" / "head.npz")
    paint = np.asarray(head["skin"][0].image).reshape(-1, head["skin"][0].image.shape[-1])[:, :3].mean(axis=0) / 255
    assert np.abs(paint - (0.2, 0.55, 0.3)).max() < 0.03 and head["skin"][0].points is skin.points and head["eyes"], paint
    curls = [build.handed(figure, folder / name / "hair.npz")["hair"] for name in ("all", "curl")]
    # Of hair that was made with the new shoes on and of hair that was made on the figure of the file: the same curl on the same head.
    assert all(len(found) == 1 for found in curls) and np.abs(curls[0][0].points - curls[1][0].points).max() < 1e-4, np.abs(curls[0][0].points - curls[1][0].points).max()
    for part, pieces in {**out, **head, "hair": curls[0]}.items():
        figure.put(part, pieces)
    seen = build.laid(figure, {})
    wanted = build.written(folder / "ana.glb", figure, seen, source)
    mean, most = build.far_off(folder / "ana.glb", wanted, figure, seen, build.moments(figure, 3))
    assert mean < 0.001 and most < 0.01 and not build.report_of(folder / "ana.glb", folder / "cast-ana.glb", True)["wrong"], (mean, most)
    print("ok the pieces fit the person of the file")


if __name__ == "__main__":
    if INSIDE:
        make(Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path(tempfile.mkdtemp(prefix="toon-build-")))
    else:
        from core.toon import build as program
        where, begun = Path(tempfile.mkdtemp(prefix="toon-build-")), program.blender()
        if begun is None:
            print("NOT TRIED: there is no Blender on this computer")
            sys.exit()
        done = subprocess.run([str(begun), "-b", "--factory-startup", "--python-exit-code", "1", "-P", __file__, "--", str(where)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\n".join(line for line in done.stdout.splitlines()[-60:] if line.strip()))
        if done.returncode:
            raise SystemExit(f"Blender ended with {done.returncode}\n{done.stderr[-3000:]}")
        check(where)
