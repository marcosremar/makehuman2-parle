"""The clothes step (`tools/toon_clothes.py`) in Blender: run with
`blender -b --factory-startup --python-exit-code 1 -P tests/test_toon_clothes_scene.py`.

The made-up person of `toon_dressed.py` with the head of the small character of `toon_small`, whose skeleton is moved into that body,
written the way the files of the cast are: the top in three meshes and what is on the legs in two, under a skeleton with a scale of its own.
What must hold: the old clothes are gone and one mesh stands for each under the names the game knows, hung on the same bones and with maps of
its own; the skin goes in under the cloth and nowhere else, and every shape key with it; the file comes out whole; and who wears no top, or whose outfit names one garment, gets
what it names. How the cloth is cut is in the tests of the garments (`test_toon_tops.py` and its sisters)."""
import functools
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bpy  # noqa: F401  (toon_tests runs in Blender what loads it)
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import toon_dressed as made  # noqa: E402
import toon_small  # noqa: E402
import toon_body  # noqa: E402
import toon_clothes  # noqa: E402
import toon_glb  # noqa: E402
import toon_photo  # noqa: E402
import toon_pilot  # noqa: E402
import toon_tailor  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-clothes-"))
MATERIAL = {"Outfit_Top": "Roupa_top", "Outfit_Bottom": "Roupa_bottom", "Footwear": "Roupa_shoes"}
# The skeleton of the small character with its joints where the made-up person has them; toes, each right after its foot as a file has them; and the whole
# spine, which the body step measures a trunk by.
PLACES = {**{name: tuple(place) for name, place in made.JOINTS.items()}, "HeadTop_End": (0, 0, 1.70)}
for side, sign in (("Left", 1), ("Right", -1)):
    PLACES[f"{side}Hand"] = (sign * 0.40, -0.01, 1.03)
_bones = dict(toon_small.BONES)
toon_small.BONES.clear()
for bone, (parent, _, turn) in _bones.items():
    toon_small.BONES[bone] = ("Spine2" if parent == "Spine" else parent, PLACES[bone], turn)
    if bone == "Spine":
        toon_small.BONES.update({"Spine1": ("Spine", (0, 0, 1.18), (5, 0, 0)), "Spine2": ("Spine1", (0, 0, 1.26), (0, 0, 0))})
    if bone.endswith("Foot"):
        toon_small.BONES[bone[:-4] + "ToeBase"] = (bone, PLACES[bone[:-4] + "ToeBase"], (90, 0, 0))
_parts = toon_small.parts


def written(name, sex, without=()):
    """The person as a file of the cast, `without` the garments of these names."""
    look = made.person(sex)

    def dressed():
        hung = lambda part: {bone: part.weights[:, number] for number, bone in enumerate(made.JOINTS)}
        flat = lambda points, cell: toon_small.island(0.5 + 0.4 * points[:, [0, 2]] / (0.5, 1.8), cell)
        for part, material, points, uv, faces, shares, steps in _parts():
            if part.startswith(("Outfit_", "Footwear")):
                continue
            if part == "Body":
                # Of the small character only the head and what is on it, the first four squares of its map; of the person all below the chin.
                own = np.floor(uv[faces[:, 0]] * 4).astype(int) @ (1, 4) < 4
                # Torn as in the files of the cast: without the faces that `prepared` has put into the notches.
                torn, count = look.skin.triangles[:len(look.skin.triangles) - len(look.mend)], len(look.skin.points)
                # The map of a skin has a seam: front and back lie on squares of their own, and on it each point is there twice. Here it goes through the widest notch.
                corners, notch = look.skin.points[torn], look.skin.points[look.mend][:, :, 1]
                seam = notch[np.ptp(notch, axis=1).argmax()].mean()
                skin = SimpleNamespace(points=np.tile(look.skin.points, (2, 1)), triangles=torn + count * (corners[:, :, 1].mean(axis=1) > seam)[:, None],
                                       weights=np.tile(look.skin.weights, (2, 1)))
                neck = corners[:, :, 2].max(axis=1) < 1.49
                old, faces = len(points), np.concatenate([faces[own], skin.triangles[neck] + len(points)])
                points, uv = np.concatenate([points, skin.points]), np.concatenate([uv, flat(skin.points[:count], 4), flat(skin.points[count:], 5)])
                mine = hung(skin)
                # The end of an arm is a hand, which the body step keeps out of the chest.
                for side, sign in (("Left", 1), ("Right", -1)):
                    far = sign * skin.points[:, 0] > 0.39
                    mine = {**{bone: np.where(far, 0.0, much) for bone, much in mine.items()}, f"{side}Hand": far.astype(float)}
                shares = {bone: np.concatenate([shares.get(bone, np.zeros(old)), mine.get(bone, np.zeros(len(skin.points)))]) for bone in {**shares, **mine}}
                steps = {key: np.concatenate([step, np.tile((0.0, 0.0, 0.002), (len(skin.points), 1))]) for key, step in steps.items()}
                used, faces = np.unique(faces, return_inverse=True)
                points, uv, faces = points[used], uv[used], faces.reshape(-1, 3)
                shares, steps = {bone: much[used] for bone, much in shares.items()}, {key: step[used] for key, step in steps.items()}
            yield part, material, points, uv, faces, shares, steps
        for word, garment in (("Outfit_Top", look.top), ("Outfit_Bottom", look.bottom), ("Footwear", look.shoes)):
            if word in without:
                continue
            piece = toon_tailor.pieces_of(garment) if word != "Footwear" else np.zeros(len(garment.points), int)
            for number in range(piece.max() + 1):
                some = np.flatnonzero(piece == number)
                own = np.full(len(piece), -1)
                own[some] = np.arange(len(some))
                faces = garment.triangles[piece[garment.triangles[:, 0]] == number]
                points = garment.points[some]
                last = f".{number:03d}" if number else ""
                yield (word + last, MATERIAL[word] + last, points, flat(points, number), own[faces],
                       {bone: much[some] for bone, much in hung(garment).items()}, {})

    toon_small.parts = lambda: list(dressed())
    path = toon_small.write(FOLDER / f"cast-{name}.glb")
    toon_small.parts = _parts
    return path, look


def test_the_step_on_a_whole_character():
    for name, sex, most in (("lucia", "female", 9600), ("carlos", "male", 13600)):
        path, look = written(name, sex)
        scene = toon_pilot.Scene(path, sex)
        assert sum(obj.name.startswith("Outfit_Top") for obj in scene.garments) == 3 and sum(obj.name.startswith("Outfit_Bottom") for obj in scene.garments) == 2
        rest, keys = scene.points(scene.body), {key: scene.shape(scene.body, key) for key in scene.keys(scene.body)}
        spots = lambda: np.array([loop.uv for loop in scene.body.data.uv_layers.active.data])
        faces, mend, uv = scene.triangles(scene.body), toon_clothes.gathered(scene).mend, spots()
        others = {obj.name: scene.points(obj) for obj in scene.meshes if obj not in scene.garments and obj != scene.body}
        toon_clothes.apply(scene)
        assert sorted(obj.name for obj in scene.garments) == ["Footwear", "Outfit_Bottom", "Outfit_Top"], [obj.name for obj in scene.garments]
        assert not [obj.name for obj in bpy.data.objects if obj.name.startswith(("Outfit_", "Footwear")) and obj not in scene.garments], "nothing of the old clothes is left"
        step = scene.points(scene.body) - rest
        now, uv_now = scene.triangles(scene.body), spots()
        same = lambda triangles: set(map(tuple, np.sort(triangles, axis=1).tolist()))
        assert len(mend) and len(now[0]) == len(faces[0]) + len(mend) and same(now[0]) == same(faces[0]) | same(mend), "the skin has the faces that close its notches"
        assert (rest[mend][:, :, 2] < made.JOINTS["Neck"][2] + 0.02).all(), "and none over the neck: the mouth is an open edge too"
        # A new face lies in one island of the map, though its corners may belong to two: from one to the other it lay over the half of the map, and of the face painted there.
        where = np.full((len(rest), 2), np.nan)
        where[faces[0].ravel()] = uv[faces[1].ravel()]
        assert (np.ptp(np.floor(4 * where[mend]), axis=1) > 0).any(), "some notch goes over the seam of the map"
        long = lambda some: np.linalg.norm(some - np.roll(some, 1, axis=1), axis=2).max(axis=1)
        wide, old = long(uv_now[now[1]]) / long(rest[now[0]]), {tuple(face): spots_ for face, spots_ in zip(np.sort(faces[0], axis=1).tolist(), uv[faces[1]].sum(axis=1))}
        fresh = np.array([tuple(face) not in old for face in np.sort(now[0], axis=1).tolist()])
        assert fresh.sum() == len(mend) and wide[fresh].max() < 4 * np.median(wide), wide[fresh].max() / np.median(wide)
        assert all(np.abs(old[tuple(sorted(face))] - spots_).max() < 1e-6 for face, spots_ in zip(now[0][~fresh], uv_now[now[1][~fresh]].sum(axis=1))), "the others stay"
        far = np.linalg.norm(step, axis=1)
        assert (far > 1e-4).sum() > 40 and far.max() < 0.0225 and far[rest[:, 2] > 1.48].max() < 1e-7, "skin goes in under the cloth; the head stays"
        for key, was in keys.items():
            assert np.abs(scene.shape(scene.body, key) - was).max() < 1e-6, f"{key} is the same step from where the skin now is"
        assert all(np.abs(scene.points(obj) - others[obj.name]).max() < 1e-7 for obj in scene.meshes if obj.name in others)
        for obj in scene.garments:
            points, (triangles, _) = scene.points(obj), scene.triangles(obj)[:2]
            assert np.isfinite(points).all() and len(np.unique(triangles)) == len(points), f"{obj.name}: every point is in a face"
            assert [material.name for material in obj.data.materials] == [MATERIAL[obj.name]], "the names of the old ones, which the file had"
            maps = [node.image for node in obj.data.materials[0].node_tree.nodes if node.type == "TEX_IMAGE"]
            assert len(maps) == 2 and all(image.size[0] in (256, 512) for image in maps), "a map of colours and one of the relief"
            groups = {group.index: group.name for group in obj.vertex_groups}
            assert set(groups.values()) <= {bone.name for bone in scene.rig.data.bones}
            for vertex in obj.data.vertices:
                shares = [group.weight for group in vertex.groups if group.weight > 0]
                assert 1 <= len(shares) <= 4 and abs(sum(shares) - 1) < 1e-3, (obj.name, shares)
            # A place is where the pattern was laid: the cloth stays where the old one was, but shorts and trousers go up under the top as high as it needs.
            old = {"Outfit_Top": look.top, "Outfit_Bottom": look.bottom, "Footwear": look.shoes}[obj.name].points
            high = old.max(axis=0) + 0.09
            if obj.name == "Outfit_Bottom":
                hem = next(scene.points(other) for other in scene.garments if other.name == "Outfit_Top")[:, 2].min()
                assert hem + 0.02 < points[:, 2].max() < hem + 0.04, (name, points[:, 2].max() - hem, "under the top, and no higher")
                high[2] = hem + 0.04
            assert (points.min(axis=0) > old.min(axis=0) - 0.04).all() and (points.max(axis=0) < high).all(), obj.name
        count = sum(len(scene.triangles(obj)[0]) for obj in scene.garments)
        assert count < most, count
        scene.finish()
        result = str(FOLDER / f"out-{name}.glb")
        scene.save(result)
        assert toon_glb.report(path, result), "the file lost something on the way"


def test_the_shoes_stay_in_the_trousers_after_the_body_step():
    # The two steps as the chain runs them: the first narrows the trouser legs and leaves the shoes with their socks as they are.
    path, look = written("carlos", "male")
    scene = toon_pilot.Scene(path, "male")
    leg = lambda: scene.points(scene.bottom) if hasattr(scene, "bottom") else np.concatenate([scene.points(obj) for obj in scene.garments if obj.name.startswith("Outfit_Bottom")])
    wide = lambda points: np.ptp(points[(points[:, 0] > 0) & (np.abs(points[:, 2] - points[:, 2].min() - 0.03) < 0.02)], axis=0)[0]
    was = wide(leg())
    toon_body.apply(scene)
    assert wide(leg()) < 0.97 * was, "the legs of the trousers are narrower at the hem"
    # Painting takes the most of the time, and here it is the shapes that count: small maps.
    whole = toon_clothes.cut_and_painted
    toon_clothes.cut_and_painted = functools.partial(whole, size=256)
    try:
        toon_clothes.apply(scene)
    finally:
        toon_clothes.cut_and_painted = whole
    parts = {obj.name: SimpleNamespace(points=scene.points(obj), triangles=scene.triangles(obj)[0]) for obj in scene.garments}
    for sign in (1, -1):
        half = lambda name: SimpleNamespace(points=parts[name].points, triangles=parts[name].triangles[(parts[name].points[parts[name].triangles][:, :, 0] * sign > 0).all(axis=1)])
        trousers, shoe = half("Outfit_Bottom"), half("Footwear")
        hem, top = trousers.points[np.unique(trousers.triangles)][:, 2].min(), shoe.points[np.unique(shoe.triangles)][:, 2].max()
        assert top > hem + 0.025, "part of the shoe is in the leg"
        heights = np.arange(hem + 0.012, top - 0.002, 0.004)
        inside = shoe.points[np.unique(shoe.triangles)]
        middle = inside[inside[:, 2] > hem + 0.012].mean(axis=0) * (1, 1, 0)
        out = lambda surface: toon_tailor.rounds(surface, middle, toon_tailor.axes_of(toon_tailor.UP), heights)
        room = out(trousers) - out(shoe)
        assert np.isfinite(room).mean() > 0.5 and np.nanmin(room) > 0.0005, (1000 * np.nanmin(room, axis=1), "all round and at every height the leg goes round it")


def test_how_the_arms_hang_is_read_from_the_clips():
    scene = toon_pilot.Scene(toon_small.write(FOLDER / "cast-arms.glb"))
    turns = toon_clothes.arm_turns(scene)
    # The small character lifts one arm in its idle, by 30 degrees in the middle of it, and none in its walk.
    assert set(turns) == {"LeftArm"}
    angle = lambda turn: np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))
    assert abs(angle(turns["LeftArm"]) - 30 * np.sin(np.pi * np.arange(4) / 4).mean()) < 1.0
    # The same way round as Blender turns it.
    whole = lambda matrix: toon_tailor.unit(np.array(scene.rig.matrix_world @ matrix)[:3, :3].T).T
    toon_photo.pose(scene.rig, "idle", 0.5)
    posed = whole(scene.rig.pose.bones["LeftArm"].matrix) @ whole(scene.rig.data.bones["LeftArm"].matrix_local).T
    axis = lambda turn: np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]) / (2 * np.sin(np.radians(angle(turn))))
    assert angle(posed) > 25 and axis(posed) @ axis(turns["LeftArm"]) > 0.999


def test_who_goes_without_a_garment():
    whole = toon_clothes.OUTFITS["carlos"]
    # A man on the beach has no top in his file and none in his outfit; and what an outfit does not name stays as it was, here all but the shoes.
    for without, words, fresh in ((("Outfit_Top",), ("bottom", "shoes"), {"Outfit_Bottom", "Footwear"}), ((), ("shoes",), {"Footwear"})):
        path, _ = written("nobody", "male", without)
        scene = toon_pilot.Scene(path, "male")
        rest, was = scene.points(scene.body), {obj.name: scene.points(obj) for obj in scene.garments}
        toon_clothes.OUTFITS["nobody"] = {word: whole[word] for word in words}
        try:
            toon_clothes.apply(scene)
        finally:
            del toon_clothes.OUTFITS["nobody"]
        now = {obj.name: scene.points(obj) for obj in scene.garments}
        old = {name for name in was if not name.startswith(tuple(fresh))}
        assert set(now) == fresh | old and all(np.abs(now[name] - was[name]).max() < 1e-7 for name in old), (sorted(now), sorted(was))
        assert all(np.isfinite(points).all() for points in now.values())
        step = np.linalg.norm(scene.points(scene.body) - rest, axis=1)
        assert step.max() < 0.0225 and step[rest[:, 2] > 1.0].max(initial=0) < 1e-7, "no skin of the trunk is moved: nothing covers it"


def test_who_has_no_pattern_keeps_the_clothes():
    path = toon_small.write(FOLDER / "cast-small.glb")
    scene = toon_pilot.Scene(path)
    was = {obj.name: scene.points(obj) for obj in scene.meshes}
    toon_clothes.apply(scene)
    now = {obj.name: scene.points(obj) for obj in scene.meshes}
    assert list(now) == list(was) and all(np.abs(now[name] - was[name]).max() < 1e-7 for name in was)


# The paint is looked at in the other test: here its maps may be small.
toon_clothes.cut_and_painted = functools.partial(toon_clothes.cut_and_painted, size=256)

if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("toon_clothes in the scene: all passed")
