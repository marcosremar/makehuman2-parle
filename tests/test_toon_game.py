"""The file for the game without the skin nobody sees (`tools/toon_game.py`), on a bare tube with a sleeve round its middle: run with `python tests/test_toon_game.py` (numpy only)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_game  # noqa: E402
import toon_glb  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def tube(radius, low, high, rows, round_=24, out=1):
    """A tube along y: points, the way out there, triangles."""
    turn, high_ = np.meshgrid(np.linspace(0, 2 * np.pi, round_, endpoint=False), np.linspace(low, high, rows))
    way = np.stack([np.cos(turn), 0 * turn, np.sin(turn)], axis=2).reshape(-1, 3)
    points = radius * way + np.stack([0 * high_, high_, 0 * high_], axis=2).reshape(-1, 3)
    at = lambda row, column: row * round_ + column % round_
    faces = [face for row in range(rows - 1) for column in range(round_) for face in ((at(row, column), at(row + 1, column), at(row + 1, column + 1)), (at(row, column), at(row + 1, column + 1), at(row, column + 1)))]
    faces = np.array(faces)
    corners = points[faces]
    outward = (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * corners.mean(axis=1) * (1, 0, 1)).sum(axis=1)
    faces[outward < 0] = faces[outward < 0][:, ::-1]
    return points, out * way, faces


def small_file(keys=1, hung=False):
    """A body with a move of a shape key, and a top round its middle; `hung`: the body on one bone and the top on another."""
    doc, binary = dict(asset=dict(version="2.0"), buffers=[dict(byteLength=0)], bufferViews=[], accessors=[], meshes=[], nodes=[]), bytearray()

    def put(values, kind, target=None):
        values = np.asarray(values)
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary), byteLength=values.nbytes))
        binary.extend(values.tobytes())
        binary.extend(b"\0" * (-len(binary) % 4))
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]) - 1, componentType={"f": 5126, "H": 5123}[values.dtype.char], count=len(values), type=kind))
        if kind == "VEC3":
            doc["accessors"][-1].update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        return len(doc["accessors"]) - 1

    for name, (points, normals, faces) in (("Body", tube(0.10, 0.0, 1.0, 51)), ("Outfit_Top", tube(0.12, 0.3, 0.7, 21))):
        part = dict(attributes=dict(POSITION=put(points.astype(np.float32), "VEC3"), NORMAL=put(normals.astype(np.float32), "VEC3"),
                                    JOINTS_0=put(np.arange(4 * len(points)).reshape(-1, 4).astype(np.uint16), "VEC4")), indices=put(faces.reshape(-1, 1).astype(np.uint16), "SCALAR"))
        if hung:
            on = np.zeros((len(points), 4))
            part["attributes"].update(JOINTS_0=put((on + (name != "Body") * (np.arange(4) == 0)).astype(np.uint16), "VEC4"), WEIGHTS_0=put((on + (np.arange(4) == 0)).astype(np.float32), "VEC4"))
        if name == "Body" and keys:
            part["targets"] = [dict(POSITION=put((0.01 * points[:, 1:2] * normals).astype(np.float32), "VEC3"))]
        doc["meshes"].append(dict(primitives=[part]))
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"]) - 1))
    if hung:
        doc["skins"] = [dict(inverseBindMatrices=put(np.repeat(np.eye(4, dtype=np.float32).reshape(1, 16), 2, axis=0), "MAT4"))]
    return doc, binary


def test_only_what_lies_under_cloth_is_covered():
    points, normals, _ = tube(0.10, 0.0, 1.0, 51)
    sleeve, _, faces = tube(0.12, 0.3, 0.7, 21)
    under = toon_game.covered(points, normals, sleeve[faces])
    inside = (points[:, 1] > 0.305) & (points[:, 1] < 0.695)
    assert under[inside].all() and not under[(points[:, 1] < 0.295) | (points[:, 1] > 0.705)].any()
    # An arm that hangs beside a shirt sees its outer side, and stays bare.
    beside, way, _ = tube(0.03, 0.4, 0.6, 9)
    assert not toon_game.covered(beside + (0.16, 0, 0), way, sleeve[faces]).any()


def test_the_skin_deep_under_the_cloth_goes_and_all_else_stays_as_it_was():
    doc, binary = small_file()
    before = {word: toon_glb.accessor(doc, binary, index) for word, index in doc["meshes"][0]["primitives"][0]["attributes"].items()}
    move = toon_glb.accessor(doc, binary, doc["meshes"][0]["primitives"][0]["targets"][0]["POSITION"])
    top = toon_glb.accessor(doc, binary, doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"])
    had = doc["accessors"][doc["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
    binary, all_, went = toon_game.for_the_game(doc, binary)
    part = doc["meshes"][0]["primitives"][0]
    now = {word: toon_glb.accessor(doc, binary, index) for word, index in part["attributes"].items()}
    faces = toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)
    assert all_ == had and went == had - len(faces) and 0.15 * had < went < 0.40 * had, (had, went)
    assert faces.max() == len(now["POSITION"]) - 1, "no point is left over"
    # Point for point the rows of before, the moves of the expressions among them.
    row = {tuple(place): number for number, place in enumerate(before["POSITION"])}
    was = np.array([row[tuple(place)] for place in now["POSITION"]])
    assert all((now[word] == before[word][was]).all() for word in before) and np.allclose(toon_glb.accessor(doc, binary, part["targets"][0]["POSITION"]), move[was], atol=2e-4)
    middle = now["POSITION"][faces].mean(axis=1)[:, 1]
    assert not ((middle > 0.3 + toon_game.KEEP + 0.03) & (middle < 0.7 - toon_game.KEEP - 0.03)).any(), "nothing is left deep under the cloth"
    whole = tube(0.10, 0.0, 1.0, 51)[2]
    bare = lambda heights: ((heights < 0.3 + toon_game.KEEP - 0.03) | (heights > 0.7 - toon_game.KEEP + 0.03)).sum()
    assert bare(middle) == bare(before["POSITION"][whole].mean(axis=1)[:, 1]), "and what one can look at is whole"
    assert (toon_glb.accessor(doc, binary, doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"]) == top).all()


def test_a_fold_that_looks_out_of_the_garment_is_no_bare_skin():
    """In an armpit the way straight out of the skin leads along the sleeve into the open. With cloth on nearly all sides it is under it all the same; the same patch above the hem is bare."""
    points, normals, triangles = tube(0.10, 0.0, 1.0, 51)
    sleeve, _, faces = tube(0.12, 0.3, 0.7, 21)
    aside = points[:, 0] > 0.09
    for high, inside in ((0.5, True), (0.9, False)):
        ways = normals.copy()
        ways[aside & (np.abs(points[:, 1] - high) < 0.035)] = (0, 1, 0)
        patch = np.flatnonzero(aside & (np.abs(points[:, 1] - high) < 0.015))
        without, told = (toon_game.way_in(points, ways, triangles, sleeve[faces], some) for some in ((), sleeve[faces]))
        assert (without[patch] == 0).all() and (told[patch] > toon_game.KEEP).all() == inside, (high, told[patch])
    assert np.isfinite(told).all(), "what shows still shows"


def test_what_a_clip_pushes_through_the_cloth_goes_too():
    """In the one clip there is the top slides three centimetres to one side: over against it the body comes out, up to the hem."""
    aside = np.repeat(np.eye(4)[None], 2, axis=0)
    aside[1, 0, 3] = -0.03
    figure = SimpleNamespace(clips=["slides"], clip=lambda name: SimpleNamespace(length=1.0), pose=lambda name, time: aside if time > 0.4 else np.repeat(np.eye(4)[None], 2, axis=0),
                             bones=SimpleNamespace(lying=np.repeat(np.eye(4)[None], 2, axis=0)))
    left, edge = {}, {}
    for word, who in (("whole", None), ("still", None), ("moving", figure)):
        doc, binary = small_file(hung=True)
        if word != "whole":
            binary, had, went = toon_game.for_the_game(doc, binary, who)
        part = doc["meshes"][0]["primitives"][0]
        middle = toon_glb.accessor(doc, binary, part["attributes"]["POSITION"])[toon_glb.accessor(doc, binary, part["indices"]).reshape(-1, 3).astype(int)].mean(axis=1)
        left[word] = middle[(middle[:, 1] > 0.305) & (middle[:, 1] < 0.695)]
        edge[word] = ((middle[:, 1] < 0.3) | (middle[:, 1] > 0.7)).sum()
    assert edge["whole"] == edge["still"] == edge["moving"] > 0, f"up to the hem all stays: {edge}"
    out, other = (lambda some: (some[:, 0] > 0.085).sum()), (lambda some: (some[:, 0] < -0.05).sum())
    assert out(left["still"]) > 0 and out(left["moving"]) == 0, "nothing is left where it came out"
    assert other(left["still"]) == other(left["moving"]) > 0, "and all is where it did not"


def test_the_arms_go_up_about_their_joints():
    names = ["Spine", "LeftShoulder", "LeftArm", "LeftForeArm"]
    places = {"Spine": np.array((0, 0, 1.0)), "LeftShoulder": np.array((0.03, 0, 1.3)), "LeftArm": np.array((0.15, 0, 1.3)), "LeftForeArm": np.array((0.15, 0, 1.0))}
    still = np.repeat(np.eye(4)[None], 4, axis=0)
    at = lambda bones, number, place: (bones[number] @ np.append(place, 1.0))[:3]
    out = toon_game.with_the_arms(names, places, still, (0, 90, 0, 0))
    assert (out[0] == still[0]).all() and np.allclose(at(out, 2, places["LeftArm"]), places["LeftArm"]) and np.allclose(at(out, 3, places["LeftForeArm"]), (0.45, 0, 1.3)), "a hanging arm goes out to the side"
    ahead = toon_game.with_the_arms(names, places, still, (0, 0, 90, 0))
    assert np.allclose(at(ahead, 3, places["LeftForeArm"]), (0.15, -0.3, 1.3)), "and ahead"
    up = toon_game.with_the_arms(names, places, still, (20, 0, 0, 0))
    assert np.allclose(at(up, 1, places["LeftArm"]), at(up, 2, places["LeftArm"])) and at(up, 2, places["LeftArm"])[2] > 1.33, "the arm stays on its shoulder"


def test_the_head_goes_over_about_the_neck():
    """With the head held the neck stays where it is and the head goes to the side it leans to; the trunk is left as it was."""
    names, places = ["Spine2", "Neck", "Head"], {"Spine2": np.array([0, 0, 1.2]), "Neck": np.array([0, 0, 1.4]), "Head": np.array([0, 0, 1.5])}
    there = toon_game.with_the_head(names, places, [np.eye(4)] * 3, (0, 20))
    at = [(there[number] @ np.append(places[name], 1))[:3] for number, name in enumerate(names)]
    assert np.allclose(there[0], np.eye(4)) and np.allclose(at[1], places["Neck"])
    assert at[2][0] > 0.03 and abs(np.linalg.norm(at[2] - at[1]) - 0.1) < 1e-9


def test_only_skin_in_a_sleeve_is_out_of_sight():
    """An arm along x, 40 cm long, in a sleeve of 15 cm: what lies deep in it is hidden, never what is past its end; and nothing at all where cloth lies on one side of the arm only, as a strap or the edge of an armhole."""
    figure = SimpleNamespace(clips=["idle"], pose=lambda name, time: np.repeat(np.eye(4)[None], 2, axis=0),
                             bones=SimpleNamespace(lying=np.repeat(np.eye(4)[None], 2, axis=0), names=["LeftArm", "LeftForeArm"], places={"LeftArm": np.zeros(3), "LeftForeArm": np.array((0.3, 0, 0))}))
    hidden = {}
    for word in ("sleeve", "strap"):
        doc, binary = small_file(hung=True)
        parts = [mesh["primitives"][0] for mesh in doc["meshes"]]
        for part, (points, normals, faces) in zip(parts, (tube(0.05, -0.05, 0.40, 46), tube(0.06, -0.05, 0.15, 21))):
            if word == "strap" and part is parts[1]:
                faces = faces[(points[faces][:, :, 0] > 0.01).all(axis=1)]
                kept = np.unique(faces)
                points, normals, faces = points[kept], normals[kept], np.searchsorted(kept, faces)
            joints = np.zeros((len(points), 4))
            for name, values in (("POSITION", points[:, [1, 2, 0]].astype(np.float32)), ("NORMAL", normals[:, [1, 2, 0]].astype(np.float32)), ("JOINTS_0", joints.astype(np.uint16)), ("WEIGHTS_0", (joints + (np.arange(4) == 0)).astype(np.float32))):
                toon_game.put(doc, binary, part["attributes"][name], values)
            toon_game.put(doc, binary, part["indices"], faces.reshape(-1, 1).astype(np.uint16))
        out = toon_game.in_the_sleeves(figure, doc, binary, parts[0], parts[1:], parts[1:])
        hidden[word] = toon_glb.accessor(doc, binary, parts[0]["attributes"]["POSITION"])[:, 0], out
    along, out = hidden["sleeve"]
    # (A place that a look along the arm just grazes counts as seen, to be on the safe side.)
    assert out[(along > 0.055) & (along < 0.135)].mean() > 0.8 and not out[along > 0.145].any(), "deep in the sleeve, and not past its end"
    assert not hidden["strap"][1].any(), "an armhole without a sleeve stays whole"


def test_thighs_lie_in_a_lined_skirt():
    """The lining of a skirt looks at the skin, and straight out from a thigh one meets that first: it passed for bare right up to the waist. Well over the hem it goes, and a hand's length up from there, where one looks in at who sits, it stays."""
    points, normals, triangles = tube(0.08, 0.0, 1.0, 51)
    wide, _, faces = tube(0.20, 0.3, 0.9, 21)
    skirt = np.concatenate([wide[faces], (wide * (0.96, 1, 0.96))[faces[:, ::-1]]]).astype(np.float32)
    assert (toon_game.way_in(points, normals, triangles, skirt) == 0).mean() > 0.9, "as it was: the lining covers nothing"
    inside = toon_game.in_the_skirt(points.astype(np.float32), skirt)
    high = points[:, 1]
    assert inside[(high > 0.33) & (high < 0.87)].all() and not inside[(high < 0.27) | (high > 0.93)].any()
    far = toon_game.way_in(points, normals, triangles, skirt, inside=inside)
    assert (far[(high > 0.48) & (high < 0.72)] > toon_game.MOUTH).all() and (far[high < 0.42] < toon_game.MOUTH).all()
    # A hand that hangs beside the skirt has it on one side.
    assert not toon_game.in_the_skirt((points * (0.3, 1, 0.3) + (0.26, 0, 0)).astype(np.float32), skirt).any()


def test_skin_up_a_short_sleeve_ends_before_its_trim():
    """An arm along x in a sleeve of 15 cm: what lies in the sleeve may go where it comes out through that, up to `BRIM` from its end, and nothing of the shoulder or past the end."""
    figure = SimpleNamespace(bones=SimpleNamespace(lying=np.repeat(np.eye(4)[None], 2, axis=0), names=["LeftArm", "LeftForeArm"], places={"LeftArm": np.zeros(3), "LeftForeArm": np.array((0.3, 0, 0))}))
    doc, binary = small_file(hung=True)
    parts = [mesh["primitives"][0] for mesh in doc["meshes"]]
    for part, (points, normals, faces) in zip(parts, (tube(0.05, -0.05, 0.40, 91), tube(0.06, -0.05, 0.15, 21))):
        joints = np.zeros((len(points), 4))
        for name, values in (("POSITION", points[:, [1, 2, 0]].astype(np.float32)), ("NORMAL", normals[:, [1, 2, 0]].astype(np.float32)), ("JOINTS_0", joints.astype(np.uint16)), ("WEIGHTS_0", (joints + (np.arange(4) == 0)).astype(np.float32))):
            toon_game.put(doc, binary, part["attributes"][name], values)
        toon_game.put(doc, binary, part["indices"], faces.reshape(-1, 1).astype(np.uint16))
    out, along = toon_game.up_the_sleeves(figure, doc, binary, parts[0], parts[1:]), toon_glb.accessor(doc, binary, parts[0]["attributes"]["POSITION"])[:, 0]
    assert out[(along > 0.035) & (along < 0.14)].all() and not out[(along < 0.025) | (along > 0.15 - toon_game.BRIM + 0.001)].any()


def test_who_wears_nothing_of_ours_keeps_all():
    doc, binary = small_file()
    doc["nodes"][1]["name"] = "Hat"
    assert toon_game.for_the_game(doc, binary)[1:] == (0, 0)


if __name__ == "__main__":
    run_all(globals(), "toon_game")
