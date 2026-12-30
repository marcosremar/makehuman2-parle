"""From the document to the file for the game (`core/toon/build.py`): the file has what the screen shows, the shortest way is taken, the bar tells the truth, and one after the
other. Nothing here starts Blender: what it says is played to who listens."""
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import editor_small
import numpy as np

from core.toon import build, places
from core.toon.figure import Figure, Piece, Shaped, shape_rules
from core.toon.person import Person

places.tools()
import toon_glb  # noqa: E402

FACE = {"nose_wide": 0.8, "eyes_big": 0.6, "eyes_high": -0.5, "mouth_wide": 0.5, "face_long": 0.4}
BODY = {"legs_long": 0.9, "belly": 0.7, "shoulders_wide": -0.5, "head_big": 0.3, "thighs": 0.6}
OUT = Path(editor_small.FOLDER)


def made(name, values, change=None):
    """The small person with those sliders in a file: (its path, how far it is from the screen, the figure, how it is seen)."""
    figure, source = Figure.read(editor_small.GLB), toon_glb.read(str(editor_small.GLB))
    if change:
        change(figure)
    seen = build.laid(figure, values)
    wanted = build.written(OUT / f"{name}.glb", figure, seen, source)
    return OUT / f"{name}.glb", build.far_off(OUT / f"{name}.glb", wanted, figure, seen), figure, seen


def test_the_file_is_what_the_screen_shows():
    for name, values in (("face", FACE), ("body", BODY), ("both", {**FACE, **BODY})):
        path, (mean, most), figure, seen = made(name, values)
        assert mean < 0.001 and most < 0.01, (name, mean, most)
        # And against the screen by a way of its own: the file read as any other person, point by point in every clip.
        back, shaped = Figure.read(path), Shaped(figure, shape_rules().SLIDERS)
        points, joints = shaped.at(values)
        assert np.abs(points - figure.whole.points).max() > 0.002, "nothing moved, so nothing was tried"
        for clip in back.clips:
            for at in (0.0, 0.3):
                one, other = figure.posed(figure.pose(clip, at, joints, shaped.stride(values)), points), back.posed(back.pose(clip, at))
                assert np.linalg.norm(one - other, axis=1).max() < 2e-5, (name, clip, at)
        if name == "face":
            assert not toon_glb.check(str(editor_small.GLB), str(path))[0]


def test_an_expression_goes_with_the_sliders():
    path, _, figure, seen = made("keys", FACE)
    back = Figure.read(path)
    for piece, own in zip(back.own["skin"], figure.own["skin"]):
        for key in ("eyeBlinkLeft", "jawOpen"):
            there, moves, _ = seen.shaped.moves(own, key, seen.values)
            now, ways = np.zeros((len(own.points), 3)), np.zeros((len(own.points), 3))
            now[there], (places_, kept, _) = moves, piece.keys[key]
            ways[places_] = kept
            assert np.abs(now - ways).max() < 2e-6, key


def test_nothing_changed_gives_the_same_person_back():
    path, (mean, most), _, _ = made("same", {})
    assert most < 0.001
    wrong, said = toon_glb.check(str(editor_small.GLB), str(path), True)
    assert not wrong, wrong
    (one, first), (two, second) = toon_glb.read(str(editor_small.GLB)), toon_glb.read(str(path))
    data = lambda doc, binary: [bytes(binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]) for view in (doc["bufferViews"][image["bufferView"]] for image in doc["images"])]
    assert data(one, first) == data(two, second), "an image that did not change goes over byte for byte"
    strip = lambda doc: sorted(json.dumps({word: value for word, value in material.items() if word != "pbrMetallicRoughness"}, sort_keys=True) for material in doc["materials"])
    assert strip(one) == strip(two)


def test_other_pieces():
    red = np.full((16, 16, 3), (200, 30, 40), np.uint8)
    seen_through = np.full((16, 16, 4), 128, np.uint8)

    def change(figure):
        skin, top = figure.own["skin"][0], figure.own["top"][0]
        under = np.abs(skin.points[:, 2] - 1.2) < 0.1
        tucks = np.zeros_like(skin.points)
        tucks[under] = (0, 0.004, 0)
        shirt = replace(top, name="Outfit_Shirt", image=red, keys={}, hides=under, tucks=tucks, normals=None, bones=None, weights=None)
        figure.put("top", [shirt])
        figure.put("worn", [Piece("Acc_Hat", "worn", top.points + (0, 0, 0.5), top.triangles, uv=top.uv, image=seen_through, seen_through="BLEND", tint=(0.5, 0.5, 0.5, 1.0), rough=0.4)])

    path, (mean, most), figure, seen = made("pieces", {**FACE, **BODY}, change)
    assert mean < 0.001 and most < 0.01
    doc, binary = toon_glb.read(str(path))
    names = [node["name"] for node in doc["nodes"] if "mesh" in node]
    assert "Outfit_Shirt" in names and "Acc_Hat" in names and "Outfit_Top" not in names and "Acc_Glasses" not in names
    count, before = toon_glb.triangles_of(doc), toon_glb.triangles_of(toon_glb.read(str(editor_small.GLB))[0])
    assert count["Body"] < before["Body"], "the skin that the shirt hides is not in the file"
    shirt, hat = (next(material for material in doc["materials"] if material["name"] == name) for name in ("Outfit_Shirt", "Acc_Hat"))
    kinds = {image["name"]: image["mimeType"] for image in doc["images"]}
    assert kinds["Outfit_Shirt-cor"] == "image/jpeg" and kinds["Acc_Hat-cor"] == "image/png"
    assert hat["alphaMode"] == "BLEND" and abs(hat["pbrMetallicRoughness"]["roughnessFactor"] - 0.4) < 1e-6 and "alphaMode" not in shirt
    back = Figure.read(path)
    assert abs(back.piece("top").image.reshape(-1, 3).mean(axis=0) - (200, 30, 40)).max() < 4
    assert not any("moved" in line and "wrong" in line for line in toon_glb.check(str(editor_small.GLB), str(path))[0])
    for mesh in toon_glb.character((doc, binary)).meshes:
        shares = toon_glb.accessor(doc, binary, mesh.primitive["attributes"]["WEIGHTS_0"]).sum(axis=1)
        assert np.abs(shares - 1).max() < 1e-4, mesh.name


def test_skin_that_comes_through():
    figure = Figure.read(editor_small.GLB)
    # (The legs of the small person are wider than their shoes: that is found as well.)
    calm = build.comes_through(figure, figure.whole.points)
    assert calm["Outfit_Top"] == 0 and calm["Footwear"] > 50, calm
    # The trunk grows through the shirt at the front: where it stood 1 cm under it, it stands 4 mm over it.
    skin, top = figure.whole.spans[0][1], next(points for piece, points, _ in figure.whole.spans if piece.part == "top")
    points = figure.whole.points.copy()
    body = points[skin]
    out = (np.abs(body[:, 2] - 1.2) < 0.08) & (body[:, 1] < 0) & (np.abs(body[:, 0]) < 0.12)
    front = float(points[top][:, 1].min())
    body[out, 1] = front - 0.004
    points[skin] = body
    found = build.comes_through(figure, points)
    assert found["Outfit_Top"] > 20 and found["Footwear"] == calm["Footwear"], found
    some = build.moments(figure, 3)
    assert len(some) == 3 and {clip for clip, _ in some} <= set(figure.clips)
    assert build.through_in(figure, build.laid(figure, {}), some)["piece"] == "Footwear"


def test_a_ray_and_a_triangle():
    corners = np.array([[(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 2), (1, 0, 2), (0, 1, 2)]], float)
    starts, down = np.array([(0.2, 0.2, 1.0), (0.8, 0.8, 1.0), (0.2, 0.2, 3.0), (0.2, 0.2, -1.0)]), np.tile((0.0, 0, -1), (4, 1))
    near = np.array([[0, 1]] * 4)
    assert build.struck(starts, down, corners, near, 0.0, 1.5).tolist() == [True, False, True, False]
    assert build.struck(starts, -down, corners, near, 0.0, 1.5).tolist() == [True, False, False, True]
    assert build.struck(starts, down, corners, near, 1.5, 9.0).tolist() == [False, False, True, False], "the lower of the two, 3 m under it"
    assert not build.struck(starts, down, corners, np.full((4, 2), 2), 0.0, 9.0).any(), "nothing is near"


def test_the_shortest_way():
    class Shirts:
        READS = {"top": ("outfit",), "worn": ("worn",)}

    class Coarse:
        READS, FINAL = {"hair": ("hair",)}, False

    found = {"top": Shirts, "worn": Shirts, "hair": Coarse}
    start = Person.start("cast-ana")
    say = lambda **words: [person.set(path.replace("__", "."), value) for path, value in words.items()] and None
    person = start.copy()
    say(shape__nose_wide=0.4, name="Outra")
    plan = build.plan_of(person, found)
    assert not plan.chain and not plan.why and not plan.parts and plan.steps == ["straight.read", "straight.pieces", "straight.write", "straight.check"], plan
    say(outfit__top__kind="shirt")
    assert build.plan_of(person, found).parts == {"top"} and not build.plan_of(person, found).chain
    # A colour of hair is made by the chain, for who makes the hair says that it is for the screen alone; and of the small person nothing is known that the chain could begin with.
    say(hair__colour=(10, 20, 30))
    plan = build.plan_of(person, found)
    assert plan.parts == {"top", "hair"} and plan.why[0] == "old_cast" and "o cabelo" in plan.why[1]["what"][0], plan
    say(sex="male", tone="golden", eyes="dark", brows={"thick": 1.0})
    assert build.touched(person, start) >= {"whole", "skin", "eyes", "brows"}
    assert build.names_of({"top", "bottom", "hair"}) == ("o cabelo e a roupa", "the hair and the clothes")
    assert build.names_of({"hair"}) == ("o cabelo", "the hair") and build.names_of({"skin", "hair", "shoes"})[0] == "a pele, o cabelo e o calçado"
    missing = Person({"base": "nobody-here", "name": "Zé"})
    assert build.plan_of(missing, found).why == ("no_base", {"name": "Zé", "base": "nobody-here"})


def as_the_chain_hands_it_over(name, change, raise_=0.0, cloth=None):
    """What `some_groups` lays down, made without Blender: the clothes of the small person (`change`d), on a body that stands `raise_` higher, its points in another order."""
    figure, source = Figure.read(editor_small.GLB), toon_glb.read(str(editor_small.GLB))
    skin = figure.own["skin"][0]
    mixed = np.random.default_rng(3).permutation(len(skin.points))
    back = np.argsort(mixed)
    bare = skin.points[mixed].astype(float)
    now, triangles = change(bare.copy()), back[skin.triangles]
    if cloth is not None:
        triangles = triangles[~cloth(bare[triangles].mean(axis=1))]
    top = figure.own["top"][0]
    for part in ("skin", "eyes", "brows", "lashes", "mouth", "beard", "hair", "bottom", "worn", "shoes"):
        figure.put(part, [])
    figure.put("top", [replace(top, points=top.points + np.float32((0, -0.01, raise_)), image=np.full((8, 8, 3), (20, 160, 60), np.uint8))])
    seen = build.laid(figure, {})
    seen.joints = figure.bones.at_rest + (0, 0, raise_)
    path = OUT / f"clothes-{name}.npz"
    build.written(path.with_suffix(".glb"), figure, seen, source)
    np.savez(path, group="clothes", names=figure.bones.names, joints=seen.joints, uv=skin.uv[mixed].astype(float), bare=bare, points=now + (0, 0, raise_), triangles=triangles,
             sewn=np.zeros((0, 3), int), hips=figure.joints["Hips"][2], raised=raise_, head=bare[:, 2] > 1.55)
    return path


def test_only_what_is_new_comes_out_of_the_chain():
    """A shirt that was made in Blender by itself, on the person of the file: it takes the skin in where Blender did and hides what it hid, whatever order the points have there, and in
    higher shoes all of the person stands higher."""
    waist = lambda points: (np.abs(points[:, 2] - 1.2) < 0.08)[:, None]
    path = as_the_chain_hands_it_over("a", lambda points: points + waist(points) * (0, 0.006, 0), 0.03, lambda middles: np.abs(middles[:, 2] - 1.2) < 0.03)
    figure = Figure.read(editor_small.GLB)
    skin, before = figure.own["skin"][0], figure.own["skin"][0].points.copy()
    out = build.handed(figure, path)
    assert sorted(part for part in out if out[part]) == ["top"] and set(out) == {"top", "bottom", "shoes"}
    top = out["top"][0]
    assert np.abs(top.points - figure.own["top"][0].points - (0, -0.01, 0)).max() < 2e-6 and abs(top.lift - 0.03) < 1e-6
    assert np.abs(top.tucks - waist(before) * (0, 0.006, 0)).max() < 1e-6
    assert top.hides.sum() == (np.abs(before[skin.triangles].mean(axis=1)[:, 2] - 1.2) < 0.03).sum() > 0
    assert (np.asarray(top.image)[0, 0] == (20, 160, 60)).all() or np.abs(top.image.reshape(-1, 3).mean(axis=0) - (20, 160, 60)).max() < 4
    result, (mean, most), figure, seen = made("handed", FACE, lambda figure: [figure.put(part, pieces) for part, pieces in build.handed(figure, path).items()])
    assert mean < 0.001 and most < 0.01
    names = [node["name"] for node in toon_glb.read(str(result))[0]["nodes"] if "mesh" in node]
    assert "Outfit_Top" in names and "Footwear" not in names
    assert abs(seen.joints[0][2] - figure.bones.at_rest[0][2] - 0.03) < 1e-4, "in these shoes all of them stands higher"
    # Another body: the head is 3 mm off, or its map is another. Then nothing that was made on it fits.
    for wrong in (dict(bare=dict(np.load(path))["bare"] + (0, 0.003, 0)), dict(uv=dict(np.load(path))["uv"] * 0.9)):
        np.savez(OUT / "clothes-b.npz", **{**dict(np.load(path)), **wrong})
        try:
            build.handed(Figure.read(editor_small.GLB), OUT / "clothes-b.npz")
            raise AssertionError("it took clothes that were made on another body")
        except build.OtherBody:
            pass


def test_what_is_brought_from_outside_needs_no_chain():
    """A hat from another program is put on straight, over the hair of the file; and where a shirt from outside takes the place of ours, nobody has to make ours anew."""
    import toon_small
    from core.toon import bring_in
    points, uv, faces = toon_small.ball((0, 0, 1), (0.25, 0.29, 0.22), 20, 8, 0, last=np.pi / 2)
    name = bring_in.keep(bring_in.Thing("cap", [bring_in.Part("cap", points, faces, uv=uv)]))
    person = Person.start("cast-ana")
    person.set("brought.hat", {"thing": name, "kind": "hat"})
    plan = build.plan_of(person, {})
    assert not plan.chain and not plan.why and plan.parts == {"worn", "hair"}, vars(plan)
    document, result = OUT / "chapeu.json", OUT / "chapeu.glb"
    person.write(document)
    told = build.straight(document, result)
    assert not told["wrong"] and told["mm"] < 0.01 and [word for word, _ in told["brought"]["hat"]] == ["stands_stiff", "no_picture"], told
    heights = {node["name"]: max(doc["accessors"][stroke["attributes"]["POSITION"]]["max"][1] for stroke in doc["meshes"][node["mesh"]]["primitives"])
               for doc in [toon_glb.read(str(result))[0]] for node in doc["nodes"] if "mesh" in node}
    assert heights["Acc_Hat"] > heights["Acc_Hair_Long"], heights
    # Of the old cast no step in Blender can make a shirt. Here none has to.
    person.set("outfit.top", {"kind": "shirt"})
    assert build.plan_of(person, {}).why[0] == "old_cast"
    person.set("brought.top", {"thing": name, "kind": "top"})
    plan = build.plan_of(person, {})
    assert not plan.why and not plan.chain and plan.parts == {"worn", "hair", "top"}
    person.set("outfit.bottom", {"kind": "jeans"})
    assert build.plan_of(person, {}).why
    person.set("brought.top.kind", "dress")
    assert not build.plan_of(person, {}).why, "a dress takes the place of the trousers as well"


def test_each_group_is_kept_by_itself():
    """Who changes a shirt does not pay for the head, who changes a colour of the skin does not pay for the shirt, and what was made once is made once."""
    start = Person({**Person.start("cast-ana").words, "base": "cast-ana", "sex": "female", "old": False, "tone": "golden", "eyes": "dark", "brows": {"thick": 1.0}, "hair": {"style": "waves"},
                    "outfit": {"top": {"kind": "tee"}}, "worn": {"cap": {}}})
    tools, base = places.tools(), places.glb("cast-ana")
    before = build.Person.start, build.blender, build.cast, build.kept_scene
    build.Person.start, build.blender, build.cast, build.kept_scene = lambda name: start.copy(), lambda: Path("blender"), lambda: OUT, lambda person, step: True
    try:
        plans = {}
        for name, (word, value) in {"shirt": ("outfit.top", {"kind": "shirt"}), "tone": ("tone", "deep-brown"), "hair": ("hair", {"style": "bob"}), "age": ("old", True)}.items():
            person = start.copy()
            person.set(word, value)
            plans[name] = build.plan_of(person, {})
        long = build.hangs_on_them(base)
        assert [*plans["shirt"].groups] == ["clothes", *(["hair"] if long else [])] and [*plans["tone"].groups] == ["head"] and [*plans["hair"].groups] == ["hair"]
        assert plans["shirt"].steps[:2] == ["chain.blender", "chain.clothes"] and "chain.eyes" in plans["tone"].steps and "chain.clothes" not in plans["tone"].steps
        assert plans["hair"].steps == ["chain.blender", "chain.worn", "chain.hair", "chain.hand", *(f"straight.{name}" for name in ("read", "pieces", "write", "check"))]
        assert plans["age"].kept and not plans["age"].groups and "chain.save" in plans["age"].steps and "chain.body" in plans["age"].steps
        # The shirt with another tone and another name is the same shirt; under another cap the hair is another.
        both = start.copy()
        for word, value in (("outfit.top", {"kind": "shirt"}), ("tone", "deep-brown"), ("name", "Outra"), ("shape.belly", 0.4)):
            both.set(word, value)
        plan = build.plan_of(both, {})
        assert plan.groups["clothes"] == plans["shirt"].groups["clothes"] and plan.groups["head"] == plans["tone"].groups["head"]
        capped = start.copy()
        capped.set("worn.cap", None)
        assert build.key_of(capped, base, tools, "hair") != build.key_of(start, base, tools, "hair") and build.key_of(capped, base, tools, "head") == build.key_of(start, base, tools, "head")
        for path in plan.groups.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        plan = build.plan_of(both, {})
        assert not plan.chain and not build.missing_of(plan) and not any(name.startswith("chain") for name in plan.steps)
        assert build.plan_of(both, {}, True).kept, "nothing fits on the body of the file: all of them is made anew"
    finally:
        build.Person.start, build.blender, build.cast, build.kept_scene = before
        for path in (build.OUT / "guardados").glob("*.npz"):
            path.unlink()


def test_the_bar_tells_the_truth():
    now = [0.0]
    times = build.Times(OUT / "times.json")
    for name, seconds in (("chain.clothes", (60, 62, 500)), ("chain.hair", (20,)), ("chain.save", (30, 34))):
        for one in seconds:
            times.note(name, one)
    assert build.Times(OUT / "times.json").of("chain.clothes") == 62 and times.of("chain.body") is None
    assert times.together(["chain.clothes", "chain.hair"]) == 82 and times.together(["chain.body"]) is None
    steps = ["chain.body", "chain.clothes", "chain.hair", "chain.save"]
    course = build.Course(steps, times, lambda: now[0])
    course.begin("chain.body")
    assert course.now() == (None, None), "nobody has measured a body: nothing is made up"
    course.end(skipped=True)
    seen = []
    for name, took in (("chain.clothes", 124), ("chain.hair", 40), ("chain.save", 68)):
        course.begin(name)
        for _ in range(4):
            now[0] += took / 4
            seen.append((*course.now(), now[0]))
        course.end()
    shares = [share for share, _, _ in seen]
    assert shares == sorted(shares) and shares[-1] <= 0.99
    # This run takes twice as long as those before; once the first step is over the bar knows it. In the end 232 seconds have gone.
    for share, left, at in seen[4:]:
        assert abs(at + left - 232) < 0.12 * 232, (share, left, at)
    course = build.Course(["chain.clothes"], times, lambda: now[0])
    course.begin("chain.body")
    assert course.steps == ["chain.body", "chain.clothes"], "a body that was not foreseen takes its place"


CHAIN = """Blender 4.5.16 LTS
OPEN rio-ana-x female in 2.1 s: 1.635 m
STEP whole
    opened as it was kept
STEP whole done in 0.0 s
STEP body
    opened as it was kept
STEP body done in 0.0 s
STEP clothes
    something: about a shirt
STEP clothes done in 64.8 s
STEP worn
STEP worn done in 0.1 s
STEP hair
STEP hair done in 12.7 s
{own}SAVED x.glb in 40.0 s
{more}"""


def test_what_the_chain_says():
    from types import SimpleNamespace
    for own in ("", "STEP own\nSTEP own done in 0.0 s\n"):
        times = build.Times(OUT / f"heard{len(own)}.json")
        job = SimpleNamespace(course=build.Course([f"chain.{name}" for name in ("blender", "body", "clothes", "worn", "hair", "save", "check")], times), step=None)
        heard, steps = build.Heard(job, "chain", times), []
        for line in CHAIN.format(own=own, more="CHECK 1 wrong\n  WRONG: the skeleton is another").splitlines():
            heard(line)
            steps.append(job.step)
        assert list(dict.fromkeys(steps)) == ["blender", "body", "clothes", "worn", "hair", "save", "check"], steps
        assert "chain.body" not in times.known and "chain.clothes" in times.known, "what was opened as it was kept says nothing of how long it takes"
    assert heard.why(1) == ("wrong", {"what": "the skeleton is another"})
    for said, word in (("MemoryError: Unable to allocate 3 GiB", "no_memory"), ("OSError: [Errno 28] No space left on device", "no_disk"), ("KeyError: 'x'", "broken")):
        heard = build.Heard(job, "chain", times)
        heard(said)
        assert heard.why(1)[0] == word, (said, heard.why(1))
    assert heard.why(75)[0] == "no_place" and heard.why(124)[0] == "too_long"
    assert all(len(pair) == 2 and all(pair) for pair in (*build.SAID.values(), *build.STEPS.values()))


def test_a_program_ends_with_all_it_started():
    beside = OUT / "alive.txt"
    child = f"import time, pathlib\nfor n in range(300):\n    pathlib.Path({str(beside)!r}).write_text(str(n)); time.sleep(0.05)"
    parent = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\nprint('begun', flush=True)\ntime.sleep(60)"
    held, lines = [], []

    def heard(line):
        lines.append(line)
        while not beside.exists():
            time.sleep(0.05)
        held[0].end()

    began = time.time()
    code = build.run([sys.executable, "-c", parent], dict(os.environ), heard, OUT / "run.txt", lambda leash: leash and held.append(leash))
    assert lines == ["begun"] and code != 0 and time.time() - began < 50
    time.sleep(0.5)
    last = beside.read_text()
    time.sleep(0.6)
    assert beside.read_text() == last, "what it had started goes on"
    assert build.run([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), print, OUT / "run.txt", longest=1.0) == build.TOO_LONG
    # Who waits for room first has the time from their first word on.
    speaks = "import time; time.sleep(1.2); print('here', flush=True); time.sleep({})"
    assert build.run([sys.executable, "-c", speaks.format(0)], dict(os.environ), lines.append, OUT / "run.txt", longest=1.0, waits=True) == 0 and lines[-1] == "here"
    assert build.run([sys.executable, "-c", speaks.format(60)], dict(os.environ), lines.append, OUT / "run.txt", longest=1.0, waits=True) == build.TOO_LONG
    assert build.run([sys.executable, "-c", "print('çã'); raise SystemExit(75)"], {**os.environ, "PYTHONUTF8": "1"}, lines.append, OUT / "run.txt") == build.NO_PLACE
    assert lines[-1] == "çã"


def test_nothing_goes_into_a_project():
    game = OUT / "jogo"
    (game / "gente" / "novas").mkdir(parents=True)
    (game / "project.godot").write_text("")
    assert build.belongs_to(game / "gente" / "novas") == "jogo" and build.belongs_to(OUT / "prontos") is None
    try:
        build.chosen_folder(game / "gente")
        raise AssertionError("it took the folder of a game")
    except ValueError as wrong:
        assert str(wrong) == "jogo"
    assert build.chosen_folder() == places.HOME / "prontos"
    (OUT / "aqui").mkdir()
    assert build.chosen_folder(OUT / "aqui") == OUT / "aqui" == build.chosen_folder()
    build.choices(light=True)
    assert build.chosen_folder() == OUT / "aqui" and build.choices()["light"] is True
    job = build.Job(Person.start("cast-ana"), "ana", game / "gente")
    job.make(build.Times(OUT / "times.json"), {})
    assert job.state == "failed" and job.why[0] == "project" and not list((game / "gente").glob("*.glb"))


def test_many_in_a_row():
    begun, line = [], build.Line(OUT / "list" / "fila.json", build.Times(OUT / "times.json"), {})

    class Quick(build.Job):
        def _make(self, work, times, found):
            begun.append((self.name, line.running is self))
            time.sleep(0.02)
            if self.name == "dois":
                raise RuntimeError("a fault")
            self.state = "done"

    before, build.Job = build.Job, Quick
    try:
        jobs = [line.add(Person({"base": "cast-ana", "name": name}), name, OUT) for name in ("um", "dois", "três", "quatro", "cinco")]
        line.move(jobs[3], -1)
        line.move(jobs[0], -1)
        line.remove(jobs[4])
        again = line.add(Person({"base": "cast-ana", "name": "um", "shape": {"belly": 0.5}}), "um", OUT)
        assert [job.name for job in line.waiting] == ["um", "dois", "quatro", "tres"] and line.waiting[0] is again
        # The program ends and is opened again: they are all there, and wait till somebody says go.
        line = build.Line(OUT / "list" / "fila.json", line.times, {})
        assert [job.name for job in line.waiting] == ["um", "dois", "quatro", "tres"] and line.waiting[0].person.get("shape.belly") == 0.5 and not line.going and not begun
        line.go()
        while line.worker:
            time.sleep(0.01)
        assert begun == [("um", True), ("dois", True), ("quatro", True), ("tres", True)]
        assert [job.state for job in line.jobs] == ["done", "failed", "done", "done"] and line.jobs[1].why[0] == "broken"
        # Halted, only the one that is asked for is made, before the others.
        begun.clear()
        line.halt()
        some = [line.add(Person({"base": "cast-ana", "name": name}), name, OUT) for name in ("a", "b", "c")]
        line.go(some[2])
        while line.worker:
            time.sleep(0.01)
        assert [name for name, _ in begun] == ["c"] and [job.name for job in line.waiting] == ["a", "b"]
        line.remove(some[0]), line.remove(some[1]), line.remove(some[2])
        line.again(line.jobs[1])
        line.stop(line.waiting[0])
        assert line.jobs[-1].name == "dois" and line.jobs[-1].state == "stopped"
        line.clear()
        assert not line.jobs
    finally:
        build.Job = before
    folder = OUT / "gente"
    folder.mkdir()
    Person({"base": "cast-ana", "name": "Bia"}).write(folder / "bia.json")
    Person({"base": "cast-ana", "name": "Caio", "shape": {"belly": 7}}).write(folder / "caio.json")
    (folder / "lista.json").write_text("[1, 2]")
    assert line.add_files([folder], OUT) == (1, ["caio.json", "lista.json"]) and [job.name for job in line.waiting] == ["bia"]


def test_all_the_way():
    """The button, but for the window: a process of its own, the file and the document in the folder, what came out, and the second time nothing is made again."""
    person, folder = Person.start("cast-ana"), OUT / "prontas"
    person.set("shape", {**FACE, "belly": 0.5})
    person.set("name", "Ana Prova")
    line = build.Line(OUT / "way" / "fila.json", build.Times(OUT / "way" / "tempos.json"), {})
    job = line.add(person, "Ana Prova", folder)
    line.go()
    while line.worker:
        time.sleep(0.05)
    assert job.state == "done", (job.why, job.log.read_text(encoding="utf-8")[-1500:])
    assert sorted(path.name for path in folder.iterdir()) == ["ana-prova.glb", "ana-prova.json"]
    beside = Person.read(folder / "ana-prova.json").words
    assert {word: beside[word] for word in beside if word not in ("kind", "version")} == person.words
    told = job.report
    assert told["mm"] < 0.001 and told["clips"] == 2 and told["expressions"] >= 7 and not told["wrong"] and told["triangles"] > 100 and told["calls"] == 10, told
    assert set(line.times.known) == {"straight.read", "straight.pieces", "straight.write", "straight.check"}
    second = line.add(person, "Ana Prova", folder)
    line.go()
    while line.worker:
        time.sleep(0.05)
    assert second.state == "done" and not second.fresh and second.report == told, (second.state, second.fresh, second.why, second.report)
    assert not list((build.OUT / "obra").iterdir()), "nothing is left lying about"


if __name__ == "__main__":
    editor_small.run(globals())
