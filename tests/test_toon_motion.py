"""The one door to finished movements: the steps in order, what is measured, the list and the files for the game: `python tests/test_toon_motion.py`."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_limits as T  # noqa: E402
import test_toon_seat as chair  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_glb  # noqa: E402
import toon_motion as M  # noqa: E402
import toon_moves  # noqa: E402
import toon_ruler as R  # noqa: E402
from toon_dressed import run_all  # noqa: E402

ROUND, RATE = 20, 30


def rod(start, end, wide, deep=None, rows=14, closed=True):
    """A round piece from one place to another: points, ways out, triangles."""
    deep, a = deep or wide, np.linspace(0, 2 * np.pi, ROUND, endpoint=False)
    along = toon_moves.unit(end - start)
    one = toon_moves.unit(np.cross(along, (0, 0, 1.0) if abs(along[2]) < .9 else (0, 1.0, 0)))
    two = np.cross(along, one)
    p, n, f = [], [], []
    for k, share in enumerate(np.linspace(0, 1, rows)):
        small = .55 if k in (0, rows - 1) else 1
        p += [start + (end - start) * share + small * (wide * np.cos(x) * one + deep * np.sin(x) * two) for x in a]
        n += [toon_moves.unit(np.cos(x) * one / wide + np.sin(x) * two / deep) for x in a]
    for k in range(rows - 1):
        for x in range(ROUND):
            q = k * ROUND + x, k * ROUND + (x + 1) % ROUND
            f += [(q[0], q[1], q[1] + ROUND), (q[0], q[1] + ROUND, q[0] + ROUND)]
    p += [start, end] * closed
    n += [-along, along] * closed
    for x in range(ROUND * closed):
        f += [(len(p) - 2, (x + 1) % ROUND, x), (len(p) - 1, (rows - 1) * ROUND + x, (rows - 1) * ROUND + (x + 1) % ROUND)]
    return np.array(p), np.array(n), np.array(f)


def dressed():
    """The person of the tests of the joints, made of round pieces, in a shirt, trousers and shoes."""
    b, pieces = T.BODY, []
    up = lambda x, y, z=0.0: np.array([x, y, z])
    pieces += [("Spine1", "top", *rod(up(0, .98), up(0, 1.34), .15, .10, closed=False)), ("Hips", "bottom", *rod(up(0, .84), up(0, 1.0), .15, .10)), ("Head", "skin", *rod(up(0, 1.47), up(0, 1.72), .075, .09))]
    for side in ("Left", "Right"):
        at = lambda word: b.at(side + word)
        toe = at("ToeBase") + (0, 0, .06)
        pieces += [(side + "Arm", "top", *rod(at("Arm"), at("ForeArm"), .040)), (side + "ForeArm", "skin", *rod(at("ForeArm"), at("Hand"), .030)), (side + "Hand", "skin", *rod(at("Hand"), at("HandMiddle1"), .032, .014)),
                   (side + "UpLeg", "bottom", *rod(at("UpLeg"), at("Leg"), .060)), (side + "Leg", "bottom", *rod(at("Leg"), at("Foot"), .045)), (side + "Foot", "shoes", *rod(at("Foot") * (1, 0, 1) + (0, .03, -.05), toe * (1, 0, 1) + (0, .03, 0), .035, .03))]
    first = np.cumsum([0] + [len(p) for _, _, p, _, _ in pieces])
    points, normals = (np.concatenate([piece[k] for piece in pieces]) for k in (2, 3))
    faces = np.concatenate([f + at for (*_, f), at in zip(pieces, first)])
    strong, part = (np.concatenate([np.full(len(piece[2]), piece[k], object) for piece in pieces]) for k in (0, 1))
    mouth = np.array([[x, 1.55, .09] for x in np.linspace(-.02, .02, 9)])
    points, normals = np.concatenate([points, mouth]), np.concatenate([normals, np.tile((0, 0, 1.0), (9, 1))])
    strong, part = np.append(strong, ["Head"] * 9), np.append(part, ["mouth"] * 9)
    body = toon_moves.Body(b.names, b.parent, b.local, b.turn, points, strong, part)
    body.normals = normals
    return C.Worn(body, points, normals, faces, part, np.array([[body.of[bone]] for bone in strong]), np.ones((len(points), 1)), body.names)


WORN = dressed()
BODY = WORN.body
RULER = R.Ruler(WORN)


def arms_down(clip):
    """The arms hang beside the body."""
    for side, x in (("Left", 1), ("Right", -1)):
        clip = T.turned(clip, side + "Arm", (0, 0, 1), -30 * x)
    return clip


STANDS = arms_down(T.still(2.0))


def walking(speed=1.0, step=.5):
    """On the spot: one foot goes back on the floor while the other comes forward through the air."""
    long = BODY.at("LeftUpLeg")[1] - BODY.at("LeftFoot")[1]
    many = int(round(2 * step * RATE)) + 1
    t = np.arange(many) / RATE
    reach = np.arcsin(speed * step / 2 / long)
    clip, hips = arms_down(T.still(2 * step)), None
    for side, begins in (("Left", 0.0), ("Right", step)):
        u = ((t - begins) / step) % 2
        on = u <= 1
        way = np.where(on, np.sin(reach) * (1 - 2 * u), -np.sin(reach) * np.cos(np.pi * (u - 1)))
        lift = np.where(on, 0, np.sin(np.pi * (u - 1)))
        clip = T.turned(clip, side + "UpLeg", (1, 0, 0), -np.degrees(np.arcsin(way)) - 25 * lift)
        clip = T.turned(clip, side + "Leg", (1, 0, 0), 50 * lift)
        clip = T.turned(clip, side + "Foot", (1, 0, 0), np.degrees(np.arcsin(way)) - 25 * lift)
        hips = np.where(on, long * np.cos(np.arcsin(way)), 0) if hips is None else np.where(on & (hips == 0), long * np.cos(np.arcsin(way)), hips)
    return {**clip, "hips": (BODY.at("Hips") + np.stack([0 * t, hips - long, 0 * t], 1)).tolist()}


def sitting():
    """On a chair: thighs level, shins upright, a hand on the thigh."""
    clip = arms_down(T.still(2.0))
    for side in ("Left", "Right"):
        clip = T.turned(T.turned(clip, side + "UpLeg", (1, 0, 0), -88), side + "Leg", (1, 0, 0), 88)
    down = np.linalg.norm(BODY.at("LeftUpLeg") - BODY.at("LeftLeg"))
    return {**clip, "hips": [(BODY.at("Hips") - (0, down, .4)).tolist()] * len(clip["times"])}


def test_who_stands_still_has_all_marks():
    marks = RULER.marks(STANDS)
    assert R.total(marks) == 10 and marks["round"][0] == 0, marks


def test_each_fault_is_found_and_only_that():
    many = len(STANDS["times"])
    shake = np.zeros(many)
    shake[20:40] = 7 * (-1.0) ** np.arange(20)
    leap = np.zeros(many)
    leap[30:] = 45
    slid = np.array(STANDS["hips"])
    slid[:, 0] += .24 * np.array(STANDS["times"])
    cases = dict(body=T.turned(STANDS, "LeftArm", (0, 0, 1), -22), tremble=T.turned(STANDS, "Head", (0, 1, 0), shake), flip=T.turned(STANDS, "Head", (0, 1, 0), leap), slide={**STANDS, "hips": slid.tolist()},
                 floor={**STANDS, "hips": (np.array(STANDS["hips"]) - (0, .05, 0)).tolist()}, joints=T.turned(STANDS, "LeftHand", BODY.at("LeftHand") - BODY.at("LeftForeArm"), 130), legs=T.turned(STANDS, "LeftUpLeg", (0, 0, 1), -14),
                 jolt=T.turned(STANDS, "LeftArm", (1, 0, 0), leap * -1))
    for what, clip in cases.items():
        marks = RULER.marks(clip)
        assert marks[what][1] < 7.5, (what, marks)
        assert R.total(marks) <= marks[what][1] + 2


def test_the_floor_of_a_walk_is_measured_and_not_called_sliding():
    clip = walking(1.0)
    found = R.stances(R.Motion(BODY, clip), RULER.soles)
    assert np.allclose(R.floor_speed(found), (0, -1.0), atol=.08), R.floor_speed(found)
    assert RULER.marks(clip)["slide"][0] < 12
    _, about = M.finished(WORN, clip, "walk", steps=())
    row, _ = M.described(WORN, clip, about)
    assert row["kind"] == "walking" and abs(row["speed"] - 1) < .08 and row["repeats"] and "way" not in row and row["feet"]["left"] and row["feet"]["right"], row


def test_who_sits_is_known_with_the_seat_and_the_hand_on_the_thigh():
    clip = sitting()
    held = M.posture(BODY, R.Motion(BODY, clip).P)
    assert set(held) == {"seated"} and set(M.posture(BODY, R.Motion(BODY, STANDS).P)) == {"standing"}
    _, about = M.finished(WORN, clip, "sit", steps=())
    row, _ = M.described(WORN, clip, about)
    hip = np.linalg.norm(BODY.at("LeftLeg") - BODY.at("LeftFoot")) + BODY.at("LeftFoot")[1]
    assert row["kind"] == "seated" and abs(row["seat"] - (hip - .06)) < .05, (row, hip)
    # The left hand comes to lie on the thigh, and leaves it.
    motion = R.Motion(BODY, clip)
    thigh = (motion.at("LeftUpLeg")[0] + 2 * motion.at("LeftLeg")[0]) / 3 + (0, .06 + .022, 0)
    many = len(clip["times"])
    move = np.clip(np.minimum(np.arange(many), many - 1 - np.arange(many)) / 15, 0, 1)
    pose = M.limits.Pose(BODY, clip)
    goal = thigh * move[:, None] + pose.at("LeftHand") * (1 - move[:, None])
    for _ in range(6):
        M.limits.brought_back(pose, "LeftArm", "LeftForeArm", "LeftHand", goal, np.full(many, 1.0))
    ahead = M.limits.least(toon_moves.unit(BODY.at("LeftHandMiddle1") - BODY.at("LeftHand"))[None], np.array([[0, 0, 1.0]]))
    pose.lie("LeftHand", Rotation.from_rotvec(Rotation.from_matrix(ahead).as_rotvec() * move[:, None]).as_matrix())
    laid = {**clip, "turns": {**clip["turns"], **{bone: Rotation.from_matrix(pose.own[:, BODY.of[bone]]).as_quat().tolist() for bone in ("LeftArm", "LeftForeArm", "LeftHand")}}}
    found = [one for one in M.touched(RULER, R.Motion(BODY, laid)) if one["on"] == "thigh" and one["hand"] == "left"]
    assert len(found) == 1 and .2 < found[0]["from"] < .8 and 1.2 < found[0]["to"] < 1.9, found


def test_the_steps_go_in_order_and_what_is_missing_or_breaks_is_told():
    kept, seen = M.step, []

    def made_up(places):
        return {"a": ("a", lambda worn, clip, name: (seen.append("a"), ({**clip, "hips": [[0, 1.0, 0]] * len(clip["hips"])}, {"n": np.float64(1)}))[1]), "b": ("b", lambda worn, clip, name: 1 / 0),
                "c": ("c", lambda worn, clip, name: ({**clip, "hips": clip["hips"][:-1]}, {})), "d": ("d", lambda worn, clip, name: (seen.append(clip["hips"][0][1]), (clip, {}))[1])}.get(places[0], (None, None))
    M.step = made_up
    try:
        clip, about = M.finished(WORN, STANDS, "x", steps=(("one", ("a",)), ("two", ("nowhere",)), ("three", ("b",)), ("four", ("c",)), ("one", ("d",))))
    finally:
        M.step = kept
    assert seen == ["a", 1.0] and about["missing"] == ["two"] and set(about["broken"]) == {"three", "four"} and "one again" in about["steps"] and clip["hips"][0] == [0, 1.0, 0]
    row, _ = M.described(WORN, clip, about)
    assert any("three broke" in what for what in row["failed"])
    json.dumps(about["steps"])
    assert M.step(("toon_limits.repaired",))[1] is M.limits.repaired and M.step(("toon_nowhere.repaired",)) == (None, None)


def test_a_hand_led_away_and_sides_out_of_step_are_found():
    """Free of everything and quite even, and still not the movement that was recorded."""
    swing = 40 * np.sin(np.linspace(0, 4 * np.pi, 61)) ** 2
    both = lambda left, right: T.turned(T.turned(STANDS, "LeftArm", (0, 0, 1), left), "RightArm", (0, 0, 1), -right)
    recorded = both(swing, swing)
    marks = RULER.marks(recorded, recorded)
    assert marks["led"] == (0.0, 10) and marks["mirror"] == (0.0, 10)
    late = RULER.marks(both(swing, np.roll(swing, 6)), recorded)
    assert late["mirror"][1] < 7.5 and late["jolt"][1] > 9, late
    away = RULER.marks(both(swing + 70, swing + 70), recorded)
    assert away["led"][1] < 5 and away["mirror"][1] == 10 and R.total(away) <= away["led"][1] + 2, away
    assert "mirror" not in RULER.marks(both(swing, 0 * swing), both(swing, 0 * swing)), "who waves with one hand has no two sides"


def test_a_smoothing_that_spoils_is_told_and_what_it_spoilt_runs_again():
    many = len(STANDS["times"])
    slides = {**STANDS, "hips": (np.array(STANDS["hips"]) + np.outer(.24 * np.arange(many) / RATE, (1, 0, 0))).tolist()}
    runs = []

    def places(what):
        return {"even": lambda worn, clip, name: (runs.append("smooth"), (slides if len(runs) > 2 else clip, {}))[1], "feet": lambda worn, clip, name: (runs.append("steps"), ({**clip, "hips": STANDS["hips"]}, {}))[1]}[what[0]]
    kept, M.step = M.step, lambda what: (what[0], places(what)) if what else (None, None)
    try:
        clip, about = M.finished(WORN, STANDS, "x", steps=(("smooth", ("even",)), ("steps", ("feet",)), ("smooth", ("even",))))
    finally:
        M.step = kept
    assert about["spoilt"]["smooth again"]["slide"][1] > 20 and about["mended"]["run_again"] == ["steps"] and runs == ["smooth", "steps", "smooth", "steps"]
    assert about["marks"]["slide"][1] == 10 and np.allclose(clip["hips"], STANDS["hips"])


def test_who_sits_is_seated_before_the_feet_are_set():
    """The way from standing to the chair was taken out of the hips: only the seat, asked first, can still tell it."""
    worn = chair.WORN
    worn.body.normals = np.tile((0, 1.0, 0), (len(worn.body.points), 1))
    steps = tuple(one for one in M.STEPS if one[0] in ("steps", "seat"))
    assert [what for what, _ in steps] == ["steps", "seat"]
    for clip in (chair.sitting_down(), chair.sitting_down(-.02)):
        assert [what for what, _ in M.in_order(worn, clip, steps)] == ["seat", "steps"]
        new, about = M.finished(worn, clip, "x", steps=steps)
        assert not about["broken"] and list(about["steps"]) == ["seat", "steps"], about
        travel = about["steps"]["seat"]["travel"]
        assert abs(travel[0][1] - .40) < .03 and np.abs(travel[1]).max() < .01, travel
        hips = R.Motion(worn.body, new).at("Hips")
        assert abs(hips[0, 2] - hips[-1, 2] - .40) < .03 and about["marks"]["slide"][0] < 1, "and the hips go that way while the feet stand"
    order = lambda clip: [what for what, _ in M.in_order(WORN, clip, M.STEPS)]
    written = [what for what, _ in M.STEPS]
    assert order(STANDS) == order(walking(1.0)) == written, "who stands or walks keeps the order"
    seated = order(sitting())
    assert seated.index("seat") + 1 == seated.index("steps") and sorted(seated) == sorted(written)


def test_what_a_smoothing_spoilt_of_who_sits_is_put_right_seat_first():
    seen, kept = [], M.step
    bad = {**STANDS, "hips": (np.array(STANDS["hips"]) + np.outer(.24 * np.arange(61) / RATE, (1, 0, 0))).tolist()}

    def places(what):
        name = what[0]
        return name, lambda worn, clip, _: (seen.append(name), (bad if name == "smooth" else STANDS if name == "steps" else clip, {}))[1]
    M.step = places
    try:
        for steps in ((("steps", ("steps",)), ("seat", ("seat",))), (("seat", ("seat",)), ("steps", ("steps",)))):
            seen.clear()
            motion = R.Motion(BODY, STANDS)
            before, after = (STANDS, RULER.marks(STANDS, motion)), (bad, RULER.marks(bad, motion))
            M.mended(WORN, "x", RULER, motion, before, after, {"slide": [0, 24]}, steps, dict(steps={}, seconds={}, broken={}))
            assert seen == [what for what, _ in steps], seen
    finally:
        M.step = kept


def test_of_two_that_are_held_down_alike_the_better_one_is_kept():
    """One thing that neither can help holds both totals down; the rest must not be forgotten for it."""
    class Same:
        marks = staticmethod(lambda clip, _: {"slide": (0.0, 10.0), "jolt": (0.0, 10.0), "body": (40.0, 5.0)})
    worse, better = {"slide": (24.0, 8.0), "jolt": (0.0, 10.0), "body": (40.0, 5.0)}, {"slide": (0.0, 10.0), "jolt": (0.0, 10.0), "body": (40.0, 5.0)}
    assert R.total(worse) == R.total(better), "the worst one decides"
    _, marks = M.mended(WORN, "x", Same, None, (STANDS, worse), (STANDS, better), {}, (), dict(steps={}, seconds={}, broken={})); assert marks["slide"][1] == 10


def test_a_sole_that_an_ankle_cannot_lay_flat_stands_on_its_edge():
    """A leg far out to the side with the foot flat on the floor: the limit tilts the foot, and it neither goes through the floor nor hangs over it."""
    out = T.comes_and_goes(58)
    clip = T.turned(T.turned(STANDS, "LeftUpLeg", (0, 0, 1), out), "LeftFoot", (0, 0, 1), 0)
    pose = M.limits.Pose(BODY, clip)
    pose.lie("LeftFoot", np.repeat(BODY.world[BODY.of["LeftFoot"]][None], pose.many, axis=0))
    clip = {**clip, "turns": {**clip["turns"], "LeftFoot": Rotation.from_matrix(pose.own[:, BODY.of["LeftFoot"]]).as_quat().tolist()}}
    new, told = M.limits.repaired(WORN, clip)
    assert told["joints"]["LeftFoot"] > 5 and M.limits.measured(BODY, new) == {}
    low = [M.limits.lowest(p, "LeftFoot", p.at("LeftFoot"), p.world("LeftFoot")) for p in (M.limits.Pose(BODY, clip), M.limits.Pose(BODY, new))]
    assert np.abs(low[1] - low[0]).max() < .004, np.abs(low[1] - low[0]).max()


def test_the_slow_step_runs_only_when_needed_and_only_for_the_better():
    deep = T.turned(STANDS, "LeftArm", (0, 0, 1), -22)
    runs, gives = [], []
    kept, M.step = M.step, lambda what: ("slow", lambda worn, clip, name: (runs.append(1), (gives[-1], {}))[1])
    try:
        clip, about = M.finished(WORN, STANDS, "x", steps=(("windows", ("slow",)),))
        assert not runs and clip is STANDS and about["steps"]["windows"] == "nothing left to do"
        gives.append(STANDS)
        clip, _ = M.finished(WORN, deep, "x", steps=(("windows", ("slow",)),))
        assert np.allclose(clip["turns"]["LeftArm"], STANDS["turns"]["LeftArm"]) and runs == [1]
        gives.append(T.turned(deep, "LeftArm", (0, 0, 1), -15))
        clip, about = M.finished(WORN, deep, "x", steps=(("windows", ("slow",)),))
        assert clip is deep and "windows" in about["undone"]
    finally:
        M.step = kept


def test_an_arm_is_not_laid_at_the_side_when_that_puts_it_into_the_body():
    deep, kept = T.turned(STANDS, "LeftArm", (0, 0, 1), -22), M.step
    M.step = lambda what: ("fast", lambda worn, clip, name: (deep, {}))
    try:
        clip, about = M.finished(WORN, STANDS, "x", steps=(("side", ("fast",)),))
        assert clip is STANDS and "side" in about["undone"]
    finally:
        M.step = kept


def test_a_hair_too_deep_at_the_side_costs_the_arm_a_few_degrees_and_not_the_whole_step():
    """A finger that is a little wider tips the mark of the arm at the side: it goes out a little, and is not left where it stood off before. (The one above is still given up: no room helps it.)"""
    off, kept, asked = T.turned(STANDS, "LeftArm", (0, 0, 1), 20), M.step, []
    side = lambda deep: lambda worn, clip, name, more=0.0: (asked.append(more), (T.turned(STANDS, "LeftArm", (0, 0, 1), more - deep), {"Left": [more]}))[1]
    out = lambda clip: float(np.degrees((Rotation.from_quat(STANDS["turns"]["LeftArm"][5]).inv() * Rotation.from_quat(clip["turns"]["LeftArm"][5])).magnitude()))
    found = []
    try:
        for deep in np.arange(0, 16, 1.0):
            M.step = lambda what, deep=deep: ("toon_rest.beside", side(deep))
            clip, about = M.finished(WORN, off, "x", steps=(("side", ("toon_rest.beside",)),))
            assert clip is not off and not about["undone"] and about["steps"]["side"] == {"Left": [asked[-1]]}, (deep, about["undone"])
            found.append((deep, asked[-1], out(clip)))
    finally:
        M.step = kept
    assert max(more for _, more, _ in found) > 0 and max(asked) <= 8, found
    assert max(abs(deep - more - away) for deep, more, away in found if deep >= more) < .1, found
    assert np.abs(np.diff([more - deep for deep, more, _ in found])).max() <= 4, ("no wider finger makes the arm leap", found)


def test_what_may_follow():
    raised = T.turned(STANDS, "LeftArm", (0, 0, 1), np.linspace(0, 100, 61))
    poses = {}
    for name, clip in dict(stands=STANDS, raises=raised, sits=sitting()).items():
        poses[name] = M.ends(BODY, R.Motion(BODY, clip))[0]
    rows = {"stands": dict(starts="standing", ends="standing", repeats=True), "raises": dict(starts="standing", ends="standing", repeats=False), "sits": dict(starts="seated", ends="seated", repeats=True)}
    after = M.follows(rows, poses)
    assert set(after["stands"][0]) == {"stands", "raises"} and after["raises"][0] == [] and after["sits"] == (["sits"], [])


def test_only_the_keys_that_are_needed():
    t = np.arange(91) / 30
    keys = Rotation.from_euler("xy", np.stack([40 * np.sin(t * 2), 25 * np.sin(3 * t)], 1), degrees=True).as_quat()
    rows, all_ = M.thinned(t, keys, .1)
    back = toon_moves.unit(np.stack([np.interp(t, t[rows], all_[rows, k]) for k in range(4)], 1))
    assert len(rows) < 80, len(rows)
    assert np.degrees((Rotation.from_quat(back).inv() * Rotation.from_quat(keys)).magnitude()).max() < .11
    assert len(M.thinned(t, np.tile([0, 0, 0, 1.0], (91, 1)), .1)[0]) == 1


def test_all_the_files_of_a_person_and_going_on_where_it_stopped():
    folder = Path(tempfile.mkdtemp(prefix="toon-motion-"))
    (folder / "somebody.glb").write_bytes(b"a body")
    clips = {"stands": STANDS, "walks": walking(1.0), "looks": T.turned(STANDS, "Head", (0, 1, 0), T.comes_and_goes(140))}
    (folder / "clips.json").write_text(json.dumps({"clips": clips}))
    kept = C.Worn.read, toon_moves.Body.read, M.STEPS, M.finished
    C.Worn.read, toon_moves.Body.read = (lambda path: WORN), (lambda path: BODY)
    M.STEPS = (("limits", ("toon_limits.repaired",)), ("steps", ("toon_nowhere.repaired",)), ("limits", ("toon_limits.kept",)))
    whole = kept[3]
    M.finished = lambda worn, clip, name="": whole(worn, clip, name, M.STEPS)
    go = lambda **more: M.person(folder / "somebody.glb", folder / "clips.json", folder / "out", glb_too=True, say=lambda line: None, **more)
    try:
        assert go(part=(0, 2)) is None and not (folder / "out/motion.json").exists(), "the others are not there yet"
        told = go(part=(1, 2))
        assert told and set(told["clips"]) == set(clips) and told["steps_left_out"] == ["steps"]

        def never(*_):
            raise AssertionError("worked out twice")
        M.finished = never
        assert go()["clips"] == told["clips"]
    finally:
        C.Worn.read, toon_moves.Body.read, M.STEPS, M.finished = kept
    listed = json.loads((folder / "out/motion.json").read_text(encoding="utf-8"))["clips"]
    assert listed["looks"]["was"] < listed["looks"]["quality"] and listed["looks"]["seconds"] == 2.0 and listed["walks"]["kind"] == "walking"
    wire = json.loads((folder / "out/clips/looks.clip.json").read_text())
    assert wire["clip"]["duration"] == 2.0 and {"bindPositions", "bindRotations", "groundSpeed", "legLengthM"} <= set(wire) and json.loads((folder / "out/clips/walks.clip.json").read_text())["groundSpeed"] > .9
    # And the one file: every movement on bones of the right names, the turns as they were worked out.
    doc, binary = toon_glb.read(folder / "out/clips.glb")
    assert {one["name"] for one in doc["animations"]} == set(clips) and [node["name"] for node in doc["nodes"]] == BODY.names
    clip = json.loads((folder / "out/parts/looks.json").read_text())["clip"]
    table = toon_glb.clip_table(doc, binary, next(one for one in doc["animations"] if one["name"] == "looks"))
    times, keys, _ = table["Head", "rotation"]
    keys = toon_moves.unit(np.asarray(keys, float))
    now = toon_moves.unit(np.stack([np.interp(clip["times"], times, keys[:, k]) for k in range(4)], 1))
    assert np.degrees((Rotation.from_quat(now).inv() * Rotation.from_quat(clip["turns"]["Head"])).magnitude()).max() < .15
    assert np.isclose(table["Hips", "translation"][0][-1], 2.0)


def test_what_was_worked_out_is_old_when_any_file_behind_it_changed():
    """Only the files named in `STEPS` counted: after a repair of `toon_free` or `toon_clear` the old movements were taken again without a word."""
    with tempfile.TemporaryDirectory() as folder:
        for path in Path(M.__file__).parent.glob("*.py"):
            (Path(folder) / path.name).write_bytes(path.read_bytes())
        before = M.stamp(b"body", {}, folder); assert M.stamp(b"body", {}, folder) == before == M.stamp(b"body", {})
        for name in ("toon_free", "toon_clear", "toon_ruler", "toon_motion", "toon_things", "toon_limits"):
            path = Path(folder) / f"{name}.py"; was = path.read_bytes(); path.write_bytes(was + b"\n"); assert M.stamp(b"body", {}, folder) != before, name; path.write_bytes(was)
        path = Path(folder) / "toon_hair_buns.py"; path.write_bytes(b"\n"); assert M.stamp(b"body", {}, folder) == before, "a file that has no hand in it does not count"


if __name__ == "__main__":
    run_all(globals(), "motion")
