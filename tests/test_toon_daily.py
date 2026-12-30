"""Our movements of a day with things and with two people: hands meet what they hold, two who were worked out apart meet, feet do not slide, nothing jerks: `python tests/test_toon_daily.py`."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as S  # noqa: E402
import toon_daily as Y  # noqa: E402
import toon_moves as M  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def person(size=1.0):
    """The made-up person of the other tests, as tall as one likes, with cheeks."""
    b = S.somebody(); cheeks = np.array([[x * .07, 1.565, .05 + z] for x in (-1, 1) for z in (-.004, 0, .004)]); points = np.concatenate([b.points, cheeks]) * size
    new = M.Body(b.names, b.parent, b.local * size, b.turn, points, np.concatenate([b.strong, np.array(["Head"] * 6, object)]), np.concatenate([b.part, np.array(["skin"] * 6, object)]))
    return S.skinned(new, slice(None), np.concatenate([b.normals, np.zeros((6, 3))]))


ONE, TWO = person(), person(.95)
CLIPS = {n: f(ONE) for n, f in Y.DAILY.items() if n not in Y.STOPPED}


def other(places, apart, aside=0.0):
    """Places of who stands in front, turned round, seen from here."""
    return np.array(places) * [-1, 1, -1] + [aside, 0, apart]


def test_nothing_jerks_and_no_foot_slides():
    assert set(Y.DAILY) == set(Y.TOLD)
    for name, clip in CLIPS.items():
        for bone in ("LeftHand", "RightHand", "Head"):
            assert np.linalg.norm(np.diff(clip["places"][bone], 2, axis=0), axis=1).max() * M.FPS ** 2 < 30, (name, bone)
        for s in M.SIDES:
            ball = clip["places"][s + "ToeBase"]; down = ball[:, 1] < ball[:, 1].min() + .004; both = down[1:] & down[:-1]
            assert np.linalg.norm(np.diff(ball[:, [0, 2]], axis=0), axis=1)[both].max() * M.FPS < .05, (name, s)


def test_hands_meet_what_they_hold():
    for name, clip in CLIPS.items():
        for what, (_, off) in clip.get("met", {}).items():
            assert off < 25, (name, what, off)


def test_things_are_held_by_the_skin_of_the_fingers():
    bad = {}
    for name in ("parleBagFloor", "parleBagChair", "parlePayCard", "parlePayTap", "parleDoorPull", "parleDoorPush", "parleShakeHands"):  # one limit for all
        try:
            S.held_well(ONE, name, CLIPS[name])
        except AssertionError as e:
            bad[name] = str(e)
    for name in bad:
        print("NOT GOOD YET", name, bad[name])
    assert set(bad) <= set(Y.NOT_GOOD), bad


def test_things_have_a_place_for_every_frame():
    for name, clip in CLIPS.items():
        for thing, p in clip.get("props", {}).items():
            for way in ([p["track"]] if "track" in p else p["cords"]):
                assert len(way) in (1, len(clip["times"])) and np.isfinite(np.array(way)).all(), (name, thing)


def test_two_people_worked_out_apart_meet():
    a, b = CLIPS["parleShakeHands"], Y.shake_hands(TWO)
    assert np.linalg.norm(np.array(a["palm"]) - other(b["palm"], *reversed(a["partner"]["at"])), axis=1)[33:66].max() < .004


def test_the_files_for_the_game():
    folder, read = Path(tempfile.mkdtemp(prefix="toon-daily-")), M.Body.read; M.Body.read = staticmethod(lambda path: ONE)
    rows = Y.for_game("x.glb", folder, ["parleShakeHands", "parleDoorPush"]); M.Body.read = read
    assert [r["file"] for r in rows] == ["parle-door-push.glb", "parle-shake-hands.glb"]
    assert json.loads((folder / "things/parleShakeHands.json").read_text())["partner"]["at"][1] == Y.APART and json.loads((folder / "things/parleDoorPush.json").read_text())["moved"][1] > 0


if __name__ == "__main__":
    run_all(globals(), "toon_daily")
