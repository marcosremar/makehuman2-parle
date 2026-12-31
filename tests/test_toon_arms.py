"""Arms that stay out of the body (`tools/toon_arms.py`), on the made-up character of `toon_small.py`: run with `python tests/test_toon_arms.py` (numpy, scipy and cv2)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools"), str(Path(__file__).resolve().parent.parent)]
import toon_arms  # noqa: E402
import toon_glb  # noqa: E402
import toon_small  # noqa: E402
from core.toon.figure import TO_BLENDER, Figure  # noqa: E402
from toon_dressed import run_all  # noqa: E402

FOLDER = Path(tempfile.mkdtemp(prefix="toon-arms-"))


def somebody(name, **clips):
    """The character with clips that hold the arms down by so many degrees from where they rest, straight out: {clip: (left, right)}, or a list of those, one a second."""
    path = toon_small.write(FOLDER / f"{name}.glb", toon_small.character(clips=False))
    bones, (doc, binary) = Figure.read(path, images=False).bones, toon_glb.read(path)
    binary, told, back = bytearray(binary), {}, TO_BLENDER[:3, :3]
    for clip, down in clips.items():
        told[clip] = []
        keys = down if isinstance(down, list) else [down] * 2
        for side, much in zip(("Left", "Right"), zip(*keys)):
            arm = bones.names.index(f"{side}Arm")
            above, lying = (bones.lying[place][:3, :3] / np.linalg.norm(bones.lying[place][:3, :3], axis=0) for place in (bones.parent[arm], arm))
            turns = [toon_arms.quaternion(above.T @ back.T @ toon_arms.swing(1 if side == "Left" else -1, -one, 0) @ back @ lying) for one in much]
            told[clip].append((f"{side}Arm", "rotation", np.arange(len(turns), dtype=float), np.stack(turns), "LINEAR"))
    toon_glb.add_clips(doc, binary, told)
    toon_glb.write(path, doc, binary)
    return path


def test_out_is_out_on_both_sides():
    left, right = (toon_arms.swing(side, 20, 0) @ np.array([0, 0, -1.0]) for side in (1, -1))
    assert left[0] > 0.3 and right[0] < -0.3 and np.allclose(left[1:], right[1:]), "a hanging arm goes to its own side"
    apart = np.maximum(0.040 - 0.002 * toon_arms.OUT[:, None] - 0.002 * toon_arms.AHEAD, 0)
    assert toon_arms.chosen(apart, toon_arms.MEETING)[0] <= toon_arms.MEETING and toon_arms.chosen(apart, toon_arms.MEETING)[1] >= 12, "hands that meet go to the front together"
    ahead = toon_arms.swing(1, 0, 12) @ np.array([0, 0, -1.0])
    assert ahead[1] < -0.2 and abs(ahead[0]) < 1e-9, "and to the front, where the face looks"
    x, y, z, w = toon_arms.quaternion(toon_arms.turn((0, 0, 1), 90))
    assert np.allclose((x, y, z, w), (0, 0, np.sqrt(0.5), np.sqrt(0.5)))


def test_the_least_that_is_enough_is_taken():
    deep = np.maximum(0.030 - 0.004 * toon_arms.OUT[:, None] - 0.0 * toon_arms.AHEAD, 0)
    # A hand counts as out at 3 mm (`TOUCHES`; it was 10, and what was left could be seen): 30 - 4 x degrees falls under 3 mm at 6.75, and the next step of two degrees is 8. With 10 mm it was 6.
    out, ahead, was, now = toon_arms.chosen(deep)
    assert (out, ahead) == (8.0, 0.0) and was == 0.030 and now <= toon_arms.TOUCHES, (out, ahead, was, now)
    assert toon_arms.chosen(np.zeros_like(deep))[:2] == (0.0, 0.0), "who touches nothing keeps the clip"
    assert toon_arms.chosen(np.full_like(deep, 0.05))[:2] == (0.0, 0.0), "and so does who would gain nothing by it"


def test_an_arm_in_the_body_comes_out_and_the_other_stays():
    path = somebody("one", walk=(112, 45), waving=(-40, 45))
    before = {clip: toon_arms.depths(Figure.read(path, images=False), clip) for clip in ("walk", "waving")}
    assert before["walk"]["Left"][0, 0] > 0.015 and before["walk"]["Right"][0, 0] < 0.005, before["walk"]
    result = FOLDER / "one-out.glb"
    about = toon_arms.fitted(path, result)
    left, right = about["clips"]["walk"]["left"], about["clips"]["walk"]["right"]
    assert left["out"] > 0 and left["now_mm"] < 0.5 * left["was_mm"] and (right["out"], right["ahead"]) == (0, 0), about
    assert about["clips"]["waving"] == dict(left=dict(out=0.0, ahead=0.0, was_mm=0.0, now_mm=0.0), right=dict(out=0.0, ahead=0.0, was_mm=0.0, now_mm=0.0)), about
    assert json.loads((FOLDER / "one-out.arms.json").read_text(encoding="utf-8")) == about and np.isclose(about["locomotion"], np.radians(left["out"]), atol=1e-3)
    # The file does what was tried: read again, the arm lies as deep as was told, and nothing else has moved.
    after = Figure.read(result, images=False)
    assert abs(1000 * toon_arms.depths(after, "walk")["Left"][0, 0] - left["now_mm"]) < 1.0
    old = Figure.read(path, images=False)
    names = old.bones.names
    for clip in ("walk", "waving"):
        for number, name in enumerate(names):
            same = np.allclose(old.pose(clip, 0.5)[number], after.pose(clip, 0.5)[number], atol=1e-4)
            assert same == (clip != "walk" or name not in ("LeftArm", "LeftForeArm", "LeftHand")), (clip, name)


def test_a_hand_on_a_belly_goes_to_the_front_and_one_at_the_head_stays_there():
    # What only the front helps: 50 mm deep, 2 mm less for each degree, so 23.5 of them; the next that is tried is 24.
    deep = np.maximum(0.050 - 0.0 * toon_arms.OUT[:, None] - 0.002 * toon_arms.AHEAD, 0)
    assert toon_arms.chosen(deep)[:2] == (0.0, 24.0) and toon_arms.chosen(deep, toon_arms.MEETING)[:2] == (0.0, 24.0), toon_arms.chosen(deep)
    assert toon_arms.chosen(deep, toon_arms.AT_HEAD)[1] == toon_arms.AT_HEAD_AHEAD, "a telephone stays at the ear"


def test_hands_that_meet_go_the_same_way():
    path, was = somebody("meet", walk=(112, 45)), toon_arms.most_out
    try:
        toon_arms.most_out = lambda *_: toon_arms.MEETING
        rows = toon_arms.fitted(path, FOLDER / "meet-out.glb")["clips"]["walk"]
    finally:
        toon_arms.most_out = was
    left, right = rows["left"], rows["right"]
    assert (left["out"], left["ahead"]) == (right["out"], right["ahead"]) != (0.0, 0.0), rows
    assert left["now_mm"] < left["was_mm"], rows


def test_hands_that_only_pass_each_other_do_not_meet():
    # Both arms straight ahead: the hands are near each other all the time.
    path, near = somebody("run", jogging=(0, 0), clapping=(0, 0)), toon_arms.MEET
    try:
        toon_arms.MEET = 9.0
        figure = Figure.read(path, images=False)
        assert toon_arms.most_out(figure, "clapping") == toon_arms.MEETING
        assert toon_arms.most_out(figure, "jogging") > toon_arms.MEETING, "who runs may open the arms"
    finally:
        toon_arms.MEET = near


def test_the_turn_changes_in_time_and_goes_back():
    # Free, 40 mm deep for a while (2 mm less for each degree out: 18.5 of them, so 20), and free again.
    deep = np.where(np.arange(21)[:, None, None] // 7 == 1, np.maximum(0.040 - 0.002 * toon_arms.OUT[:, None] - 0.0 * toon_arms.AHEAD, 0), 0.0)
    way, turns = toon_arms.cheapest(np.stack([toon_arms.priced(one) for one in deep]), loop=True)
    assert turns[0].tolist() == turns[-1].tolist() and turns[0, 0] <= 4 and turns[10, 0] >= 18, turns.tolist()
    assert np.abs(np.diff(turns[:, 0])).max() <= 14, "slowly there and back: so many degrees in a quarter of a second"
    pinned = toon_arms.cheapest(np.stack([toon_arms.priced(one) for one in deep]), pinned={10: 0})[1]
    assert pinned[10].tolist() == [0.0, 0.0] and pinned[7, 0] > 0, "and nowhere else where it is told where to be"


def test_a_gesture_in_which_the_hands_meet_once_is_led_out_beside_that():
    # The arms rest in the body to begin with and at the end; between that they are held out beside it, and for that moment the hands count as meeting.
    path, was, was_at = somebody("once", hug=[(112, 112), (112, 112), (30, 30), (112, 112), (112, 112)]), toon_arms.most_out, toon_arms.most_at
    try:
        toon_arms.most_out = lambda *_: toon_arms.MEETING
        toon_arms.most_at = lambda figure, clip, moments: np.where(np.abs(np.asarray(moments) - 0.5) < 0.08, toon_arms.MEETING, 90.0)
        rows = toon_arms.fitted(path, FOLDER / "once-out.glb")["clips"]["hug"]
    finally:
        toon_arms.most_out, toon_arms.most_at = was, was_at
    assert rows["left"].get("changes") and rows["left"]["out"] > toon_arms.MEETING, rows
    before, after = (Figure.read(one, images=False) for one in (path, FOLDER / "once-out.glb"))
    ends = [toon_arms.depths_at(figure, "hug", [0.0, 1.0])["Left"][:, 0, 0].max() for figure in (before, after)]
    assert ends[0] > 0.015 and ends[1] < 0.006, ends


def test_the_game_gets_one_turn_for_walking_and_one_for_each_gesture_that_wants_it():
    line = lambda deep, by: np.maximum(deep - by * toon_arms.OUT[:, None] - 0.0 * toon_arms.AHEAD, 0)
    told = {"idle": (line(0.020, 0.002), 90.0), "walk": (line(0.024, 0.002), 90.0), "jogging": (line(0.090, 0.002), 90.0), "maleWalk": (line(0.2, 0), 90.0), "sitChairIdle": (line(0.2, 0), 90.0),
            **{clip: (line(0, 0), 90.0) for clip in ("waving", "talking", "thinking", "nodYes", "counting", "yawn")}, "yellOut": (line(0.030, 0.004), 90.0)}
    said = toon_arms.settings(told, "female")
    # One angle serves all standing and walking clips, so it is chosen by their mean (it was the worst of them, which one clip alone could push up): (20 + 24) / 2 - 2 x degrees is under 3 mm at 9.5, so 10.
    # jogging, maleWalk and sitChairIdle no angle helps, and they have no say. yellOut: 30 - 4 x degrees is under 3 mm at 6.75, so 8 degrees = 0.14.
    assert np.isclose(said["armAbductionRad"], np.radians(10), atol=1e-3), said
    assert said["gestureAbduction"] == dict(armRad=0.0, forearmRad=0, forwardRad=0.0, byClip={"yellOut": dict(armRad=0.14, forearmRad=0, forwardRad=0.0)}), said


def test_a_lining_is_no_body():
    figure = Figure.read(somebody("two", walk=(45, 45)), images=False)
    trunk = np.flatnonzero(toon_arms.shares(figure, toon_arms.TRUNK) > 0.6)
    before = toon_arms.faces_out(figure, trunk)
    figure.whole.normals[trunk] *= -1
    after = toon_arms.faces_out(figure, trunk)
    assert before.mean() > 0.8 and after.mean() < before.mean(), (before.mean(), after.mean())


if __name__ == "__main__":
    run_all(globals(), "toon_arms")
