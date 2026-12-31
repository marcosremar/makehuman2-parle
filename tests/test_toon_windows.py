"""Only the stretches of a movement in which a hand is in something are changed, and the change fades out: `python tests/test_toon_windows.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_windows as windows  # noqa: E402


def test_stretches_that_meet_are_one_and_the_noise_is_none():
    deep = np.zeros(200); deep[[50, 60]] = 0.01; deep[150] = 0.0009
    assert windows.windows(deep, 12) == [(38, 72)]
    deep[0] = deep[199] = 0.005
    assert windows.windows(deep, 12) == [(0, 12), (38, 72), (187, 199)], "and none goes past the ends"


def test_a_stretch_is_opened_only_round_what_is_worth_it():
    """An arm that lies on the side by two millimetres all the while made one stretch of the whole movement as soon as something was deep for a moment."""
    deep = np.full(600, 0.002); deep[300:304] = 0.012
    assert windows.windows(deep, 12) == [(0, 599)] and windows.windows(deep, 12, windows.WORTH) == [(288, 315)]
    asked = []; old = windows.solved, windows.hits, windows.clear.laid_out, windows.clear.walk, windows.clear.around
    windows.solved = lambda worn, clip, over=windows.FINE: (asked.append(over), (dict(clip), {"after": 3.0}))[1]; windows.hits = lambda *_: deep; windows.clear.laid_out = lambda body, clip: (np.zeros(600), 0, 0); windows.clear.walk = lambda *_: (0, 0); windows.clear.around = lambda *_: ()
    try:
        windows.repaired(type("Worn", (), {"body": None}), {})
    finally:
        windows.solved, windows.hits, windows.clear.laid_out, windows.clear.walk, windows.clear.around = old
    assert asked == [windows.WORTH]


def test_the_change_is_whole_where_it_was_wrong_and_gone_at_the_edges():
    deep = np.zeros(120); deep[55:61] = 0.02; u = windows.share(deep, 20, 95, 0.05, False)
    assert u[35:41].min() > 0.995 and u[0] < 0.01 and u[-1] < 0.01
    assert abs(np.diff(u, 2)).max() < 0.03, "it comes and goes without a jolt"


def test_a_hand_led_farther_takes_longer_to_come_back():
    deep = np.zeros(200); deep[100] = 0.02; near, far = (windows.share(deep, 20, 180, go, False).sum() for go in (0.01, 0.20))
    assert far > near


def test_the_end_of_a_loop_is_near_its_beginning():
    deep = np.zeros(91); deep[88:] = 0.02
    assert windows.share(deep, 0, 90, 0.02, True)[0] > 0.9 and windows.share(deep, 0, 90, 0.02, False)[0] < 0.01


def test_a_touch_of_two_pictures_is_solved_and_a_clip_that_does_not_loop_keeps_its_end():
    """It fell between the pictures of the first look when that took every third one."""
    m, bad = 60, (31, 32)
    class Body: of = {s + n: i + 1 + 3 * k for k, s in enumerate(windows.clear.SIDES) for i, n in enumerate(windows.ARM)}
    class Worn: body = Body()
    eye = np.tile(np.eye(3), (m, 7, 1, 1)); aside = windows.Rotation.from_rotvec([0, 0, 0.3]).as_matrix(); clip = {"times": list(np.arange(m) / 30), "hips": [[k * .05, 0, 0] for k in range(m)], "turns": {n: [[0, 0, 0, 1]] * m for n in Body.of}}
    old = {n: getattr(windows.clear, n) for n in ("laid_out", "walk", "around", "looked", "clear", "bend")}

    def laid_out(body, c):
        n = len(c["times"]); own = np.tile(np.eye(3), (n, 7, 1, 1))
        for x, i in Body.of.items():
            own[:, i] = windows.Rotation.from_quat(c["turns"][x]).as_matrix()
        return np.array(c["times"]), own, np.array(c["hips"])

    def walk(body, own, hips):
        P = np.zeros((len(own), 7, 3)); P[:] = hips[:, None]; P[:, 1:] += np.einsum("tnij,j->tni", own[:, 1:], [0, .5, 0]); P[:, 0] += [0, 1, 0]; return P, own

    def looked(worn, P, W, s, frames, *_, **__):  # the left arm is in something in two pictures, unless it is turned aside
        at = np.array(clip["hips"])[:, 0]; return {i: [("skin", [0], np.array([.02]), None)] for i in frames if s == "Left" and round(P[i, 0, 0] / .05) in bad and W[i, Body.of["LeftArm"], 0, 1] > -.25 and len(at)}
    try:
        windows.clear.laid_out, windows.clear.walk, windows.clear.looked = laid_out, walk, looked; windows.clear.around = lambda *_: (); windows.clear.bend = lambda P, of, s: np.zeros(len(P))
        windows.clear.clear = lambda worn, part, loop: ({**part, "turns": {**part["turns"], "LeftArm": windows.Rotation.from_matrix(np.tile(aside, (len(part["times"]), 1, 1))).as_quat().tolist()}}, {})
        new, told = windows.solved(Worn(), clip)
    finally:
        for n, f in old.items():
            setattr(windows.clear, n, f)
    turn = np.array(new["turns"]["LeftArm"]); assert told["before"] == 20.0 and told["after"] == 0 and abs(turn[31, 2]) > .14 and abs(turn[[0, -1], 2]).max() < 1e-3


def test_a_loop_wrong_only_at_its_last_picture_is_cut_open_far_from_it():
    deep = np.zeros(91); deep[90] = 0.02; assert windows.quiet(deep) == 45
    deep[30] = 0.02; assert windows.quiet(deep) == 60, "the last picture is the first one again"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test(); print("ok", name)
