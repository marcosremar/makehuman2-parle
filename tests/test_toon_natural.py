"""Gestures as people make them: the nearer joint leads, the fingers come one after the other, a face is never the same on both sides nor all at once, lids and eyes live, and nobody repeats themselves: `python tests/test_toon_natural.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_talk as Y  # noqa: E402
import toon_moves as moves  # noqa: E402
import toon_natural as N  # noqa: E402
import toon_talk as T  # noqa: E402
from toon_dressed import run_all  # noqa: E402

LAID = ("parleThanks", "parleThink", "parleHoldBelly", "parleHoldHead", "parlePointSelf", "parleClap")  # where the hand has to be somewhere: how the arm comes there is told by that
TOLD = {}


def told(name):
    if name not in TOLD:
        TOLD[name] = N.measured(Y.BODY, Y.made(name))
    return TOLD[name]


def test_the_ruler_tells_who_comes_later():
    t = np.arange(120) / 30; a = np.exp(-((t - 1.5) / .2) ** 2); b = np.exp(-((t - 1.6) / .2) ** 2); assert abs(N.lag(a, b) - .1) < .01 and abs(N.lag(b, a) + .1) < .01 and abs(N.lag(a, a)) < .001


def test_the_fingers_come_one_after_the_other():
    for name in ("parleWave", "parleTalk", "parleComeHere", "parleShrug"):
        for s in ("Left", "Right"):
            if s in told(name):
                assert 40 <= told(name)[s]["chain"] <= 160, (name, s, told(name)[s]["chain"])


def test_the_forearm_comes_after_the_upper_arm_and_the_hand_after_it():
    for name in ("parleTalk", "parleWave"):  # (not in a shrug, where the forearms open and the upper arms follow)
        for s in ("Left", "Right") if name == "parleTalk" else ("Right",):
            first, last = told(name)[s]["after"]; assert 20 <= first <= 160 and first + last >= 50, (name, s, first, last)


def test_the_collar_bone_goes_up_with_the_arm():
    for name in ("parleTalk", "parleWave"):  # Ludewig 2009: 6 degrees over the whole rise of an arm
        assert 2 <= told(name)["Right"]["collar"] <= 14, (name, told(name)["Right"]["collar"])


def test_a_face_is_not_the_same_on_both_sides_nor_all_at_once():
    for name in T.TALK:
        assert .04 <= told(name)["uneven"] <= .30, (name, told(name)["uneven"])
    assert told("parleWave")["parts"] >= 60


def test_lids_shut_as_often_and_as_fast_as_lids_do():
    for name in T.TALK:
        c = Y.made(name); lid = np.asarray(c["face"]["eyeBlinkLeft"]); assert told(name)["blinks"] >= 60 / (c["times"][-1] + 3), (name, told(name)["blinks"]); assert told(name)["blinks"] < 50, name
        if name not in ("parleHoldBelly", "parleHoldHead", "parleThanks"):  # whose eyes stay shut for a while
            assert lid.max() > .9 and 60 <= told(name)["shut"] <= 270, (name, lid.max(), told(name)["shut"])
    assert told("parleTalk")["gaps"] > .1


def test_the_eyes_stay_on_the_other_while_the_head_turns_and_leave_in_jumps():
    for name in T.TALK:
        assert told(name)["looks"] >= 15, (name, told(name)["looks"])
    c = Y.made("parleNo"); yaw, _ = Y.head(c); eye = np.radians(28) * (np.asarray(c["face"]["eyeLookOutLeft"]) - c["face"]["eyeLookInLeft"]); on = slice(12, 60); assert np.corrcoef(yaw[on], eye[on])[0, 1] < -.9 and np.ptp((yaw + eye)[on]) < .6 * np.ptp(yaw[on])  # who says no does not let go of them


def test_every_shape_of_the_face_is_between_nothing_and_all():
    for name in T.TALK:
        for n, v in Y.made(name)["face"].items():
            assert 0 <= min(v) and max(v) <= 1 and v[0] == v[-1] == 0, (name, n)


def test_a_hand_goes_up_and_comes_down_outside_of_the_hip():
    """Straight up or down before the hip it went as deep as 35 mm through the loose shirts of slim people (`toon_day` tells it on the real ones)."""
    for name in ("parleThanks", "parleHoldBelly", "parleHoldHead", "parlePointSelf", "parleThink"):
        for b in (Y.BODY, Y.STOUT):
            c = Y.made(name, b); h = c["places"]["RightHand"] - c["places"]["Spine2"] + b.at("Spine2"); way = (h[:, 1] < h[0, 1] + .18) & (np.linalg.norm(h - h[0], axis=1) > .10); assert way.any() and (abs(h[way, 0]) - abs(h[0, 0])).min() > 0, (name, b is Y.STOUT, (abs(h[way, 0]) - abs(h[0, 0])).min())


def test_a_hand_at_the_chin_stays_below_the_mouth_of_a_head_that_another_turns():
    """A game that looks with the head of its people holds it upright: a hand that went to where the nod of the clip took the chin was at the nose there. Who thinks with `led` keeps the head near still and the hand lower."""
    for b in (Y.BODY, Y.STOUT):
        c = T.think(b, led=True); on = slice(45, 93); mouth = c["places"]["Head"][on] + b.mouth - b.at("Head"); p, F = T.hand_at(b, c, "Right"); sk = T.grip.skin(b, "Right"); top = np.array([(sk.posed(np.asarray(c["shape"]["Right"][i])) @ F[i].T + p[i])[:, 1].max() for i in range(on.start, on.stop)])
        assert (mouth[:, 1] - top).min() > 0, (b is Y.STOUT, (mouth[:, 1] - top).min()); nod = Y.head(c); assert max(np.ptp(nod[0][on]), np.ptp(nod[1][on])) < np.radians(12), np.degrees([np.ptp(x[on]) for x in nod])


def test_what_goes_round_has_no_seam():
    """Smoothed up to its ends and not across them, listening jumped the head by 4.5 mm every 8 seconds in a game, and what was evened out of the way of broad clothes closed 17 degrees off."""
    x = np.r_[np.linspace(0, 1, 30), np.linspace(1, 0, 91)]; out = moves.evened(x, 3, True); step = np.diff(np.r_[out, out[1:4]]); assert out[0] == out[-1] and abs(np.diff(step)).max() < .02, abs(np.diff(step)).max()
    for c in (Y.made("parleTalk"), Y.made("parleListen"), T.listen(Y.BODY, led=True)):
        for n in ("Spine2", "Head", "RightArm", "LeftArm"):
            W = c["world"][n]; off = np.degrees((Rotation.from_matrix(W[0]).inv() * Rotation.from_matrix(W[-1])).magnitude()); assert off < .05, (n, off)


def test_a_head_that_a_game_turns_is_carried_slowly_by_who_listens():
    p = T.listen(Y.BODY, led=True)["places"]["Head"][:, [0, 2]]; fast = np.hypot(*np.diff(np.r_[p, p[1:2]], axis=0).T).max() * 30; assert fast < .060, fast  # metres a second


def test_a_brief_greeting_is_over_when_a_game_wants_the_hand():
    """A game whose greeting lasts 3 seconds sent the hand to work while it was still up, and it fell at 2 metres a second."""
    c = T.wave(Y.BODY, brief=True); p = c["places"]["RightHand"]; t = np.array(c["times"]); fall = -np.diff(p[:, 1]) * 30; assert abs(t[-1] - 3.0) < .02 and np.ptp(p[t > 2.7], axis=0).max() < .03 and p[:, 1].max() > p[0, 1] + .45 and fall.max() < 1.05, (t[-1], np.ptp(p[t > 2.7], axis=0).max(), fall.max())
    swing = (c["places"]["RightHand"] - c["places"]["RightForeArm"])[(t > .8) & (t < 1.9), 0]; assert Y.swings(swing, .03) >= 2  # and it has waved


def test_a_brief_greeting_is_seen_by_who_frames_the_face():
    """In a game the picture of a talk ends a little beyond the shoulders: a hand that waved out there was never seen. All of it stays by the head while it is up."""
    for b in (Y.BODY, Y.STOUT):
        for brief in (True, False):
            c = T.wave(b, brief=brief, near=True); t = np.array(c["times"]); on = (t > .8) & (t < 1.85); p, _ = T.hand_at(b, c, "Right"); side = abs(p[on, 0] - c["places"]["Head"][on, 0]); high = p[on, 1] - c["places"]["Head"][on, 1]; wide = b.reach / .46
            assert side.max() < .25 * wide and high.min() > -.17 * wide, (b is Y.STOUT, brief, side.max(), high.min())
            x = (c["places"]["RightHand"] - c["places"]["RightForeArm"])[(t > .7) & (t < 1.6), 0]; assert np.ptp(x) > .06, np.ptp(x)  # and it waves before a goodbye of 1.6 seconds is over


def swung(c):
    """How wide each swing of the forearm to the side is (m), one after the other, while the hand is up."""
    t = np.array(c["times"]); x = (c["places"]["RightHand"] - c["places"]["RightForeArm"])[(t > .95) & (t < 2.55), 0]; turns = np.flatnonzero(np.diff(np.sign(np.diff(x)))) + 1; return abs(np.diff(x[turns]))


def test_the_last_swing_of_a_wave_is_still_a_wave():
    """Blind judges saw the later swings almost stall: who waves lets go of it while it still swings."""
    for b in (Y.BODY, Y.STOUT):
        w = swung(Y.made("parleWave", b)); assert len(w) >= 4 and w[-1] < w[0] and w.min() > .7 * w.max(), (b is Y.STOUT, np.round(w, 3))


def test_two_people_and_two_times_are_not_the_same():
    b = Y.BODY; first = Y.made("parleWave")["places"]["RightHand"]; again = T.wave(b)["places"]["RightHand"]; assert np.allclose(first, again)  # the same take is the same
    b.take = 1
    try:
        other = T.wave(b)
    finally:
        b.take = 0
    far = np.linalg.norm(other["places"]["RightHand"] - first, axis=1); assert .015 < far.max() < .25, far.max(); assert np.abs(np.subtract(other["face"]["eyeBlinkLeft"], Y.made("parleWave")["face"]["eyeBlinkLeft"])).max() > .3


if __name__ == "__main__":
    run_all(globals(), "the near joint leads, fingers in a chain, faces alive, never twice the same")
