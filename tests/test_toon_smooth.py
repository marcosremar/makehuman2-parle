"""No trembling and no flips, and the beats stay as sharp as they were: `python tests/test_toon_smooth.py`. The movements are made here."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as moves  # noqa: E402
import test_toon_steps as feet  # noqa: E402
import toon_clear  # noqa: E402
import toon_smooth as smooth  # noqa: E402
import toon_steps  # noqa: E402
from toon_dressed import run_all  # noqa: E402

BODY = moves.BODY
WORN = SimpleNamespace(body=BODY)
RATE = 30


def about(axis, degrees):
    return Rotation.from_rotvec(np.radians(np.asarray(degrees, float))[:, None] * np.asarray(axis, float)).as_quat()


def rest(bone):
    return Rotation.from_matrix(BODY.turn[BODY.of[bone]])


def clip(turns, seconds=3.0, rate=RATE):
    """A movement of the stand-in: {bone: what it turns from where it rests}."""
    times = np.arange(int(round(seconds * rate)) + 1) / rate
    out = {n: np.repeat(rest(n).as_quat()[None], len(times), 0) for n in BODY.names}
    for n, q in turns.items():
        out[n] = (rest(n) * Rotation.from_quat(q)).as_quat()
    return {"times": times.tolist(), "hips": [list(BODY.at("Hips"))] * len(times), "turns": {n: q.tolist() for n, q in out.items()}}


def beat(t, at=1.5, wide=.12):
    """An arm that is flung up by 70 degrees in a quarter of a second."""
    return 70 / (1 + np.exp(-(t - at) / (wide / 4)))


def test_what_was_even_stays_the_very_same():
    t = np.arange(91) / RATE
    for angle in (beat(t), 25 * np.sin(2 * np.pi * 3 * t), 8 * np.sin(2 * np.pi * 4 * t)):  # an accent, a quick wave, and a shaking as quick as people shake on purpose
        one = clip({"RightArm": about([1, 0, 0], angle)}); new, told = smooth.repaired(WORN, one, "own")
        assert new is one and not told["joints"], told


def test_trembling_goes_and_the_gesture_stays():
    t = np.arange(91) / RATE; slow = 30 * np.sin(2 * np.pi * .4 * t); shake = np.where(abs(t - 2) < .25, 5 * np.sin(2 * np.pi * 7 * t), 0)
    one = clip({"RightForeArm": about([1, 0, 0], slow + shake)}); new, told = smooth.repaired(WORN, one)
    assert told["joints"]["RightForeArm"]["tremble"][0] > 4 and told["joints"]["RightForeArm"]["tremble"][1] <= smooth.TREMBLE, told
    assert new["turns"]["LeftLeg"] is one["turns"]["LeftLeg"] and new["hips"] is one["hips"], "the other joints keep their very numbers"
    got = np.degrees((rest("RightForeArm").inv() * Rotation.from_quat(new["turns"]["RightForeArm"])).as_rotvec())[:, 0]
    assert abs(got - slow).max() < 2 and np.ptp(got) > .97 * np.ptp(slow)
    far = abs(t - 2) > .9; assert abs(got - slow)[far].max() < .05, "and beside it nothing has changed"


def test_an_accent_beside_the_trembling_keeps_its_speed():
    t = np.arange(121) / RATE; move = beat(t, 1.0) + np.where(abs(t - 3) < .2, 6 * np.sin(2 * np.pi * 7.5 * t), 0); one = clip({"LeftArm": about([1, 0, 0], move)}, 4.0); new, told = smooth.repaired(WORN, one)
    a, b = (smooth.steps(np.array(c["turns"]["LeftArm"]))[:60, 0].max() for c in (one, new)); assert told["joints"] and b > .995 * a, (a, b)
    was, now = (smooth.lively(BODY, {**c, "times": c["times"][:70], "hips": c["hips"][:70], "turns": {n: q[:70] for n, q in c["turns"].items()}})["LeftHand"] for c in (one, new)); assert now["most"] > .99 * was["most"] and abs(now["reach"] - was["reach"]) < .001


def test_a_flip_in_one_picture_is_spread():
    t = np.arange(91) / RATE; angle = np.where(t > 1.5, 32.0, 0) + 10 * t; q = about([0, 1, 0], angle); assert smooth.faults(q)[2] > 25
    new, told = smooth.repaired(WORN, clip({"RightHand": q})); assert told["joints"]["RightHand"]["flip"][1] <= smooth.FLIP
    got = Rotation.from_quat(new["turns"]["RightHand"]); assert smooth.angle(got.as_quat()[[0, -1]], (rest("RightHand") * Rotation.from_quat(q[[0, -1]])).as_quat()).max() < 1


def test_a_wild_picture_is_not_believed():
    """One key that lies 90 degrees off, and three that go nearly all the way round: the ruler of single pictures sees nothing in either."""
    t = np.arange(91) / RATE; angle = 20 * np.sin(2 * np.pi * .5 * t); one = angle.copy(); one[40] += 90; round_ = angle.copy(); round_[60:64] += [80, 170, 250, 330]; round_[64:] += 360
    for q in (about([1, 0, 0], one), about([1, 0, 0], round_)):
        new, told = smooth.repaired(WORN, clip({"LeftForeArm": q})); assert told["joints"]["LeftForeArm"]["wild"], told
        got = np.array(new["turns"]["LeftForeArm"]); want = (rest("LeftForeArm") * Rotation.from_quat(about([1, 0, 0], angle))).as_quat(); assert smooth.angle(got, want).max() < 2
        assert ((got[1:] * got[:-1]).sum(1) > .9).all(), "and the signs go on"


def test_a_foot_that_stood_still_stands_when_its_leg_was_evened():
    """Thigh and shin turn over so that the sole stays: what is taken from each of them must not add up to a foot that wanders."""
    t = np.arange(91) / RATE; bend = 25 + 6 * np.sin(2 * np.pi * .5 * t) + 14 * (t > 1.51) - 14 * (t > 1.98); one = clip({"LeftUpLeg": about([1, 0, 0], -bend), "LeftLeg": about([1, 0, 0], 2 * bend)})
    one["turns"]["LeftFoot"] = (rest("LeftFoot") * Rotation.from_quat(about([1, 0, 0], -bend + 4 * np.where(abs(t - 1.8) < .3, np.sin(2 * np.pi * 7 * t), 0)))).as_quat().tolist()
    was = toon_clear.walk(BODY, *toon_clear.laid_out(BODY, one)[1:])[0][:, BODY.of["LeftFoot"]]; new, told = smooth.repaired(WORN, one); assert {"LeftUpLeg", "LeftLeg"} <= set(told["joints"]), told
    now = toon_clear.walk(BODY, *toon_clear.laid_out(BODY, new)[1:])[0][:, BODY.of["LeftFoot"]]; miss = np.linalg.norm(gaussian_filter1d(now - was, 2, axis=0), axis=1)
    print("foot from its place", miss.max()); assert miss.max() < .003
    assert all(max(smooth.faults(np.array(new["turns"][n]))[1:]) < smooth.FLIP and smooth.faults(np.array(new["turns"][n]))[1] <= smooth.TREMBLE for n in ("LeftUpLeg", "LeftLeg", "LeftFoot")), "and the leg does not tremble again"


def test_the_sole_of_who_runs_stays_on_the_floor_when_the_leg_is_evened():
    """Hip and knee tremble against each other just before the foot comes down. Each evened for itself they put the heel into the floor and the foot elsewhere."""
    worn = feet.WORN; body = worn.body; one, told = toon_steps.repaired(worn, feet.running(worn)); t = np.array(one["times"]); lies = [abs(q[..., 1].min(1)) < .001 for q in feet.soles(worn, one).values()]
    for (side, on) in zip(("Left", "Right"), lies):
        k = np.arange(len(t)); shake = np.zeros(len(t))
        for i in np.flatnonzero(on[:-1] & ~on[np.r_[len(t) - 2, k[:-2]]]):  # the picture in which it comes down
            shake[(i - np.arange(1, 5)) % (len(t) - 1)] = [5, -5, 5, -4]
        shake[-1] = shake[0]
        for bone, much in (("UpLeg", 1), ("Leg", -1)):
            one["turns"][side + bone] = (Rotation.from_quat(one["turns"][side + bone]) * Rotation.from_quat(about([1, 0, 0], much * shake))).as_quat().tolist()
    was = max(smooth.faults(np.array(one["turns"][s + n]), True)[1] for s in ("Left", "Right") for n in ("UpLeg", "Leg")); new, told = smooth.repaired(worn, one); now = max(smooth.faults(np.array(new["turns"][s + n]), True)[1] for s in ("Left", "Right") for n in ("UpLeg", "Leg", "Foot"))
    a, b = feet.soles(worn, one), feet.soles(worn, new); moved = max(np.linalg.norm(a[s] - b[s], axis=2)[on].max() for s, on in zip(a, lies)); low = min(q[..., 1].min() for q in b.values())
    print("trembling", was, now, "sole moved", moved, "lowest", low); assert was > 4 and now < was / 2 and now <= smooth.TREMBLE * smooth.BEARS and moved < .002 and low > -.004


def test_between_the_pictures_that_stay_a_joint_is_evened():
    t = np.arange(61) / RATE; stays = (np.arange(61) % 60 < 12) | (np.arange(61) % 60 > 50); shake = np.where(stays, 0, 5 * np.sin(2 * np.pi * 7 * t)); q = about([1, 0, 0], 30 * np.sin(np.pi * t) + shake); new = smooth.between(q, stays, True); was, now = (smooth.faults(x, True)[1] for x in (q, new))
    assert smooth.angle(q, new)[stays].max() < 1e-4 and now < was / 2, (was, now); calm = about([1, 0, 0], 30 * np.sin(np.pi * t)); assert smooth.angle(calm, smooth.between(calm, stays, True)).max() < 1e-4


def test_signs_that_jump_are_no_flip():
    t = np.arange(91) / RATE; q = about([1, 0, 0], 60 * np.sin(2 * np.pi * .5 * t)); q[::3] *= -1; one = clip({"RightArm": q}); assert smooth.repaired(WORN, one)[0] is one
    shaken = clip({"RightArm": q, "Head": about([1, 0, 0], 4 * np.sin(2 * np.pi * 7 * t))}); new = np.array(smooth.repaired(WORN, shaken)[0]["turns"]["RightArm"]); assert ((new[1:] * new[:-1]).sum(1) > 0).all()


def test_a_loop_still_closes_and_goes_on():
    """Trembling just where the clip begins anew."""
    t = np.arange(61) / RATE; angle = 30 * np.sin(np.pi * t) + 4 * np.sin(2 * np.pi * 7 * t); new, told = smooth.repaired(WORN, clip({"LeftFoot": about([1, 0, 0], angle)}, 2.0)); q = np.array(new["turns"]["LeftFoot"]); assert told["loop"] and smooth.angle(q[0], q[-1]) < .05
    twice = np.concatenate([q[:-1], q]); assert smooth.faults(twice)[1] <= smooth.TREMBLE + .05, "over the seam too"


def test_other_times_become_whole_pictures_and_keep_the_peaks():
    """24 keys a second and a length that is no whole number of pictures. Straight lines from key to key cut the peaks off."""
    t = np.arange(50) / 24; angle = 35 * np.sin(2 * np.pi * 2.5 * t); shake = 5 * np.sin(2 * np.pi * 7 * t); one = clip({"RightArm": about([1, 0, 0], angle), "Head": about([0, 1, 0], shake)}, 49 / 24, 24); new, _ = smooth.repaired(WORN, one)
    times = np.array(new["times"]); assert np.allclose(np.diff(times), 1 / RATE, atol=2e-4) and abs(times[-1] - t[-1]) < 1 / RATE / 2 + 1e-6
    got = np.degrees((rest("RightArm").inv() * Rotation.from_quat(new["turns"]["RightArm"])).as_rotvec())[:, 0]; assert abs(got - 35 * np.sin(2 * np.pi * 2.5 * times * t[-1] / times[-1])).max() < 1.0


def test_a_wrung_wrist_shares_with_the_forearm_and_the_hand_stays():
    t = np.arange(91) / RATE; body = BODY; i = body.of["RightHand"]; along = body.local[i] / np.linalg.norm(body.local[i]); turn = 125 * np.sin(np.pi * t / 3) ** 2; hand = (Rotation.from_rotvec(np.radians(turn)[:, None] * along) * rest("RightHand")).as_quat()
    one = clip({}); one["turns"]["RightHand"] = hand.tolist(); new, told = smooth.repaired(WORN, one); was, now = told["wrists"]["Right"]; assert was > 120 and now < 95, told
    (P, W), (P1, W1) = (toon_clear.walk(body, *toon_clear.laid_out(body, c)[1:]) for c in (one, new)); assert abs(P - P1)[:, i].max() < 1e-4 and abs(W - W1)[:, i].max() < 1e-3
    assert smooth.repaired(WORN, new)[0] is new, "twice is once"
    helper = "RightWristHelper"
    if helper in body.of:
        h = Rotation.from_quat(new["turns"][helper]); lower = rest("RightHand").inv() * Rotation.from_quat(new["turns"]["RightHand"]); assert abs((rest("RightHand").inv() * h).magnitude() - lower.magnitude() / 2).max() < .02
    gentle = clip({}); gentle["turns"]["RightHand"] = (Rotation.from_rotvec(np.radians(turn * .5)[:, None] * along) * rest("RightHand")).as_quat().tolist(); assert smooth.repaired(WORN, gentle)[0] is gentle


if __name__ == "__main__":
    run_all(globals(), "smooth")
