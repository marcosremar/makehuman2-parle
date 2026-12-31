"""Who stands does it with knees nearly straight and the hips over the feet, and the feet do not notice: `python tests/test_toon_stand.py`. The movements are made here, bent at the knees as recorded ones are."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_seat as chair  # noqa: E402
import test_toon_steps as feet  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_motion  # noqa: E402
import toon_smooth  # noqa: E402
import toon_stand as S  # noqa: E402
from toon_dressed import run_all  # noqa: E402

WORN, BODY = feet.WORN, feet.WORN.body
LONG = float(sum(np.linalg.norm(BODY.at("Left" + b) - BODY.at("Left" + a)) for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"))))
FLOOR = .08                                       # how high an ankle is over a flat foot


def high(bend):
    """How high the place of the hips is over feet right below them, with knees bent so (degrees)."""
    return FLOOR + float(S.reach((LONG / 2, LONG / 2), bend)) + BODY.at("Hips")[1] - BODY.at("LeftUpLeg")[1]


def standing(bend=26.0, seconds=4.0, behind=.03, sways=.012, more=0.0, step=None, yaw=0.0):
    """Both feet on the floor, the knees bent by about `bend` and up to `more` further, the hips `behind` the ankles and swaying from side to side."""
    def hips(t):
        return np.array([sways * np.sin(2 * np.pi * t / seconds), high(bend + more * np.sin(np.pi * t / seconds) ** 2), -behind])

    def ankle(side):
        return lambda t: np.array([side * .10, FLOOR, 0.0]) + (step(t) if step and side > 0 else 0)
    clip = feet.made(WORN, hips, {"Left": ankle(1), "Right": ankle(-1)}, {s: lambda t: 0.0 for s in S.SIDES}, seconds)
    if yaw:
        for s, sign in zip(S.SIDES, (1, -1)):
            pose = posed(clip); shin, sole = pose.W[:, BODY.of[s + "Leg"]], pose.W[:, BODY.of[s + "Foot"]]; clip["turns"][s + "Foot"] = Rotation.from_matrix(np.swapaxes(shin, 1, 2) @ Rotation.from_rotvec([0, np.radians(sign * yaw), 0]).as_matrix() @ sole).as_quat().tolist()
    return clip


def posed(clip):
    return S.Pose(WORN, *C.laid_out(BODY, clip)[1:])


def after(clip, knee=None):
    new, told = S.repaired(WORN, clip); assert new is not clip, told
    was, now = posed(clip), posed(new)
    for s in S.SIDES:
        assert np.abs(now.at(s + "Foot") - was.at(s + "Foot")).max() < .0002, "a foot stays where it was"
        assert min(now.knee[s]) > S.LEAST - .3, "no knee is quite straight"
        assert toon_smooth.faults(toon_smooth.signed(np.array(new["turns"][s + "Leg"])))[0].max() <= 1, "and none trembles"
    return was, now, told


def test_who_stands_bent_stands_up():
    was, now, told = after(standing())
    assert min(np.median(was.knee[s]) for s in S.SIDES) > 24 and max(np.median(now.knee[s]) for s in S.SIDES) < 10, told
    assert np.median(now.P[:, 0, 1] - was.P[:, 0, 1]) > .015 and told["up"] > 15
    ahead = lambda pose: np.median((pose.at("LeftUpLeg") + pose.at("RightUpLeg") - pose.at("LeftFoot") - pose.at("RightFoot"))[:, 2]) / 2
    assert ahead(was) < -.02 and .02 < ahead(now) < .05, "the hips are over the feet, not behind them"


def test_trunk_head_and_hands_ride_along_and_the_soles_lie_as_they_lay():
    was, now, _ = after(standing()); by = now.P[:, 0] - was.P[:, 0]
    for bone in ("Hips", "Spine2", "Head", "LeftHand", "RightHand"):
        k = BODY.of[bone]; assert np.abs(now.W[:, k] - was.W[:, k]).max() < 1e-3 and np.abs(now.P[:, k] - was.P[:, k] - by).max() < 1e-3, bone
    for s in S.SIDES:
        assert np.abs(now.W[:, BODY.of[s + "Foot"]] - was.W[:, BODY.of[s + "Foot"]]).max() < 1e-3


def test_the_sway_and_the_bending_of_the_knees_stay():
    was, now, _ = after(standing(more=16.0, sways=.02)); assert abs(np.ptp(now.P[:, 0, 0]) - np.ptp(was.P[:, 0, 0])) < .002, "from side to side as before"
    deeper = [np.ptp(np.percentile(np.mean([pose.knee[s] for s in S.SIDES], axis=0), (50, 99))) for pose in (was, now)]; assert deeper[0] > 7 and deeper[1] > .75 * deeper[0], ("who goes deeper than at rest does it by about as much as before", deeper)


def test_hips_past_the_foot_come_back_over_the_feet():
    """With both soles on the floor and the hips farther to the side than the ankle there somebody falls. Who has the weight on one leg, and who only sways, keeps it."""
    def leaning(off, bend=26.0):
        ankles = {s: (lambda x: lambda t: np.array([x, FLOOR, 0.0]))(x) for s, x in zip(S.SIDES, (.10, -.10))}
        return feet.made(WORN, lambda t: np.array([off + .012 * np.sin(np.pi * t / 2), high(bend) - .02, -.03]), ankles, {s: lambda t: 0.0 for s in S.SIDES}, 4.0)
    middle = lambda pose: (pose.at("LeftUpLeg") + pose.at("RightUpLeg") - pose.at("LeftFoot") - pose.at("RightFoot"))[:, 0] / 2
    for bend in (26.0, 12.0):
        was, now, told = after(leaning(-.13, bend)); assert np.abs(middle(was)).max() > .12 and np.abs(middle(now)).max() < .08 and told["aside"] > 45, (bend, told, middle(now).round(3))
        assert np.median(middle(now)) < -.04, "she still has the weight on that side"
    was, now, told = after(leaning(.03)); assert np.abs(middle(now) - middle(was)).max() < .002 and "aside" not in told, told


def test_a_squat_stays_a_squat():
    """Who stands and goes down on their knees for a moment comes as low as recorded."""
    def deep(t):
        return np.array([0, high(24 + 76 * np.exp(-((t - 8) / .35) ** 2)), -.03])
    clip = feet.made(WORN, deep, {s: (lambda x: lambda t: np.array([x, FLOOR, 0.0]))(x) for s, x in zip(S.SIDES, (.10, -.10))}, {s: lambda t: 0.0 for s in S.SIDES}, 12.0); was, now, _ = after(clip)
    k = 8 * C.RATE; assert abs(now.P[k, 0, 1] - was.P[k, 0, 1]) < .002 and now.P[30, 0, 1] - was.P[30, 0, 1] > .015


def test_it_goes_over_softly_to_a_walk():
    """Two seconds they stand, then they walk on the spot: there nothing is changed, and between there is no jerk."""
    walk = feet.walking(WORN, hovers=0, sways=0); still = standing(bend=24.0, seconds=2.0); n = len(still["times"]); between = 9; times = np.arange(n + between + 2 * len(walk["times"])) / C.RATE; w = lambda q: np.concatenate([q, q])

    def joined(a, b, turns):
        a, b = np.array(a), w(np.array(b)); u = np.linspace(0, 1, between + 2)[1:-1, None]; b = b * (np.where((b * a[-1]).sum(1, keepdims=True) < 0, -1, 1) if turns else 1); mid = a[-1] * (1 - u) + b[0] * u; q = np.concatenate([a, mid, b]); return (q / np.linalg.norm(q, axis=1, keepdims=True) if turns else q).tolist()
    clip = {"times": times.tolist(), "turns": {b: joined(still["turns"][b], walk["turns"][b], True) for b in still["turns"]}, "hips": joined(still["hips"], walk["hips"], False)}
    new, told = S.repaired(WORN, clip); was, now = posed(clip), posed(new); by = np.linalg.norm(now.P[:, 0] - was.P[:, 0], axis=1); assert by[:n // 3].min() > .02 and by[n + between:].max() < .0005 and 0 < told["for"] < .6, (told, by.round(3))
    assert np.abs(np.diff(by, 2)).max() * C.RATE ** 2 < 1.0, "no jerk on the way"
    for s in S.SIDES:
        assert np.abs(now.at(s + "Foot") - was.at(s + "Foot")).max() < .0002


def test_a_small_step_to_the_side_is_a_part_of_standing():
    def step(t):
        u = np.clip((t - 1.8) / .5, 0, 1); return np.array([.08 * u * u * (3 - 2 * u), .03 * np.sin(np.pi * u) ** 2, 0])
    clip = standing(step=step, sways=0); on = S.stands(posed(clip)); assert on.all()
    _, now, _ = after(clip); assert np.median(now.knee["Right"]) < 12


def test_feet_like_a_ducks_come_in_a_little_about_their_ankles():
    was, now, told = after(standing(yaw=45.0)); out = [S.outwards(pose, np.ones(len(pose.P), bool)) for pose in (was, now)]
    for s in S.SIDES:
        assert abs(out[0][s] - 45) < .5 and 30 < out[1][s] < 36 and abs(told["in"][s] - 12) < .5, (out, told)
        assert np.ptp(now.W[:, BODY.of[s + "Foot"]], axis=0).max() < 1e-3, "and they do not turn on the floor"
    assert "in" not in after(standing(yaw=15.0))[2]


def test_left_as_they_are():
    cases = {"who stands well": standing(bend=8.0), "who walks": feet.walking(WORN), "who walks and has a floor": feet.S.repaired(WORN, feet.walking(WORN))[0], "who crouches": standing(bend=60.0), "who runs": feet.running(WORN)}
    for what, clip in cases.items():
        assert S.repaired(WORN, clip)[0] is clip, what
    for clip in (chair.sitting_down(), chair.sitting_down(-.02)):
        assert S.repaired(chair.WORN, clip)[0] is clip, "who sits down"


def test_a_hand_that_lies_on_a_thigh_or_holds_on_is_not_taken_from_there():
    sways = standing(bend=30.0, sways=.05); on = np.ones(len(sways["times"]), bool); hangs, laid, holds = (posed(sways) for _ in range(3)); k, j = (BODY.of["LeftHand" + n] for n in ("", "Middle1"))
    laid.P[:, k] = laid.P[:, j] = .4 * laid.at("LeftUpLeg") + .6 * laid.at("LeftLeg") + (0, 0, .09); holds.P[:, [k, j]] = holds.P[:, [k, j]].mean(0)
    assert [S.holds_on(pose, on) for pose in (hangs, laid, holds)] == [None, "a hand on a thigh", "a hand on something"]
    kept, S.holds_on = S.holds_on, lambda pose, on: "a hand on a thigh"
    try:
        new, told = S.repaired(WORN, sways); assert new is sways and told == {"left": "a hand on a thigh"}
    finally:
        S.holds_on = kept


def test_once_more_changes_nothing():
    new, _ = S.repaired(WORN, standing()); assert S.repaired(WORN, new)[0] is new


def test_it_has_its_place_among_the_steps():
    names = [what for what, _ in toon_motion.STEPS]; assert names.index("steps") < names.index("stand") < names.index("arms") and names.index("seat") < names.index("stand")
    assert toon_motion.step(dict(toon_motion.STEPS)["stand"])[1] is S.repaired


if __name__ == "__main__":
    run_all(globals(), "stand")
