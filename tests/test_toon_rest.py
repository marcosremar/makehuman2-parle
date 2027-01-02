"""How arms hang and are carried before they are led out of the body (`tools/toon_rest.py`), on the made-up person of `test_toon_clear.py`; the movements are made here: `python tests/test_toon_rest.py`."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_grip as grip  # noqa: E402
import toon_held as held  # noqa: E402
import toon_rest as R  # noqa: E402
from test_toon_free import OF, WORN, clip_of, hanging, pear, places, waits  # noqa: E402
from toon_dressed import run_all  # noqa: E402

BODY = WORN.body
AHEAD, UP, OUT = np.array((0.0, 0, 1)), np.array((0.0, 1, 0)), np.array((1.0, 0, 0))


def posed(upper, fore, along, thumb, sway=lambda t: 0 * t, seconds=3.0):
    """The left arm points these ways all the time (the thumb looks so), and the whole of it goes to and fro about the way ahead by `sway` (radians); the right one hangs."""
    clip = clip_of(seconds, RightArm=lambda t: (0, 0, .75))
    times = np.array(clip["times"])
    ways = [np.repeat(np.asarray(way, float)[None], len(times), 0) for way in (upper, fore, along, thumb)]
    ways = [np.einsum("tij,tj->ti", R.about(AHEAD, sway(times)), way) for way in ways]
    arms = R.Carried(WORN, clip)
    arms.put("Left", *R.built(BODY, "Left", *ways))
    return arms.written()


def bones(clip, side="Left"):
    P, _ = places(clip)
    return [P[:, OF[side + name]] for name in ("Arm", "ForeArm", "Hand", "HandMiddle1")]


def measure(worn, side="Left"):
    """What `room` asks of a ruler: which points are the trunk and which the arm."""
    trunk, arm = np.isin(worn.part, ("top",)), np.isin(worn.strong, [side + name for name in ("ForeArm", "Hand", "HandMiddle1", "HandIndex1")]) & (worn.part == "skin")
    return SimpleNamespace(sets={"trunk": np.flatnonzero(trunk), "arm" + side: np.flatnonzero(arm), "arm" + ("Right" if side == "Left" else "Left"): np.flatnonzero(arm)})


def test_an_arm_hangs_as_a_whole_and_not_in_a_bow():
    """Elbow and hand are on one line seen from before, the elbow bent to the front alone, the thumb ahead and a little in."""
    new, told = R.repaired(WORN, waits())
    shoulder, elbow, wrist, _ = bones(new)
    aside = lambda way: np.degrees(np.arctan2(way[:, 0], -way[:, 1]))
    bow = aside(elbow - shoulder) - aside(wrist - elbow)
    assert 0 < bow.min() and bow.max() < 14, bow.round(1)
    ahead = np.degrees(np.arctan2((wrist - elbow)[:, 2], -(wrist - elbow)[:, 1]) - np.arctan2((elbow - shoulder)[:, 2], -(elbow - shoulder)[:, 1]))
    assert 10 < np.median(ahead) < 20, np.median(ahead)
    P, _ = places(new)
    thumb = R.unit(P[:, OF["LeftHandIndex1"]] - P[:, OF["LeftHandPinky1"]])
    assert np.median(thumb[:, 2]) > .8 and -.6 < np.median(thumb[:, 0]) < -.2, np.median(thumb, axis=0)
    assert told["hangs"]["Left"][-1] == 1.0


def test_an_arm_that_was_led_far_out_comes_back_to_the_side_and_one_that_holds_something_stays():
    far = posed((.75, -1, .1), (.1, -1, .3), (.1, -1, .3), AHEAD)
    WORN._ruler = measure(WORN)
    try:
        new, told = R.beside(WORN, far, only=("Left",))
        again, nothing = R.beside(WORN, far, only=())
    finally:
        del WORN._ruler
    out = lambda clip: np.degrees(np.arctan2(*(R.unit(bones(clip)[1] - bones(clip)[0]) * (1, -1, 1)).T[:2]))
    assert out(far).min() > 30 and out(new).max() < 27, (out(far).min(), out(new).max())
    assert told["Left"] and again is far and not nothing
    assert np.allclose(bones(new, "Right")[2], bones(far, "Right")[2])


def test_only_an_arm_that_lies_too_deep_gets_more_room_at_the_side():
    far, kept = posed((.75, -1, .1), (.1, -1, .3), (.1, -1, .3), AHEAD), R.AT_MOST
    WORN._ruler = measure(WORN)
    out = lambda clip: np.degrees(np.arctan2(*(R.unit(bones(clip)[1] - bones(clip)[0]) * (1, -1, 1)).T[:2]))
    try:
        usual, free = (R.beside(WORN, far, only=("Left",), more=more)[0] for more in (0.0, 3.0))
        R.AT_MOST = -1.0   # (as if the flank were everywhere)
        deep, roomy = (R.beside(WORN, far, only=("Left",), more=more)[0] for more in (0.0, 3.0))
    finally:
        R.AT_MOST = kept
        del WORN._ruler
    assert np.allclose(out(usual), out(free)), "what lies well stays"
    assert np.allclose(out(roomy) - out(deep), 3.0, atol=.3), (out(deep), out(roomy))


def test_an_arm_that_jumps_out_for_a_moment_and_back_stays_at_the_side():
    jumps = posed((.15, -1, 0), (.1, -1, .2), (.1, -1, .2), AHEAD, sway=lambda t: .5 * np.exp(-((t - 1.5) / .2) ** 2))
    WORN._ruler = measure(WORN)
    try:
        new, _ = R.beside(WORN, jumps, only=("Left",))
    finally:
        del WORN._ruler
    assert np.ptp(bones(jumps)[2], axis=0).max() > .12 and np.ptp(bones(new)[2], axis=0).max() < .05, np.ptp(bones(new)[2], axis=0)


def test_who_stands_does_not_swing_an_arm_that_was_led_to_and_fro():
    """The steps before it lead an arm out of the cloth here and there; what that leaves of a to and fro is no walk."""
    led = posed((.15, -1, .25), (.1, -1, .5), (.1, -1, .5), AHEAD)
    arms = R.Carried(WORN, led)
    turn = R.about(OUT, -.30 * np.sin(2 * np.pi * arms.times / 3))
    arms.put("Left", *(turn @ arms.since("Left" + name) for name in ("Arm", "ForeArm", "Hand")))
    led = arms.written()
    WORN._ruler = measure(WORN)
    try:
        stands, walks = (R.beside(WORN, clip, only=("Left",))[0] for clip in (led, {**led, "speed": [0, 0, 1.2]}))
    finally:
        del WORN._ruler
    far = lambda clip: np.ptp((bones(clip)[2] - bones(clip)[0])[:, 2])  # noqa: E731
    assert far(stands) < .5 * far(led) and far(walks) > .7 * far(led), (far(led), far(stands), far(walks))


def test_a_hand_that_went_once_round_hangs_as_before():
    """The end of a loop is its beginning, also where the thumb went a whole round in between."""
    clip = posed((.1, -1, 0), (.1, -1, .1), (.1, -1, .1), AHEAD)
    arms = R.Carried(WORN, clip)
    share = np.clip((arms.times / arms.times[-1] - .35) / .3, 0, 1)
    # (Not quite the same at the end, as a sum of small turns never is.)
    arms.put("Left", arms.since("LeftArm").copy(), arms.since("LeftForeArm").copy(), R.about(UP, 2 * np.pi * share + .25 * np.sin(2 * np.pi * arms.times / arms.times[-1])) @ arms.since("LeftHand"))
    P, _ = places(R.repaired(WORN, arms.written())[0])
    assert np.linalg.norm(P[0] - P[-1], axis=1).max() < .001, np.linalg.norm(P[0] - P[-1], axis=1).max()


def test_the_hand_of_who_stands_hangs_at_the_seam_of_the_trousers():
    for ahead in (-.1, .15, .3):
        WORN._ruler = measure(WORN)
        try:
            new, told = R.beside(WORN, posed((.3, -1, ahead), (.1, -1, ahead + .15), (.1, -1, ahead + .1), AHEAD), only=("Left",))
        finally:
            del WORN._ruler
        assert told, ahead
        P, _ = places(new)
        hip, knee, palm = P[:, OF["LeftUpLeg"]], P[:, OF["LeftLeg"]], (P[:, OF["LeftHand"]] + P[:, OF["LeftHandMiddle1"]]) / 2
        down = np.clip((hip - palm)[:, 1:2] / (hip - knee)[:, 1:2], 0, 1)
        off = (palm - hip - down * (knee - hip))[:, 2]
        assert -.01 < np.median(off) < .05, (ahead, np.median(off))


def test_about_broad_hips_the_arm_goes_ahead_and_not_out():
    """It is looked for on the body how the arm may hang: where broad hips are in the way of the hand it goes ahead round them, and the forearm still falls straight down beside them."""
    clip, ahead = hanging(.95, 0), []
    for low in (.10, .24, .30):
        worn = pear(low)
        worn.normals = np.where(worn.part[:, None] == "top", R.unit(worn.points * (1, 0, 1)), R.unit(worn.points - BODY.at("LeftForeArm")))
        rested = R.hang(arms := R.Carried(worn, clip), looks := measure(worn), told := {})
        assert rested is None and "Left" in told["hangs"]
        shoulder, elbow, wrist, _ = bones(arms.written())
        aside = lambda way: np.degrees(np.arctan2(way[:, 0], -way[:, 1]))
        deep, off = R.Look(arms, "Left", np.ones(len(arms.times), bool), looks)()
        ahead.append(float(np.median(np.degrees(np.arctan2((elbow - shoulder)[:, 2], -(elbow - shoulder)[:, 1])))))
        assert np.median(aside(wrist - elbow)) < 8.5 and np.median(aside(elbow - shoulder)) < 24, (low, told)
        assert deep.max() < 8, (low, deep)
    assert ahead[0] + 3 < ahead[-1] < 18, ahead


def test_the_fingers_of_a_hand_at_rest_are_curled_more_and_more():
    clip = waits()
    assert not any("Index" in name for name in R.repaired(WORN, clip)[0]["turns"]), "of fingers the movement says nothing about nothing is said"
    clip["turns"] |= {name: [[0.0, 0, 0, 1]] * len(clip["times"]) for name in BODY.names if name.startswith("LeftHand") and name != "LeftHand"}
    new, _ = R.repaired(WORN, clip)
    _, W = places(new)
    since = lambda bone: W[:, OF[bone]] @ BODY.world[OF[bone]].T
    bent = [np.degrees(Rotation.from_matrix(np.swapaxes(since("LeftHand"), 1, 2) @ since(f"LeftHand{finger}3")).magnitude()).mean() for finger in grip.FINGERS]
    assert 25 < bent[0] < bent[1] < bent[2] < bent[3] < 90, np.round(bent)
    assert not any(much.any() for much in held.holding(WORN, W).values()), "and nobody takes that for a cup"


def test_an_elbow_over_a_hanging_hand_comes_down_and_the_hand_stays():
    """The puppet: the upper arm level to the side, the forearm hanging from it."""
    clip = posed((.93, -.05, .35), (-.62, -.62, .48), (-.62, -.62, .48), (.5, .1, .8), sway=lambda t: .05 * np.sin(np.pi * t))
    new, told = R.repaired(WORN, clip)
    (shoulder, elbow, wrist, _), (_, elbow_, wrist_, _) = bones(clip), bones(new)
    assert np.linalg.norm(wrist_ - wrist, axis=1).max() < .002, "the hand stays"
    assert (elbow[:, 1] - elbow_[:, 1]).min() > .05 and (elbow_[:, 1] < shoulder[:, 1] - .05).all(), (elbow - elbow_)[::12].round(3)
    assert told["elbows"]["Left"] > 20
    assert np.abs(np.diff(elbow_, 2, axis=0)).max() < 3 * np.abs(np.diff(elbow, 2, axis=0)).max() + 2e-4, "without a jerk"


def test_after_the_arms_were_led_out_elbows_come_down_where_there_is_room():
    clip = posed((.8, -.55, .1), (-.25, -.9, .35), (-.25, -.9, .35), AHEAD, seconds=4.0)
    many = len(clip["times"])

    def lying(now):
        """The body is in the way of a lower elbow in the second half of the time."""
        low = (bones(clip)[1] - bones(now)[1])[:, 1]
        return {"Left": np.where(np.arange(many) > many / 2, 400 * np.maximum(low, 0), 1.0), "Right": np.zeros(many)}
    new, told = R.lowered(WORN, clip, lying, 5.0)
    low = (bones(clip)[1] - bones(new)[1])[:, 1]
    assert told["Left"] > 10 and low[many // 6:many // 3].min() > .02 > .012 > low[-many // 4:].max() and lying(new)["Left"].max() < 5.1, (told, low.round(3))
    assert np.linalg.norm(bones(clip)[2] - bones(new)[2], axis=1).max() < .004, "the hand stays"


def test_a_hand_that_comes_before_the_belly_is_no_hand_at_rest():
    """An arm that hangs and then brings the hand ahead, low as it still is, is left there."""
    comes = lambda t: np.exp(-((t - 4) / .35) ** 4)
    clip = clip_of(8, LeftArm=lambda t: (-.75 * comes(t), 0, -.75), LeftForeArm=lambda t: (0, 0, 0), RightArm=lambda t: (0, 0, .75))
    arms = R.Carried(WORN, clip)
    much, swings = R.hanging(arms, "Left")
    ahead = (bones(clip)[2] - bones(clip)[0])[:, 2]
    assert np.ptp(ahead) > .15 and R.free.hanging(arms.P, arms.T, OF, "Left", arms.times, arms.loop, R.DOWN).min() > .9, "the movement is made up wrong"
    middle = len(much) // 2
    assert swings == 0 and much[:20].min() > .9 and much[-20:].min() > .9 and much[middle] < .1, (swings, much.round(1))


def raised(shows=True, across=0.0):
    """The left hand held up before the left eye, waving; the palm looks ahead, or at the face."""
    shoulder = BODY.at("LeftArm")
    wrist = BODY.at("Head") + (across, .0, .20)
    way = wrist - shoulder
    a, b, far = BODY.long("LeftArm", "LeftForeArm"), BODY.long("LeftForeArm", "LeftHand"), np.linalg.norm(way)
    along = (a * a + far * far - b * b) / (2 * far)
    down = R.unit(-UP + (UP @ way) * way / far ** 2)
    elbow = along * way / far + np.sqrt(max(a * a - along * along, 0)) * down
    return posed(elbow, way - elbow, UP, OUT * (-1 if shows else 1), sway=lambda t: .06 * np.sin(2 * np.pi * t))


def test_a_hand_that_waves_goes_beside_the_face_and_goes_on_waving():
    clip = raised()
    new, told = R.repaired(WORN, clip)
    face = np.abs(BODY.points[(BODY.strong == "Head") & (BODY.part == "skin")][:, 0]).max()
    (_, _, was, root), (_, _, now, root_) = bones(clip), bones(new)
    assert (root[:, 0] < .06).any() and root_[:, 0].min() > min(face, .06) and told["aside"]["Left"] > 30, (root[:, 0].min(), root_[:, 0].min(), face, told)
    assert np.ptp(now[:, 0]) > .7 * np.ptp(was[:, 0]) and np.abs(now[:, 1] - was[:, 1]).max() < .03, "it waves as far, and as high"


def test_who_cries_has_the_hands_at_the_face():
    clip = raised()
    assert "aside" in R.repaired(WORN, clip, "waving")[1] and "aside" not in R.repaired(WORN, clip, "crying")[1]


def test_a_hand_that_is_bound_for_the_head_goes_there():
    assert "aside" not in R.repaired(WORN, raised(shows=False))[1]


def test_a_wrist_bent_for_nothing_is_bent_less():
    clip = posed((.35, -.80, .45), (.15, .05, .98), (.15, .97, -.1), (0, .1, 1))
    new, told = R.repaired(WORN, clip)

    def bent(one):
        _, elbow, wrist, _ = bones(one)
        _, W = places(one)
        hand = W[:, OF["LeftHand"]] @ BODY.world[OF["LeftHand"]].T @ R.unit(BODY.at("LeftHand") - BODY.at("LeftForeArm"))
        return np.degrees(np.arccos(np.clip((hand * R.unit(wrist - elbow)).sum(1), -1, 1)))
    assert bent(clip).min() > 60 and bent(new).max() < R.BENT + 2 and told["wrists"]["Left"] > 15, (bent(clip).round(), bent(new).round())


if __name__ == "__main__":
    run_all(globals(), "rest")
