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
from test_toon_free import OF, WORN, clip_of, hanging, opening, pear, places, waits  # noqa: E402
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
    assert 0 < bow.min() and bow.max() < 9, bow.round(1)
    ahead = np.degrees(np.arctan2((wrist - elbow)[:, 2], -(wrist - elbow)[:, 1]) - np.arctan2((elbow - shoulder)[:, 2], -(elbow - shoulder)[:, 1]))
    assert 10 < np.median(ahead) < 20, np.median(ahead)
    P, _ = places(new)
    thumb = R.unit(P[:, OF["LeftHandIndex1"]] - P[:, OF["LeftHandPinky1"]])
    assert np.median(thumb[:, 2]) > .8 and -.6 < np.median(thumb[:, 0]) < -.2, np.median(thumb, axis=0)
    assert told["hangs"]["Left"][2] == 1.0


def test_a_hand_that_went_once_round_hangs_as_before():
    """The end of a loop is its beginning, also where the thumb went a whole round in between."""
    clip = posed((.1, -1, 0), (.1, -1, .1), (.1, -1, .1), AHEAD)
    arms = R.Carried(WORN, clip)
    share = np.clip((arms.times / arms.times[-1] - .35) / .3, 0, 1)
    # (Not quite the same at the end, as a sum of small turns never is.)
    arms.put("Left", arms.since("LeftArm").copy(), arms.since("LeftForeArm").copy(), R.about(UP, 2 * np.pi * share + .25 * np.sin(2 * np.pi * arms.times / arms.times[-1])) @ arms.since("LeftHand"))
    P, _ = places(R.repaired(WORN, arms.written())[0])
    assert np.linalg.norm(P[0] - P[-1], axis=1).max() < .001, np.linalg.norm(P[0] - P[-1], axis=1).max()


def test_a_broad_body_has_the_whole_arm_farther_out():
    """It is looked for on the body how near it may hang: about broad hips farther out than about narrow ones, and no farther than that asks."""
    clip, out = hanging(.95, 0), []
    for low in (.10, .24, .30):
        worn = pear(low)
        worn.normals = np.where(worn.part[:, None] == "top", R.unit(worn.points * (1, 0, 1)), R.unit(worn.points - BODY.at("LeftForeArm")))
        rested = R.hang(arms := R.Carried(worn, clip), measure(worn), told := {})
        assert rested is None and "Left" in told["hangs"]
        out.append(float(np.median(opening(arms.written())[0])))
    assert out[0] < 12 and out[0] + 3 < out[1] < out[2] < 34, out


def test_the_fingers_of_a_hand_at_rest_are_curled_more_and_more():
    new, _ = R.repaired(WORN, waits())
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
