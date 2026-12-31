"""Both arms led out of the body in a second or two (`tools/toon_free.py`), on the made-up person of `test_toon_moves.py` in the shirt of `test_toon_clear.py`: `python tests/test_toon_free.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_clear as T  # noqa: E402
import toon_arms  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_free as F  # noqa: E402
from toon_dressed import run_all  # noqa: E402

WORN, OF = T.WORN, T.WORN.body.of


def clip_of(seconds, **turns):
    """A movement of turns (rotation vectors over the time) from the rest."""
    t = np.linspace(0, seconds, int(round(seconds * 24)) + 1)
    turns = {name: Rotation.from_rotvec(np.stack([np.broadcast_to(np.asarray(v, float), t.shape) for v in way(t)], 1)).as_quat().tolist() for name, way in turns.items()}
    return {"times": t.tolist(), "hips": np.repeat(WORN.body.local[:1], len(t), 0).tolist(), "turns": turns}


def places(clip):
    _, own, hips = C.laid_out(WORN.body, clip, 24)
    return C.walk(WORN.body, own, hips)


def jumping(out=.0):
    """Both arms from hanging in the shirt to over the head and back, twice in 1.1 seconds."""
    up = lambda t: .55 - (1.35 - out) * np.cos(2 * np.pi * t / .55)
    return clip_of(1.1, LeftArm=lambda t: (0, 0, up(t)), RightArm=lambda t: (0, 0, -up(t)))


def test_a_hand_in_the_shirt_comes_out_and_nothing_else_moves():
    clip = T.gesture(-.03)
    new, told = F.freed(WORN, clip)
    left = C.measure(WORN, new)
    assert max([v[0] for side in left.values() for v in side.values()], default=0) < 5, left
    for name, turns in clip["turns"].items():
        if not name.startswith(("LeftArm", "LeftFore", "LeftHand", "RightArm", "RightFore", "RightHand")):
            assert new["turns"][name] is turns, name
    assert new["times"] is clip["times"] and told["moved"]["Right"] < 120 and told["moved"]["Left"] < 40, told


def test_what_was_right_stays_the_very_same():
    clip = T.gesture(.10)
    assert F.freed(WORN, clip)[0] is clip


def test_a_quick_movement_of_both_arms_stays_in_step():
    clip = jumping()
    before = C.measure(WORN, clip)
    assert before["Left"]["top"][0] > 20 and before["Right"]["top"][0] > 20, before
    new, _ = F.freed(WORN, clip)
    (P0, _), (P, _) = places(clip), places(new)
    left, right = (P[:, OF[s + "Hand"]] for s in C.SIDES)
    assert np.linalg.norm(left - right * [-1, 1, 1], axis=1).max() < .02, "the left arm does what the right one does"
    for s in C.SIDES:
        assert np.linalg.norm(P[:, OF[s + "Hand"]] - P0[:, OF[s + "Hand"]], axis=1).max() < .20, "a hand goes no farther than out of the shirt"
        high = P0[:, OF[s + "Hand"], 1] > 1.5
        assert high.any() and np.linalg.norm((P - P0)[high][:, OF[s + "Hand"]], axis=1).max() < .09, "and over the head it stays where it was"
    left = C.measure(WORN, new)
    assert max([v[0] for side in left.values() for v in side.values()], default=0) < 12, left


def test_the_step_of_the_whole_movement_does_both():
    """`toon_arms.repaired`: quickly first, and exactly only where that left something."""
    clip = T.gesture(-.03)
    new, told = toon_arms.repaired(WORN, clip, "gesture")
    assert C.measure(WORN, new) == {"Left": {}, "Right": {}} or told["windows"]["deep"] <= 10, told
    assert toon_arms.repaired(WORN, T.gesture(.10))[1]["windows"]["deep"] == 0


def test_no_hand_is_led_farther_than_it_was_deep():
    """An arm that stands beside the hole its own shoulder was cut out of is in nothing, and one that is shallow in the shirt goes a little way."""
    clip = jumping(.45)
    new, _ = F.freed(WORN, clip)
    (P0, _), (P, _) = places(clip), places(new)
    assert max(np.linalg.norm((P - P0)[:, OF[s + "Hand"]], axis=1).max() for s in C.SIDES) < .08


def test_a_wrung_wrist_is_shared_with_the_forearm_and_goes_no_farther_than_a_hand_can():
    axis = F.unit(WORN.body.place[OF["LeftHand"]] - WORN.body.place[OF["LeftForeArm"]])
    turn = lambda t: 2.5 * np.sin(np.pi * t / 2) ** 2
    clip = clip_of(2, LeftArm=lambda t: (0, 0, .6 + 0 * t), RightArm=lambda t: (0, 0, -.6 + 0 * t), LeftHand=lambda t: tuple(a * turn(t) for a in axis))
    new, _ = F.freed(WORN, clip)
    own = C.laid_out(WORN.body, new, 24)[1]
    fore, hand = (F.twisted(own[:, OF[n]], axis) for n in ("LeftForeArm", "LeftHand"))
    neutral = F.Arms(F.Cloud(WORN), *places(clip)).neutral["Left"]
    assert abs(hand).max() < 1.0 and abs(fore - hand).max() < .02, (fore, hand)
    assert abs(fore + hand + neutral).max() < F.TWIST + .15


def test_a_hand_with_a_telephone_goes_to_the_ear_and_a_short_touch_does_not():
    P, T = (np.repeat(x[None], 120, 0) for x in (WORN.body.place, np.tile(np.eye(3), (len(WORN.body.names), 1, 1))))
    t, head = np.arange(120) / 24, WORN.body.place[OF["Head"]]
    P = P.copy()
    side = np.array([[-.08, y, z] for y in np.linspace(-.02, .02, 4) for z in np.linspace(-.03, .03, 4)])
    worn = type("Worn", (), dict(body=WORN.body, points=head + side, part=np.array(["skin"] * 16, object), strong=np.array(["Head"] * 16, object)))
    for n in ("Hand", "HandMiddle1"):
        P[30:110, OF["Right" + n]] = head + [-.07, -.12 if n == "Hand" else -.04, .12]
        P[:30, OF["Right" + n]] = P[110:, OF["Right" + n]] = head + [-.3, -.6, 0]
    looks = C.flat
    C.flat = lambda body, W, s: np.repeat(np.array([[1.0, 0, 0]]) if s == "Right" else [[0, 0, 1.0]], len(W), 0)
    try:
        go = F.at_the_ear(worn, P, T, t, False)
        short = F.at_the_ear(worn, P[30:90], T[:60], t[:60], False)
    finally:
        C.flat = looks
    assert np.allclose(go["Right"][70], [-.04, .03, -.09], atol=.005) and not go["Left"].any(), go["Right"][70]
    assert np.linalg.norm(np.diff(go["Right"], axis=0), axis=1).max() * 24 < .4, "it goes there slowly"
    assert not any(v.any() for v in short.values())


def test_through_the_open_top_of_a_head_a_hand_is_in_nothing():
    """The skin under the hair is taken away: from over the head the nearest wall is the inside of the face, 11 cm off, and that is no depth."""
    rng = np.random.default_rng(3)
    way = rng.normal(size=(6000, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    ball, area = .10 * way, way * (4 * np.pi * .10 ** 2 / len(way))
    left = way[:, 1] < .5
    q = np.array([[0, -.02, 0], [0, -.08, 0], [0, .12, 0], [.14, 0, 0]])
    assert np.allclose(F.round_about(q, ball, area), [1, 1, 0, 0], atol=.12)
    assert ((F.round_about(q, ball[left], area[left]) > .5) == [True, True, False, False]).all()


def test_what_cannot_be_led_out_stays_as_it_was():
    """An arm told not to go anywhere useful: nothing is moved far for nothing."""
    clip, stuck = T.gesture(-.03), F.STUCK
    F.STUCK, solved = -1, F.solved
    F.solved = lambda B, *a: np.full((B.shape[1], 14), .3)
    try:
        new, told = F.freed(WORN, clip)
    finally:
        F.STUCK, F.solved = stuck, solved
    assert new is clip and told["given_up"], told


def test_the_curves_are_even_and_a_loop_closes():
    t = np.linspace(0, 1.5, 37)
    for loop in (False, True):
        B, D = F.curves(t, loop, 1 + np.sin(np.pi * t / 1.5) ** 2)
        assert np.allclose(B.sum(1), 1) and abs(D.sum(1)).max() < 1e-6
    assert np.allclose(B[0], B[-1])


if __name__ == "__main__":
    run_all(globals(), "free")
