"""Both arms led out of the body in a second or two (`tools/toon_free.py`), on the made-up person of `test_toon_moves.py` in the shirt of `test_toon_clear.py`: `python tests/test_toon_free.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_clear as T  # noqa: E402
import test_toon_seat as seat  # noqa: E402
import toon_arms  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_free as F  # noqa: E402
import toon_held  # noqa: E402
import toon_rest  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_limits import joints_of  # noqa: E402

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


def test_arms_alike_stay_so_when_one_is_deeper_in_the_body():
    """The deeper one alone went far ahead, and who jumps like a jack swam with one arm."""
    clip = clip_of(1.1, LeftArm=lambda t: (0, 0, .55 - 1.35 * np.cos(2 * np.pi * t / .55)), RightArm=lambda t: (0, 0, -.45 + 1.35 * np.cos(2 * np.pi * t / .55)))
    (P0, _), (P, _) = places(clip), places(F.freed(WORN, clip)[0])
    apart = lambda P: np.linalg.norm(P[:, OF["LeftHand"]] - P[:, OF["RightHand"]] * [-1, 1, 1], axis=1).max()
    assert apart(P0) < .06 and apart(P) < .25, (apart(P0), apart(P))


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


def hanging(down, ahead, seconds=2):
    """Both arms hang, turned down by so many radians from where they rest, and sway a little."""
    sway = lambda t: down - .04 * np.sin(np.pi * t)
    return clip_of(seconds, LeftArm=lambda t: (ahead, 0, -sway(t)), RightArm=lambda t: (ahead, 0, sway(t)))


def pear(low):
    """The person in a shirt that is as wide as this (metres from the middle) about the hips."""
    b = T.S.BODY
    p, f = T.tube(1, .7, .88, 1.34)
    p[:, [0, 2]] *= np.interp(p[:, 1], [.88, 1.0, 1.34], [low, low, .145])[:, None]
    n, names = len(b.points), list(b.names)
    bones = np.concatenate([b.shared, np.full((len(p), 1), names.index("Spine1"))])
    points = np.concatenate([b.points, p])
    return C.Worn(b, points, np.zeros_like(points), f + n, np.concatenate([b.part, np.array(["top"] * len(p), object)]), bones, np.ones((len(points), 1)), names)


def opening(clip, side="Left"):
    """How far (degrees, picture by picture) an upper arm hangs out to its side, and to the front."""
    P, _ = places(clip)
    way = P[:, OF[side + "ForeArm"]] - P[:, OF[side + "Arm"]]
    return np.degrees(np.arctan2(way[:, 0] * (1 if side == "Left" else -1), -way[:, 1])), np.degrees(np.arctan2(way[:, 2], -way[:, 1]))


def test_an_arm_that_hangs_comes_out_to_its_side_and_not_to_the_front():
    """It was in the shirt from shoulder to hand: the nearest way out was before the belly, and both arms were held out like those of somebody who walks asleep."""
    new, _ = F.freed(WORN, hanging(1.2, 0))
    for side in C.SIDES:
        out, ahead = opening(new, side)
        assert abs(ahead).max() < 25 and -10 < out.min() and out.max() < 25, (side, out.round(), ahead.round())


def test_an_arm_that_hangs_lies_on_the_side_of_a_broad_body():
    """No farther from it than sleeve and flesh ask for: not like that of somebody who carries two buckets."""
    worn = pear(.28)
    new, _ = F.freed(worn, hanging(.7, -.2))
    assert max(opening(new, side)[0].mean() for side in C.SIDES) < 14, [opening(new, side)[0].mean() for side in C.SIDES]
    assert max([v[0] for side in C.measure(worn, new).values() for v in side.values()], default=0) < 8


def test_what_hangs_is_told_from_what_does_something():
    t = np.linspace(0, 2, 49)
    hang = lambda clip: F.hanging(places(clip)[0], F.Arms(F.Cloud(WORN), *places(clip)).T, OF, "Left", t, False)
    assert hang(hanging(.7, 0)).min() > .95 and hang(clip_of(2, LeftArm=lambda t: (0, 0, .3 + 0 * t))).max() < .05
    both = hang(clip_of(2, LeftArm=lambda t: (0, 0, -.7 + np.clip(4 * (t - 1), 0, 1.2))))
    assert both[:20].min() > .95 and both[-15:].max() < .05 and abs(np.diff(both)).max() < .35, both


def test_down_is_where_things_fall_and_not_where_the_chest_points():
    """Who leans or bows has hanging arms as well."""
    lean = .95
    clip = clip_of(1, Spine=lambda t: (lean, 0, 0), LeftArm=lambda t: (-lean, 0, -1.2), RightArm=lambda t: (-lean, 0, 1.2))
    P, W = places(clip)
    way = P[0, OF["LeftHand"]] - P[0, OF["LeftArm"]]
    assert -way[1] > .9 * np.linalg.norm(way), "the arm does not hang: the movement is made up wrong"
    assert F.hanging(P, F.Arms(F.Cloud(WORN), P, W).T, OF, "Left", np.array(clip["times"]), False).min() > .95


def angles(clip, side="Left"):
    """How far (degrees, picture by picture) the hand is before the shoulder and aside of it, and how far the elbow is bent."""
    P, _ = places(clip)
    upper, fore = P[:, OF[side + "ForeArm"]] - P[:, OF[side + "Arm"]], P[:, OF[side + "Hand"]] - P[:, OF[side + "ForeArm"]]
    way, sign = upper + fore, 1 if side == "Left" else -1
    bent = (upper * fore).sum(1) / np.linalg.norm(upper, axis=1) / np.linalg.norm(fore, axis=1)
    return np.degrees([np.arctan2(way[:, 2], -way[:, 1]), np.arctan2(sign * way[:, 0], -way[:, 1]), np.arccos(np.clip(bent, -1, 1))])


def waits(sway=.05, up=0.0):
    """The left arm waits as somebody else's: off the side, with a bent elbow, the hand before the thigh; it sways, and (`up`) is lifted aside in the middle of the time. The right one hangs straight."""
    lift = lambda t: up * np.exp(-((t - 2) / .35) ** 2)
    return clip_of(4, LeftArm=lambda t: (sway * np.sin(np.pi * t), 0, -.30 + lift(t)), LeftForeArm=lambda t: (0, -.7, 0), RightArm=lambda t: (0, 0, .75))


# How an arm that waits may hang at most: the hand ahead and aside of the shoulder, and the elbow bent (degrees; and 4 more).
HANGS = np.array((3.0, 7.0, 12.0))


def test_an_arm_that_only_waits_hangs_at_the_side_and_what_it_does_it_still_does():
    clip = waits()
    new, told = toon_rest.repaired(WORN, clip)
    was, now = angles(clip), angles(new)
    assert (np.median(was, axis=1) > HANGS + 5).all(), np.median(was, axis=1)
    assert (np.median(now, axis=1) < HANGS + 4).all(), (np.median(was, axis=1), np.median(now, axis=1))
    # It sways as far as before.
    assert np.ptp(was[0]) > 2 and abs(np.ptp(now[0]) - np.ptp(was[0])) < .35 * np.ptp(was[0]), (np.ptp(was[0]), np.ptp(now[0]))
    assert set(told["hangs"]) == {"Left"} and new["turns"]["RightArm"] is clip["turns"]["RightArm"]
    # Lifted in between, it is lifted as high, and goes there and back without a jump.
    clip = waits(up=1.6)
    new, _ = toon_rest.repaired(WORN, clip)
    (_, was, _), (_, now, _) = angles(clip), angles(new)
    assert abs(now[48] - was[48]) < 1 and now[4] < was[4] - 5 and abs(np.diff(now)).max() < 1.5 * abs(np.diff(was)).max(), (was.round(), now.round())


def test_an_arm_that_swings_or_that_belongs_to_who_sits_is_left_as_it_is():
    clip = waits(sway=.45)
    assert toon_rest.repaired(WORN, clip) == (clip, {})
    clip = waits()
    clip["turns"] |= clip_of(4, LeftUpLeg=lambda t: (-1.5, 0, 0), RightUpLeg=lambda t: (-1.5, 0, 0))["turns"]
    assert toon_rest.repaired(WORN, clip) == (clip, {})


def test_only_the_arm_lies_on_the_body_and_no_hand():
    cloud = F.Cloud(WORN)
    for side in C.SIDES:
        hand = np.char.startswith(WORN.strong[cloud.points[side]].astype(str), side + "Hand")
        assert hand.any() and not cloud.gives[side][hand].any() and cloud.gives[side].max() <= max(F.GIVES[1]) and (cloud.fingers[side] == hand).all()


def test_where_an_arm_lies_too_deep_less_is_allowed():
    """The step looks at what came out with the ruler: there and then, and on that side alone, the arm is led out farther."""
    clip, asked = hanging(.7, -.2), []
    many, worn = len(clip["times"]), pear(.28)
    worn.points = worn.body.points  # (as with who has the clothes among the points of the body)

    def freed(worn, clip, told_all=False, gives=None, begin=None):
        asked.append((gives, begin))
        return dict(clip), dict(loop=False, deep=[[], []], moved={}, knots=len(asked), each=0, worst=0, q=0)

    def lying(measure, clip):
        deep = np.ones(many)
        deep[10:14] = 12.0 if len(asked) == 1 else 5.0
        return {"Left": deep, "Right": np.ones(many)}
    import toon_windows
    old = F.freed, toon_arms.lying, toon_windows.repaired, toon_rest.repaired
    F.freed, toon_arms.lying, toon_windows.repaired, toon_rest.repaired, worn._ruler = freed, lying, lambda worn, clip, name, over: (clip, {}), lambda worn, clip, *_: (clip, {}), object()
    try:
        _, told = toon_arms.repaired(worn, clip)
    finally:
        F.freed, toon_arms.lying, toon_windows.repaired, toon_rest.repaired = old
    assert len(asked) == 2 and asked[0] == (None, None) and asked[1][1] == 1, asked
    left, right = asked[1][0]["Left"], asked[1][0]["Right"]
    assert (right == 1).all() and left[12] < .7 and left[-5:].min() > .97 and abs(np.diff(left)).max() < .1, left
    assert told["lies"] == 5.0 and not {"knots", "each", "worst", "q"} & set(told)


def lowest(worn, clip):
    """How far over the thighs (metres, below nought: in them) the lowest place of each hand is, picture by picture, on the seated person of `test_toon_seat.py`."""
    P, W = seat.laid(clip)
    out = {}
    for side in C.SIDES:
        rows = np.flatnonzero(np.char.startswith(worn.strong.astype(str), side + "Hand"))
        u, _, off, way = seat.T.Thigh(worn, side).seen(P, W, np.stack([worn.posed(P, W, i, rows) for i in range(len(P))]))
        out[side] = np.where((u > 0) & (u < 1.1) & (way[..., 1] > .1), off, 9).min(1)
    return out


def test_a_hand_that_lies_on_a_thigh_still_touches_it_when_the_arm_is_led_out():
    """Where the side of the trunk gives way nowhere, fingers keep off a hem: but not off the thigh they were laid on, over which they stood by two centimetres."""
    clip, _ = seat.T.repaired(seat.WORN, seat.hands_down(.04))
    for gives in (None, {side: np.zeros(len(clip["times"])) for side in C.SIDES}):
        new, _ = F.freed(seat.WORN, clip, gives=gives)
        for side, off in lowest(seat.WORN, new).items():
            assert -.001 < off.min() and off.max() < .008, (side, off.min(), off.max())


def test_the_hand_of_who_sits_lies_flat_on_the_thigh():
    """It was over it by some centimetres, as on the thigh of another body."""
    clip = seat.hands_down(-.09)
    new, told = toon_held.on_thighs(seat.WORN, clip)
    assert set(told) == set(map(str.lower, C.SIDES)), told
    was, now = lowest(seat.WORN, clip), lowest(seat.WORN, new)
    for side in C.SIDES:
        assert np.median(was[side]) > .02 and abs(np.median(now[side])) < .012, (side, np.median(was[side]), np.median(now[side]))
        assert np.ptp(now[side][10:-10]) < .004, "it does not stay there"
    # Hands in the lap, one at the other, and those of who stands are none of that.
    clip = T.gesture(.10)
    assert toon_held.on_thighs(WORN, clip) == (clip, {})


def test_a_hem_on_a_thigh_is_what_a_hand_lies_on_and_a_belly_over_it_is_not():
    flat = np.array([(x, 0, z) for x in np.linspace(-.06, .06, 9) for z in np.linspace(0, .3, 21)])
    hem, belly, aside = (.0, .012, .05), (.0, .10, .05), (.2, .012, .05)
    found = toon_held.hem_on(flat, np.array([hem, belly, aside]), np.array((0, 1.0, 0)))
    assert np.allclose(found, [hem])
    assert not len(toon_held.hem_on(flat, np.zeros((0, 3)), np.array((0, 1.0, 0))))


def test_a_cup_is_known_by_the_fingers_and_stays_level_when_the_arm_is_led_out():
    clip = T.gesture(-.03)
    P, W = places(clip)
    hand = lambda one: places(one)[1][:, OF["RightHand"]]
    tilt = lambda one: np.degrees((Rotation.from_matrix(hand(one)) * Rotation.from_matrix(hand(clip)).inv()).magnitude()).max()
    assert not any(much.any() for much in toon_held.holding(WORN, W).values()), "nobody has a cup in the hand"
    loose, _ = F.freed(WORN, clip)
    old = toon_held.holding
    toon_held.holding = lambda worn, world: {"Left": np.zeros(len(world)), "Right": np.ones(len(world))}
    try:
        level, _ = F.freed(WORN, clip)
    finally:
        toon_held.holding = old
    assert tilt(level) < 8 and tilt(level) < .5 * tilt(loose), (tilt(level), tilt(loose))
    assert max([v[0] for side in C.measure(WORN, level).values() for v in side.values()], default=0) < 5
    # The fingers round a cup, on a body that has some.
    body = toon_held.marks_of(WORN)["hands"]
    grips = toon_held.gripped(body, "Right", "cup")
    if grips.shape is not None:
        world = np.repeat(WORN.body.world[None], 40, 0)
        for bone, turn in toon_held.grip.digits(body, "Right", grips.shape).items():
            if bone in OF:
                world[:, OF[bone]] = turn[0] @ WORN.body.world[OF[bone]]
        much = toon_held.holding(WORN, world)
        assert much["Right"].min() > .95 and not much["Left"].any()


def test_only_a_level_thigh_has_a_hand_on_it():
    P, _ = seat.laid(seat.hands_down(.0))
    assert F.level(P, seat.OF).all() and not F.level(places(T.gesture(.10))[0], OF).any()


def test_a_wrist_is_bent_no_farther_than_the_ranges_of_the_joints_let_it():
    """To the little finger a hand goes less far than to its back: what was asked of it beyond that, `toon_limits` took away again afterwards, and pressed the hand back into the thigh."""
    joint = joints_of(WORN.body)["LeftHand"]
    side = joint.made(np.zeros(1), np.radians([-48.0]), np.zeros(1))[0]
    turn = Rotation.from_matrix(side).as_rotvec()
    clip = clip_of(2, LeftArm=lambda t: (0, 0, .5 + 0 * t), RightArm=lambda t: (0, 0, -.5 + 0 * t), LeftHand=lambda t: tuple(a * np.sin(np.pi * t / 2) ** 2 for a in turn))
    new, _ = F.freed(WORN, clip)
    own = C.laid_out(WORN.body, new, 24)[1]
    beside = np.degrees(joint.told(own[:, OF["LeftHand"]])[1])
    assert beside.min() > -35 - 4 and joint.limited(own[:, OF["LeftHand"]])[1].mean() < .35, beside.round()
    arms = F.Arms(F.Cloud(WORN), *places(clip))
    back_ = joint.made(np.radians([40.0, -40.0]), np.zeros(2), np.zeros(2))
    assert arms.bends("Left", back_)[1].max() == 0 and np.degrees(arms.bends("Left", side[None])[1][0]) > 10


def test_the_curves_are_even_and_a_loop_closes():
    t = np.linspace(0, 1.5, 37)
    for loop in (False, True):
        B, D = F.curves(t, loop, 1 + np.sin(np.pi * t / 1.5) ** 2)
        assert np.allclose(B.sum(1), 1) and abs(D.sum(1)).max() < 1e-6
    assert np.allclose(B[0], B[-1])


if __name__ == "__main__":
    run_all(globals(), "free")
