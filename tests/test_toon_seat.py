"""Who sits, sits on one seat with both feet still on the floor, and comes there without sliding: `python tests/test_toon_seat.py`. The movements are made here."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as S  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_seat as T  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_windows import written  # noqa: E402

UP = np.array([0, 1.0, 0])


def rod(a, b, wide, rows=14, round_=24):
    """A round piece from one place to another, open at both ends."""
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < .9 else np.cross(d, [1.0, 0, 0]); u /= np.linalg.norm(u); v = np.cross(d, u); x = np.linspace(0, 2 * np.pi, round_, endpoint=False)
    p = np.concatenate([a + (b - a) * k + wide * (np.cos(x)[:, None] * u + np.sin(x)[:, None] * v) for k in np.linspace(0, 1, rows)]); f = []
    for r in range(rows - 1):
        for k in range(round_):
            q = r * round_ + k, r * round_ + (k + 1) % round_; f += [(q[0], q[1], q[1] + round_), (q[0], q[1] + round_, q[0] + round_)]
    return p, np.array(f)


def person(thigh=.055):
    """The made-up person of the movements with legs of flesh, `thigh` thick, and feet."""
    b = S.somebody(); at = b.at; points, faces, whose = [b.points], [], [b.strong]; many = len(b.points)
    for s, x in (("Left", 1), ("Right", -1)):
        for bone, a, z, w in ((s + "UpLeg", at(s + "UpLeg"), at(s + "Leg"), thigh), (s + "Leg", at(s + "Leg"), at(s + "Foot"), .7 * thigh), (s + "Foot", at(s + "Foot") * [1, 0, 1] + [0, .03, -.03], at(s + "ToeBase") * [1, 0, 1] + [0, .03, 0], .03), (s + "ToeBase", at(s + "ToeBase") * [1, 0, 1] + [0, .03, 0], at(s + "ToeBase") * [1, 0, 1] + [0, .03, .05], .03)):
            p, f = rod(a, z, w); points.append(p); faces.append(f + many); whose.append(np.array([bone] * len(p), object)); many += len(p)
    points, faces, strong = np.concatenate(points), np.concatenate(faces), np.concatenate(whose); names = list(b.names); part = np.concatenate([b.part, np.array(["skin"] * (len(points) - len(b.part)), object)])
    b.points, b.strong, b.part, b.floor = points, strong, part, 0.0; bones = np.array([[names.index(n)] for n in strong]); return C.Worn(b, points, np.zeros_like(points), faces, part, bones, np.ones((len(points), 1)), names)


WORN = person(); BODY, OF = WORN.body, WORN.body.of


def clip_of(P, W, body=BODY):
    own = T.own_of(body, W); m = len(P); return {"times": (np.arange(m) / C.RATE).tolist(), "hips": P[:, 0].tolist(), "turns": {n: written(own[:, i]) for i, n in enumerate(body.names)}}


def standing(m, hips, lean=0.0, body=BODY):
    """Somebody whose hips are at `hips` and whose trunk leans, legs as at rest."""
    own = np.repeat(body.turn[None], m, 0); own[:, body.of["Spine"]] = Rotation.from_rotvec(np.outer(np.broadcast_to(lean, m), [1.0, 0, 0])).as_matrix(); return C.walk(body, own, np.asarray(hips, float))


def sitting_down(sunk=.03, travel=.40, still=30, down=40, after=40):
    """A game's clip of sitting down: the feet stood still while the hips went back and down, and then the way back was taken out of them, so that the feet slide; the seat is `sunk` too low, and there the feet hang in the air."""
    m = still + down + after; u = T.eased((np.arange(m) - still) / down); low = T.level_of(BODY) + .05; hips = np.stack([0 * u, .93 - u * (.93 - low), -travel * u], 1); P, W = standing(m, hips, .5 * np.sin(np.pi * u))
    for s in T.SIDES:
        T.legged(BODY, P, W, s, np.tile(BODY.at(s + "Foot") + [0, 0, .02], (m, 1)), W[:, OF[s + "Foot"]])
    P[:, :, 2] += (travel * u)[:, None]; P[:, :, 1] += (sunk * u)[:, None]; clip = clip_of(P, W); return clip


def laid(clip, worn=WORN):
    t, own, hips = C.laid_out(worn.body, clip); return C.walk(worn.body, own, hips)


def test_who_sits_is_known_by_the_balance_and_who_squats_is_let_be():
    P, W = laid(sitting_down()); on = T.sits(WORN, P, W); assert not on[:55].any() and on[75:].all()
    m = 60; low = T.level_of(BODY) + .05; P, W = standing(m, np.tile([0, low, .0], (m, 1)), .5)
    for s in T.SIDES:  # the feet under the weight: a squat
        T.legged(BODY, P, W, s, np.tile(BODY.at(s + "Foot") + [0, 0, .03], (m, 1)), W[:, OF[s + "Foot"]])
    squat = clip_of(P, W); assert not T.sits(WORN, P, W).any(); assert T.repaired(WORN, squat)[0] is squat
    P, W = standing(m, np.tile([0, .95, 0], (m, 1))); stands = clip_of(P, W); assert T.repaired(WORN, stands) == (stands, {})


def test_the_way_to_the_seat_is_given_back_and_no_foot_slides():
    clip = sitting_down(); slid = np.ptp(T.feet(WORN, *laid(clip))["Left"][0][:, 2]); assert slid > .38, "in the clip as it comes they do"
    new, told = T.repaired(WORN, clip); P, W = laid(new); ends = T.feet(WORN, P, W)
    for s in T.SIDES:
        for e in ends[s]:
            assert np.ptp(e[:, [0, 2]], axis=0).max() < .006 and abs(e[:, 1]).max() < .008, (s, np.ptp(e, axis=0), e[:, 1].max())
    assert abs(told["travel"][0][1] - .40) < .03 and np.abs(told["travel"][1]).max() < 1e-6, told
    hips = P[:, 0]; assert abs(np.diff(hips, 2, axis=0)).max() * C.RATE ** 2 < 14, "no jolt on the way"; assert (np.diff(hips[:, 1]) < .002).all(), "and only down"


def test_the_seat_has_one_height_and_the_thighs_are_level():
    seat = T.seat_of(WORN); assert abs(seat - (.49 - .055)) < .012, seat
    for sunk in (.03, -.02):
        new, told = T.repaired(WORN, sitting_down(sunk)); P, W = laid(new); a, z = (int(x * C.RATE) for x in told["sits"][0]); assert abs(told["seat"] - seat) < .006 and told["level_mm"] < 6, told
        for s in T.SIDES:
            slope = (P[a + 6:z, OF[s + "Leg"]] - P[a + 6:z, OF[s + "UpLeg"]])[:, 1]; assert abs(slope).max() < .03
    assert abs(T.repaired(WORN, sitting_down(), height=seat + .04)[1]["seat"] - seat - .04) < .006, "or the one of the game's chair"


def test_a_leg_keeps_its_length_and_its_knee():
    P, W = laid(sitting_down()); P1, W1 = P.copy(), W.copy(); goal = P[:, OF["LeftFoot"]] + [.05, .03, -.04]; T.legged(BODY, P1, W1, "Left", goal, W[:, OF["LeftFoot"]])
    assert np.linalg.norm(P1[60:, OF["LeftFoot"]] - goal[60:], axis=1).max() < 1e-6; knee, hip = P1[:, OF["LeftLeg"]], P1[:, OF["LeftUpLeg"]]; assert np.ptp(np.linalg.norm(knee - hip, axis=1)) < 1e-9
    own = T.own_of(BODY, W1)[:, OF["LeftLeg"]]; turn = Rotation.from_matrix(own @ BODY.turn[OF["LeftLeg"]].T).as_rotvec(); assert (turn[60:, 0] > .5).all() and abs(turn[60:, 1:]).max() < .12, "it only bends"
    Q, V = C.walk(BODY, T.own_of(BODY, W1), P1[:, 0]); assert abs(Q - P1).max() < 1e-9 and abs(V - W1).max() < 1e-9


def over_the_other(worn, deep=.02):
    """Somebody who sits with the right leg over the left one, as deep in it as a slimmer body would not be."""
    body, m = worn.body, 40; low = T.level_of(body) + .05; P, W = standing(m, np.tile([0, low, 0], (m, 1)), body=body); a = body.long("RightUpLeg", "RightLeg")
    T.legged(body, P, W, "Left", np.tile([.02, .08, a], (m, 1)), W[:, body.of["LeftFoot"]]); T.legged(body, P, W, "Right", np.tile([.16, .22, a + .20], (m, 1)), W[:, body.of["RightFoot"]]); return clip_of(P, W, body)


def test_a_leg_over_the_other_lies_on_it_and_thick_ones_stand_side_by_side():
    clip = over_the_other(WORN); new, told = T.repaired(WORN, clip); was, now = told["legs_mm"]; assert told["crossed"] and was > 15 and now < 7, told
    P, W = laid(new); assert np.min([e[:, 1] for e in T.feet(WORN, P, W)["Right"]]) > .05, "it still hangs"
    thick = person(.115); clip = over_the_other(thick); new, told = T.repaired(thick, clip); P, W = laid(new, thick); assert not told["crossed"], told
    for ends in T.feet(thick, P, W).values():
        assert max(abs(e[:, 1]).max() for e in ends) < .01
    assert P[0, thick.body.of["LeftFoot"], 0] - P[0, thick.body.of["RightFoot"], 0] > .20


def hands_down(deep, body=BODY, worn=WORN):
    """Somebody who sits with both hands down to the thighs, palms down, `deep` in them (metres)."""
    m = 60; low = T.level_of(body) + .05; P, W = standing(m, np.tile([0, low, 0], (m, 1)), body=body); of = body.of; a = body.long("LeftUpLeg", "LeftLeg")
    for s, x in (("Left", 1), ("Right", -1)):
        T.legged(body, P, W, s, np.tile([x * body.at("LeftUpLeg")[0], .08, a], (m, 1)), W[:, of[s + "Foot"]]); hand = of[s + "Hand"]; H = np.stack([[0, 0, 1.0], [0, -1.0, 0], np.cross([0, 0, 1.0], [0, -1.0, 0])], 1)
        W[:, hand] = H @ body.hand[s].T @ body.world[hand]; knee, hip = P[:, of[s + "Leg"]], P[:, of[s + "UpLeg"]]; palm = hip + .55 * (knee - hip) + UP * (.055 - deep)
        goal = palm - (W[:, hand] @ body.world[hand].T) @ body.hand[s] @ np.array([.8 * np.linalg.norm(body.at(s + "HandMiddle1") - body.at(s + "Hand")), .5 * body.palm(s), 0]); a0, b0, c0 = (body.at(s + n) for n in ("Arm", "ForeArm", "Hand"))
        T.bent(body, P, W, [of[s + n] for n in ("Arm", "ForeArm", "Hand")], goal, T.unit(np.cross(c0 - b0, b0 - a0)), np.array([0, 0, -1.0])); W[:, hand] = H @ body.hand[s].T @ body.world[hand]
    return clip_of(P, W, body)


def hands_over(P, W, worn=WORN):
    """How far over the skin of the thigh the lowest places of each hand are, frame by frame (metres; below nought: in it)."""
    out = {}
    for s in T.SIDES:
        rows = np.flatnonzero(np.char.startswith(worn.strong.astype(str), s + "Hand")); u, a, off, way = T.Thigh(worn, s).seen(P, W, np.stack([worn.posed(P, W, i, rows) for i in range(len(P))])); out[s] = np.percentile(np.where((u > 0) & (u < 1.1) & (way[..., 1] > .1), off, 9), 3, axis=1)
    return out


def test_a_hand_that_rests_on_a_thigh_lies_on_it_and_not_in_it():
    clip = hands_down(.04); assert all(v.max() < -.02 for v in hands_over(*laid(clip)).values()), "in the clip as it comes they are in it"
    new, told = T.repaired(WORN, clip); assert told["hands_on_thighs"] == {"Left": 1.0, "Right": 1.0}, told; P, W = laid(new)
    for s, off in hands_over(P, W).items():
        assert -.004 < off.min() and off.max() < .004, (s, off.min(), off.max())


def test_who_bends_down_farther_than_a_back_can_does_it_in_the_hips():
    m = 90; u = np.sin(np.pi * np.arange(m) / (m - 1)) ** 2; own = np.repeat(BODY.turn[None], m, 0); bones = [n for n in ("Spine", "Spine1", "Spine2") if n in OF]
    for n in bones:
        own[:, OF[n]] = Rotation.from_rotvec(np.outer(u * np.radians(105) / len(bones), [1.0, 0, 0])).as_matrix() @ own[:, OF[n]]
    P, W = C.walk(BODY, own, np.stack([0 * u, .93 - .1 * u, 0 * u], 1))
    for s in T.SIDES:
        T.legged(BODY, P, W, s, np.tile(BODY.at(s + "Foot") + [0, 0, .02], (m, 1)), W[:, OF[s + "Foot"]])
    clip = clip_of(P, W); new, told = T.repaired(WORN, clip); Q, V = laid(new); back = lambda V: np.degrees(Rotation.from_matrix((V[:, OF["Spine2"]] @ BODY.world[OF["Spine2"]].T) @ np.swapaxes(V[:, OF["Hips"]] @ BODY.world[OF["Hips"]].T, 1, 2)).magnitude())
    assert back(W).max() > 100 and back(V).max() < T.STOOP + 7 and told["back"][0] > 100, told; i = OF["Spine2"]; assert abs(V[:, i] - W[:, i]).max() < 1e-3, "the chest is turned as it was"
    for s in T.SIDES:
        assert abs(Q[:, OF[s + "Foot"]] - P[:, OF[s + "Foot"]]).max() < .003, "and the feet stand"
    assert abs(np.diff(Q[:, i], 2, axis=0)).max() * C.RATE ** 2 < 2 * abs(np.diff(P[:, i], 2, axis=0)).max() * C.RATE ** 2 + 1; assert np.linalg.norm(Q[:, i] - P[:, i], axis=1).max() < .06, "and it is where it was"


if __name__ == "__main__":
    run_all(globals(), "the seat")
