"""Walking, stepping, turning and sitting: a sole that carries goes with the floor, knees bend one way, legs keep out of each other, the seat is met, and one movement ends as the next begins: `python tests/test_toon_walk.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_motion as D  # noqa: E402
import test_toon_moves as H  # noqa: E402
import toon_grip as G  # noqa: E402
import toon_moves as M  # noqa: E402
import toon_walk as W  # noqa: E402
from toon_dressed import run_all  # noqa: E402

WORN = D.dressed()
B = WORN.body
B.worn = WORN
B.sharers, B.shared, B.shares = list(B.names), np.array([[B.of[n]] for n in WORN.strong]), np.ones((len(WORN.points), 1))
for S in W.SIDES:  # its shoes bend at the ball
    toe = (WORN.strong == S + "Foot") & (WORN.points[:, 2] > B.at(S + "ToeBase")[2])
    WORN.strong[toe] = B.strong[toe] = S + "ToeBase"
    WORN.order[toe] = B.of[S + "ToeBase"]
B.skins = {s: G.skin(H.BODY, s) for s in W.SIDES}  # hands with fingers
DONE = {}


def made(name):
    if name not in DONE:
        DONE[name] = W.WALK[name](B)
    return DONE[name]


def at(clip, bone):
    return clip["all"][0][:, B.of[bone]]


def sole(clip, side):
    """The lowest place of a foot, picture by picture."""
    rows = np.flatnonzero(np.isin(WORN.strong, (side + "Foot", side + "ToeBase"))); P, T = clip["all"]; return np.array([WORN.posed(P, T, i, rows)[:, 1].min() for i in range(len(P))])


def bends(clip):
    """The knees: how far they are bent (degrees), and how far (metres) the knee stands before the line from hip to ankle."""
    for s in W.SIDES:
        hip, knee, foot = (at(clip, s + x) for x in ("UpLeg", "Leg", "Foot")); u, v = M.unit(knee - hip), M.unit(foot - knee); ahead = Rotation.from_matrix(clip["all"][1][:, B.of[s + "Foot"]] @ B.world[B.of[s + "Foot"]].T).apply([0, 0, 1.0]) * [1, 0, 1]
        yield np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1))), ((knee - (hip + foot) / 2) * M.unit(ahead)).sum(1)


WALKS = ("parleWalk", "parleHurry", "parleWalkCarry")


def test_a_foot_that_carries_goes_with_the_floor():
    for name in WALKS:
        c = made(name); t = np.array(c["times"]); g = c["told"]
        for s, late in (("Left", 0), ("Right", .5)):
            ball = at(c, s + "ToeBase"); share = (t / t[-1] - late) % 1; on = (share > .12) & (share < .46); go = np.diff(ball, axis=0) * W.FPS; both = on[1:] & on[:-1]
            assert np.abs(go[both] - [0, 0, -c["speed"]]).max() < .05, (name, s, go[both]); low = sole(c, s); assert low.min() > -.003 and np.abs(low[on]).max() < .004, (name, s, low)
            swing = (share > .72) & (share < .9); assert low[swing].min() > .008, (name, low[swing])
        assert abs(g["stride"] - c["speed"] * t[-1]) < 1e-3


def test_a_walk_has_no_seam_no_jolt_and_two_equal_legs():
    for name in WALKS:
        c = made(name); n = len(c["times"]) - 1; mirror = np.array([-1, 1, 1])
        for bone in ("Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "Hips"):
            p = at(c, bone); assert np.linalg.norm(p[0] - p[-1]) < 2e-4, (name, bone); round_ = np.concatenate([p[:-1], p[:2]]); assert np.linalg.norm(np.diff(round_, 2, axis=0), axis=1).max() * W.FPS ** 2 < 75, (name, bone)
        assert np.abs(at(c, "LeftFoot")[:n // 2] * mirror - at(c, "RightFoot")[n // 2:n]).max() < .002


def test_the_knees_bend_as_the_books_say():
    knee = np.array(W.KNEE); c = made("parleWalk"); x = np.array(c["times"]) / c["times"][-1]; bent, _ = next(bends(c)); off = np.abs(bent - np.interp(x, *knee.T)); assert off.mean() < 9 and off.max() < 24, off.round()
    for name in W.WALK:
        for bent, ahead in bends(made(name)):
            assert bent.min() > 1.0 and bent.max() < 115 and ahead.min() > 0, (name, bent.min(), bent.max(), ahead.min())


def test_no_leg_goes_through_the_other_and_no_arm_into_the_body():
    for name in W.WALK:
        c = made(name); assert W.crossing(B, c, 1).max() < .005, name; assert max(v.max() for v in c["short"].values()) < .004, name
        for s, d in W.deep_arms(B, c).items():
            assert d.max() < (.020 if "Down" in name or "Up" in name else .003), (name, s, d.max())  # this person has no way round the hips in sitting down that is quite free


def test_steps_and_turns_end_as_they_begin():
    for name, turned in (("parleStepLeft", 0), ("parleStepRight", 0), ("parleStepBack", 0), ("parleTurnLeft", np.pi / 2), ("parleTurnRight", -np.pi / 2)):
        c = made(name); P = c["all"][0]; R = Rotation.from_euler("y", turned).as_matrix(); went = np.array([c["went"][0], 0, c["went"][1]]); assert np.abs(P[0] @ R.T + went - P[-1]).max() < .008, (name, np.abs(P[0] @ R.T + went - P[-1]).max()); assert abs(c.get("turned", 0) - turned) < 1e-4
        first = "Right" if name in ("parleStepLeft", "parleTurnLeft") else "Left"; assert np.ptp(at(c, first + "ToeBase")[:int(.8 * W.FPS)], axis=0).max() < .006, (name, np.ptp(at(c, first + "ToeBase")[:int(.8 * W.FPS)], axis=0))  # one foot stands while the other goes
        for s in W.SIDES:
            assert sole(c, s).min() > -.004, (name, s, sole(c, s).round(4))
    for a, b in (("Left", "Right"), ("Right", "Left")):
        assert np.sign(made("parleStep" + a)["went"][0]) == W.SIDES[a] and np.sign(made("parleStep" + b)["went"][0]) == W.SIDES[b]


def test_all_begin_where_the_other_movements_stand():
    still = M.solve(B, 1.0, {}, sway=0.0)
    for name in ("parleStand", "parleStepLeft", "parleStepBack", "parleTurnLeft", "parleSitDown"):
        for bone in ("Hips", "Head", "LeftHand", "RightHand", "LeftFoot"):
            assert np.linalg.norm(at(made(name), bone)[0] - still["places"][bone][0]) < .012, (name, bone)
    c = made("parleStand"); assert np.linalg.norm(c["all"][0][0] - c["all"][0][-1], axis=1).max() < .002 and np.ptp(at(c, "Hips")[:, 0]) > .04  # the weight does go over
    assert max(np.ptp(at(c, s + "Foot"), axis=0).max() for s in W.SIDES) < .001


def test_the_seat_is_met_and_kept():
    down, sit, up = (made(n) for n in ("parleSitDown", "parleSit", "parleStandUp"))
    for c in (down, sit, up):
        gap = W.under(B, c, c["front"]); on = c["sit"] > .99; assert on.any() and np.abs(gap[on] + W.PRESSED).max() < .003, gap[on]; assert gap[c["sit"] < .01].min(initial=1) > -.001
        assert max(np.ptp(at(c, s + "Foot"), axis=0).max() for s in W.SIDES) < .001 and np.allclose(c["props"]["seat"]["track"], sit["props"]["seat"]["track"])
    assert np.linalg.norm(down["all"][0][-1] - sit["all"][0][0], axis=1).max() < .012 and np.linalg.norm(up["all"][0][0] - sit["all"][0][0], axis=1).max() < .012; assert np.linalg.norm(up["all"][0][-1] - down["all"][0][0], axis=1).max() < .012
    lean = at(down, "Neck")[:, 2] - at(down, "Hips")[:, 2]; met = np.flatnonzero(down["sit"] > .5)[0]; assert lean[:met].max() > lean[0] + .2 and lean[-1] < lean[:met].max() - .15  # ahead first, up again on the seat


def test_the_bag_hangs_in_the_hand_and_clear_of_the_legs():
    c = made("parleWalkCarry"); q = np.array(c["props"]["bag"]["track"]); P, T = c["all"]; own = np.einsum("tji,tj->ti", T[:, B.of["RightHand"]], q[:, :3] - P[:, B.of["RightHand"]]); assert np.linalg.norm(own - own[0], axis=1).max() < .001 and c["told"]["bag in legs"] < 1 and c["told"]["bag over the floor"] > .05
    assert np.degrees(Rotation.from_quat(q[:, 3:]).magnitude()).max() < 8


def test_the_box_of_the_seller_hangs_from_the_other_shoulder():
    c = made("parleWalkBeach"); way = np.array(c["props"]["strap"]["cords"][0]); assert way.shape[0] == len(c["times"]) and np.linalg.norm(way[0] - way[-1], axis=1).max() < .01 and (way[:, :, 0].min(1) < 0).all()
    top = np.array([w[w[:, 1].argmax()] for w in way]); assert (np.linalg.norm(top - at(c, "RightArm"), axis=1) < .16).all() and np.linalg.norm(np.diff(way, axis=0), axis=2).max() < .05


if __name__ == "__main__":
    run_all(globals(), "people stand, walk, step, turn and sit")
