"""Walking, stepping, turning and sitting: a sole that carries goes with the floor, knees bend one way, legs keep out of each other, the seat is met, and one movement ends as the next begins: `python tests/test_toon_walk.py`."""
import copy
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
            assert np.abs(go[both] - np.negative(c["speed"])).max() < .05, (name, s, go[both]); low = sole(c, s); assert low.min() > -.003 and np.abs(low[on]).max() < .004, (name, s, low)
            swing = (share > .72) & (share < .9); assert low[swing].min() > .008, (name, low[swing])
        assert abs(g["stride"] - c["speed"][2] * t[-1]) < 1e-3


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
        gap, met = W.under(B, c, c["front"]), W.under(B, c, c["front"], True); on = c["sit"] > .99; back = on & (np.array(c["times"]) > c["times"][-1] - .3 if c is down else np.array(c["times"]) < .3 if c is up else on); assert on.any() and gap[on].max() < -.004 and gap[on].min() > -W.PLANK, gap[on]; assert np.abs(met[back] + W.PRESSED).max() < .004, met[back]  # the buttocks themselves, not the thighs at the edge
        assert gap[c["sit"] < .01].min(initial=1) > -.001
        assert max(np.ptp(at(c, s + "Foot"), axis=0).max() for s in W.SIDES) < .001 and np.allclose(c["props"]["seat"]["track"], sit["props"]["seat"]["track"])
    assert np.linalg.norm(down["all"][0][-1] - sit["all"][0][0], axis=1).max() < .012 and np.linalg.norm(up["all"][0][0] - sit["all"][0][0], axis=1).max() < .012; assert np.linalg.norm(up["all"][0][-1] - down["all"][0][0], axis=1).max() < .012
    lean = at(down, "Neck")[:, 2] - at(down, "Hips")[:, 2]; met = np.flatnonzero(down["sit"] > .5)[0]; assert lean[:met].max() > lean[0] + .2 and lean[-1] < lean[:met].max() - .15  # ahead first, up again on the seat


def test_who_sits_is_upright_far_back_on_the_buttocks_and_alive():
    c = made("parleSit"); P, T = c["all"]; tip = lambda bone: np.degrees(np.arcsin((T[:, B.of[bone]] @ B.world[B.of[bone]].T)[:, 1, 2] * -1)); assert tip("Spine2").mean() < 14 and tip("Hips").max() < 0, (tip("Spine2").mean(), tip("Hips").max())  # the pelvis rolls back, the chest stands
    behind = at(c, "LeftUpLeg")[:, 2] - c["front"]; assert (behind < -.10).all() and (behind > W.PERCH * -1 - .01).all() and np.ptp(at(c, "Neck")[:, 0]) > .03 and np.ptp(at(c, "RightHand")[:, 1]) > .025 and np.ptp(tip("Spine2")) > 2; look = T[:, B.of["Head"]] @ B.world[B.of["Head"]].T @ [0, 0, 1.0]; assert np.degrees(np.ptp(np.arctan2(look[:, 0], look[:, 2]))) > 25


def test_the_hands_lie_on_the_thighs_with_every_finger():
    c = made("parleSit")
    for s in W.SIDES:
        at_, F, told = B.laps[s]; off = told[8]; assert np.sort(off[:4])[2] < .007 and off[:4].max() < .015, (s, off.round(4))  # the four fingers
        still = np.array(c["times"]) < (4.5 if s == "Right" else 99)
        palm = (c["all"][1][0][B.of[s + "Hand"]] @ B.world[B.of[s + "Hand"]].T @ B.hand[s] @ G.skin(B, s).level.T)[:, 1]; assert palm[1] < -.45, (s, palm)  # down, not to the side
        assert told[5] < 65 and np.ptp(np.einsum("tji,tj->ti", c["all"][1][:, B.of[s + "UpLeg"]], at(c, s + "Hand") - at(c, s + "UpLeg"))[still], axis=0).max() < .002  # and they stay there; the right one lifts once
    up = made("parleStandUp"); left = np.flatnonzero(up["sit"] < .5)[0]
    for s in W.SIDES:
        own = np.einsum("tji,tj->ti", up["all"][1][:, B.of[s + "UpLeg"]], at(up, s + "Hand") - at(up, s + "UpLeg")); assert np.linalg.norm(own[:left] - own[0], axis=1).max() < .02, s  # they push till the seat is left


def test_the_hem_on_the_lap_is_what_the_hand_lies_on():
    t = np.arange(2) / M.FPS; go, _, tip = W.sat(B, W.TIPPED); two = lambda v: np.array([v] * 2, float); c = W.laid(B, W.Pose(t, two(go), two([0, tip, 0]), np.zeros((2, 3)), np.zeros((2, 3)), W.stood(B, t), {})); bare = W.Lap(B, c, "Left"); P, T = (x[0] for x in c["all"]); w = WORN; of = B.of["LeftUpLeg"]; d = bare.e - bare.a
    row = np.flatnonzero((w.strong == "LeftUpLeg") & np.isin(w.part, ("skin", "bottom"))); q = w.posed(c["all"][0], c["all"][1], 0, row); along = (q - bare.a) @ d / (d @ d); row = row[(along > .15) & (along < .6) & (q[:, 1] > bare.a[1])]; up = B.world[of] @ T[of].T @ [0, .015, 0]
    hem = copy.copy(w)  # the same with a hem laid 15 mm over that part of the thigh
    for name, more in (("points", w.points[row] + up), ("normals", w.normals[row]), ("strong", w.strong[row]), ("part", np.array(["top"] * len(row), object)), ("order", w.order[row]), ("weights", w.weights[row])):
        setattr(hem, name, np.concatenate([getattr(w, name), more]))
    b = copy.copy(B); b.worn = hem; lap = W.Lap(b, c, "Left"); q = w.posed(c["all"][0], c["all"][1], 0, row) + [0, .005, 0]; way = (q - bare.a) @ d / (d @ d); mid = (way > .25) & (way < .5) & ((T[of] @ B.world[of].T @ w.normals[row].T)[1] > .7)
    assert mid.sum() > 2 and (bare.far(q[mid]) > .002).all() and (lap.far(q[mid]) < -.004).all(), (bare.far(q[mid]), lap.far(q[mid]))  # a little over the thigh is under the hem
    knee = bare.e + [0, .12, 0]; assert abs(lap.far(knee) - bare.far(knee)) < 1e-6
    n = len(row); j = B.of["Hips"]; rest = lambda q, turn: (q - c["all"][0][0, j]) @ turn + B.place[j]; R = T[j] @ B.world[j].T; over = w.posed(c["all"][0], c["all"][1], 0, row) + [0, .015, 0]; looks = (T[of] @ B.world[of].T @ w.normals[row].T).T; deep = {}
    for name, look, high in (("hem", looks, 0), ("front", np.array([[0, .15, .99]] * n), 0), ("belly", looks, .06)):  # the same cloth hung on the hips: it is lap where it lies over the thigh and looks up, not as the steep front of a belly, nor high over it
        hem = copy.copy(w)
        for key, more in (("points", rest(over + [0, high, 0], R)), ("normals", look @ R), ("strong", np.array(["Hips"] * n, object)), ("part", np.array(["top"] * n, object)), ("order", np.full_like(w.order[row], j)), ("weights", np.eye(w.weights.shape[1])[np.zeros(n, int)])):
            setattr(hem, key, np.concatenate([getattr(w, key), more]))
        b = copy.copy(B); b.worn = hem; lap = W.Lap(b, c, "Left"); deep[name] = lap.far(q[mid]); spot = q[mid][0]; assert abs(lap.up(spot) - bare.up(spot)) < 1e-6, "how high over the thigh says nothing of the cloth"
    assert (deep["hem"] < -.004).all() and (deep["front"] > .002).all() and (deep["belly"] > .002).all(), deep


def elbow(clip, side):
    a, b, c = (at(clip, side + x) for x in ("Arm", "ForeArm", "Hand")); return np.degrees(np.arccos(np.clip((M.unit(b - a) * M.unit(c - b)).sum(1), -1, 1)))


def test_who_is_in_a_hurry_leans_steps_out_and_bends_the_arms():
    walk, fast = made("parleWalk"), made("parleHurry"); ahead = lambda c: float((at(c, "Neck") - at(c, "Hips"))[:, 2].mean()); assert ahead(fast) > ahead(walk) + .09 and fast["told"]["stride"] > 1.25 * walk["told"]["stride"] and fast["speed"][2] > 1.5 * walk["speed"][2]
    for s in W.SIDES:
        assert elbow(fast, s).min() > 40 and elbow(fast, s).max() < 100, (s, elbow(fast, s).round())
        for c in (walk, fast):
            assert c["shape"][s][:, [1, 4, 7, 10]].min() > .55, s  # no hand with its fingers stretched


def test_a_small_step_lifts_the_foot_little_and_the_trunk_goes_along():
    for name in ("parleStepLeft", "parleStepRight", "parleStepBack", "parleTurnLeft", "parleTurnRight"):
        c = made(name); assert max(sole(c, s).max() for s in W.SIDES) < .040, name; P, T = c["all"]; lean = np.degrees(Rotation.from_matrix(T[:, B.of["Spine2"]] @ B.world[B.of["Spine2"]].T).as_euler("yxz")); assert max(np.ptp(lean[:, 1]), np.ptp(lean[:, 2])) > 3, (name, np.ptp(lean, axis=0))
        for s in W.SIDES:
            own = np.einsum("tji,tj->ti", T[:, B.of["Spine2"]], at(c, s + "Hand") - at(c, s + "Arm")); assert np.linalg.norm(own - own[0], axis=1).max() > .025 and np.linalg.norm(own[-1] - own[0]) < .02, (name, s)  # the arms answer, and hang at the end


def test_a_step_aside_is_short_both_arms_answer_and_a_step_back_is_looked_at():
    for name in ("parleStepLeft", "parleStepRight"):
        c = made(name); assert .10 < abs(c["went"][0]) < .20; wide = at(c, "LeftFoot")[:, 0] - at(c, "RightFoot")[:, 0]; assert wide.max() < wide[0] + .20
        for s in W.SIDES:
            own = np.einsum("tji,tj->ti", c["all"][1][:, B.of["Spine2"]], at(c, s + "Hand") - at(c, s + "Arm")); far = np.linalg.norm(own - own[0], axis=1).max(); assert .025 < far < .14, (name, s, far)
    c = made("parleStepBack"); look = c["all"][1][:, B.of["Head"]] @ B.world[B.of["Head"]].T @ [0, 0, 1.0]; yaw = np.degrees(np.arctan2(look[:, 0], look[:, 2])); foot = at(c, "RightFoot")[:, 2]; assert np.abs(yaw).max() > 35 and np.abs(yaw).argmax() < np.flatnonzero(foot < foot[0] - .5 * abs(c["went"][1]))[0] + 4 and abs(yaw[-1]) < 3  # the eyes before the foot is down


def test_the_speed_is_a_way_as_who_mends_steps_reads_it():
    from toon_steps import repaired
    for name in WALKS + ("parleWalkBeach",):
        v = made(name)["speed"]; assert len(v) == 3 and v[0] == v[1] == 0 and .5 < v[2] < 3, (name, v)
    c = made("parleWalk"); done, _ = repaired(WORN, {k: c[k] for k in W.KEPT if k in c}, "parleWalk"); assert np.linalg.norm(np.array(done["speed"]) - c["speed"]) < .12, done["speed"]


def test_the_bag_hangs_in_the_hand_and_clear_of_the_legs():
    c = made("parleWalkCarry"); q = np.array(c["props"]["bag"]["track"]); P, T = c["all"]; own = np.einsum("tji,tj->ti", T[:, B.of["RightHand"]], q[:, :3] - P[:, B.of["RightHand"]]); assert np.linalg.norm(own - own[0], axis=1).max() < .001 and c["told"]["bag in legs"] < 1 and c["told"]["bag over the floor"] > .05
    assert np.degrees(np.arccos(Rotation.from_quat(q[:, 3:]).apply([0, 1.0, 0])[:, 1])).max() < 8  # upright, but for resting on the thigh
    assert elbow(c, "Right").max() < 22 and c["told"]["out"] < .20, (elbow(c, "Right").max(), c["told"]["out"]); lean = at(c, "Neck")[:, 0] - at(c, "Hips")[:, 0]; assert lean.mean() > .02, lean.mean()  # a long arm near the hip, the trunk to the other side


def test_the_box_of_the_seller_hangs_from_the_other_shoulder():
    c = made("parleWalkBeach"); way = np.array(c["props"]["strap"]["cords"][0]); assert way.shape[0] == len(c["times"]) and np.linalg.norm(way[0] - way[-1], axis=1).max() < .01 and (way[:, :, 0].min(1) < 0).all()
    palm = (c["all"][1][:, B.of["LeftHand"]] @ B.world[B.of["LeftHand"]].T @ B.hand["Left"] @ G.skin(B, "Left").level.T)[:, :, 1]; assert palm[:, 1].max() < -.97  # the whole palm lies on the lid
    top = np.array([w[w[:, 1].argmax()] for w in way]); assert (np.linalg.norm(top - at(c, "RightArm"), axis=1) < .16).all() and np.linalg.norm(np.diff(way, axis=0), axis=2).max() < .05
    lid = np.array(c["props"]["box"]["track"]); own = [Rotation.from_quat(lid[:, 3:]).inv().apply(way[:, i] - lid[:, :3]) for i in (0, -1)]; assert max(np.ptp(o, axis=0).max() for o in own) < .002  # both ends held by the box
    turn = Rotation.from_quat(lid[:, 3:]); assert np.degrees(turn.magnitude()).max() > 4 and np.ptp(lid[:, 1]) > .02  # which swings and bounces


def test_a_seated_hand_lies_as_much_on_its_first_finger_as_on_its_last():
    made("parleSit"); t = np.arange(2) / W.FPS; go, _, tip = B.sits; lean = B.sit_lean; bare = W.laid(B, W.Pose(t, np.repeat(go[None], 2, 0), np.array([[0, tip, 0]] * 2), np.array([[.03, lean - .02, .01], [-.03, lean + .02, -.01]]), np.zeros((2, 3)), W.stood(B, t), {s: dict(fore=W.FORE) for s in W.SIDES}))
    for s in W.SIDES:
        at_, F, told = B.laps[s]; P, T = (x[0] for x in bare["all"]); j = B.of[s + "UpLeg"]; lap = W.Lap(B, bare, s); first, last = (np.sort(lap.far(p @ (T[j] @ F).T + P[j] + T[j] @ at_))[:4].mean() for p in G.skin(B, s).pads[:2]); assert abs(first - last) < .009 and max(first, last) < .022, (s, first, last)
        assert np.ptp(told[3][[0, 3, 6, 9]]) < .75, (s, told[3][:12].round(2))  # no finger stands up by itself


def test_a_load_is_seen_in_the_trunk_and_the_shoulder():
    free = made("parleWalk"); lean = lambda c: np.degrees(np.arctan2(*(at(c, "Neck") - at(c, "Hips"))[:, :2].T)); low = lambda c: float((np.einsum("tji,tj->ti", c["all"][1][:, B.of["Spine2"]] @ B.world[B.of["Spine2"]].T, at(c, "RightArm") - at(c, "LeftArm"))[:, 1]).mean())
    for name, away in (("parleWalkCarry", 1), ("parleWalkBeach", -1)):
        c = made(name); assert (away * lean(c)).mean() > 7, (name, lean(c).mean()); assert c["told"]["stride"] < .95 * free["told"]["stride"], name
    assert low(made("parleWalkCarry")) < low(free) - .02, (low(made("parleWalkCarry")), low(free))


def test_in_a_turn_the_shoes_keep_their_distance_and_a_leg_that_follows_bends():
    from scipy.spatial import cKDTree
    for name in ("parleTurnLeft", "parleTurnRight"):
        c = made(name); P, T = c["all"]; rows = [np.flatnonzero(np.isin(WORN.strong, (s + "Foot", s + "ToeBase"))) for s in W.SIDES]; near = min(cKDTree(WORN.posed(P, T, i, rows[0])[:, [0, 2]]).query(WORN.posed(P, T, i, rows[1])[:, [0, 2]])[0].min() for i in range(len(P))); assert near > .03, (name, near)
    for name, side in (("parleStepLeft", 1), ("parleStepRight", 0)):
        bent = [b for b, _ in bends(made(name))][side]; assert bent.max() > bent[0] + 22, (name, bent.max(), bent[0])


def test_who_steps_aside_stands_on_a_straight_leg_with_the_trunk_over_it():
    for name, side in (("parleStepLeft", 0), ("parleStepRight", 1)):
        c = made(name); bent = [q for q, _ in bends(c)][side]; near, far = (at(c, s + "Foot")[:, 0] for s in (("Left", "Right") if side == 0 else ("Right", "Left"))); share = lambda bone: (at(c, bone)[:, 0] - far) / (near - far); alone = np.flatnonzero(share("Hips") > .8)
        assert bent[alone].max() < bent[0] + 8, (name, bent[alone].round()); assert share("Hips").max() > .85 and share("Neck").max() > .85, (name, share("Neck").max()); assert np.ptp(at(c, "Hips")[:, 1]) < .012, (name, np.ptp(at(c, "Hips")[:, 1]))  # no squat


def test_a_step_back_throws_no_hand_ahead():
    c = made("parleStepBack"); T = c["all"][1]
    for s in W.SIDES:
        own = np.einsum("tji,tj->ti", T[:, B.of["Spine2"]] @ B.world[B.of["Spine2"]].T, at(c, s + "Hand") - at(c, s + "Arm")); assert (own[:, 2] - own[0, 2]).max() < .10, (s, (own[:, 2] - own[0, 2]).max())


def test_who_waits_puts_the_weight_on_one_leg_with_open_hands():
    c = made("parleStand"); hips = at(c, "Hips")[:, 0]; feet = at(c, "LeftFoot")[0, 0] - at(c, "RightFoot")[0, 0]; assert np.ptp(hips) > .30 * feet, (np.ptp(hips), feet)
    for s in W.SIDES:
        v = c["shape"][s]; assert v[:, [0, 3, 6, 9]].max() < .50 and v[:, [1, 4, 7, 10]].max() < .62, (s, v.max(0)[:12].round(2))


if __name__ == "__main__":
    run_all(globals(), "people stand, walk, step, turn and sit")
