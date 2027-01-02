"""Gestures with nothing in the hand: they begin and end as one stands, nothing jolts, no wrist is broken, a hand laid on the body lies on it, palms meet, and what is told is told: `python tests/test_toon_talk.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_talk as T  # noqa: E402
from toon_dressed import run_all  # noqa: E402
from toon_moves import SIDES  # noqa: E402


def somebody(wide=.15, deep=.105):
    """The made-up person of the other tests with a trunk and a head that have a surface: places close together, and the ways out of them."""
    b = M.somebody(); keep = ~((b.strong == "Spine1") | ((b.strong == "Head") & (b.part == "skin") & (abs(b.points[:, 0]) > 1))); a = np.linspace(0, 2 * np.pi, 120, endpoint=False); p, n, whose = [], [], []
    for y in np.arange(.88, 1.40, .008):
        p.append(np.stack([wide * np.sin(a), np.full(120, y), deep * np.cos(a)], 1)); n.append(T.unit(np.stack([np.sin(a) / wide, 0 * a, np.cos(a) / deep], 1))); whose += ["Hips" if y < 1.0 else "Spine" if y < 1.1 else "Spine1" if y < 1.2 else "Spine2"] * 120
    for u in np.linspace(-1.45, 1.45, 60):
        d = np.stack([np.sin(a) * np.cos(u), np.full(120, np.sin(u)), np.cos(a) * np.cos(u)], 1); size = np.array([.075, .115, .095]); p.append([0, 1.585, .012] + d * size); n.append(T.unit(d / size)); whose += ["Head"] * 120
    p, n = np.concatenate(p), np.concatenate(n); body = M.M.Body(M.NAMES, M.PARENT, b.local, b.turn, np.concatenate([b.points[keep], p]), np.concatenate([b.strong[keep], np.array(whose, object)]), np.concatenate([b.part[keep], np.array(["skin"] * len(p), object)]))
    normals = np.concatenate([b.normals[keep], n]); return M.skinned(body, np.ones(len(normals), bool), normals)


BODY = somebody()
STOUT = somebody(.165, .185)  # whose arms go round a broad chest
DONE = {}
LOOPS = ("parleTalk", "parleListen")


def made(name, b=BODY):
    if (name, b is STOUT) not in DONE:
        DONE[name, b is STOUT] = T.TALK[name](b)
    return DONE[name, b is STOUT]


def head(c):
    """How the head is turned to the side and nods, over time (radians)."""
    f = np.einsum("tij,j->ti", c["world"]["Head"] @ BODY.world[BODY.of["Head"]].T, [0, 0, 1.0]); return np.arctan2(f[:, 0], f[:, 2]), -np.arcsin(f[:, 1])


def swings(x, least):
    """How often a line turns round by at least so much."""
    many, way, last = 0, 0, x[0]
    for v in x:
        if way >= 0 and v < last - least or way <= 0 and v > last + least:
            many += way != 0; way = 1 if v > last else -1; last = v
        elif (v - last) * way > 0:
            last = v
    return many


def test_all_begin_and_end_standing_and_nothing_jolts():
    for name in T.TALK:
        c = made(name); P, W = M.walked(BODY, c); turn = lambda n, i, j: np.degrees((Rotation.from_matrix(W[n][i]).inv() * Rotation.from_matrix(W[n][j])).magnitude())
        for n in ("Hips", "Head", "LeftArm", "RightArm", "RightForeArm", "LeftForeArm", "RightHand", "LeftHand"):
            step = np.degrees((Rotation.from_matrix(W[n][:-1]).inv() * Rotation.from_matrix(W[n][1:])).magnitude()); assert turn(n, 0, -1) < (.3 if name in LOOPS else 4), (name, n, "ends otherwise than it began", turn(n, 0, -1)); assert abs(np.diff(step)).max() < 12, (name, n, "jolts", abs(np.diff(step)).max())
        for s in SIDES:
            assert np.ptp(P[s + "Foot"], axis=0).max() < .001, (name, s, "the foot slips")
        assert 2 <= c["times"][-1] <= 8.1, name


def test_no_wrist_is_broken():
    for name in T.TALK:
        P, W = M.walked(BODY, made(name))
        for s, k in SIDES.items():
            fore, hand = P[s + "Hand"] - P[s + "ForeArm"], W[s + "Hand"] @ (BODY.world[BODY.of[s + "Hand"]].T @ BODY.hand[s][:, 0]); bent = np.degrees(np.arccos(np.clip((T.unit(fore) * hand).sum(1), -1, 1))).max(); assert bent < 45, (name, s, bent)


def test_a_hand_laid_on_the_body_lies_on_it():
    for name, sides in {"parleThanks": ("Right",), "parleThink": ("Right",), "parleHoldBelly": ("Right", "Left"), "parleHoldHead": ("Right",), "parlePointSelf": ("Right",)}.items():
        c = made(name); told = c["lies"] if isinstance(c["lies"], list) else [c["lies"]]; assert len(told) == len(sides)
        for t in told:
            assert -.3 <= min(t.values()) < 2, (name, t)  # millimetres from the skin of the hand to what it lies on


def in_a_shirt(wide=.16, deep=.115):
    """The same person in a shirt: a tube that bends with the trunk."""
    import toon_clear
    import toon_shop
    from test_toon_clear import tube
    b = somebody(); p, f = tube(wide, deep, .88, 1.40); n = len(b.points); names = list(b.names); own = [names.index("Hips" if y < 1.0 else "Spine" if y < 1.1 else "Spine1" if y < 1.2 else "Spine2") for y in p[:, 1]]
    points = np.concatenate([b.points, p]); skin = np.array([names.index(x) if x in names else 0 for x in b.strong]); b.worn = toon_clear.Worn(b, points, np.zeros_like(points), f + n, np.concatenate([b.part, np.array(["top"] * len(p), object)]), np.concatenate([skin, own])[:, None], np.ones((len(points), 1)), names); toon_shop.at_rest(b); return b


def with_more(b, points, ways, part, bone):
    """The person with a patch of surface more, all of it on one bone."""
    n = len(points); own = np.zeros((n, b.shared.shape[1]), b.shared.dtype); own[:, 0] = list(b.sharers).index(bone); much = np.zeros((n, b.shares.shape[1])); much[:, 0] = 1
    b.points, b.normals, b.shared, b.shares = np.concatenate([b.points, points]), np.concatenate([b.normals, ways]), np.concatenate([b.shared, own]), np.concatenate([b.shares, much]); b.part, b.strong = np.concatenate([b.part, np.array([part] * n, object)]), np.concatenate([b.strong, np.array([bone] * n, object)]); return b


def test_an_arm_over_the_fold_of_a_wide_sleeve_is_not_in_the_side():
    """How deep the left arm is in the side as the elbow is out in a shrug: the side is where a patch of cloth is, which looks in and down (a fold), or out."""
    def deep(x, way):
        b = somebody(); a, z = b.at("LeftArm"), b.at("LeftForeArm"); d = T.unit(z - a); u = T.unit(np.cross(d, [0, 0, 1.0])); v = np.cross(d, u); turn, along = (g.ravel() for g in np.meshgrid(np.linspace(0, 2 * np.pi, 24, endpoint=False), np.linspace(.5, .95, 12))); out = np.cos(turn)[:, None] * u + np.sin(turn)[:, None] * v
        with_more(b, a + along[:, None] * (z - a) + .04 * out, out, "skin", "LeftArm"); y, z = (g.ravel() for g in np.meshgrid(np.arange(1.14, 1.34, .008), np.arange(-.06, .06, .008))); n = len(y); with_more(b, np.stack([np.full(n, x), y, z], 1), np.tile(T.unit(np.array(way, float)), (n, 1)), "top", "Spine2")
        c = T.shrug(b); c["bones"] = T.bones(b, c); return max(T.pressed(b, c, i, "Left", 0.0) for i in range(22, 44, 4))
    assert deep(.165, (-.8, -.6, 0)) < .002, deep(.165, (-.8, -.6, 0)); assert deep(.24, (1, 0, 0)) > .01, deep(.24, (1, 0, 0))


def test_hands_on_a_dressed_belly_touch_it_through_every_cramp_and_pass_beside_the_shirt():
    b = in_a_shirt(); c = T.hold_belly(b); c["bones"] = T.bones(b, c); t = np.asarray(c["times"])
    for s in ("Right", "Left"):
        r = np.flatnonzero(np.char.startswith(b.strong.astype(str), s + "Hand") & (b.part == "skin")); far = {round(float(t[i]), 2): float(T.shell_far(b, c, i, s)(T.as_posed(b, c, i, r)[0]).min()) for i in range(0, len(t), 4)}
        assert max(d for x, d in far.items() if 1.3 < x < 3.6) < .006, (s, far)  # before, a hand stood up to two centimetres off in every cramp
        assert min(far.values()) > -.006, (s, far)


def test_the_hand_on_the_heart_is_over_the_bust_and_the_hands_on_the_belly_are_at_its_middle():
    for b in (BODY, STOUT):
        def on(name, bone, side):  # where the knuckles are on a bone as the body stands
            c = made(name, b); i = int(1.8 * 30); P, W = T.bones(b, c); p, F = T.hand_at(b, c, side); n = b.of[bone]; return (W[i, n] @ b.world[n].T).T @ (p[i] + F[i][:, 0] * b.knuckle - P[i, n]) + b.at(bone)
        heart = on("parleThanks", T.CHEST, "Right"); assert abs(heart[1] - T.breastbone(b)) < .035 and b.high - .12 < heart[1] and -.03 < heart[0] < .08, heart
        r, l = (on("parleHoldBelly", "Spine", s) for s in ("Right", "Left")); assert abs(r[1] - l[1]) < .07 and -.10 < r[0] < 0 < l[0] < .10 and max(r[1], l[1]) < .45 * b.at("Hips")[1] + .55 * b.high, (r, l)


def palm(b, c, side):
    """The middle of a palm, on its skin, and the way it faces, over time."""
    p, F = T.hand_at(b, c, side); sk = T.grip.skin(b, side); q = sk.posed(np.asarray(c["shape"][side][40])); near = (sk.strong == 0) & (abs(q[:, 0] - .6 * b.knuckle) < .02) & (abs(q[:, 2]) < .02); return p + F @ np.array([.6 * b.knuckle, np.quantile(q[near, 1], .9) if near.any() else b.palm(side), 0]), F[:, :, 1]


def test_the_palms_meet_at_every_clap():
    for b in (BODY, STOUT):  # the whole palms, face to face, not an edge or the tips of the fingers, and long enough to be seen
        c = made("parleClap", b); (p, n), (q, m) = (palm(b, c, s) for s in SIDES); gap = np.linalg.norm(p - q, axis=1); met = np.flatnonzero(gap < .02); starts = met[np.diff(met, prepend=-9) > 3]; assert len(starts) == 6, gap[25:110:3]
        assert all((gap[i - 1:i + 2] < gap[i] + .009).all() for i in range(29, 29 + 14 * 6, 14)), [gap[i - 1:i + 2].round(4) for i in range(29, 29 + 14 * 6, 14)]  # on each beat they are together for three pictures, not for one
        facing = np.degrees(np.arccos(np.clip(-(n * m).sum(1), -1, 1))); assert facing[met].max() < 20 and gap[met].min() < .015, (facing[met].max(), gap[met])
        assert all(np.isin([i, i + 1], met).all() for i in starts), met
        assert max(np.degrees(np.arccos(np.clip(-T.unit(c["places"][s + "ForeArm"] - c["places"][s + "Arm"])[met, 1], -1, 1))).max() for s in SIDES) < 62  # upper arms low
    b = BODY; c = made("parleClap"); d = np.linalg.norm(c["places"]["RightHand"] - c["places"]["LeftHand"], axis=1); low = [i for i in range(1, len(d) - 1) if d[i] <= d[i - 1] and d[i] < d[i + 1] and d[i] < d.min() + .03]; low = [i for i, j in zip(low, [-9] + low) if i - j > 8]; assert len(low) == 6 and np.ptp(d[low]) < .012, d[low]
    (p, F), (q, G) = (T.hand_at(BODY, c, s) for s in SIDES); palm_ = lambda o, W: o + W[:, :, 0] * BODY.knuckle * .8
    for i, j in zip(low[:-1], low[1:]):
        assert np.linalg.norm((palm_(p, F) - palm_(q, G))[i:j], axis=1).max() > np.linalg.norm((palm_(p, F) - palm_(q, G))[i]) + .10  # and are seen to part between
    up = low[0], low[-1] + 1
    for s in SIDES:  # before the chest, the elbows bent and low, not at arm's length
        S, E, H = (c["places"][s + n][slice(*up)] for n in ("Arm", "ForeArm", "Hand")); bent = np.degrees(np.arccos(np.clip((T.unit(E - S) * T.unit(H - E)).sum(1), -1, 1))); assert bent.min() > 55 and (S[:, 1] - E[:, 1]).min() > .5 * BODY.arm[s][0] and (H[:, 1] < S[:, 1] + .06).all(), (s, bent.min(), (S[:, 1] - E[:, 1]).min())


def tips(c, i, side="Right"):
    """Where the ends of the fingers are at a picture: {finger: place}."""
    p, F = T.hand_at(BODY, c, side); sk = T.grip.skin(BODY, side); q = sk.posed(np.asarray(c["shape"][side][i])) @ F[i].T + p[i]; return {f: q[sk.of(f + "3")] for f in (*T.grip.FINGERS, "Thumb")}


def curled(c, side="Right"):
    """How far the fingers are closed over time (radians, the mean of the four)."""
    return np.asarray(c["shape"][side])[:, :12].reshape(-1, 4, 3).sum(2).mean(1)


def test_the_chin_is_held_between_the_index_and_the_thumb():
    c = made("parleThink"); i = int(2.1 * 30); turn = c["world"]["Head"][i] @ BODY.world[BODY.of["Head"]].T; at = c["places"]["Head"][i] + turn @ (T.chin(BODY) - BODY.at("Head")); q = tips(c, i)
    for f in ("Index", "Thumb"):
        assert np.linalg.norm(q[f] - at, axis=1).min() < .045, (f, np.linalg.norm(q[f] - at, axis=1).min())
    assert max(v[:, 1].max() for v in q.values()) < at[1] + .045  # no finger stands up before the face
    assert curled(c)[i] > 2


def test_the_index_and_no_other_finger_points_at_the_own_chest():
    for b in (BODY, STOUT):  # its very end is there, and it lies slantwise, its length seen by who stands before, not its end alone
        c = made("parlePointSelf", b); i = int(1.7 * 30); turn = c["world"][T.CHEST][i] @ b.world[b.of[T.CHEST]].T; p, F = T.hand_at(b, c, "Right"); sk = T.grip.skin(b, "Right"); v = np.asarray(c["shape"]["Right"][i]); q = sk.posed(v) @ F[i].T + p[i]; way = F[i] @ [np.cos(v[:3].sum()), np.sin(v[:3].sum()), 0]; end = q[sk.of("Index3")]; tip = turn.T @ (end[np.argsort(-end @ way)[:6]].mean(0) - c["places"][T.CHEST][i]) + b.at(T.CHEST); there, out = T.spot_on(b, *tip[:2])
        assert abs(tip[0]) < .04 and b.high - .16 < tip[1] < b.high and abs((tip - there) @ out) < .012, (tip, there); askew = np.degrees(np.arccos(-(turn.T @ way) @ out)); assert 30 < askew < 75 and np.hypot(*way[:2]) > .55, (askew, way)
    c = made("parlePointSelf"); t = c["lies"]; assert t["Index"] < 2 and all(t[f] > t["Index"] + 4 for f in ("Middle", "Ring", "Pinky")), t
    v = np.asarray(c["shape"]["Right"])[int(1.7 * 30)][:12].reshape(4, 3).sum(1); assert v[0] < v[1:].min() - 1, v


def test_the_fingers_close_and_open_again_to_call_somebody():
    c = made("parleComeHere"); x = curled(c)[25:95]; assert swings(x, 1.5) >= 4 and x.max() > 2.8 and x.min() < 1, (swings(x, 1.5), x.max(), x.min())


def test_who_listens_leans_in_tilts_the_head_and_nods():
    c = made("parleListen"); yaw, nod = head(c); up = np.einsum("tij,j->ti", c["world"]["Head"] @ BODY.world[BODY.of["Head"]].T, [0, 1.0, 0]); aside = np.degrees(np.arctan2(up[:, 0], up[:, 1])); assert np.ptp(aside) > 15 and swings(nod, .12) >= 5, (np.ptp(aside), swings(nod, .12))
    chest = np.einsum("tij,j->ti", c["world"]["Spine2"] @ BODY.world[BODY.of["Spine2"]].T, [0, 1.0, 0]); assert np.degrees(np.arcsin(chest[:, 2])).max() > 12 and np.degrees(abs(np.arcsin(chest[:, 0]))).max() < 4
    for s, k in SIDES.items():  # no arm stands off like a wing
        u = T.unit(c["places"][s + "ForeArm"] - c["places"][s + "Arm"]); off = np.degrees(np.arctan2(k * u[:, 0], -u[:, 1])); assert np.ptp(off) < 9, (s, np.ptp(off))


def test_a_hand_calls_the_waiter_from_as_high_as_the_head():
    c = made("parleCallWaiter"); i = int(1.8 * 30); q = tips(c, i)["Index"]; assert q[:, 1].max() > c["places"]["Head"][i, 1] + .15, q[:, 1].max() - c["places"]["Head"][i, 1]


def test_one_to_five_are_shown_one_after_the_other():
    straight = [sum(max(v[:3]) < .5 for v in np.array(T.fingers(BODY, n))[:12].reshape(4, 3)) for n in range(6)]; assert straight == [0, 1, 2, 3, 4, 4], straight
    out = [T.fingers(BODY, n)[12:] for n in (4, 5)]; assert not np.allclose(*out)  # the fifth is the thumb
    c = made("parleCount"); assert (c["places"]["RightHand"][45:120, 1] > c["places"]["RightForeArm"][45:120, 1] + .15).all()  # upright


def test_the_thumb_of_three_and_four_lies_high_across_the_hand():
    s = T.grip.skin(BODY, "Right")
    for many in (3, 4):
        assert s.posed(T.fingers(BODY, many))[s.of("Thumb3")][:, 0].max() > .72 * BODY.knuckle, (many, s.posed(T.fingers(BODY, many))[s.of("Thumb3")][:, 0].max() / BODY.knuckle)


def test_both_arms_start_a_shrug_together():
    c = made("parleShrug"); went = [np.flatnonzero(np.linalg.norm(c["places"][s + "Hand"] - c["places"][s + "Hand"][0], axis=1) > .05)[0] for s in SIDES]; assert abs(went[0] - went[1]) <= 3, went


def test_yes_nods_and_no_shakes():
    (yaw, nod), (side, down) = head(made("parleYes")), head(made("parleNo")); assert swings(nod, .15) >= 3 and np.ptp(nod) > .35 and np.ptp(yaw) < .15, (swings(nod, .15), np.ptp(nod), np.ptp(yaw)); assert swings(side, .25) >= 3 and np.ptp(side) > .8 and np.ptp(down) < .3, (swings(side, .15), np.ptp(down))


def test_the_shoulders_go_up_in_a_shrug_and_the_hand_in_a_hello():
    c = made("parleShrug")
    for s in SIDES:
        y = c["places"][s + "Arm"][:, 1] - c["places"]["Spine2"][:, 1]; assert .030 < y.max() - y[0] < .09, y.max() - y[0]
    c = made("parleWave"); hand, elbow, arm = (c["places"]["Right" + n] for n in ("Hand", "ForeArm", "Arm")); up = hand[:, 1] > elbow[:, 1] + .15; assert up.sum() > 30 and swings((hand - elbow)[up][:, 0], .06) >= 3 and (abs(hand[up, 0]) > .16).all() and (elbow[up, 1] < arm[up, 1]).all() and abs(elbow[up, 0] - arm[up, 0]).max() < .16


def test_a_hand_goes_up_and_down_along_the_body_and_not_out_to_who_stands_there():
    for name, up in {"parleThanks": (.95, 2.75), "parleThink": (1.30, 3.15), "parleHoldHead": (1.05, 3.50), "parlePointSelf": (.85, 1.95), "parleCallWaiter": (.80, 3.54)}.items():
        c = made(name); p = c["places"]["RightHand"]; ahead = p[:, 2] - c["places"]["Spine2"][:, 2]; way = np.r_[0:int(up[0] * 30), int(up[1] * 30):len(p)]; low = way[p[way, 1] < BODY.high - .06]; assert ahead[low].max() < .75 * BODY.reach, (name, ahead[low].max() / BODY.reach)


def test_folded_fingers_end_on_the_palm_and_the_thumb_lies_over_them():
    s = T.grip.skin(BODY, "Right")
    for many in range(4):
        v = T.fingers(BODY, many); p = s.posed(v)
        for f in T.grip.FINGERS[many:]:
            assert v[3 * T.grip.FINGERS.index(f):][:3].sum() < 4.1 and p[s.of(f + "3")][:, 1].min() > 0, (many, f, p[s.of(f + "3")][:, 1].min())
        on = np.any([s.of(f) for f in T.grip.FINGERS[many:]], 0); assert np.linalg.norm(p[s.of("Thumb3")][:, None] - p[on][None], axis=2).min() < .012, many


def test_two_clapping_hands_are_a_pair_and_both_travel():
    c = made("parleClap"); (p, F), (q, G) = (T.hand_at(BODY, c, s) for s in SIDES); up = slice(int(.95 * 30), int(3.0 * 30)); rise = [np.degrees(np.arcsin(x[up, 1, 0])) for x in (F, G)]; assert abs(rise[0] - rise[1]).mean() < 25, abs(rise[0] - rise[1]).mean()
    trunk = c["places"]["Spine2"]; went = [np.ptp((x - trunk)[up], axis=0).max() for x in (p, q)]; assert min(went) > .6 * max(went) and min(went) > .05, went


def test_nobody_freezes_while_a_hand_is_held():
    for name, (a, z) in {"parleWave": (.9, 2.5), "parleThanks": (1.0, 2.7), "parleThink": (1.35, 3.1), "parleCount": (1.0, 4.8), "parleHoldHead": (1.1, 3.4), "parleCallWaiter": (1.2, 3.2), "parleComeHere": (.9, 2.9)}.items():
        c = made(name); at = slice(int(a * 30), int(z * 30)); turned = lambda n: np.degrees((Rotation.from_matrix(c["world"][n][at][0]).inv() * Rotation.from_matrix(c["world"][n][at])).magnitude()); other = c["places"]["LeftHand"][at] - c["places"]["LeftArm"][at]
        assert np.ptp(turned("Head")) > 5 and np.ptp(turned("Spine2")) > 1.5 and np.ptp(other, axis=0).max() > .02, (name, np.ptp(turned("Head")), np.ptp(turned("Spine2")), np.ptp(other, axis=0).max())


def test_the_face_goes_along_and_comes_back():
    for name in T.TALK:
        c = made(name); face = c["face"]; assert max(max(v) for v in face.values()) > .3 and all(len(v) == len(c["times"]) and v[0] == v[-1] == 0 and 0 <= min(v) and max(v) <= 1 for v in face.values()), name
    assert max(made("parleWave")["face"]["mouthSmileLeft"]) > .5 and max(made("parleHoldBelly")["face"]["browDownRight"]) > .4
    assert {name for name in T.TALK if max(made(name)["face"].get("browDownLeft", [0])) > .1} == {"parleNo", "parleHoldBelly", "parleHoldHead", "parleAngry"}, "a frown where nobody means one"


if __name__ == "__main__":
    run_all(globals(), "people greet, count, clap, think, ache, talk and listen")
