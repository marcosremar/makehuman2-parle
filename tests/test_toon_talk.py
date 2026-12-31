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


def somebody():
    """The made-up person of the other tests with a trunk and a head that have a surface: places close together, and the ways out of them."""
    b = M.somebody(); keep = ~((b.strong == "Spine1") | ((b.strong == "Head") & (b.part == "skin") & (abs(b.points[:, 0]) > 1))); a = np.linspace(0, 2 * np.pi, 120, endpoint=False); p, n, whose = [], [], []
    for y in np.arange(.88, 1.40, .008):
        wide, deep = .15, .105; p.append(np.stack([wide * np.sin(a), np.full(120, y), deep * np.cos(a)], 1)); n.append(T.unit(np.stack([np.sin(a) / wide, 0 * a, np.cos(a) / deep], 1))); whose += ["Hips" if y < 1.0 else "Spine" if y < 1.1 else "Spine1" if y < 1.2 else "Spine2"] * 120
    for u in np.linspace(-1.45, 1.45, 60):
        d = np.stack([np.sin(a) * np.cos(u), np.full(120, np.sin(u)), np.cos(a) * np.cos(u)], 1); size = np.array([.075, .115, .095]); p.append([0, 1.585, .012] + d * size); n.append(T.unit(d / size)); whose += ["Head"] * 120
    p, n = np.concatenate(p), np.concatenate(n); body = M.M.Body(M.NAMES, M.PARENT, b.local, b.turn, np.concatenate([b.points[keep], p]), np.concatenate([b.strong[keep], np.array(whose, object)]), np.concatenate([b.part[keep], np.array(["skin"] * len(p), object)]))
    normals = np.concatenate([b.normals[keep], n]); return M.skinned(body, np.ones(len(normals), bool), normals)


BODY = somebody()
DONE = {}
LOOPS = ("parleTalk", "parleListen")


def made(name):
    if name not in DONE:
        DONE[name] = T.TALK[name](BODY)
    return DONE[name]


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


def test_the_palms_meet_at_every_clap():
    c = made("parleClap"); d = np.linalg.norm(c["places"]["RightHand"] - c["places"]["LeftHand"], axis=1); low = [i for i in range(1, len(d) - 1) if d[i] <= d[i - 1] and d[i] < d[i + 1] and d[i] < d.min() + .03]; assert len(low) == 7 and np.ptp(d[low]) < .012, d[low]
    (p, F), (q, G) = (T.hand_at(BODY, c, s) for s in SIDES); palm = lambda o, W: o + W[:, :, 0] * BODY.knuckle * .8
    for i in low:  # the whole palms, not an edge or the tips of the fingers
        facing, go = np.degrees(np.arccos(np.clip(-F[i, :, 1] @ G[i, :, 1], -1, 1))), (palm(p, F) - palm(q, G))[i]; aside = go - (go @ F[i, :, 1]) * F[i, :, 1]; assert facing < 20 and np.linalg.norm(aside) < .03 and abs(go @ F[i, :, 1]) < .08, (i, facing, aside, go @ F[i, :, 1])
    for i, j in zip(low[:-1], low[1:]):
        assert d[i:j].max() > d[i] + .015  # and part between


def test_one_to_five_are_shown_one_after_the_other():
    straight = [sum(max(v[:3]) < .5 for v in np.array(T.grip.flat(T.shown(n)))[:12].reshape(4, 3)) for n in range(6)]; assert straight == [0, 1, 2, 3, 4, 4], straight
    out = [T.grip.flat(T.shown(n))[12:] for n in (4, 5)]; assert not np.allclose(*out)  # the fifth is the thumb
    c = made("parleCount"); assert (c["places"]["RightHand"][45:120, 1] > c["places"]["RightForeArm"][45:120, 1] + .15).all()  # upright


def test_yes_nods_and_no_shakes():
    (yaw, nod), (side, down) = head(made("parleYes")), head(made("parleNo")); assert swings(nod, .06) >= 3 and np.ptp(yaw) < .15, (swings(nod, .06), np.ptp(yaw)); assert swings(side, .15) >= 3 and np.ptp(side) > .4 and np.ptp(down) < .3, (swings(side, .15), np.ptp(down))


def test_the_shoulders_go_up_in_a_shrug_and_the_hand_in_a_hello():
    c = made("parleShrug")
    for s in SIDES:
        y = c["places"][s + "Arm"][:, 1] - c["places"]["Spine2"][:, 1]; assert .010 < y.max() - y[0] < .06, y.max() - y[0]
    c = made("parleWave"); hand, elbow, arm = (c["places"]["Right" + n] for n in ("Hand", "ForeArm", "Arm")); up = hand[:, 1] > elbow[:, 1] + .15; assert up.sum() > 30 and swings((hand - elbow)[up][:, 0], .02) >= 3 and (elbow[up, 1] < arm[up, 1]).all() and abs(elbow[up, 0] - arm[up, 0]).max() < .16


if __name__ == "__main__":
    run_all(globals(), "people greet, count, clap, think, ache, talk and listen")
