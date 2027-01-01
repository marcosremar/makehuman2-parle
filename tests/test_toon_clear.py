"""Hands stay out of clothes and bodies: what is inside of an open shirt is found, on every frame, and led out without a jerk: `python tests/test_toon_clear.py`."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as S  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_moves as M  # noqa: E402
import toon_shop  # noqa: E402
from toon_dressed import run_all  # noqa: E402

ROUND = 48


def tube(wide, deep, low, high, rows=26):
    """A shirt without neck, hem or anything in it: a tube open at both ends."""
    a = np.linspace(0, 2 * np.pi, ROUND, endpoint=False); p = np.array([[wide * np.sin(x), y, deep * np.cos(x)] for y in np.linspace(low, high, rows) for x in a]); f = []
    for r in range(rows - 1):
        for k in range(ROUND):
            q = r * ROUND + k, r * ROUND + (k + 1) % ROUND; f += [(q[0], q[1], q[1] + ROUND), (q[0], q[1] + ROUND, q[0] + ROUND)]
    return p, np.array(f)


def dressed():
    b = copy.copy(S.BODY); p, f = tube(.17, .12, .88, 1.40); n = len(b.points); points = np.concatenate([b.points, p]); part = np.concatenate([b.part, np.array(["top"] * len(p), object)]); names = list(b.names); bones = np.concatenate([b.shared, np.full((len(p), 1), names.index("Spine1"))])
    return C.Worn(b, points, np.zeros_like(points), f + n, part, bones, np.ones((len(points), 1)), names)


WORN = dressed()
WORN.body.worn = WORN
toon_shop.at_rest(WORN.body)  # the arms hang beside the shirt, as for everybody who is dressed


def gesture(out):
    """The right hand comes before the belly, `out` metres ahead of the cloth, and goes down again."""
    at = np.array([-.03, 1.08, .12 + out]); return M.solve(WORN.body, 2.4, {"Right": M.Hand([(0, None), (.2, None), (.9, at, [.9, .1, .1], [0, 0, -1]), (1.5, at, [.9, .1, .1], [0, 0, -1]), (2.2, None), (2.4, None)], [(0, "flat"), (2.4, "flat")], grip=(.05, 0))})


def test_an_open_shirt_has_an_inside():
    p, f = tube(.17, .12, .88, 1.40); lid, new = C.lids(f, p, len(p)); all_ = np.concatenate([p] + [(w @ p[r])[None] for r, w in new]); shell = C.Shell(np.concatenate([f, lid]), all_, np.arange(len(f) + len(lid)) >= len(f))
    rng = np.random.default_rng(3); q = rng.uniform([-.22, .8, -.17], [.22, 1.5, .17], (600, 3)); inside = ((q[:, 0] / .17) ** 2 + (q[:, 2] / .12) ** 2 < .97) & (q[:, 1] > .885) & (q[:, 1] < 1.395); outside = ((q[:, 0] / .17) ** 2 + (q[:, 2] / .12) ** 2 > 1.01) | (q[:, 1] < .875) | (q[:, 1] > 1.405)
    d, way = shell.deep(all_, q, near=.3); assert (d[inside] > 0).all() and (d[outside] == 0).all(); assert abs(shell.deep(all_, np.array([[0, 1.1, .09]]))[0][0] - .03) < .002
    turns = shell.round(all_, q); assert ((turns > .5) == (C.wound(q, all_[shell.triangles]) > .5)).all(); assert (np.linalg.norm(way[d > 0], axis=1) > .99).all()


def test_a_hand_in_the_shirt_is_found_and_led_out():
    clip = gesture(-.03); before = C.measure(WORN, clip); assert before["Right"]["top"][0] > 25 and not before["Left"], before
    new, told = C.clear(WORN, clip); assert not told["after"]["Right"] and not told["after"]["Left"], told
    assert C.measure(WORN, new)["Right"] == {}; assert told["moved"] < 90 and told["jerk_added"] < 12, told
    assert len(new["times"]) == len(clip["times"]) and np.allclose(new["turns"]["RightUpLeg"], clip["turns"]["RightUpLeg"], atol=2e-4)


def test_one_stands_wider_only_where_that_leads_the_legs_out_of_each_other():
    import toon_walk
    real, hip, own = toon_walk.crossing, M.UNDER * abs(WORN.body.at("LeftUpLeg")[0]), abs(WORN.body.at("LeftFoot")[0]); got = {}
    try:
        for name, deep in (("shorts that touch in the fork however one stands", lambda h: .011 - .05 * (h - hip)), ("thick trousers", lambda h: max(0, .011 - .5 * (h - hip)))):
            b = copy.copy(WORN.body); toon_walk.crossing = lambda b, c, step=2, deep=deep: np.array([deep(b.half)]); toon_shop.at_rest(b); got[name] = b.half
    finally:
        toon_walk.crossing = real
    narrow, wide = got.values(); assert abs(narrow - hip) < 1e-6 and hip + .01 < wide < own, (got, hip, own)


def test_what_was_right_stays_the_very_same():
    clip = gesture(.10); new, told = C.clear(WORN, clip); assert new is clip and told["moved"] == 0



def test_hands_that_belong_together_are_known():
    P = np.zeros((90, len(WORN.body.names), 3)); of = WORN.body.of
    for s, x in (("Left", .3), ("Right", -.3)):
        for n in ("Hand", "HandMiddle1", "HandMiddle3", "HandThumb3"):
            if s + n in of:
                P[:, of[s + n], 0] = x; P[30:60, of[s + n], 0] = x / 10
    tie = C.tied(P, of); assert tie[45] > .99 and tie[0] < .01 and abs(np.diff(tie)).max() < .25  # taken up and let go evenly


def test_the_wrist_stays_straight_and_nothing_jerks():
    clip = gesture(-.03); new, told = C.clear(WORN, clip); assert told["wrist"] <= 5.1 and told["wrist_most"][1] <= max(45, told["wrist_most"][0]) + .1 and told["jerk_added"] <= 2 and told["off"] < 3, told
    a, b = (C.laid_out(WORN.body, c)[1][:, WORN.body.of["RightShoulder"]] for c in (clip, new)); assert np.allclose(a, b, atol=1e-3)  # the collar bone is left alone


def test_the_helpers_turn_half_as_far_as_the_bone_below():
    """What leads an arm out turns the bones; the helpers of shoulder, elbow and wrist follow, or the skin of the armpit stays behind."""
    names = ["LeftShoulder", "LeftArm", "LeftShoulderHelper", "LeftForeArm", "LeftElbowHelper"]; rng = np.random.default_rng(1); some = lambda n: Rotation.from_rotvec(rng.normal(0, .6, (n, 3))).as_matrix()
    body = SimpleNamespace(names=names, of={n: i for i, n in enumerate(names)}, parent=[-1, 0, 0, 1, 1], world=some(5)); own = np.repeat(some(5)[None], 3, 0); new = C.helped(body, own)
    for a, b, h in ((0, 1, 2), (1, 3, 4)):  # from the rest, as the bone above sees it
        turn = lambda i: Rotation.from_matrix(body.world[a] @ new[0, i] @ body.world[i].T).as_rotvec(); assert np.allclose(turn(h) * 2, turn(b), atol=1e-6)
    assert np.allclose(new[:, [0, 1, 3]], own[:, [0, 1, 3]])


def test_the_curves_are_even_and_a_loop_closes():
    for m, loop in ((90, False), (36, True)):
        B, D = C.curves(m, loop); assert np.allclose(B.sum(1), 1) and np.allclose(D.sum(1), 0, atol=1e-6)
    assert np.allclose(B[0], B[-1])


if __name__ == "__main__":
    run_all(globals(), "clear")
