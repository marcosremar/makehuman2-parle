"""What one person does across a counter, at a table and in the street: things are held by the fingers and lie where they are said to, the arm that points is nearly straight and points there: `python tests/test_toon_day.py`."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import test_toon_moves as M  # noqa: E402
import toon_clear as C  # noqa: E402
import toon_day as D  # noqa: E402
import toon_grip as G  # noqa: E402
import toon_moves  # noqa: E402
import toon_serve as V  # noqa: E402
import toon_shop as S  # noqa: E402
import toon_street as R  # noqa: E402
import toon_sure as Q  # noqa: E402
from toon_dressed import run_all  # noqa: E402

S.HOW, V.LOW_GRIPS = S.HOW[1::3], [x for x in V.LOW_GRIPS if x[0] == -.55][::3]  # enough to try
DONE = {}


def made(name):
    if name not in DONE:
        DONE[name] = D.all_moves()[name](M.BODY)
    return DONE[name]


def track(c, thing):
    q = np.array(c["props"][thing]["track"], float); return q[:, :3], Rotation.from_quat(q[:, 3:]).as_matrix()


# the made-up hand of the tests has a thumb that does not come round to a pinch; on real bodies `toon_day.looked` asks for it
def test_every_grip_has_its_fingers_on_the_thing_and_not_in_it():
    for make, few in ((V.document_grip, 3), (V.plate_grip, 4), (V.pick_grip, 2)):
        told = make(M.BODY).told; assert told["touch"] >= few and ("Thumb" in told["who"] or make is not V.plate_grip) and told["poke"] < .8, (make.__name__, told)
    g = V.tongs_grip(M.BODY); s = G.skin(M.BODY, "Right")
    for angle in np.linspace(V.WIDE, V.SHUT, 7):  # the thumb stays on the arm it moves
        d = V.arm_far((s.posed(V.shaped(g, angle)) - g.at) @ g.turn, angle); assert -.0015 < d[s.of("Thumb")].min() < .003, (angle, d[s.of("Thumb")].min())


def test_a_flat_round_thing_is_told_from_its_rim():
    s = G.skin(M.BODY, "Right"); far = V.disc_leaf(s, .08, .006); p = np.tile([.079, .02, 0.0], (len(s.points), 1)); d = far(p); assert abs(d[s.of("Index")][0] + .001) < 1e-9 and d[s.of("Thumb")][0] > .01  # one millimetre inside the rim, however far above


def test_the_document_is_shown_upright_and_taken_back():
    c = made("parleShowId"); p, W = track(c, "document"); i = int(2.0 * 30); assert -W[i, 1, 2] > .75, W[i]  # its far end is up
    assert p[i, 2] > p[0, 2] + .10 and np.linalg.norm(p[0] - p[-1]) < .02 and np.linalg.norm(np.diff(p[45:80], axis=0), axis=1).max() < .003


def test_the_bit_comes_to_the_lips_and_stays_with_the_head():
    c = made("parleTaste"); assert max(v for _, v in c["met"].values()) < 2, c["met"]
    p, _ = track(c, "bit"); assert np.allclose(p[:40], p[0]) and p[-1, 1] > M.BODY.mouth[1] - .06


def test_the_plate_stays_level():
    c = made("parleOfferTaste"); _, W = track(c, "plate"); tilt = np.degrees(np.arccos(min(1, W[:, 1, 1].min()))); assert tilt < 8, tilt


def test_a_drink_is_set_down_upright_and_left():
    for name, size, saucer in (("parleServeBeer", V.BEER, 0), ("parleServeCoffee", V.COFFEE, .014)):
        c = made(name); p, W = track(c, "drink"); z = int(round(c["props"]["drink"]["held"][0][1] * 30)); assert c["missed"]["put"] < 1.5 and np.allclose(p[z:], p[-1]) and W[-1, 1, 1] > np.cos(np.radians(1.5)) and abs(p[-1, 1] - size[2] / 2 - saucer - .75) < .003, (name, c["missed"], c["leans"], p[-1])


def test_the_hand_that_leans_stays_while_the_weight_goes_over():
    c = made("parleLeanCounter"); side, a, z = c["laid"]; p = c["at"][side][0][int(a * 30):int(z * 30)]; hips = np.array(c["hips"])[:, 0]; assert np.ptp(p, axis=0).max() < .001 and np.ptp(hips) > .05, (np.ptp(p, axis=0), np.ptp(hips))


def test_an_arm_points_there_nearly_straight():
    for name, side, way in (("parlePointAhead", "Right", 0), ("parlePointRight", "Right", -1), ("parlePointLeft", "Left", 1)):
        c = made(name); i = int(1.55 * 30); d = c["places"][side + "Hand"][i] - c["places"][side + "Arm"][i]; assert np.linalg.norm(d) > .94 * M.BODY.reach and (d[0] * way > .75 * np.linalg.norm(d) if way else d[2] > .9 * np.linalg.norm(d)) and abs(d[1]) < .12 and c["aims"] < 25, (name, d, c["aims"])
        hold = c["places"][side + "Hand"][41:84] - c["places"][side + "Arm"][41:84]; assert np.linalg.norm(hold, axis=1).min() > .91 * M.BODY.reach, name  # the second push does not fold the elbow


def test_feet_that_step_are_looked_at_while_they_stand():
    """`toon_sure` told every step of somebody who opens a fridge as feet that slide."""
    b = M.BODY; go = {"Left": [(0, (0, 0), 0.0), (.5, (0, 0), 0.0), (1.0, (0, -.25), 0.0), (2.5, (0, -.25), 0.0)], "Right": [(0, (0, 0), 0.0), (1.0, (0, 0), 0.0), (1.5, (0, -.25), 0.0), (2.5, (0, -.25), 0.0)]}
    c = toon_moves.solve(b, 2.5, {}, hips=[(0, (0, 0, 0)), (.5, (0, 0, 0)), (1.5, (0, 0, -.25)), (2.5, (0, 0, -.25))], feet=go); still = toon_moves.solve(b, 1.0, {}); told = lambda c: Q.footed(b, C.walk(b, *C.laid_out(b, c)[1:])[0], c)
    assert Q.stands(c, "Left", 76) == [(0, 15), (30, 75)] and "feet" not in still and Q.stands(still, "Left", 31) == [(0, 30)]
    assert told(c)["feet"] < 1 and told(c)["aloft"] == 0, told(c)
    assert told({k: v for k, v in c.items() if k != "feet"})["feet"] > 200, "one that does not say so has slid"
    late = {**c, "feet": {**go, "Left": [(0, (0, 0), 0.0), (.8, (0, 0), 0.0), *go["Left"][2:]]}}; assert told(late)["feet"] > 20, "and one that goes while it is said to stand"
    both = toon_moves.solve(b, 2.5, {}, feet={s: go["Left"] for s in go}); assert told(both)["aloft"] > .4 and any("no foot" in w for w in Q.wrong({"hands": {}, "wrist": {}, "met": {}, **told(both)}))


def test_all_that_is_made_is_there_and_says_what_it_carries():
    there = D.all_moves(); assert {"parleWave", "parleKnock", "parleEat", "parleWalk", "parleServeBeer", "parlePointLeft"} <= set(there)
    assert {"speed", "loop", "went", "turned", "props"} <= set(D.carries("parleWalk")) and {"face", "feet", "props", "grips"} - set(D.carries("parleEat")) == {"grips"}


if __name__ == "__main__":
    run_all(globals(), "the movements of a day")
