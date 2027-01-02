"""
What a hand gives, asks for and shows with nothing in it: for a game where the thing itself lies on a counter, or where there is none.

    python tools/toon_hands_over.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Who is looked at from the front, a step and a half away, hardly seems to move an arm that goes to the other one: what tells of giving is the back of a hand that comes up half closed, rolls over and comes open, how high that is, and the elbow that
leaves the side first. And a game keeps free hands off what stands on the counter, by pushing them up: a hand sent a whole arm's length ahead ends before the face. So it opens over its own side of the counter, before the lower chest, with the
fingers a little inwards (straight at the one who looks, an open hand is a fist). Made by `toon_talk.act`, so that the near joint leads and the fingers come last, and checked by `tools/toon_day.py`.
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from toon_grip import flat  # noqa: E402
from toon_moves import SIDES, unit  # noqa: E402
from toon_talk import EASY, GIVES, HANGS, SOFT, Arm, act, asker, bends, elbow, feel, living  # noqa: E402


GATHERED = ((.38, .50, .26), (.46, .56, .30), (.52, .60, .32), (.50, .66, .36), (.50, .78, .36), (.14, .22), .6)  # a hand that comes with something in it, before it opens


def reached(b, side, out, low, ahead, points, palm, off=.060, pole=(.34, -.84, -.42)):
    """An arm with the wrist so far out from its own shoulder, below it and ahead of it (shares of the arm), but no nearer to what is worn than `off` (metres); where its fingers point and its palm faces ([outwards, up, ahead]), the elbow towards `pole`: in the words of a key of `toon_talk.Arm`."""
    k = SIDES[side]; m = np.array([k, 1, 1]); S = b.at(side + "Arm"); p = S + b.reach * np.array([k * out, -low, ahead]); z = np.arange(p[2], .8, .005); free = -b.inside(np.stack([np.full(len(z), p[0]), np.full(len(z), p[1]), z], 1)) > off; p[2] = z[free.argmax()]
    d = p - S; p = S + d * min(1, .94 * b.reach / np.linalg.norm(d)); e = elbow(b, side, S, p, np.array(pole) * m); f = unit(p - e); d = unit(np.array(points, float) * m); q = np.array(palm, float) * m; q = unit(q - (q @ d) * d)
    return (unit(e - S) * m).tolist(), (f * m).tolist(), (q * m).tolist(), bends(np.stack([d, q, np.cross(d, q)], -1), f, k).tolist()


def broad(b):
    """How far the belly stands out beyond the shoulder at the height of the elbow, 0 to 1 (from 3.5 to 6.5 cm): it holds the arm off the side, and the hand would be beside the picture and not in it."""
    y = b.at("RightArm")[1] - .55 * b.reach; return float(np.clip((b.side(y - .05, y + .05) - abs(b.at("RightArm")[0]) - .035) / .03, 0, 1))


def fanned(shape, much):
    """A shape of the hand with its fingers so far apart (radians, the index towards the thumb, the little one away from it): seen from their ends they are told apart."""
    v = flat(shape).copy(); v[22:26] += much * np.array([1.0, .2, -.6, -1.4]); return v


def give(b):
    """«Aqui está», «pode aproximar»."""
    end = 3.3; who = asker(b); wide = broad(b); co, si = np.cos(.38 * wide), np.sin(.38 * wide); turn = lambda v: [v[0] * co - v[2] * si, v[1], v[0] * si + v[2] * co]  # round a belly the hand points further inwards
    at = lambda out, low, ahead, points, palm: reached(b, "Right", out - .04 * wide, low + .05 * wide, ahead, turn(points), turn(palm)); gathered, offered, eased = fanned(GATHERED, .0), fanned(GIVES, .13), fanned(EASY, .08)
    right = [(0, HANGS), (.03, HANGS), (.27, *at(.13, .66, .14, [-.10, -.35, .93], [-.97, .05, -.20])), (.50, *at(.055, .37, .15, [-.32, .62, .72], [-.61, .29, -.74])), (.70, *at(.05, .315, .28, [-.32, .30, .90], [-.22, .88, -.40])), (.92, *at(.08, .315, .44, [-.28, -.08, .95], [.10, .93, .36])), (1.14, *at(.05, .355, .34, [-.31, -.02, .95], [.03, .97, .24])),
             (1.50, *at(.135, .28, .48, [-.15, -.20, .97], [.17, .88, .46])), (1.82, *at(.105, .36, .33, [-.28, .02, .96], [-.02, .98, .18])), (2.10, *at(.19, .46, .14, [-.30, .20, .93], [-.72, .66, .0])), (2.42, *at(.27, .88, -.06, [.0, -.74, .67], [-.95, -.10, .05])), (2.78, HANGS), (end, HANGS)]
    c = act(b, end, {"Right": Arm(right, [(0, "loose"), (.06, "loose"), (.34, gathered), (.58, gathered), (.88, offered), (1.14, eased), (1.48, offered), (1.82, eased), (2.12, SOFT), (2.7, "loose"), (end, "loose")]),
                     "Left": living(b, "Left", end, [(.12, 0, 0), (.72, .10, .60), (1.15, .03, .48), (1.56, .13, .72), (1.98, .03, .34), (2.5, 0, 0)])},
            [(0, (0, 0, 0)), (.22, ("at", who, 0)), (.92, (.02, .09, .05)), (1.18, ("at", who, .07)), (1.52, (.02, .07, .08)), (1.98, ("at", who, .03)), (2.7, (0, .01, 0)), (end, (0, 0, 0))],
            weight=[(0, 0), (.20, -.08), (.92, .38), (1.52, .50), (2.1, .22), (2.8, 0), (end, 0)], bend=[(0, 0), (.24, -.015), (.94, .031), (1.18, .016), (1.54, .032), (2.0, .008), (2.7, 0), (end, 0)], twist=[(0, 0), (.24, -.04), (.92, .12), (1.5, .09), (2.1, .0), (2.8, 0), (end, 0)], seed=301)
    return feel(c, mouthSmile=[(0, 0), (.3, .1), (.9, .55), (2.0, .5), (2.8, 0), (end, 0)], browInnerUp=[(0, 0), (.2, .05), (.7, .5), (1.6, .35), (2.5, 0), (end, 0)], browOuterUp=[(0, 0), (.2, 0), (.7, .45), (1.6, .25), (2.5, 0), (end, 0)])


HANDS_OVER = {"parleGive": give}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], HANDS_OVER)
