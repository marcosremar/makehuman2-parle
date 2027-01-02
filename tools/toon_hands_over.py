"""
What a hand gives, asks for and shows with nothing in it: for a game where the thing itself lies on a counter, or where there is none.

    python tools/toon_hands_over.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Who is looked at from the front, a step and a half away, hardly seems to move an arm that goes to the other one: what tells of giving is the palm that turns up and comes open, how high the hand is, and the elbow. So the hand
comes up to the lower chest half closed, goes from there to the other and opens as it arrives. Made by `toon_talk.act`, so that the near joint leads and the fingers come last, and checked by `tools/toon_day.py`.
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


def fanned(shape, much):
    """A shape of the hand with its fingers so far apart (radians, the index towards the thumb, the little one away from it): seen from their ends they are told apart."""
    v = flat(shape).copy(); v[22:26] += much * np.array([1.0, .2, -.6, -1.4]); return v


def give(b):
    """«Aqui está», «pode aproximar»."""
    end = 3.3; who = asker(b); at = lambda *x, **k: reached(b, "Right", *x, **k); gathered, offered, eased = fanned(GATHERED, .0), fanned(GIVES, .13), fanned(EASY, .08)
    right = [(0, HANGS), (.03, HANGS), (.27, *at(.13, .66, .14, [-.10, -.35, .93], [-.97, .05, -.20])), (.52, *at(.06, .34, .16, [-.34, .68, .65], [-.60, .30, -.74])), (.69, *at(.05, .25, .28, [-.34, .34, .88], [-.22, .88, -.40])), (.88, *at(.08, .215, .43, [-.30, -.10, .95], [.10, .93, .36])), (1.10, *at(.08, .29, .40, [-.33, -.03, .94], [.05, .96, .26])),
             (1.45, *at(.18, .195, .45, [-.18, -.22, .96], [.14, .90, .42])), (1.80, *at(.15, .295, .35, [-.30, .02, .95], [-.02, .98, .18])), (2.08, *at(.21, .44, .14, [-.30, .20, .93], [-.72, .66, .0])), (2.40, *at(.27, .88, -.06, [.0, -.74, .67], [-.95, -.10, .05])), (2.76, HANGS), (end, HANGS)]
    c = act(b, end, {"Right": Arm(right, [(0, "loose"), (.16, "loose"), (.48, gathered), (.64, gathered), (.88, offered), (1.12, eased), (1.46, offered), (1.80, eased), (2.12, SOFT), (2.7, "loose"), (end, "loose")]),
                     "Left": living(b, "Left", end, [(.12, 0, 0), (.72, .10, .60), (1.15, .03, .48), (1.52, .13, .72), (1.95, .03, .34), (2.5, 0, 0)])},
            [(0, (0, 0, 0)), (.22, ("at", who, 0)), (.90, (.02, .09, .05)), (1.16, ("at", who, .07)), (1.48, (.02, .07, .08)), (1.95, ("at", who, .03)), (2.7, (0, .01, 0)), (end, (0, 0, 0))],
            weight=[(0, 0), (.20, -.08), (.90, .55), (1.5, .70), (2.1, .35), (2.8, 0), (end, 0)], bend=[(0, 0), (.24, -.03), (.90, .11), (1.14, .075), (1.48, .10), (2.0, .03), (2.7, 0), (end, 0)], twist=[(0, 0), (.24, -.05), (.90, .14), (1.5, .09), (2.1, .0), (2.8, 0), (end, 0)], seed=301)
    return feel(c, mouthSmile=[(0, 0), (.3, .1), (.9, .55), (2.0, .5), (2.8, 0), (end, 0)], browInnerUp=[(0, 0), (.2, .05), (.7, .5), (1.6, .35), (2.5, 0), (end, 0)], browOuterUp=[(0, 0), (.2, 0), (.7, .45), (1.6, .25), (2.5, 0), (end, 0)])


HANDS_OVER = {"parleGive": give}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], HANDS_OVER)
