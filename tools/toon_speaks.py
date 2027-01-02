"""
What the arms of somebody do while they speak, for a game that frames them from the head to the waist: «yes, of course, I see».

    python tools/toon_speaks.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Nobody does it as the next one: which hand leads, how the palm turns, how large and how soon it is and where the trunk goes belong to the person (`manner`).

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_alive as alive  # noqa: E402
from toon_moves import SIDES, unit  # noqa: E402
from toon_talk import EASY, GIVES, HANGS, RESTS, SOFT, Arm, act, asker, bends, elbow, feel, hung  # noqa: E402

LOW = (.45, -.80, -.40)  # where an elbow is that nobody lifts
EYES = np.array([0, .08, .09])  # from the root of the head
OTHER = {"Right": "Left", "Left": "Right"}


def hand(b, out, under, ahead, fingers, palm, pole=LOW, side="Right", miss=(0, 0)):
    """The arm with the wrist so far outward of the middle of the body and so far under the eyes (m: it is there that it is seen), so far ahead of the shoulder (share of the arm), the fingers and the palm that way ([outwards, up, ahead]): in the words of a key of `toon_talk.Arm`.
    `miss`: how much too far outward and under the wrist came, tried before: clothes hold the elbow off a broad body, so the upper arm stays as it is and the forearm aims anew."""
    k = SIDES[side]; m = np.array([k, 1, 1]); S = b.at(side + "Arm"); p = np.array([k * out, (b.at("Head") + EYES)[1] - under, S[2] + ahead * b.reach]); e = elbow(b, side, S, p, np.array(pole) * m); f = unit(p + [-k * miss[0], miss[1], 0] - e); d = unit(np.array(fingers) * m); q = np.array(palm) * m; q = unit(q - (q @ d) * d)
    return (unit(e - S) * m).tolist(), (f * m).tolist(), (q * m).tolist(), tuple(bends(np.stack([d, q, np.cross(d, q)], -1), f, k))


def turned(a, z, x):
    """The way a share `x` of the turn from the way `a` to the way `z`."""
    a, z = unit(a), unit(z); angle = np.arccos(np.clip(a @ z, -1, 1)); return (np.sin((1 - x) * angle) * a + np.sin(x * angle) * z) / max(1e-9, np.sin(angle))


def rising(b, top, near, far, palm, bent, across=0.0, side="Right"):
    """The arm on its way from hanging to the key `top`: the upper arm has done the share `near` of its turn and the forearm the share `far` of its own, and leans so far outward: who leads is told, and no elbow goes astray on the way."""
    u, f, *_ = hung(b)[side]; return turned(u, top[0], near).tolist(), unit(turned(f, top[1], far) + [across, 0, 0]).tolist(), palm, bent


# How one hand says it: where the wrist is as the palm has turned and where it is ready (outward, under the eyes, ahead), the ways of fingers and palm, how much of it the other arm does, and how long the way up takes beside the others. What is seen of a hand from the front is its turning and its thumb: a palm flat to the sky is a line there, so it never lies quite flat.
KINDS = {"gives": dict(top=(.138, .275, .56, (-.02, .22, .97), (-.42, .88, -.20)), ready=(.140, .310, .57, (.06, .14, .99), (-.26, .95, -.13)), other=1.0, long=1.0),
         "shows": dict(top=(.138, .270, .52, (.00, .46, .89), (-.88, .38, -.20)), ready=(.142, .300, .54, (.10, .36, .93), (-.66, .71, -.25)), other=.75, long=1.03),
         "heart": dict(top=(.143, .280, .54, (.06, .28, .96), (-.36, .90, -.24)), ready=(.143, .310, .55, (.10, .20, .97), (-.32, .93, -.16)), other=.90, long=1.05, by=(.085, .290, .44, (-.76, .40, .51), (-.28, .28, -.92))),
         "small": dict(top=(.135, .300, .54, (-.04, .20, .98), (-.64, .75, -.18)), ready=(.138, .325, .54, (.02, .14, .99), (-.50, .85, -.14)), other=.55, long=.97)}


def manner(b, seed):
    """How this person does it, the same every time (and another way with another `b.take`): one in five leads with the left hand."""
    r = alive.someone(b, seed, ("manner", len(b.points), round(1000 * b.belly()))); return dict(lead="Left" if r.random() < .20 else "Right", kind=str(r.choice(list(KINDS))), large=r.uniform(-.012, .012), pace=r.uniform(.93, 1.08), late=r.uniform(.11, .19), lean=r.uniform(-.018, .018), turn=r.uniform(.05, .11), again=r.uniform(.60, 1.0))


def acknowledge(b, miss=(0, 0), tries=2, **other_way):
    """Yes, of course, I see: one hand comes up before the chest, opens and turns its palm half up with a small stroke, stays there and does a smaller one; the other arm comes along lower and later. As people do who talk, the hands stay up once they are there, and the trunk keeps calm."""
    w = {**manner(b, 241), **other_way}; s, z = w["lead"], OTHER[w["lead"]]; k = -SIDES[s]; way = KINDS[w["kind"]]; who = asker(b); T = min(.80, way["long"] * w["pace"] * (.46 + .62 * b.reach)); end = round(T + 1.56 + .08 * w["again"], 3); big = w["large"]; tall = (b.at("Head") + EYES)[1] - b.high - .21; share, late, q = way["other"], w["late"], w["again"]
    at = lambda out, under, ahead, fingers, palm: hand(b, out, under - big + tall, ahead, fingers, palm, side=s, miss=miss); ready = lambda out=0.0, down=0.0, lift=0.0, turn=0.0: at(way["ready"][0] + out, way["ready"][1] + down, way["ready"][2], np.add(way["ready"][3], [0, lift, 0]), np.add(way["ready"][4], [turn, 0, 0]))
    near = lambda out, under, ahead, *hand_: at(out, under, max(ahead, (b.front((b.at("Head") + EYES)[1] - under) + .06 - b.at(s + "Arm")[2]) / b.reach), *hand_)  # before the clothes, however far they reach
    top = at(*way["top"]); by = (.80 * T, *near(*way["by"])) if "by" in way else (.78 * T, *rising(b, top, .98, .90, [-.78, .42, -.40], (.14, .02), side=s))
    lead = [(0, HANGS), (.25 * T, *rising(b, top, .34, .18, [-.95, -.15, .0], (.10, .04), side=s)), (.53 * T, *rising(b, top, .77, .58, [-.88, .15, -.35], (.24, .03), side=s)), by, (T, *top),
            (T + .24, *ready(.014, .042, -.10, .12)), (T + .50, *ready(.018 * q, -.042 * q, .04 * q, -.22 * q)), (T + .74, *ready(.014 * q, .040 * q, -.08, .12)), (T + .90, *ready(.004, .016, .0, .0)), (T + 1.08, *rising(b, top, .66, .74, [-.80, .48, .10], (.08, .02), .26, side=s)), (T + 1.27, *rising(b, top, .26, .36, [-.88, -.10, .20], (.12, .04), .42, side=s)), (end - .14, HANGS), (end, HANGS)]
    low = hand(b, .175, .390 + .10 * (1 - share), .46, [-.08, -.04, .98], [-.66, .72, .05], side=z); less = lambda x: x * (.30 + .70 * share); sway = lambda close, far, turn=0.0, across=0.0: rising(b, low, less(close), less(far), [-.82 + .16 * share + turn, .10 + .58 * share, .10], (.12 - .14 * share - .5 * turn, .02), across, side=z)
    other = [(0, HANGS), (late, HANGS), (.60 * T + late, *rising(b, low, less(.72), less(.56), [-.90, .0, .10], (.20, .03), side=z)), (T + late, *sway(1, 1)), (T + late + .22, *sway(.95, .86, .12)), (T + late + .48, *sway(1, 1.03, -.12)), (T + late + .72, *sway(.95, .90, .04)), (T + late + .94, *sway(.50, .55, .0, .20)), (end - .12, HANGS), (end, HANGS)]
    both = lambda keys: [(x, k * v) for x, v in keys]; c = act(b, end, {s: Arm(lead, [(0, "loose"), (.28 * T, SOFT), (.70 * T, RESTS), (T + .06, GIVES), (T + .28, EASY), (T + .48, RESTS), (T + .72, GIVES), (T + .92, EASY), (T + 1.10, SOFT), (T + 1.38, "loose"), (end, "loose")]), z: Arm(other, [(0, "loose"), (.62 * T, SOFT), (T + late + .04, EASY), (T + late + .50, RESTS), (T + late + .76, EASY), (T + 1.38, "loose"), (end, "loose")])},
            [(0, (0, 0, 0)), (.38 * T, (0, -.05, 0)), (T + .08, (.02 * k, .15, .03 * k)), (T + .34, (.02 * k, .02, .03 * k)), (T + .72, (.02 * k, .02 + .07 * q, .02 * k)), (T + 1.10, (0, .01, .01 * k)), (end, (0, 0, 0))],
            bend=[(0, 0), (.32 * T, -.025), (T + .08, .055), (T + .40, .040), (T + .74, .040 + .012 * q), (T + 1.30, 0), (end, 0)], twist=both([(0, 0), (.32 * T, -.02), (T + .04, w["turn"]), (T + .80, .7 * w["turn"]), (T + 1.35, 0), (end, 0)]), tilt=both([(0, 0), (.32 * T, -.005), (T + .06, w["lean"]), (T + .80, .6 * w["lean"]), (T + 1.35, 0), (end, 0)]), weight=both([(0, 0), (.06, 0), (T + .10, .9), (T + .80, .7), (end - .08, 0), (end, 0)]), aside=.030, tip=.014,
            lifted={s: [(0, 0), (.06, 0), (.60 * T, .065), (T + .10, .0), (T + .46, .025 * q), (T + .76, .0), (end, 0)], z: [(0, 0), (.10, 0), (.60 * T + .5 * late, .060), (T + late + .06, .0), (T + late + .44, .02), (T + late + .7, 0), (end, 0)]}, seed=241)
    t = np.array(c["times"]); stay = (t > T + .15) & (t < T + .85); p = (c["places"][s + "Hand"] - c["places"]["Head"] - EYES)[stay].mean(0) * [-k, -1, 1] - [way["ready"][0], way["ready"][1] + .006 - big + tall, 0]
    if tries and np.hypot(*p[:2]) > .015:
        return acknowledge(b, (miss[0] + p[0], miss[1] + p[1]), tries - 1, **other_way)
    c["manner"] = w; return feel(c, mouthSmile=[(0, 0), (.15, .05), (T + .06, .6), (T + .86, .5), (end, 0)], browInnerUp=[(0, 0), (.1, .05), (.62 * T, .6), (T + .26, .3), (T + 1.0, .05), (end, 0)], browOuterUp=[(0, 0), (.1, 0), (.62 * T, .7), (T + .26, .3), (T + 1.0, 0), (end, 0)])


SPEAKS = {"parleAcknowledge": acknowledge}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], SPEAKS)
