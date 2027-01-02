"""
What one person does in the street with nothing in the hand: points the way, to the left, to the right, straight ahead.

    python tools/toon_street.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Checked by `tools/toon_day.py`.
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from toon_day import weighed  # noqa: E402
from toon_moves import FPS, SIDES, UP, frame, unit  # noqa: E402
from toon_shop import CARRY, Piece, chosen, done, grown, hand_at, hanging  # noqa: E402
from toon_till import BACK  # noqa: E402

POINT = ((.0, .06, .04), (1.05, 1.35, .70), (1.15, 1.40, .75), (1.20, 1.40, .75), (.2, .7, .75), (.35, .4), .6)  # the index straight


def point(b, side, way, shape=POINT, turns=(1.95, 2.4), longs=(.985, .970), chest=(.45, .22), over=.9, tips=.12):
    """Looks where it is, points there with an arm nearly straight, shows it once more with a small push of the hand, looks back at who asked (`turns`: from when to when), lets the arm down. `shape`: of the hand that points; `longs`: how straight the arm may be; `chest`: how far it turns to that side, and how far back for the shoulder to come forward; `over`: how much of the weight goes over; `tips`: how far the hand goes down in the push."""
    m = SIDES[side]; way = unit(way); level = unit(way * [1, 0, 1]); T = {"go": .50, "touch": 1.35, "beat": 1.95, "off": 2.85, "back": 3.85, "end": 4.4}; end = T["end"]; hang, H = hanging(b, side); far = b.at("Head") + way * 4 + [0, -.1, 0]; asker = np.array([.05 * m, b.high + .13, 1.2]); aside = float(np.clip(m * way[0], 0, 1)); ease = np.linspace(0, 1, 17) ** 2 * (3 - 2 * np.linspace(0, 1, 17)); mid = int((T["touch"] + .15) * FPS)

    def one(roll, long, how, quick=False):
        elbow, arc = how; down = unit([-m * np.sin(roll), -np.cos(roll), 0]); F = frame(way + [0, .10, 0], down); G = frame(way + [0, -tips, 0], down); aim = [b.at(side + "Arm") + way * b.reach * long]

        def make(low, off):
            q = aim[0] + off["point"]; near = q - way * .015 + [0, -.008, 0]; swing = .5 * b.reach
            pieces = [Piece(T["go"], T["touch"], hang, q, H, F, level * swing * .8 + [0, .03, .02 + arc[2] * .3], [0, swing * .9, 0] + way * .03, curve=CARRY, when=(.10, .92)), Piece(T["touch"] + .27, T["beat"] - .05, q, near, F, G, curve=ease), Piece(T["beat"] - .05, T["beat"] + .25, near, q, G, F, curve=ease), Piece(T["off"], T["back"], q, hang, F, H, [0, -swing, 0], -level * swing * .7, curve=CARRY, when=(.05, .95))]
            c = weighed([(0, 0), (.4, 0), (1.3, over * m * (aside > .3)), (2.8, over * m * (aside > .3)), (3.8, 0), (end, 0)], lambda: done(b, end, {side: (pieces, [(0, "loose"), (T["go"] + .25, "loose"), (T["touch"] - .15, shape), (T["off"] + .10, shape), (T["off"] + .50, "loose"), (end, "loose")])},
                             [(0, ("at", asker)), (.2, ("at", asker)), (.72, ("at", far)), (turns[0], ("at", far)), (turns[1], ("at", asker)), (max(3.6, turns[1] + .1), ("at", asker)), (end, ("at", asker))], low, elbow=elbow, twist=chest[0] * aside, hips=.0, turn=chest[1]), aside=.018, tilt=.0)
            c["at"] = {side: hand_at(b, c, side)}; return c
        for _ in range(3):  # the shoulder goes along: the arm is as straight as told from where it then is
            c = grown(make, [("point", mid / FPS, side, np.zeros(3), aim[0])], most=.0, quick=quick); new = c["places"][side + "Arm"][mid] + way * b.reach * long; gone = float(np.linalg.norm(new - aim[0])); aim[0] = new
            if gone < .002:
                break
        c["props"] = {}; c["marks"] = T; f = c["at"][side][1][mid:int(T["off"] * FPS), :, 0]; c["met"] = {}; c["missed"] = {"point": 0.0}; c["aims"] = round(float(np.degrees(np.arccos(np.clip(f @ way, -1, 1)).max())), 1); return c
    return chosen([(r, s) for r in (.2, .6, 1.0) for s in longs], one, (side,), T["go"], T["off"])


def point_ahead(b):
    return point(b, "Right", [-.22, .05, 1.0])


def point_right(b):
    return point(b, "Right", [-1.0, .06, .45])


def point_left(b):
    return point(b, "Left", [1.0, .06, .45])


STREET = {"parlePointAhead": point_ahead, "parlePointRight": point_right, "parlePointLeft": point_left}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], STREET)
