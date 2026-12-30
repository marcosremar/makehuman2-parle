"""
What is done at the till, one hand after the other: things go over the scanner, onto the scale, into the bag. The hands, the timing and the choice of the way are those of `toon_shop`.

    python tools/toon_till.py OUT.json BODY.glb [NAME ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_things as things  # noqa: E402
from toon_moves import SHAPES, UP, about, frame, gripped, lies, till  # noqa: E402
from toon_shop import CAN, CARRY, GRIPS, REACH, TOP, Piece, bottle, can, chosen, done, going, grown, hand_at, hanging, low_on, lying, opened, standing_off, table  # noqa: E402,F401

POT = (.036, .043, .105)
BACK = [1 - x for x in REACH[::-1]]
COME = ((.16, .06, .60), (.16, .06, .60), (.24, .06, .60), (.24, .06, .60))  # as in `toon_shop`, one for each of its arcs: with the higher ones from farther back, for long arms, whose fingers would go through what stands at the side; a short arm would come to lie behind the body


def moved(b, size, high, start, over, spot, T, look, props, thing, name, yaw_by=(0, .1), ways=GRIPS):
    """A thing is taken where it stands (`start`), goes over the places `over` [(second, place)] and is put down at `spot`. `T`: go, touch, lift, down, off, back, end."""
    start, spot = np.asarray(start, float), np.asarray(spot, float); hang, H = hanging(b); end = T["end"]

    def one(slant, yaw, how, quick=False):
        elbow, arc = how; near_ = COME[shop.ARCS.index(arc)]; g = low_on(b, size, slant, high); wide, come = opened(b, "Right", g, size)

        def make(low, off):
            stops = [(T["lift"], start, yaw + yaw_by[0], off["take"])] + [(t, np.asarray(p, float), yaw + sum(yaw_by) / 2, (off["take"] + off["put"]) / 2) for t, p in over] + [(T["down"], spot, yaw + yaw_by[1], off["put"])]; at = [(t, *lying(g, p, y, o)) for t, p, y, o in stops]
            p, F = at[0][1:]; q, G = at[-1][1:]; wrist, last = p - F @ g.at, q - G @ g.at; pieces = [Piece(T["go"], T["touch"], hang, wrist, H, F, [-arc[0], arc[1], arc[2]], F @ come * near_[0] + [0, -near_[1], 0], when=(.05, near_[2]))]; go = []
            for i, (t, p, _) in enumerate(at):  # it leaves upward, goes through the middle without stopping, and comes down from above
                a, z = at[max(0, i - 1)], at[min(len(at) - 1, i + 1)]; go.append((z[1] - a[1]) / max(1e-6, z[0] - a[0]) * (0 < i < len(at) - 1))
            if len(at) == 2:
                pieces.append(Piece(at[0][0], at[1][0], at[0][1], q, F, G, [0, .16, 0], [0, -.16, 0], g.at, CARRY))
            else:
                pieces.append(Through(at, go, g.at))
            pieces.append(Piece(T["off"], T["back"], last, hang, G, H, -G @ come * .22 + [0, .07, 0], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.40, 1)))
            c = done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .1, "loose"), (T["go"] + .60, wide), (T["touch"] - .01, wide), (T["touch"] + .13, g.shape), (T["down"] + .08, g.shape), (T["off"] + .02, wide), (T["off"] + .30, wide), (T["off"] + .80, "loose"), (end, "loose")])}, look, low, elbow=elbow, twist=.45, hips=.10)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        a, z = T["touch"] + .1, T["down"] + .08; c = grown(make, [("take", a, "Right", g.at, start), ("put", z, "Right", g.at, spot)], quick=quick); p, W = going(b, c, "Right", g, a, z)
        c["props"] = {name: {"pieces": thing, "track": things.rows(p, W), "held": [[a, z, "right"]]}, **props}; c["far"] = grip.cone(*size); c["grips"] = [("Right", name, g, a, z)]; c["marks"] = T; return c
    return chosen(ways, one, ("Right",), T["touch"], T["off"])


class Through:
    """A held thing goes through several places in one flow: `at` [(second, place, turn)], `go`: how fast it is there."""

    def __init__(self, at, go, spot):
        from scipy.interpolate import CubicHermiteSpline
        from scipy.spatial.transform import Rotation, Slerp
        self.a, self.z = at[0][0], at[-1][0]; t = [x[0] for x in at]; self.p = CubicHermiteSpline(t, [x[1] for x in at], go); self.r = Slerp(t, Rotation.from_matrix([x[2] for x in at])); self.spot = np.asarray(spot, float)

    def at(self, t):
        t = np.clip(t, self.a, self.z); F = self.r(t).as_matrix(); return self.p(t) - F @ self.spot, F


def moving(pieces, by):
    return [{**p, "points": (np.array(p["points"]) + by).round(5).tolist()} for p in pieces]


def counter(b, *more):
    near = b.front(TOP) + standing_off(b); t = table(TOP, near)
    for pieces, at in more:
        t["pieces"] += moving(pieces, np.asarray(at, float) - [0, TOP, near])
    return t, near, min(1.0, b.reach / .46)


def scan(b):
    """Takes the can from the right, draws it low over the glass in the counter and sets it down on the left."""
    _, near, k = counter(b); z = near + .15 * k; h = CAN[2] / 2; a, m, e = np.array([-.27 * k, TOP + h + .001, z]), np.array([-.08, TOP + h + .045, z + .005]), np.array([.10, TOP + h + .001, z])
    glass = [things.box((.15, .004, .15), (0, .0, 0), "#1c2226"), things.box((.17, .002, .17), (0, .0, 0), "#b9bfc3")]; stand = [things.box((.15, .13, .012), (0, .065, 0), "#2b3338"), things.box((.11, .09, .002), (0, .067, -.007), "#7d1f1f")]
    props = {"table": counter(b, (glass, [-.08, TOP, z]), (stand, [-.08, TOP, z + .20]))[0]}; T = {"go": .35, "touch": 1.30, "lift": 1.48, "down": 2.75, "off": 2.95, "back": 3.90, "end": 4.4}
    return moved(b, CAN, .012, a, [(2.05, m)], e, T, [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, ("at", a)), (1.45, ("at", a)), (1.85, ("at", m)), (2.2, ("at", m)), (2.6, ("at", e)), (3.0, ("at", e)), (3.5, (0, .05, 0)), (4.4, (0, 0, 0))], props, can(size=CAN), "can", (-.1, .35))


def scale():
    """Kitchen of a shop: a flat box, a plate on it, a face with numbers that leans back."""
    return [things.box((.26, .050, .24), (0, .025, 0), "#e6e8ea"), things.box((.24, .012, .22), (0, .058, 0), "#aeb4b8"), things.box((.20, .11, .02), (0, .115, .135), "#2b3338"), things.box((.15, .045, .002), (0, .130, .124), "#8fe0a0")]


def weigh(b):
    """Takes a pot of fruit from the counter, sets it on the plate of the scale, takes the hand away and reads what it weighs."""
    _, near, k = counter(b); z = near + .15 * k; h = POT[2] / 2; plate = TOP + .064; a, e = np.array([-.27 * k, TOP + h + .001, z]), np.array([-.02, plate + h + .001, z + .02])
    pot = [things.lathe([(1e-5, -h), (POT[0], -h), (POT[1], h), (1e-5, h)], "#dfe9ec")] + [things.ball(.017, (.020 * np.cos(x), h + .004, .020 * np.sin(x)), "#c62f2f") for x in np.arange(5) * 2 * np.pi / 5]
    props = {"table": counter(b, (scale(), [-.02, TOP, z + .03]))[0]}; face = np.array([-.02, TOP + .13, z + .15]); T = {"go": .35, "touch": 1.30, "lift": 1.48, "down": 2.35, "off": 2.60, "back": 3.55, "end": 4.6}
    return moved(b, POT, .010, a, [], e, T, [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, ("at", a)), (1.45, ("at", a)), (1.85, ("at", e)), (2.7, ("at", e)), (3.0, ("at", face)), (3.9, ("at", face)), (4.35, (0, .02, 0)), (4.6, (0, 0, 0))], props, pot, "pot", (-.1, .15))


def bag(wide=.27, deep=.19, high=.17):
    """A paper bag that is nearly full, its mouth open: four thin walls, what is in it, and bread that looks out at the back."""
    w = "#b98d5b"; full = high - .045
    return [things.box((wide, high, .003), (0, high / 2, k * deep / 2), w) for k in (-1, 1)] + [things.box((.003, high, deep), (k * wide / 2, high / 2, 0), w) for k in (-1, 1)] + [things.box((wide - .01, full, deep - .01), (0, full / 2, 0), "#7c5c39")]


BAG_TURN = (-.1, .5)  # how the hand turns from where it takes the can to where it leaves it


def put_in_bag(b):
    """Takes the can from the counter and lets it down into the open bag, among what is already in it."""
    _, near, k = counter(b); z = near + .15 * k; h = CAN[2] / 2; size = (.27, .19, round(min(.17, .57 * (b.high - TOP)), 3)); at = np.array([.02, TOP, z + .055]); full = TOP + size[2] - .045; a, e = np.array([-.27 * k, TOP + h + .001, z]), np.array([.0, full + h + .0015, z + .025]); rim = TOP + size[2] + h; first, up = np.array([(a[0] - .12) / 2 - .03, rim + .012, z + .01]), np.array([e[0] - .02, rim + .045, e[2]])
    props = {"table": counter(b, (bag(*size), at), (can("#2d6fa8"), at + [.085, size[2] - .045 + h, .045]))[0]}; T = {"go": .35, "touch": 1.30, "lift": 1.48, "down": 2.75, "off": 2.95, "back": 3.95, "end": 4.4}
    return moved(b, CAN, .032, a, [(1.93, first), (2.33, up)], e, T, [(0, (0, 0, 0)), (.12, (0, 0, 0)), (.45, ("at", a)), (1.45, ("at", a)), (1.95, ("at", e)), (3.0, ("at", e)), (3.5, (0, .05, 0)), (4.4, (0, 0, 0))], props, can(size=CAN), "can", BAG_TURN, [(s, y) for s in (.10, .30, .50) for y in (-.6, -.3, 0.0, .3, .6)])


def pay(b):
    """Has the card before the body, holds it close over the machine till it beeps, looks up at the seller, and draws it back."""
    _, near, k = counter(b); g = gripped(b, "card"); lean = .10; n = np.array([0, np.cos(lean), -np.sin(lean)]); c = np.array([-.10, TOP + .062, near + .17 * k]); over = c + n * .036 + [-.046, 0, .034]; held = b.before(-.13, .44, .13 + .12 * b.belly()); held[1] = max(held[1], TOP + .12); T = {"go": .45, "touch": 1.45, "off": 2.50, "back": 3.35, "end": 4.0}; end = T["end"]

    def one(yaw, dip, how, quick=False):
        elbow, arc = how; R, Q = about(UP, np.array([yaw, .7 * yaw])); F, G = Q @ lies([.10, 1, 0], [0, .12, 1]) @ g.turn.T, R @ lies([.18, 1, -.05], [0, -dip, 1]) @ g.turn.T

        def make(low, off):
            q = over + off["tap"]; c_ = done(b, end, {"Right": ([Piece(T["go"], T["touch"], held, q, F, G, [0, .05, .03], [0, -.05, .02], g.at), Piece(T["off"], T["back"], q, held, G, F, [0, .05, -.02], [0, -.03, -.05], g.at, CARRY)], [(0, g.shape), (end, g.shape)])},
                     [(0, (0, .10, 0)), (.2, (0, .05, 0)), (.55, ("at", c)), (1.75, ("at", c)), (2.05, (0, -.02, .02)), (2.75, (0, -.02, .02)), (3.3, (0, .08, 0)), (end, (0, .10, 0))], low, elbow=elbow, twist=.12, hips=.04)
            c_["at"] = {"Right": hand_at(b, c_, "Right")}; return c_
        c_ = grown(make, [("tap", (T["touch"] + T["off"]) / 2, "Right", g.at, over)], quick=quick); p, W = shop.with_hand(b, c_, "Right", g)
        c_["props"] = {"card": {"pieces": things.card(), "track": things.rows(p, W), "held": [[0, end, "right"]]}, "machine": till(c, 0.0, lean), "table": counter(b)[0]}; c_["far"] = grip.leaf(grip.skin(b, "Right"), grip.CARD, np.zeros(3), np.eye(3)); c_["grips"] = [("Right", "card", g, 0, end)]; c_["marks"] = T; c_["met"] = {"card over the machine": [2.0, c_["missed"]["tap"]]}; return c_
    return chosen([(y, d) for y in (.8, 1.05, 1.3, 1.55) for d in (.0, .2, .4)], one, ("Right",), T["go"], T["back"])


KEYS = ((0, 0), (2, 1), (1, 2), (2, 0))


def register(closed):
    """The till: a low box with a drawer in it (`closed`: where the front of the drawer is when it is shut, the counter below it nought), keys on a slope, a face that tells the sum. Gives (what stands, the drawer, the way out of the keys, where a key is)."""
    tilt = about([1, 0, 0], np.array([-.22]))[0]; pad = np.array([0, .155, closed + .125]); top = lambda i, j: pad + tilt @ np.array([(i - 1) * -.030, .0135, (j - 1) * .030])
    slope = lambda size, at, col: {**(q := things.box(size, at, col)), "points": (np.array(q["points"]) @ tilt.T + pad).round(5).tolist()}
    stands = [things.box((.40, .008, .34), (0, .096, closed + .175), "#3a4147"), things.box((.40, .008, .34), (0, .004, closed + .175), "#3a4147"), things.box((.008, .10, .34), (-.196, .05, closed + .175), "#3a4147"), things.box((.008, .10, .34), (.196, .05, closed + .175), "#3a4147"), things.box((.20, .035, .17), (0, .117, closed + .165), "#4a535a"),
              slope((.18, .014, .13), (0, -.004, 0), "#4a535a"), things.box((.20, .11, .018), (0, .235, closed + .255), "#2b3338"), things.box((.16, .05, .002), (0, .245, closed + .245), "#8fe0a0"), things.box((.02, .06, .018), (0, .165, closed + .255), "#2b3338")] + [slope((.022, .010, .022), ((i - 1) * -.030, .0085, (j - 1) * .030), "#e3e7ea" if (i, j) != (2, 0) else "#3c9d5a") for i in range(3) for j in range(3)]
    drawer = [things.box((.380, .076, .012), (0, 0, .006), "#59636b"), things.box((.370, .004, .26), (0, -.030, .14), "#2b3338")] + [things.box((.370, .004, .004), (0, .034, .01), "#8d979e")]
    return stands, drawer, tilt[:, 1], top


def key_in(b):
    """Types a sum on the till, sees the drawer come out, and pushes it shut with the ends of the fingers."""
    _, near, k = counter(b); front = near + .20 * k; out = .10 * k; at = np.array([-.10, TOP, 0]); stands, drawer, n, top = register(front); keys = [at + top(*q) for q in KEYS]; face = np.array([-.10, TOP + .24, front + .24]); push = np.array([-.21, TOP + .052, front - out]); shut = push + [0, 0, out]
    beat = .29; first = 1.20; hit = [first + beat * i for i in range(4)]; T = {"go": .30, "touch": first, "off": hit[-1] + .06, "meet": hit[-1] + 1.05, "shut": hit[-1] + 1.45, "back": hit[-1] + 2.35, "end": hit[-1] + 2.8}; end = T["end"]; hang, H = hanging(b); I, M = b.tip("Right", "point"), b.tip("Right", "push", "Middle"); s = grip.skin(b, "Right"); rows = s.of("Index")
    p = s.posed(grip.flat(SHAPES["point"]))[rows]; q = s.posed(grip.flat(SHAPES["push"]))[s.of("Middle")]

    def one(yaw, dip, how, quick=False):
        elbow, arc = how; R = about(UP, np.array([yaw]))[0]; F = R @ frame([0, -dip, 1], [0, -1, -dip]); G = R.T @ frame([0, -.20, 1], [0, -1, -.20]) if yaw < 0 else R @ frame([0, -.20, 1], [0, -1, -.20])
        tip = p[(p @ (F.T @ -n)).argmax()]; pad = q[(q @ (G.T @ [0, 0, 1.0])).argmax()]  # the very skin that meets the key and the drawer

        def make(low, off):
            on = [x + n * .0006 + off[f"key {i}"] for i, x in enumerate(keys)]; up = [x + n * .020 for x in on]; w = lambda x: x - F @ tip; stops = [(hit[0] - .10, w(up[0]))]
            for i in range(4):
                stops += [(hit[i], w(on[i])), (hit[i] + .04, w(on[i]))] + ([(hit[i] + .17, w((up[i] + up[i + 1]) / 2 + n * .004))] if i < 3 else [(hit[3] + .16, w(up[3] + n * .02))])
            a, z = push - G @ pad + off["meet"] - [0, 0, .0006], shut - G @ pad + off["shut"] - [0, 0, .0006]; aside = np.array([-.03, .075, -.035])
            pieces = [Piece(T["go"], stops[0][0], hang, stops[0][1], H, F, [-arc[0], arc[1], arc[2]], [0, -.05, .06], when=(.05, .7)), Through([(t, x, F) for t, x in stops], [np.zeros(3)] * len(stops), np.zeros(3)), Piece(stops[-1][0] + .10, T["meet"], stops[-1][1], a, F, G, [0, .06, -.06], [0, -.05, .06], curve=CARRY), Piece(T["meet"], T["shut"], a, z, G, G, curve=[0, .02, .10, .24, .42, .60, .76, .88, .95, .99, 1]), Piece(T["shut"] + .05, T["back"], z, hang, G, H, aside * 1.6, [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.3, 1))]
            c = done(b, end, {"Right": (pieces, [(0, "loose"), (T["go"] + .15, "loose"), (first - .25, "point"), (hit[3] + .16, "point"), (T["meet"] - .25, "push"), (T["shut"] + .05, "push"), (T["back"] - .3, "loose"), (end, "loose")])},
                     [(0, (0, 0, 0)), (.45, ("at", keys[0])), (hit[3], ("at", keys[3])), (hit[3] + .30, ("at", face)), (T["meet"] - .40, ("at", face)), (T["meet"] - .1, ("at", push)), (T["shut"] + .1, ("at", shut)), (T["back"], (0, 0, 0)), (end, (0, 0, 0))], low, elbow=elbow, twist=.12, hips=.04, after=.05)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [(f"key {i}", hit[i] + .02, "Right", tip, x + n * .0006) for i, x in enumerate(keys)] + [("meet", T["meet"], "Right", pad, push - [0, 0, .0006]), ("shut", T["shut"] + .02, "Right", pad, shut - [0, 0, .0006])], quick=quick)
        P, W = c["at"]["Right"]; z = P[:, 2] + W[:, 2] @ pad + .0006; t = np.arange(len(P)) / shop.FPS; open_ = front - out * shop.soft((t - T["off"] - .06) / .26); i, j = (int(round(T[x] * shop.FPS)) for x in ("meet", "shut")); open_[i:j + 1] = np.clip(np.maximum.accumulate(z[i:j + 1]), front - out, front); open_[j + 1:] = front
        place = np.stack([np.full(len(t), at[0]), np.full(len(t), TOP + .050), open_], 1); c["props"] = {"table": counter(b, (stands, at))[0], "machine": {"pieces": drawer, "track": things.rows(place, np.tile(np.eye(3), (len(t), 1, 1)))}}; c["marks"] = T; c["met"] = {x: [round(hit[int(x[-1])] if x[0] == "k" else T[x], 2), v] for x, v in c["each"].items()}; return c
    return chosen([(y, d) for y in (-.25, 0.0, .25, .5) for d in (.35, .7, 1.1)], one, ("Right",), T["go"], T["back"])


TILL = {"parleScan": scan, "parleWeighPot": weigh, "parleBagIn": put_in_bag, "parlePayNear": pay, "parleKeyIn": key_in}

if __name__ == "__main__":
    shop.SHOP = TILL; shop.main(sys.argv[1:])
