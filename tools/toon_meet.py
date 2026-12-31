"""
What two people do together, and what one does with a door or a phone: hands, timing and the choice of the way are those of `toon_shop`. Everybody goes to the same places in the air, so any two who did it on their own bodies meet.

    python tools/toon_meet.py OUT.json BODY.glb [NAME ...]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
from toon_moves import SHAPES, frame  # noqa: E402
from toon_shop import Piece, chosen, done, grown, hand_at, hanging  # noqa: E402
from toon_till import BACK, Through  # noqa: E402

APART, PALMS = .84, np.array([-.07, 1.04, .42])  # how far apart two people stand who shake hands, and where the palms meet: half way
FISTS = -.12  # fists meet more ahead of the shoulder than palms: the forearm goes past a belly, not across it
FIVE = .58, -.12  # for a high five one stands nearer: only so the forearm stands up and the palms lie flat on each other
BIG = .114
WAY = np.array([.30, -.10, 1]), np.array([1, -.05, -.30])  # where the fingers point and the palm looks as they meet


def clasped(b, f, p):
    """The hand round another that is at least as big as a big one (`BIG`: from the wrist to the knuckles), so that small fingers do not go through a big hand."""
    if not hasattr(b, "clasped"):
        g = grip.clasp(b, f, p, "Right", max(1.0, BIG / b.knuckle)); open_ = grip.flat(SHAPES["flat"]); loose = np.array([.3] * 12 + [.2] * (len(open_) - 12)); g.shape = g.shape * (1 - loose) + open_ * loose; g.at = g.at + [0, .0012, 0]; b.clasped = g  # a loose hand: the other's is never quite like one's own
    return b.clasped


def shake(b):
    """Looks at the other, gives the hand, palm to palm, three shakes from the elbow, lets go and takes the hand back."""
    f, p = WAY; g = clasped(b, f, p); wide = getattr(g, "wide", "flat"); hang, H = hanging(b); T = {"go": .35, "touch": 1.20, "off": 2.38, "back": 3.30, "end": 3.8}; end = T["end"]
    ups = [(1.20, 0), (1.36, .020), (1.56, -.019), (1.76, .018), (1.96, -.016), (2.14, .006), (2.38, 0)]

    def one(lift, _, how, quick=False):
        elbow, arc = how; F = frame(f, p)

        def make(low, off):
            stops = [(t, PALMS + off[t] + [0, y, 0], F) for t, y in ups]; a, z = (stops[i][1] - F @ g.at for i in (0, -1)); side = F[:, 1]
            c = done(b, end, {"Right": ([Piece(T["go"], T["touch"], hang, a, H, F, [-arc[0], arc[1], arc[2]], side * .10 + [0, lift, .05], when=(.05, .75)), Through(stops, [np.zeros(3)] * len(stops), g.at), Piece(T["off"], T["back"], z, hang, F, H, -side * .12 + [0, .02, -.05], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.3, 1))],
                                          [(0, "loose"), (T["go"] + .1, "loose"), (T["touch"] - .35, "flat"), (T["touch"] - .06, wide), (T["touch"], wide), (T["touch"] + .18, g.shape), (T["off"] - .24, g.shape), (T["off"] - .04, wide), (T["off"] + .06, wide), (T["off"] + .35, "flat"), (T["off"] + .65, "loose"), (end, "loose")])},
                     [(0, (0, 0, 0)), (.3, (0, .02, 0)), (.75, ("at", PALMS)), (1.0, ("at", PALMS)), (1.4, (0, 0, .03)), (2.3, (0, 0, .03)), (end, (0, 0, 0))], low, elbow=elbow, twist=.15, hips=.03, after=.06)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [(t, t, "Right", g.at, PALMS + [0, y, 0]) for t, y in ups], quick=quick); c["marks"] = T; c["met"] = {"palm where they meet": [T["touch"], max(c["missed"].values())]}; c["clasp"] = [T["touch"] - .1, T["off"] + .1]; c["partner"] = {"clip": "parleShake", "at": [2 * PALMS[0], APART], "turn": float(np.pi)}; return c
    return chosen([(0.0, 0), (-.06, 0)], one, ("Right",), T["go"], T["back"])


def closed_fist(b):
    """A fist to knock with: the tips in the palm (never through it), the thumb folded across the middle bones of index and middle finger, behind the front of the knuckles."""
    if not hasattr(b, "closed_fist"):
        s = grip.skin(b, "Right"); v = grip.fist(b, "Right", thumb="over").shape.copy(); q, n = s.posed(v, True); fingers = s.of("Index1") | s.of("Index2") | s.of("Index3") | s.of("Middle1") | s.of("Middle2") | s.of("Middle3"); tree = cKDTree(q[fingers]); m = n[fingers]; at = q[fingers]; front = q[:, 0].max(); thumb = s.of("Thumb2") | s.of("Thumb3"); tip = s.of("Thumb3")
        lie = q[s.of("Index2") | s.of("Middle2")]; goal = np.array([lie[:, 0].mean(), np.quantile(lie[:, 1], .95) + .008, q[s.of("Middle2")][:, 2].mean()])

        def cost(x):
            w = v.copy(); w[12:17] = x; p = s.posed(w); d, k = tree.query(p[thumb]); out = ((p[thumb] - at[k]) * m[k]).sum(-1); deep = max(0.0, float(-(out[d < .012]).min())) if (d < .012).any() else 0.0
            return np.linalg.norm(p[tip].mean(0) - goal) + 4 * deep + 3 * max(0.0, p[thumb][:, 0].max() - front + .006) + .1 * float((np.clip(np.abs(x) - [1.2, 1.2, 1.2, 1.1, 1.2], 0, 9) ** 2).sum())
        best = min((minimize(cost, x0, method="Nelder-Mead", options={"maxiter": 500, "xatol": 1e-3, "fatol": 1e-5}) for x0 in ((.1, .75, .65, .5, .6), (.3, .7, 1.0, .5, .7), (0, .9, .4, .8, .8), (.5, .5, 1.1, .3, .9))), key=lambda z: z.fun); v[12:17] = best.x; b.closed_fist = v
    return b.closed_fist


def knock(b, shape, f, p, high, middle, T, apart=APART, aside=PALMS[0]):
    """A hand goes to the plane half way between two people, touches the other's there and comes back. Each stays on its own side of the plane, so any two fit. `middle`: how far along the fingers the spot of the palm lies that comes to the middle (share of the hand); None: the middle of the whole hand, as for a fist, which lies beside the line of the wrist. `apart`: how far apart the two stand; `aside`: how far to the right of each the hands meet."""
    s = grip.skin(b, "Right"); v = shape if isinstance(shape, np.ndarray) else grip.flat(SHAPES[shape]); q = s.posed(v); F = frame(np.array(f, float), np.array(p, float)); w = q @ F.T; pad = np.array([*((F @ [middle * b.knuckle, 0, 0])[:2] if middle else w.mean(0)[:2]), w[:, 2].max()]); pad = F.T @ pad; spot = np.array([aside, high, apart / 2 - .0004]); hang, H = hanging(b); end = T["end"]; eyes = ("at", np.array([2 * aside, b.mouth[1] + .06, apart]))

    def one(back, _, how, quick=False):
        elbow, arc = how

        def make(low, off):
            a = spot + off["touch"] - F @ pad - past
            c = done(b, end, {"Right": ([Piece(T["go"], T["touch"], hang, a, H, F, [-arc[0], arc[1], arc[2]], [0, .02, back], when=(.05, .7)), Piece(T["off"], T["back"], a, hang, F, H, [0, .03, -back], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.3, 1))], [(0, "loose"), (T["go"] + .1, "loose"), (T["touch"] - .25, shape), (T["off"] + .25, shape), (T["back"] - .1, "loose"), (end, "loose")])},
                     [(0, (0, 0, 0)), (.3, (0, .02, 0)), (.6, ("at", spot)), (T["touch"] + .05, ("at", spot)), (T["off"] + .20, eyes), (T["back"], eyes), (end, (0, 0, 0))], low, elbow=elbow, twist=.15, hips=.03, after=.08)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        past = np.zeros(3); c = grown(make, [("touch", (T["touch"] + T["off"]) / 2, "Right", pad, spot)], quick=quick)
        for _ in range(0 if quick else 3):  # the wrist gives way a little and the hand lies differently: what comes past the plane is taken back, and the spot goes to where it belongs again
            P, W = c["at"]["Right"]; i, j = (int(round(T[x] * shop.FPS)) for x in ("touch", "off")); k = (i + j) // 2; past += [*(P[k] + W[k] @ pad - spot)[:2], max(float((q @ W[k].T + P[k])[:, 2].max()) for k in range(i, j + 1)) - spot[2]]; c = {**make(c["low"], c.get("off", {"touch": np.zeros(3)})), "low": c["low"], "missed": c["missed"], "off": c.get("off", {"touch": np.zeros(3)})}
        c["marks"] = T; c["met"] = {"hand at the middle": [T["touch"], c["missed"]["touch"]]}; return c
    return chosen([(x, 0) for x in (.10, .16)], one, ("Right",), T["touch"], T["off"])


def fist_bump(b):
    return knock(b, closed_fist(b), [0, .05, 1], [1, 0, 0], 1.12, None, {"go": .35, "touch": 1.10, "off": 1.32, "back": 2.10, "end": 2.5}, aside=FISTS)


def high_five(b, before=.0012):
    """The hand leans forward just until a finger comes to the other's hand as well as the ball of the thumb does: how thick that is differs from hand to hand. `before`: so much (m) the finger is ahead of the ball."""
    s = grip.skin(b, "Right"); q = s.posed(grip.flat(SHAPES["slap"])); fingers = np.any([s.of(f) for f in grip.FINGERS], 0); palm = np.array([0, .10, 1])
    ahead = lambda lean: float((lambda z: z[fingers].max() - z[~fingers].max())((q @ frame(np.array([.35, 1, lean]), palm).T)[:, 2])); lean = next((x for x in np.arange(-.10, .16, .01) if ahead(x) > before), .14)
    return knock(b, "slap", [.35, 1, float(lean)], palm, 1.52, .75, {"go": .30, "touch": 1.10, "off": 1.22, "back": 2.15, "end": 2.6}, *FIVE)


MEET = {"parleShake": shake, "parleFistBump": fist_bump, "parleHighFive": high_five}

if __name__ == "__main__":
    shop.SHOP = MEET; shop.main(sys.argv[1:])
