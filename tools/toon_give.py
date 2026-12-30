"""
Flat things that go from hand to hand: a document, a phone, money. The giver holds one end, the other one takes the far end between thumb and fingers, both hold it for a moment, the giver lets go. Each on their own body: what they share is where the thing is in the air (`WHERE`) and how it points.

    python tools/toon_pair.py OUTDIR A.glb B.glb parleGiveDocument parleGivePhone parleGiveMoney
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_things as things  # noqa: E402
from toon_moves import about, lies, with_hand  # noqa: E402
from toon_shop import CARRY, FPS, HOW, UP, Piece, chosen, done, grown, hand_at, hanging, into, round_grip  # noqa: E402
from toon_till import BACK  # noqa: E402

APART, WHERE, POINTS = .84, np.array([-.06, 1.10, .42]), np.array([.30, 0, 1])  # how far apart the two stand, where the middle of the thing changes hands (as either sees it), and where its far end points
WAD = (.065, .002, .142)
phone = lambda: [things.plate(grip.PHONE, "#20242b"), things.plate((.064, .0006, .136), "#5d8fb3", at=(0, grip.PHONE[1] / 2 + .0002, 0))]  # noqa: E731
money = lambda: [things.box(WAD, (0, 0, 0), "#7fb08a"), things.box((.040, .0024, .050), (0, 0, 0), "#a9cdb0")]  # noqa: E731
FLAT = {"Document": (things.identity, (.060, .0009, .0880), .024), "Phone": (phone, grip.PHONE, .028), "Money": (money, WAD, .046)}  # what it looks like, how big it is, how much of it lies in a hand
HALF = np.diag([-1.0, 1, -1])  # the thing as the other one has it: the other way round


def ended(b, what):
    """The grip on the end of a flat thing, and the same hand a little open."""
    if not hasattr(b, "ends"):
        b.ends = {}
    if what not in b.ends:
        _, size, inside = FLAT[what]; g = grip.card(b, "Right", size, inside); s = grip.skin(b, "Right"); wide = g.shape.copy(); wide[:3] *= .80; best = (-9, None)
        for a in (0, -.2, -.4, -.6):
            for o in (0, .25, .5, .75):
                v = wide.copy(); v[12] += a; v[14] += o; v[15:17] *= .5; d = float(g.far(s.posed(v)).min())
                if d - .004 * o > best[0]:
                    best = (d - .004 * o, v)
        b.ends[what] = g, best[1]
    return b.ends[what]


def carried(b):
    """Where it is held before and after: in front of the body, beside the belly."""
    p = b.before(-.12, .52, .15 + .10 * b.belly()); p[1] = min(max(p[1], WHERE[1] - .10), WHERE[1] + .06); return p


def flat(b, what, gives):
    """One of the two: `gives`, or takes."""
    look, size, _ = FLAT[what]; g, wide = ended(b, what); hang, H = hanging(b); held = carried(b); end = 3.8; T = {"go": .45, "out": 1.35, "off": 2.05, "back": 2.95} if gives else {"go": .60, "touch": 1.62, "lift": 2.25, "have": 3.10}
    G = lies([0, 1, 0], POINTS) @ g.turn.T; along = POINTS / np.linalg.norm(POINTS); when = 1.70 if gives else 1.90

    def one(yaw, dip, how, quick=False):
        elbow, arc = how; F = lies([0, 1, -dip], [yaw, dip, 1]) @ g.turn.T

        def make(low, off):
            q = WHERE + off["there"]; wrist = q - G @ g.at
            if gives:
                moves = [Piece(T["go"], T["out"], held, q, F, G, [0, .02, .05], along * .06, g.at, CARRY), Piece(T["off"], T["back"], wrist, hang, G, H, -along * .15 + [-.7 * b.belly(), -.01, 0], [arc[0] + .04 + 1.5 * b.belly(), -arc[1], -arc[2]], curve=BACK, when=(.35, 1))]
                shapes = [(0, g.shape), (T["off"] - .15, g.shape), (T["off"], wide), (T["off"] + .30, wide), (T["off"] + .8, "loose"), (end, "loose")]
                eyes = [(0, (0, .10, 0)), (.25, (0, 0, 0)), (.8, ("at", WHERE)), (T["off"], ("at", WHERE)), (T["off"] + .45, (0, -.02, .03)), (end, (0, 0, 0))]
            else:
                moves = [Piece(T["go"], T["touch"], hang, wrist, H, G, [-arc[0], arc[1] - .06, arc[2]], along * .15, when=(.05, .75)), Piece(T["lift"], T["have"], q, held, G, F, [0, .03, -.05], [0, -.02, -.05], g.at, CARRY)]
                shapes = [(0, "loose"), (T["go"] + .1, "loose"), (T["go"] + .55, wide), (T["touch"] - .01, wide), (T["touch"] + .15, g.shape), (end, g.shape)]
                eyes = [(0, (0, 0, 0)), (.4, (0, 0, 0)), (.9, ("at", WHERE)), (T["lift"], ("at", WHERE)), (T["lift"] + .45, (0, .02, 0)), (T["have"], (0, .10, .02)), (end, (0, 0, 0))]
            c = done(b, end, {"Right": (moves, shapes)}, eyes, low, elbow=elbow, twist=.12, hips=.04); c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        c = grown(make, [("there", when, "Right", g.at, WHERE)], quick=quick); p, W = with_hand(b, c, "Right", g); k = int(round(when * FPS))
        if gives:
            p[k:], W[k:] = p[k], W[k]
        else:
            p[:k], W[:k] = p[k], W[k]; W = W @ HALF
        c["props"] = {"thing": {"pieces": look(), "track": things.rows(p, W), "flat": size, "held": [[0, 1.90, "right"]] if gives else [[1.76, end, "right"]]}}; c["far"] = grip.leaf(grip.skin(b, "Right"), size, np.zeros(3), np.eye(3)); c["marks"] = T; c["met"] = {"the thing where both have it": [when, c["missed"]["there"]]}
        c["grips"] = [("Right", "thing", g if gives else grip.Grip(g.shape, g.at, g.turn @ HALF, g.far, g.told), *((0, 1.90) if gives else (1.76, end)))]; c["told"] = g.told; return c
    c = chosen([(y, d) for y in (.1, .45, .8) for d in (0, .25)], one, ("Right",), *((T["go"], T["off"]) if gives else (T["touch"], T["have"])))
    if c["into"] > .8 and what != "Document":  # in the clothes all the same: then the way the arm has with the flattest thing, if that one is clean
        y, d, k = flat(b, "Document", gives)["way"]; e = one(y, d, HOW[int(k)]); e["into"] = round(into(b, e, 9999), 1); e["way"] = [y, d, int(k)]; c = e if e["into"] < c["into"] else c
    return c


def handed(what):
    """Both, for `toon_pair`: the first gives. Where a big belly comes into the hand that holds the thing out, the two stand farther apart, and it changes hands half way between them all the same."""
    def both(A, B):
        best = None; near = WHERE[2]
        try:
            for more in (0, .04, .08):
                WHERE[2] = near + more; clips = [flat(A.body, what, True), flat(B.body, what, False)]; worst = max(c["into"] for c in clips)
                if best is None or worst < best[0]:
                    best = worst, clips, (float(2 * WHERE[0]), APART + 2 * more)
                if worst <= .8:
                    break
        finally:
            WHERE[2] = near
        return best[1], best[2]
    return both


CLINK = np.array([np.sin(.9), 0, np.cos(.9)])  # the side of the glass that meets the other one's: ahead and to the left, where a right hand leaves it free


def toast(b, size=grip.GLASS, aside=-.06, high=1.15):
    """The glass before the body, up to half way between the two, glass to glass at the rim, and back. They meet with the side the fingers leave free; the glass leans only as far as the fingers ask for."""
    T = {"go": .40, "touch": 1.25, "off": 1.45, "back": 2.35}; end = 3.0; held = carried(b); s = grip.skin(b, "Right"); a = np.linspace(0, 2 * np.pi, 72); ring = np.concatenate([np.stack([r * np.cos(a), np.full(72, y), r * np.sin(a)], 1) for r, y in ((size[0], -size[2] / 2), (size[1], size[2] / 2))]); over = np.cross(UP, CLINK)

    eyes = ("at", np.array([2 * aside, b.mouth[1] + .06, APART]))  # one looks at the other as one drinks to them

    def held_so(slant, yaw, least=0.0):
        """The hand upright, the hand leaning, and how far (m) the fingers stand out past the glass."""
        g = round_grip(b, size, slant, low=.014); F = about(UP, np.array([yaw]))[0] @ g.turn.T; hand = s.posed(g.shape) - g.at
        for lean in np.arange(least, least + .32, .06):
            G = about(over, np.array([lean]))[0] @ F; out = float((hand @ G.T @ CLINK).max() - (ring @ (G @ g.turn).T @ CLINK).max())
            if out < -.002:
                break
        return g, F, G, out

    def leaning(slant, yaw, how, quick, least):
        elbow, arc = how; g, F, G, _ = held_so(slant, yaw, least); meet = np.array([aside, high, APART / 2]); q0 = ring @ (G @ g.turn).T; goal = [meet - q0[(q0 @ CLINK).argmax()] - .0003 * CLINK]

        def make(low, off):
            q = goal[0] + off["there"]; c = done(b, end, {"Right": ([Piece(T["go"], T["touch"], held, q, F, G, [0, .04, .02], [0, .01, .06], g.at, CARRY), Piece(T["off"], T["back"], q, held, G, F, [0, .01, -.05], [0, -.04, -.02], g.at, CARRY)], [(0, g.shape), (end, g.shape)])},
                     [(0, (0, .04, 0)), (.3, (0, .02, 0)), (.7, ("at", meet)), (T["touch"], ("at", meet)), (T["off"] + .20, eyes), (T["back"], eyes), (end, (0, .04, 0))], low, elbow=elbow, twist=.12, hips=.04)
            c["at"] = {"Right": hand_at(b, c, "Right")}; return c
        for _ in range(1 if quick else 4):  # the wrist gives way and the glass leans otherwise: its side is brought to the meeting place as it really is
            c = grown(make, [("there", (T["touch"] + T["off"]) / 2, "Right", g.at, goal[0])], quick=quick); p, W = with_hand(b, c, "Right", g); k = int(round((T["touch"] + T["off"]) / 2 * FPS)); q = ring @ W[k].T + p[k]; miss = meet - .0003 * CLINK - q[(q @ CLINK).argmax()]
            if quick or np.linalg.norm(miss) < .0008:
                break
            goal[0] = goal[0] + miss
        c["foot first"] = float((q[:72] @ CLINK).max() - (q[72:] @ CLINK).max())
        c["props"] = {"glass": {"pieces": things.glass(size), "track": things.rows(p, W), "held": [[0, end, "right"]]}}; c["far"] = grip.cone(*size)
        c["grips"] = [("Right", "glass", g, 0, end)]; c["marks"] = T; c["met"] = {"the rims half way": [1.35, round(1000 * float(np.linalg.norm(miss)), 1)]}; c["leans"] = [0]; c["told"] = g.told; return c
    def one(slant, yaw, how, quick=False):
        """The higher the arm, the more the wrist tips the glass back, till its foot would meet the other's rim: it leans on until the rim comes first."""
        for least in (0.0,) if quick else (0.0, .12, .24, .36):
            c = leaning(slant, yaw, how, quick, least)
            if c["foot first"] < -.002:
                break
        return c
    ways = [(x, y) for x in (-.35, -.15, .10) for y in np.arange(-.6, 1.25, .3)]; out = [held_so(*w)[3] for w in ways]; free = [w for w, o in zip(ways, out) if o < -.002] or [ways[int(np.argmin(out))]]
    return chosen(free, one, ("Right",), T["go"], T["back"])


def toasted(A, B):
    return [toast(x.body) for x in (A, B)], (-.12, APART)


GIVE = {"parleToast": toasted} | {f"parleGive{what}": handed(what) for what in FLAT}
