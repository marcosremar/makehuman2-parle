"""
What one person does across a counter or beside a table, with things of their own: shows a document, holds out a plate to taste from, tastes, takes bread with tongs into a bag, sets a drink on a table, leans a hand on the counter.

    python tools/toon_serve.py OUT.json BODY.glb [NAME ...]          the movements on this body, each with its measures

Hands, timing and the choice of the way are those of `toon_shop`; what is new is how these things are held. Checked by `tools/toon_day.py`.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_things as things  # noqa: E402
from toon_day import weighed  # noqa: E402
from toon_moves import FPS, SHAPES, SIDES, UP, about, frame, track, unit, with_hand  # noqa: E402
from toon_shop import CARRY, REACH, TOP, Piece, chosen, done, grown, hand_at, hanging, lying, opened, soft, table  # noqa: E402
from toon_till import BACK, Through, bag, counter  # noqa: E402

DOCUMENT = (.060, .0009, .0880)
PLATE = (.085, .006)  # half as wide, how thick
BUN = .021  # a small cheese bread
BEER, COFFEE = (.031, .036, .145), (.027, .033, .100)


def kept(b, key, make):
    """Worked out once for a body."""
    store = b.__dict__.setdefault("serves", {})
    if key not in store:
        store[key] = make()
    return store[key]


# ---- grips
def disc_leaf(s, r, thick, at=np.zeros(3), turn=np.eye(3)):
    """A round flat thing with the thumb on it and the fingers under it (as `grip.leaf`)."""
    thumb, palm, t = s.of("Thumb"), s.of(""), thick / 2

    def far(p):
        q = (p - at) @ turn; own = np.where(palm, abs(q[:, 1]) - t, np.where(thumb, q[:, 1] - t, -q[:, 1] - t)); edge = np.hypot(q[:, 0], q[:, 2]) - r; return np.where(edge > 0, np.hypot(edge, np.maximum(own, 0)), np.maximum(own, edge))
    return far


def document_grip(b, side="Right"):
    """A document by its edge: index and middle finger behind it, the thumb before it, the rest of it out beyond the fingers for others to see."""
    def make():
        s = grip.skin(b, side); best = None; inside = .024
        for a, c in ((.45, .35), (.60, .40), (.50, .55)):
            v = grip.flat(((a, c, .15), (a + .02, c + .02, .15), (a + .05, c + .06, .18), (a + .10, c + .12, .20), (.45, .75, .8), (.1, .2), .8)); p = s.posed(v); tip = .5 * (p[s.of("Index3")].mean(0) + p[s.of("Middle3")].mean(0)); e = unit((tip - (p[s.of("Index2")].mean(0) + p[s.of("Middle2")].mean(0)) / 2) * [1, 1, 0]); n = unit(np.cross([0, 0, 1.0], e)); n = n if n[1] > 0 and n[0] < 0 or n[0] < -.3 else -n
            turn = grip.axes(y=n, z=-e); at = tip + e * (DOCUMENT[2] / 2 - inside + .010); at = grip.laid(s, v, DOCUMENT, turn, at, s.of("Index") | s.of("Middle")); far = grip.leaf(s, DOCUMENT, at, turn)
            for g, f in enumerate(grip.FINGERS):
                rows = s.of(f); keep = v[3 * g:3 * g + 3].copy(); best_ = 9
                for x in np.arange(-.2, .3, .01):
                    v[3 * g:3 * g + 3] = keep + [x, x * .5, 0]; d = far(s.posed(v))[rows].min(); w_ = abs(d - .0002) * (4 if d < 0 else 1) + .0005 * abs(x)
                    if w_ < best_:
                        best_, w = w_, v[3 * g:3 * g + 3].copy()
                v[3 * g:3 * g + 3] = w
            v = grip.oppose(s, v, far, at - e * (DOCUMENT[2] / 2 - inside + .010) + n * DOCUMENT[1] / 2, (.35, .75, .8, .1, .3), keep=.010); told = grip.judged(s, v, far); worth = told["touch"] - 2 * max(0, told["poke"] - .4)
            if best is None or worth > best[0]:
                best = (worth, grip.Grip(v, at, turn, far, told))
        return best[1]
    return kept(b, ("document", side), make)


def plate_grip(b, side="Right"):
    """A plate by its rim: the fingers flat under it, the thumb on the rim, the rest of it out over the fingers."""
    def make():
        s = grip.skin(b, side); k = s.sign; r, thick = PLATE; best = None
        for lean in (.15, .30, .45):
            for out in (.35, .7):
                n = unit([-np.sin(lean), np.cos(lean), 0]); e = unit(np.array([1.0, 0, k * out]) - n * (np.array([1.0, 0, k * out]) @ n)); turn = grip.axes(y=n, z=e); v = grip.flat(((.25, .30, .15), (.27, .32, .15), (.30, .34, .16), (.36, .38, .18), (.5, .7, .6), (.1, .2), .5)); rim = np.array([b.knuckle + .004, .01, 0]); at = rim + e * r; p = s.posed(v)[s.of("Index") | s.of("Middle") | s.of("Ring")]; q = (p - at) @ turn; on = np.hypot(q[:, 0], q[:, 2]) < r
                at = at + n * (q[on, 1].max() + thick / 2 + .0002); palm = s.posed(v)[s.of("")]; q = (palm - at) @ turn; gap = r + .001 - np.hypot(q[:, 0], q[:, 2])[abs(q[:, 1]) < thick / 2 + .002].min(initial=9); at = at + e * max(0, gap); far = disc_leaf(s, r, thick, at, turn)
                v = grip.close(s, v, far, start=.05, most=(.9, .9, .5)); v = grip.oppose(s, v, far, at - e * (r - .020) + n * thick / 2, (.5, .7, .6, .1, .3), keep=.02); told = grip.judged(s, v, far); worth = told["touch"] - 2 * max(0, told["poke"] - .5) - lean
                if best is None or worth > best[0]:
                    best = (worth, grip.Grip(v, at, turn, far, told))
        return best[1]
    return kept(b, ("plate", side), make)


PICK, HELD_AT = (.0011, .0011, .070), .046  # a toothpick: half as wide, how long; so far above the bit on it the fingers have it
BIT = .018


def pick_far(p):
    return grip.cone(*PICK)(p - [0, PICK[2] / 2 - .007, 0])


def pick_grip(b, side="Right"):
    """A thin stick between the ends of thumb, index and middle finger, going on where the fingers point: its other end comes out of the palm side."""
    def make():
        s = grip.skin(b, side); k = s.sign; best = None
        for a, c in ((.62, .62), (.75, .55), (.55, .80)):
            v = grip.flat(((a, c, .25), (a + .02, c + .03, .27), (a + .18, c + .25, .40), (a + .26, c + .32, .42), (.45, .75, .8), (.1, .2), .9)); p = s.posed(v); i, m = p[s.of("Index3")], p[s.of("Middle3")]; tip = .5 * (i.mean(0) + m.mean(0)); back = unit(tip - (p[s.of("Index2")].mean(0) + p[s.of("Middle2")].mean(0)) / 2); back = unit(back * [1, 1, 0]); inward = unit(np.cross([0, 0, 1.0], back)); inward = inward if inward[0] < 0 else -inward
            turn = grip.axes(y=-back, z=[0, 0, 1.0]); tip = .6 * i.mean(0) + .4 * m.mean(0); q = np.concatenate([i, m]) - tip; near = (abs(q[:, 2]) < .007) & (abs(q @ back) < .008); at = tip + inward * ((q[near] @ inward).max(initial=0) + PICK[0]) + back * HELD_AT; far = grip.placed(pick_far, at, turn); hold = at - back * HELD_AT
            for g, f in ((0, "Index"), (1, "Middle")):  # both ends lie on it
                rows = s.of(f); keep = v[3 * g:3 * g + 3].copy(); best_ = 9
                for x in np.arange(-.25, .35, .01):
                    v[3 * g:3 * g + 3] = keep + [x, x * .5, 0]; d = far(s.posed(v))[rows].min(); e = abs(d - .0002) * (4 if d < 0 else 1) + .0005 * abs(x)
                    if e < best_:
                        best_, w = e, v[3 * g:3 * g + 3].copy()
                v[3 * g:3 * g + 3] = w
            v = grip.oppose(s, v, far, hold + inward * PICK[0], (.35, .75, .8, .1, .3), keep=.010); told = grip.judged(s, v, far); worth = told["touch"] - 2 * max(0, told["poke"] - .4)
            if best is None or worth > best[0]:
                best = (worth, grip.Grip(v, at, turn, far, told))
        return best[1]
    return kept(b, ("pick", side), make)


TONGS = (.250, .020, .0022)  # how long, how wide, how thick an arm
HOLD = .112  # so far from the hinge the fingers have it
WIDE, SHUT = .430, .285  # how far apart the two arms stand (radians): open, and round a bread


def arm_far(p, angle=0.0):
    """One arm of the tongs: along z from the hinge, wide in x, y through it; the other one is turned by `angle` about the hinge."""
    c, s = np.cos(angle), np.sin(angle); q = np.stack([p[..., 0], c * p[..., 1] - s * p[..., 2], s * p[..., 1] + c * p[..., 2]], -1); return grip.slab((TONGS[1], TONGS[2], TONGS[0]), .0005)(q - [0, 0, TONGS[0] / 2])


def tongs_grip(b, side="Right"):
    """Tongs along the hand: one arm lies on the fingers, the thumb has the other; the hinge is at the heel of the hand. Gives the grip open, and the shape of the hand for any angle between them."""
    def make():
        s = grip.skin(b, side); k = s.sign; tried = []; end, thumb = s.of("Thumb3"), s.of("Thumb")
        for bend in (.30, .45, .60):
            for across in (.12, .25, .38):
                v = grip.flat(((bend, .35, .20), (bend + .03, .38, .22), (bend + .07, .42, .24), (bend + .12, .45, .25), (.5, .7, .8), (.1, .2), .7)); p = s.posed(v); mid = (p[s.of("Index3")].mean(0) + p[s.of("Middle3")].mean(0)) / 2; ahead = unit([np.cos(across), .0, k * np.sin(across)]); n = np.array([0, 1.0, 0])
                for dip in (.15, .35, .55):  # the arms go out of the palm, as the bent fingers do
                    z = unit(ahead * np.cos(dip) + n * np.sin(dip)); turn = grip.axes(y=n - z * (n @ z), z=z); at = mid - z * HOLD; one = lambda q, at=at, turn=turn: arm_far((q - at) @ turn); low, high = -.03, .08
                    for _ in range(26):  # laid on the fingers from the side of the thumb
                        m = (low + high) / 2; low, high = (m, high) if one(p - turn[:, 1] * m)[~thumb].min() < -.0002 else (low, m)
                    at = at + turn[:, 1] * high; far = grip.placed(arm_far, at, turn); w = grip.close(s, v, far, start=0.0, most=(1.0, .9, .6)); told = grip.judged(s, w, far); touch = [f for f in told["who"] if f != "Thumb"]; tried.append((len(touch) - .8 * sum(told["far"][f] > 1.7 for f in touch) + .5 * ("Index" in touch) - 3 * max(0, told["poke"] - .5) - .3 * bend, len(tried), w, at, turn, far))

        def thumbed(v, at, turn, far, angle, first):
            other = lambda q: arm_far((q - at) @ turn, angle); target = at + turn @ np.array([0, np.sin(angle) * HOLD + .002, np.cos(angle) * HOLD]); best = None
            for f in first:
                w = grip.oppose(s, v, other, target, f, keep=.012, avoid=lambda q: np.minimum(other(q), far(q))); q = s.posed(w); d = other(q); u = (q[end] - at) @ turn; out = float((u[:, 1] * np.cos(angle) - u[:, 2] * np.sin(angle)).mean()); cost = abs(1000 * float(d[end].min()) - .5) + 3 * max(0, -1000 * float(min(d.min(), far(q).min())) - .8) + (20 if out < 0 else 0)
                if best is None or cost < best[0]:
                    best = (cost, w)
            return best
        best = None
        for _, _, v, at, turn, far in sorted(tried, key=lambda x: (-x[0], x[1]))[:6]:
            cost, w = thumbed(v, at, turn, far, WIDE, ((.5, .7, .8, .1, .2), (.1, .7, 1.0, .1, .3), (-.2, .6, 1.1, .1, .1))); d = far(s.posed(w)); cost += (0 if d[s.of("Index")].min() < .002 else 4) + 1.5 * sum(d[s.of(f)].min() > .0013 for f in ("Index", "Middle", "Ring"))  # no forefinger left in the air, and three fingers that carry it
            if best is None or cost < best[0]:
                best = (cost, w, at, turn, far)
            if cost < 1.2:
                break
        _, v, at, turn, far = best; shapes = [v]
        for angle in np.linspace(WIDE, SHUT, 6)[1:]:  # the thumb goes along with its arm, from where it was, by the least it can
            was = shapes[-1][12:17].copy(); w = v.copy()

            def cost(x):
                w[12:17] = x; q = s.posed(w); d = arm_far((q - at) @ turn, angle); return ((d[end].min() - .0004) / .0005) ** 2 + (max(0, -.0006 - min(d[thumb].min(), far(q)[thumb].min())) / .0004) ** 2 + 6 * ((x - was) ** 2).sum()
            w = v.copy(); x = minimize(cost, was, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-3}).x; w = v.copy(); w[12:17] = x; shapes.append(w)
        g = grip.Grip(shapes[0], at, turn, far, grip.judged(s, shapes[0], far)); g.shapes = np.array(shapes); return g
    return kept(b, ("tongs", side), make)


def shaped(g, angle):
    u = np.interp(angle, [SHUT, WIDE], [5, 0]); i = int(min(4, np.floor(u))); return g.shapes[i] * (1 - u + i) + g.shapes[i + 1] * (u - i)


# ---- things
def plate():
    r, t = PLATE; return [things.lathe([(1e-5, -t / 2), (r, -t / 2), (r, t / 2), (1e-5, t / 2)], "#eef0f2"), things.tube(r * .72, .0008, (0, t / 2, 0), "#dde3e8")]


def bun(at=(0, 0, 0), color="#d9a24a"):
    return [things.ball(BUN, at, color)]


def on_plate(skip=False):
    """Buns on a plate; the first is the one that is taken."""
    return [(.0, .0)][:0 if skip else 1] + [(.048, .012), (-.046, .020), (.008, .050), (-.030, -.034), (.030, -.036)]


def arm_piece(color="#b9bfc3"):
    l, w, t = TONGS; return [things.box((w * .7, t, l * .72), (0, 0, l * .36), color), things.box((w, t, l * .28), (0, 0, l * .86), color)]


def loaf(color="#c98a3c"):
    a = np.linspace(-1, 1, 15); return [things.lathe([(max(1e-5, .031 * (1 - abs(x) ** 2.6) ** .5), .068 * x) for x in a], color, axis="x")]


# ---- movements
def tidy(c, b, side="Right"):
    c["at"] = {s: hand_at(b, c, s) for s in ([side] if isinstance(side, str) else side)}; return c


def show_id(b):
    """Has the document before the body, holds it up for the other to read, waits, and takes it back."""
    _, near, k = counter(b); g = document_grip(b); T = {"go": .45, "touch": 1.35, "off": 2.75, "back": 3.65, "end": 4.2}; end = T["end"]; held = b.before(-.12 - .8 * b.belly(), .36, .09 + .4 * b.belly()); held[1] = max(held[1], TOP + .12); S = b.at("RightArm"); show = np.array([-.08, b.high - .07, max(S[2] + 1.0 * b.reach, held[2] + .20)]); face = np.array([0, b.high + .15, near + .9])

    def one(rise, aside, face_, how, quick=False):
        elbow, arc = how; e = unit([aside, np.sin(rise), .8 * np.cos(rise)]); y = unit([-.10, .15 if face_ > 0 else -.05 + np.cos(rise), 1.0 * face_]); G = grip.axes(y=y, z=-e) @ g.turn.T; F = grip.axes(y=[-.1, .55, -.85], z=[-.3, -.8, -.5]) @ g.turn.T

        def make(low, off):
            q = show + off["show"]
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], held, q, F, G, [0, .03, .05], [0, .04, .06], g.at, CARRY, (.05, .95)), Piece(T["off"], T["back"], q, held, G, F, [0, -.02, -.05], [0, -.03, -.05], g.at, CARRY)], [(0, g.shape), (end, g.shape)])},
                             [(0, (0, .28, 0)), (.15, (0, .25, 0)), (.75, ("at", face)), (1.6, (0, .12, 0)), (1.85, ("at", face)), (2.75, ("at", face)), (3.25, (0, .15, 0)), (3.8, (0, .06, 0)), (end, (0, .28, 0))], low, elbow=elbow, twist=.12, hips=.05), b)
        c = grown(make, [("show", (T["touch"] + T["off"]) / 2, "Right", g.at, show)], quick=quick); p, W = with_hand(b, c, "Right", g)
        c["props"] = {"document": {"pieces": things.identity(), "track": things.rows(p, W), "held": [[0, end, "right"]]}, "table": counter(b)[0]}; c["far"] = grip.leaf(grip.skin(b, "Right"), DOCUMENT, np.zeros(3), np.eye(3)); c["grips"] = [("Right", "document", g, 0, end)]; c["marks"] = T; c["met"] = {"document shown": [2.0, c["missed"]["show"]]}; return c
    first = held.copy(); best = None
    for more in (0, .03, .06):  # where a loose shirt stands out to the forearm it is held farther from the body
        held[:] = first + [0, 0, more]; c = chosen([(r, a, f) for r in (1.4, 1.15) for a in (-.05, .2) for f in (-1, 1)], one, ("Right",), T["go"], T["back"])
        if best is None or c["into"] < best["into"]:
            best = c
        if c["into"] <= .8:
            break
    return best


def offer_taste(b):
    """Holds a plate of small breads before the body, holds it out over the counter, waits for one to be taken, draws it back."""
    _, near, k = counter(b); g = plate_grip(b); T = {"go": .45, "touch": 1.40, "off": 3.00, "back": 3.90, "end": 4.4}; end = T["end"]; held = b.before(-.03 - .9 * b.belly(), .42, PLATE[0] + .085); held[1] = max(held[1], TOP + .12); S = b.at("RightArm"); out = np.array([-.02 - .9 * b.belly(), max(TOP + .17, b.high - .24), max(S[2] + 1.12 * b.reach, held[2] + .18)]); face = np.array([0, b.high + .15, near + .9])

    def one(yaw, more, how, quick=False):
        elbow, arc = how; F, G = about(UP, np.array([yaw]))[0] @ g.turn.T, about(UP, np.array([yaw + more]))[0] @ g.turn.T

        def make(low, off):
            q = out + off["hold"]
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], held, q, F, G, [0, .02, .06], [0, .0, .06], g.at, CARRY), Piece(T["off"], T["back"], q, held, G, F, [0, 0, -.05], [0, 0, -.05], g.at, CARRY)], [(0, g.shape), (end, g.shape)])},
                             [(0, (0, .20, 0)), (.2, (0, .16, 0)), (.65, ("at", out)), (1.1, ("at", out)), (1.5, ("at", face)), (2.2, (0, -.02, .05)), (2.6, ("at", out)), (3.0, ("at", out)), (3.35, ("at", face)), (3.9, (0, .05, 0)), (end, (0, .20, 0))], low, elbow=elbow, twist=.12, hips=.05), b)
        c = grown(make, [("hold", (T["touch"] + T["off"]) / 2, "Right", g.at, out)], quick=quick); p, W = with_hand(b, c, "Right", g); c["leans"] = [round(float(np.degrees(np.arccos(np.clip(W[:, 1, 1], -1, 1)).max())), 2)]
        c["props"] = {"plate": {"pieces": plate() + [q for x, z in on_plate() for q in bun((x, PLATE[1] / 2 + BUN - .001, z))], "track": things.rows(p, W), "held": [[0, end, "right"]]}, "table": counter(b)[0]}; c["far"] = disc_leaf(grip.skin(b, "Right"), *PLATE); c["grips"] = [("Right", "plate", g, 0, end)]; c["marks"] = T; c["met"] = {"plate held out": [2.2, c["missed"]["hold"]]}; return c
    return chosen([(y, m) for y in (-1.6, -1.2, -.8, -.4, 0.0, .4) for m in (.0, .3)], one, ("Right",), 0, end)


def mouth_of(b, c, i):
    """Where the lips are at a picture, and which way the face looks."""
    R = c["world"]["Head"][i] @ b.world[b.of["Head"]].T; return c["places"]["Head"][i] + R @ (b.mouth - b.at("Head")), R[:, 2]


def bit(color="#f0cf6a", at=(0, 0, 0)):
    return [things.box((BIT, BIT, BIT), at, color)]


def stick(at=(0, 0, 0)):
    return [things.tube(PICK[0], PICK[2], np.asarray(at) + [0, PICK[2] / 2 - .007, 0], "#c9a36b")]


BITS = [(.045, .010), (-.045, .020), (.012, .052), (-.034, -.036), (.030, -.040)]


def taste(b):
    """Sees the plate on the counter, takes a bit of cheese by its toothpick, brings it to the lips, has it, lowers the empty stick, chews and nods."""
    _, near, k = counter(b); g = pick_grip(b); z = near + .16 * k; dish = np.array([-.10 - .8 * b.belly(), TOP + .001 + PLATE[1] / 2, z]); spot = dish + [0, PLATE[1] / 2 + BIT / 2 + .0005, 0]; T = {"go": .45, "touch": 1.35, "lift": 1.60, "eat": 2.45, "off": 2.80, "have": 3.60, "end": 5.0}; end = T["end"]; hang, H = hanging(b); after = b.before(-.14 - .5 * b.belly(), .55, .13 + .4 * b.belly()); after[1] = max(after[1], TOP + .19); bite = int(round((T["eat"] + T["off"]) / 2 * FPS)); s = grip.skin(b, "Right"); wide = g.shape.copy(); wide[:12] = g.shape[:12] * .80; wide[12:15] = g.shape[12:15] + [.25, -.05, -.05]; lips = {}

    def one(yaw, roll, how, quick=False):
        elbow, arc = how; k_ = (yaw, roll); lips.setdefault(k_, b.mouth + [0, 0, BIT / 2 + .001]); up = lambda x, y, a: grip.axes(y=y, z=x) @ about([0, 1.0, 0], np.array([a]))[0] @ g.turn.T
        F = up([0, 0, 1], [0, 1, -.10], yaw); G = up([0, 1.0, 0], [.10, -.12, 1], roll); K = up([0, 1.0, .3], [-.2, .5, .8], roll)

        def make(low, off):
            p, m, a = spot + off["take"], lips[k_] + off["eat"], after; wrist = p - F @ g.at
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], hang, wrist, H, F, [-arc[0] - .4 * b.belly(), arc[1] + 1.0 * b.belly(), arc[2]], [0, -.07 - .3 * b.belly(), .02], when=(.05, .75)), Piece(T["lift"], T["eat"], p, m, F, G, [0, .10, .02], [0, .01, -.07], g.at, CARRY, (.05, .85)), Piece(T["off"], T["have"], m, a, G, K, [0, -.01, .08], [0, -.05, 0], g.at, CARRY)],
                                                [(0, "loose"), (T["go"] + .1, "loose"), (T["go"] + .6, wide), (T["touch"] - .01, wide), (T["touch"] + .13, g.shape), (end, g.shape)])},
                             [(0, (0, 0, 0)), (.15, (0, 0, 0)), (.5, ("at", spot)), (T["lift"], ("at", spot)), (1.95, (0, .10, 0)), (T["eat"], (0, .08, 0)), (T["off"], (0, .06, 0)), (3.2, (0, .02, .03)), (3.75, (0, 0, .04)), (4.0, (0, .13, .03)), (4.25, (0, .0, .03)), (4.5, (0, .10, .02)), (end, (0, 0, 0))], low, elbow=elbow, twist=.10, hips=.05), b)
        for _ in range(1 if quick else 4):  # the head is not where it was: again with the mouth where it now is
            c = grown(make, [("take", T["touch"] + .15, "Right", g.at, spot), ("eat", (T["eat"] + T["off"]) / 2, "Right", g.at, lips[k_])], quick=quick); m, n = mouth_of(b, c, bite); new = m + n * (BIT / 2 + .001); gone = float(np.linalg.norm(new - lips[k_])); lips[k_] = new
            if gone < .0008:
                break
        p, W = with_hand(b, c, "Right", g); i = int(round((T["touch"] + .13) * FPS)); lean = float(np.degrees(np.arccos(np.clip(W[i, 1, 1], -1, 1)))); p[:i] = p[i]; W[:i] = W[i]; c["leans"] = [round(max(0, lean - 18), 2)]
        q, B = p.copy(), W.copy(); j = int(round(T["off"] * FPS)) - 2; R = c["world"]["Head"] @ b.world[b.of["Head"]].T; inner = np.einsum("tji,tj->ti", R, p - c["places"]["Head"])[j]; lies = R[j].T @ W[j]
        for t in range(j, len(q)):  # the lips have it: it goes in and stays with the head
            u = float(soft((t - j) / 6)); q[t] = c["places"]["Head"][t] + R[t] @ (inner - np.array([0, -.002, .045]) * u); B[t] = R[t] @ lies
        dish_ = plate() + [x_ for x, y in BITS for x_ in bit(at=(x, PLATE[1] / 2 + BIT / 2, y)) + stick((x, PLATE[1] / 2 + BIT / 2, y))]; stand = counter(b, (plate(), dish))[0]
        c["props"] = {"pick": {"pieces": stick(), "track": things.rows(p, W), "held": [[T["touch"] + .13, end, "right"]]}, "bit": {"pieces": bit(), "track": things.rows(q, B)}, "bits": {"pieces": dish_[2:], "track": things.rows([dish], np.eye(3))}, "table": stand}; c["far"] = pick_far; c["grips"] = [("Right", "pick", g, T["touch"] + .13, end)]; c["marks"] = T; c["met"] = {"at the lips": [round(bite / FPS, 2), round(1000 * gone + c["missed"]["eat"], 2)], "taken": [T["touch"], c["missed"]["take"]]}; return c
    return chosen([(y, r) for y in (-.6, -.1, .4, .9) for r in (-.4, .1, .6, 1.1)], one, ("Right",), T["touch"], T["have"])


def bread_bag(b):
    """With tongs in the hand: opens them over the bread in the tray, closes them on it, carries it over the rim of the bag, lets it down in it and draws the tongs out."""
    _, near, k = counter(b); g = tongs_grip(b); z = near + .20 * k; tray = np.array([-.25 * k, TOP, z]); bread = tray + [0, .012 + .033, 0]; size = (.24, .17, .12); at = np.array([.10, TOP, z + .02]); full = TOP + size[2] - .045; put = np.array([.10, TOP + size[2] + .034, z + .02]); T = {"go": .45, "over": 1.15, "touch": 1.55, "shut": 1.85, "lift": 1.95, "down": 3.10, "open": 3.35, "off": 3.45, "back": 4.35, "end": 4.8}; end = T["end"]; held = b.before(-.13, .50, .16 + .12 * b.belly()); held[1] = max(held[1], TOP + .16)
    half = WIDE - 2 * (WIDE - SHUT) / 5; ts = np.arange(int(round(end * FPS)) + 1) / FPS; angle = track([(0, SHUT + .06), (T["go"] + .1, SHUT + .06), (T["over"], WIDE), (T["touch"], WIDE), (T["shut"], SHUT), (T["down"] + .03, SHUT), (T["open"], half), (T["off"] + .45, half), (T["back"], SHUT + .06), (end, SHUT + .06)], ts, .05)[:, 0]; shapes = [(float(x), shaped(g, a)) for x, a in zip(ts, angle)]  # the thumb goes with the arm it has
    tip = np.array([0, np.sin(SHUT / 2), np.cos(SHUT / 2)]) * (TONGS[0] - .025)  # where the middle of a held bread is, from the hinge, as the lower arm has it

    def one(steep, yaw, how, quick=False):
        elbow, arc = how; a = unit([np.sin(yaw) * np.cos(steep), -np.sin(steep), np.cos(yaw) * np.cos(steep)]); o = unit([np.cos(yaw), 0, -np.sin(yaw)])
        # the middle line of the tongs goes along `a`, the two arms stand to its sides, level: the one on the fingers to the right
        y, z_ = o * np.cos(SHUT / 2) + a * np.sin(SHUT / 2) * 1.0, a * np.cos(SHUT / 2) - o * np.sin(SHUT / 2); R = np.stack([np.cross(y, z_), y, z_], 1); F = R @ g.turn.T; hinge = lambda m: m - R @ tip; H0 = grip.axes(y=[1, .1, 0], z=[.25, -.10, 1]) @ g.turn.T; h0 = held - np.array([0, 0, .0])

        def make(low, off):
            p, q = hinge(bread) + off["take"], hinge(put) + off["put"]; w = lambda h: h - F @ g.at; rise = max(p[1], q[1]) + .10
            path = Through([(T["lift"], w(p), F), ((T["lift"] + T["down"]) / 2, w([(p[0] + q[0]) / 2, rise, (p[2] + q[2]) / 2]), F), (T["down"], w(q), F)], [np.zeros(3), np.array([(q[0] - p[0]) / .85, 0, 0]), np.zeros(3)], np.zeros(3)); path.a, path.z = T["lift"], T["down"]
            return tidy(done(b, end, {"Right": ([Piece(T["go"], T["touch"], h0, p, H0, F, [0, .06, .03], np.array([0, -.10, 0]) - a * 0, g.at, REACH, (.05, .70)), path, Piece(T["off"], T["back"], q, h0, F, H0, [0, .16, 0], [0, -.02, -.06], g.at, BACK, (.35, 1))],
                                                shapes)},
                             [(0, (0, .05, 0)), (.15, (0, .05, 0)), (.55, ("at", bread)), (T["lift"], ("at", bread)), (T["lift"] + .45, ("at", put)), (T["off"] + .1, ("at", put)), (T["back"], (0, .03, 0)), (end, (0, .05, 0))], low, elbow=elbow, twist=.35, hips=.08), b)
        c = grown(make, [("take", (T["touch"] + T["shut"]) / 2, "Right", g.at + g.turn @ tip, bread), ("put", T["open"] - .1, "Right", g.at + g.turn @ tip, put)], quick=quick); p, W = with_hand(b, c, "Right", g); t = np.arange(len(p)) / FPS
        W2 = W @ about([1.0, 0, 0], -angle); i, j = int(round(T["shut"] * FPS)), int(round((T["down"] + .03) * FPS)); m = p + np.einsum("tij,j->ti", W, tip); B = W @ W[i].T; m[:i], B[:i], m[j:], B[j:] = m[i], B[i], m[j], B[j]
        lie = about(UP, np.array([yaw]))[0] @ about(UP, np.array([np.pi / 2]))[0]; basket = [things.box((.26, .010, .26), (0, .005, 0), "#8d979e")] + [things.box((.26, .016, .006), (0, .008, s_ * .130), "#8d979e") for s_ in (-1, 1)]; more = [{**q, "points": (np.array(q["points"]) @ about(UP, np.array([1.2]))[0].T + [x_, size[2] - .040, -.01]).round(5).tolist()} for x_ in (-.060, .062) for q in loaf("#b97a32")] + [things.box((size[0] - .012, .030, size[1] - .012), (0, size[2] - .030, 0), "#7c5c39")]
        ends = np.concatenate([np.array(x["points"]) for x in arm_piece()]); o_, z_ = int(T["over"] * FPS), int((T["lift"] + .2) * FPS); c["leans"] = [round(max(0, 1000 * (TOP + .0105 - min(float((p[q, None, 1] + (ends @ M[q].transpose(0, 2, 1))[..., 1]).min()) for q in [slice(o_, z_)] for M in (W, W2)))), 2)]  # the ends stay off the tray
        shape = np.concatenate([np.array(x["points"]) for x in loaf()]); gap = m[0, 1] + float((shape @ (B[0] @ lie).T)[:, 1].min()) - (TOP + .0105); m[:i + 1, 1] -= gap * (1 - np.clip((t[:i + 1] - T["shut"]) / .15 + 1, 0, 1))  # it lies in the tray until the tongs close on it
        fall = m[j, 1] + float((shape @ (B[j] @ lie).T)[:, 1].min()) - (TOP + size[2] - .0145); late = np.maximum(0, t[j:] - T["open"]); m[j:, 1] -= np.clip(4.9 * late ** 2, 0, max(fall, 0)) if fall > 0 else fall * np.minimum(1, late / .1)  # let go, it drops the last bit onto what is in the bag
        c["props"] = {"tongs": {"pieces": arm_piece(), "track": things.rows(p, W), "held": [[0, end, "right"]]}, "jaw": {"pieces": arm_piece("#aab2b7"), "track": things.rows(p, W2)}, "bread": {"pieces": loaf(), "track": things.rows(m, B @ lie)}, "table": counter(b, (basket, tray), (bag(*size) + more, at))[0]}
        c["angle"] = angle.round(4).tolist(); c["far"] = arm_far; c["grips"] = [("Right", "tongs", g, 0, end)]; c["marks"] = T; c["met"] = {}; return c
    return chosen([(s, y) for s in (.40, .55, .75) for y in (-.3, 0.0, .3, .6)], one, ("Right",), T["touch"], T["off"])


def drink(size, color, foam=None):
    out = things.glass(size, .80, color); return out + ([things.tube(size[1] * .93, .014, (0, size[2] * .5 - .020, 0), foam)] if foam else [])


BEND = .28  # how far one bends at the hips to a table, at the least (radians)
HELD, ROUND = (-.20, -.05), -.2  # where the drink is before one goes (across, height between hips and shoulders), and how far it is turned from how it is set down
LOW_GRIPS = [(s, y, bend) for s in (-.75, -.55, -.35, -.15) for y in (-.4, 0.0, .4, .7) for bend in (BEND, .45, .62)]


def over_rim(b, g, size, side="Right"):
    """How far the end of the thumb is above the rim of a glass (metres)."""
    s = grip.skin(b, side); return float((((s.posed(np.asarray(g.shape)) - g.at) @ g.turn)[s.of("Thumb3"), 1]).max()) - size[2] / 2


def glass_grip(b, size, slant, high):
    """The hand round a glass with the thumb across from the fingers and under the rim."""
    def make():
        k = (size[1] - size[0]) / size[2]; r = (size[0] + size[1]) / 2 + k * high; g = shop.round_grip(b, (r - .08 * k, r + .08 * k, .16), slant); g = grip.Grip(g.shape, g.at - g.turn[:, 1] * high, g.turn, g.far, g.told); s = grip.skin(b, "Right"); v = np.asarray(g.shape, float).copy(); q = (s.posed(v) - g.at) @ g.turn; tips = np.mean([q[s.of(f + "3")].mean(0) for f in ("Index", "Middle", "Ring")], 0); root = q[s.of("Thumb1")].mean(0); from_, to = np.arctan2(root[0], root[2]), np.arctan2(-tips[0], -tips[2]); to = from_ + (to - from_ + np.pi) % (2 * np.pi) - np.pi; best = None
        for share in (.35, .7, 1.0):
            for down in (.022, .038):
                a = from_ + share * (to - from_); y = size[2] / 2 - down; r = size[0] + (size[1] - size[0]) * (y / size[2] + .5); target = g.at + g.turn @ np.array([np.sin(a) * r, y, np.cos(a) * r]); w = grip.oppose(s, v, g.far, target, (.2, .7, .3, .1, .5), keep=.010); d = g.far(s.posed(w)); h = grip.Grip(w, g.at, g.turn, g.far, grip.judged(s, w, g.far)); over = over_rim(b, h, size)
                cost = abs(1000 * float(d[s.of("Thumb3")].min())) + 3 * max(0, h.told["poke"] - .5) + 1000 * max(0, over + .004) + .5 * float(np.abs(w[15:17]).sum())
                if best is None or cost < best[0]:
                    best = (cost, h)
        return best[1]
    return kept(b, ("glass", size, slant, high), make)


def halfway(b, g, wide):
    """Between holding and open: how the hand goes from one to the other with nothing going through the thing. Where the open hand has the thumb on the other side of it, the thumb only comes off it a little."""
    def make():
        s = grip.skin(b, "Right"); a, z = np.asarray(g.shape, float), np.asarray(wide, float); on = s.of("Thumb"); xs = (.25, .5, .75, 1.0)
        deep = lambda p, q: max(-1000 * float(g.far(s.posed(p + (q - p) * x))[on].min()) for x in xs); best = None
        for end in (z, None):
            if end is None:  # straightened, and off it by whichever turn of its root takes it farthest at once
                ends = []
                for x in np.arange(-.5, .51, .25):
                    for y in np.arange(-.5, .51, .25):
                        for w in np.arange(-.5, .51, .25):
                            e = z.copy(); e[12:15] = a[12:15] + [x, y, w]; e[15:17] = a[15:17] * .5; ends.append((deep(a, e) - .05 * 1000 * min(.02, float(g.far(s.posed(e))[on].min())), len(ends), e))
                end = min(ends)[2]
            for r in (0, .25, .5, .75, 1.0):
                for e in (0, .5, 1.0):
                    m = a + (end - a) * .4; m[12:15] = a[12:15] + (end - a)[12:15] * r; m[15:17] = a[15:17] + (end - a)[15:17] * e; cost = max(.8, deep(a, m), deep(m, end)) + .1 * (abs(r - .4) + abs(e - .4))
                    if best is None or cost < best[0]:
                        best = (cost, m, end)
            if best[0] < 1.0:
                break
        return best[1], best[2]
    return kept(b, ("halfway", id(g)), make)


def squared(W, from_, to):
    """The turns of a thing that is set down, brought upright by the table under it between two seconds: what it still leans gives way between the fingers, and it is left standing on its whole foot."""
    up = W[-1][:, 1]; axis = np.cross(up, UP); far = np.linalg.norm(axis)
    if far < 1e-9:
        return W
    much = np.clip((np.arange(len(W)) / 30 - from_) / (to - from_), 0, 1); much = much * much * (3 - 2 * much)
    return Rotation.from_rotvec(np.outer(much, axis / far * np.arctan2(far, up @ UP))).as_matrix() @ W


def serve(b, size, pieces, high=.0, saucer=.0):
    """Comes with a drink, leans to the table, sets it down before who sits there, lets go, and stands up again."""
    top = .75; near = b.front(top) + .06 + .3 * b.belly(); spot = np.array([-.06, top + saucer + size[2] / 2 + .001, near + .14]); held = b.before(*HELD, .17 + .12 * b.belly()); held[1] = max(held[1], top + .16); T = {"go": .45, "down": 1.65, "off": 1.95, "back": 3.05, "end": 3.7}; end = T["end"]; hang, H = hanging(b); guest = np.array([.12, 1.15, near + .75])

    def one(slant, yaw, bend, how, quick=False):
        elbow, arc = how; g = glass_grip(b, size, slant, high); wide, come = opened(b, "Right", g, size); mid, wide = halfway(b, g, wide)

        def make(low, off):
            p, F = lying(g, held, yaw + ROUND); q, G = lying(g, spot, yaw, off["put"]); wrist = q - G @ g.at
            return tidy(weighed([(0, 0)], lambda: done(b, end, {"Right": ([Piece(T["go"], T["down"], p, q, F, G, [0, .02, .06], [0, -.09, .02], g.at, CARRY), Piece(T["off"], T["back"], wrist, hang, G, H, -G @ come * .22 + [0, .08, 0], [arc[0], -arc[1], -arc[2]], curve=BACK, when=(.40, 1))],
                                                [(0, g.shape), (T["down"] + .10, g.shape), (T["down"] + .22, mid), (T["off"] + .04, wide), (T["off"] + .30, wide), (T["off"] + .85, "loose"), (end, "loose")])},
                             [(0, (0, .05, 0)), (.15, (0, .05, 0)), (.5, ("at", spot)), (T["off"] + .1, ("at", spot)), (T["off"] + .55, ("at", guest)), (3.0, ("at", guest)), (3.25, (.1, .22, 0)), (end, (0, 0, 0))], .55 * low, elbow=elbow, twist=.12, hips=.05), stoop=[(0, 0), (T["go"], 0), (T["down"], bend + low - .12 * quick), (T["off"] + .1, bend + low - .12 * quick), (T["back"], 0), (end, 0)]), b)
        c = grown(make, [("put", T["down"] + .10, "Right", g.at, spot)], most=.80, quick=quick); z = T["down"] + .10; p, W = shop.going(b, c, "Right", g, None, z); tilt = np.degrees(np.arccos(np.clip(W[:, 1, 1], -1, 1))); c["leans"] = [round(float(tilt[-1]), 2), round(max(0, float(tilt.max()) - 5) / 2, 2)]  # it stands, and nothing is spilt on the way
        W = squared(W, T["down"] - .20, T["down"] + .05)
        c["props"] = {"drink": {"pieces": pieces, "track": things.rows(p, W), "held": [[0, z, "right"]]}, "table": low_table(top, near, [-.06, .14], saucer)}; c["far"] = grip.cone(*size); c["grips"] = [("Right", "drink", g, 0, z)]; c["marks"] = T; c["size"] = list(size); c["met"] = {"set down": [T["down"], c["missed"]["put"]]}; return c
    return chosen(LOW_GRIPS, one, ("Right",), T["go"], T["off"])


def low_table(top, near, at, saucer):
    return {"pieces": ([things.lathe([(1e-5, 0), (.034, 0), (.066, saucer), (.060, saucer), (.040, saucer * .99), (1e-5, saucer * .99)], "#eef0f2", (at[0], 0, at[1]))] if saucer else []) + [things.box((.70, .03, .70), (0, -.015, .35), "#8a6a45"), things.tube(.035, top - .03, (0, -.03 - (top - .03) / 2, .35), "#3a4147"), things.box((.44, .02, .44), (0, -top + .01, .35), "#3a4147")], "track": things.rows([[0, top, near]], np.eye(3))}


def serve_beer(b):
    return serve(b, BEER, drink(BEER, "#e0a020", "#f7f1e0"), .015)


def serve_coffee(b):
    return serve(b, COFFEE, drink(COFFEE, "#3b2212"), .024, .014)


def lean_on(b):
    """Lays a hand on the counter, gives it some weight, talks from there with the weight going over to the other leg and back, takes the hand off again."""
    side, m = "Left", 1.0; _, near, k = counter(b); T = {"go": .40, "touch": 1.30, "off": 4.70, "back": 5.60, "end": 6.0}; end = T["end"]; g = kept(b, "flat", lambda: shop.flat_grip(b, side)); hang, H = hanging(b, side); face = np.array([-.05, b.high + .13, near + .9])

    def one(deep, yaw, out, much, how, quick=False):
        elbow, arc = how; F = about(UP, np.array([yaw]))[0] @ frame([0, 0, 1], [0, -1, 0]); spot = np.array([abs(b.at(side + "Arm")[0]) + out, TOP + .0004, near + deep])

        def make(low, off):
            q = spot + off["lay"] - F @ g.at; t = [(0, 0), (T["touch"], .0), (1.9, 1), (2.6, 1), (3.4, -.55), (3.9, -.5), (4.6, .3), (5.4, 0), (end, 0)]; c = weighed(t, lambda: done(b, end, {side: ([Piece(T["go"], T["touch"], hang, q, H, F, [.4 * b.belly(), arc[1] + 1.0 * b.belly(), .3 * arc[2]], [0, -.05 - .3 * b.belly(), .05], when=(.05, .75)), Piece(T["off"], T["back"], q, hang, F, H, [.3 * b.belly(), .07 + .3 * b.belly(), -.03], [-.3 * b.belly(), -arc[1] - .5 * b.belly(), -.3 * arc[2]], curve=BACK, when=(.3, 1))],
                                    [(0, "loose"), (T["go"] + .2, "loose"), (T["touch"] - .25, SHAPES["open"]), (T["touch"] + .08, g.shape), (T["off"], g.shape), (T["off"] + .5, "loose"), (end, "loose")])},
                             [(0, (0, 0, 0)), (.15, (0, 0, 0)), (.5, ("at", spot)), (1.1, ("at", spot)), (1.6, ("at", face)), (2.6, (-.10, .0, -.05)), (3.3, (.10, .03, .03)), (4.0, ("at", face)), (4.6, ("at", face)), (end, (0, 0, 0))], low, elbow=elbow, twist=.0, hips=.0), aside=.05 * much, tilt=.075 * much); return tidy(c, b, side)
        c = grown(make, [("lay", (T["touch"] + T["off"]) / 2, side, g.at, spot)], quick=quick); c["props"] = {"table": counter(b)[0]}; c["marks"] = T; c["met"] = {"hand on the counter": [3.0, c["missed"]["lay"]]}; c["leans"] = [round(float(np.degrees(np.arccos(np.clip(-c["at"][side][1][int((T["touch"] + .1) * FPS):int((T["off"] - .05) * FPS), 1, 1], -1, 1))).max()), 2)]
        c["laid"] = [side, T["touch"] + .13, T["off"] - .10]; return c  # flat all the while it lies there
    for much in ((1.0, .6), (.35, .2)):  # who cannot keep the hand flat with the weight going over so far lets it go over less
        c = chosen([(d, y, x, m_) for d in (.04, .10, .16) for y in (-.3, -.1, .1, .35) for x in (.04 + round(.9 * b.belly(), 2), .14 + round(.9 * b.belly(), 2)) for m_ in much], one, (side,), T["touch"], T["off"])
        if c["leans"][0] < .4:
            break
    return c


SERVE = {"parleShowId": show_id, "parleOfferTaste": offer_taste, "parleTaste": taste, "parleBreadBag": bread_bag, "parleServeBeer": serve_beer, "parleServeCoffee": serve_coffee, "parleLeanCounter": lean_on}

if __name__ == "__main__":
    import toon_day
    toon_day.main(sys.argv[1:], SERVE)
