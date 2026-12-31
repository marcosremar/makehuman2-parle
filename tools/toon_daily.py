"""
Movements of our own for the things of a day that need a thing or another person: to take a bag from the floor and hang it on the shoulder, to pay with a card,
to shake hands, to open a door. Made as those of `toon_moves` are, from poses and by this file alone, and worked out ON each body.

A movement here also tells where its things are: `props` = {name: {"pieces": [small meshes of `toon_things`], "track": [[x, y, z, qx, qy, qz, qw] a frame, or one for all]}
or {"cords": [[[x, y, z], ...] a frame]}, "held": [[from, to, "left" | "right" | "both" | "shoulder"]]}, in the axes of the person, who stands at the origin.

    python tools/toon_daily.py BODY.glb OUT.json [NAME ...]
    python tools/toon_daily.py --game BODY.glb FOLDER [NAME ...]

Axes: y up, z to the front, the left of the person at +x. Metres, radians, seconds.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_things as things  # noqa: E402
from toon_things import ball, box, rows, tube  # noqa: E402
from toon_moves import for_game as game_files  # noqa: E402
from toon_moves import told_grips  # noqa: E402,F401
from toon_moves import BELLY, CUP, FPS, FRONT, SIDES, UP, Body, Hand, about, counter, drink_cup, frame, gripped, lever_in_hand, lies, lips_at, ready, solve, till, track, unit, with_hand  # noqa: E402,F401

BAG = (.30, .22, .11)  # a cloth bag: wide, high, deep; and how long its handles are from its top
STRAP = .26


def hand_frame(b, clip, s):
    """Where a hand is and how it lies over time: its wrist, and along the fingers, out of the palm, across."""
    n = s + "Hand"; return clip["places"][n], clip["world"][n] @ (b.world[b.of[n]].T @ b.hand[s])


def spot_of(b, clip, s, spot):
    p, F = hand_frame(b, clip, s); return p + F @ np.asarray(spot, float)


def on_bone(b, clip, bone, place):
    """A place that lies on a bone, over time."""
    return clip["places"][bone] + clip["world"][bone] @ (b.world[b.of[bone]].T @ (np.asarray(place, float) - b.at(bone)))


def reached(make, second, most=1.25, steps=12):
    """How deep a movement must go: the least share at which both hands get where they are to be at that second, or from one to another."""
    a, z = (int(x * FPS) for x in (second if isinstance(second, tuple) else (second - .4, second + .2))); fits = lambda u: max(v[a:z + 1].max() for v in make(u)["short"].values()) < .002; low, high = 0.0, most
    if fits(low):
        return low
    if not fits(high):  # out of reach however deep: half way down looks like a person, all the way does not
        return .55 * most
    for _ in range(steps):
        mid = (low + high) / 2; low, high = (low, mid) if fits(mid) else (mid, high)
    return high


def on_bar(g, place, along, f):
    """What the hand of a grip does for its bar to be at `place` and lie `along`, towards the thumb, the fingers pointing as near `f` as they may."""
    return grip.hold(g, place, grip.axes(y=along, z=f))


def hook(b):
    """Where a handle lies in a hand that hangs a bag from its fingers."""
    return gripped(b, "handle").at


# ---- the bag
HOLDS = [-.25, .05, 1]  # the fingers of the hand that holds the strap on the shoulder


def hanging(b, apex, yaw, grasp, start, size=BAG, strap=STRAP):
    """A bag that hangs by its handles from `apex` (T, 3), stands at `start` until `grasp`, swings a little, and goes neither through the ground it stood on nor through the trunk.
    Gives the middle of the bag and its turn."""
    many = len(apex); drop = strap + size[1] / 2; p = np.array(start, float) + [0, size[1] / 2, 0]; v = np.zeros(3); out = np.empty((many, 3)); y = yaw[grasp]; turns = np.empty(many); sub = 8; dt = 1 / FPS / sub
    for i in range(many):
        if i < grasp:
            out[i] = p; turns[i] = y; continue
        for k in range(sub):
            a = apex[i - 1] + (apex[i] - apex[i - 1]) * (k + 1) / sub; far = p - a; force = -9.81 / drop * far * [1, 0, 1] - 3.2 * v; v = v + force * dt; p = p + v * dt; p[1] = max(a[1] - drop * .985, start[1] + size[1] / 2 if a[1] - drop < start[1] + size[1] / 2 and abs(p[0] - start[0]) + abs(p[2] - start[2]) < .3 else -9)
            deep = b.wide_at(p[1]); half = .055 + .06 * abs(np.cos(y)) * (abs(p[0]) > abs(p[2])) + .0 ; w, f, m = deep[0] + half, deep[1] + half, deep[2]
            q = np.array([p[0] / w, (p[2] - m) / f]); r = np.linalg.norm(q)
            if r < 1:
                n = unit(np.array([q[0] / w, 0, q[1] / f])); p = np.array([p[0] / r, p[1], m + (p[2] - m) / r]); v = v - min(0, v @ n) * n
        d = (yaw[i] - y + np.pi) % (2 * np.pi) - np.pi; y += .35 * d; out[i] = p; turns[i] = y
    return gaussian_filter1d(out, .8, axis=0, mode="nearest"), gaussian_filter1d(np.unwrap(turns), 1.5, mode="nearest")


def wide_at(b, y):
    """Half the width of who stands there at a height, half the depth, and its middle: trunk and thighs."""
    if not hasattr(b, "girths"):
        who = np.isin(b.strong, ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg")) & (b.part != "hair"); near = b.points[who]; ys = np.arange(.1, b.high, .04); g = []
        for h in ys:
            q = near[abs(near[:, 1] - h) < .04]; g.append([np.percentile(abs(q[:, 0]), 98), (q[:, 2].max() - q[:, 2].min()) / 2, (q[:, 2].max() + q[:, 2].min()) / 2] if len(q) > 5 else [.15, .1, 0])
        b.girths = ys, np.array(g)
    ys, g = b.girths; return [float(np.interp(y, ys, g[:, k])) for k in range(3)]


Body.wide_at = wide_at


def cords(apex, middle, turn, bar=None, size=BAG, loop=.022):
    """The two handles of a bag, from its top edges to where they hang from: a line of places a frame. `bar`: how they lie in a hand, half as far as they lie in it (T, 3)."""
    W = Rotation.from_matrix(turn); out = []; n = len(apex); over = W.apply(np.tile([loop, 0, 0], (n, 1))) if bar is None else bar; over = over * np.where((over * W.apply(np.tile([1.0, 0, 0], (n, 1)))).sum(1) < 0, -1, 1)[:, None]; aside = unit(np.cross(over, [0, 1, 0])) * .0036
    for z in (-1, 1):
        a, c = (middle + W.apply(np.tile([x * size[0] * .3, size[1] / 2, z * .8 * size[2] / 2], (n, 1))) for x in (-1, 1)); side = aside * np.sign((aside * W.apply(np.tile([0, 0, z * 1.0], (n, 1)))).sum(1))[:, None]
        drop = np.array([0, -.012, 0]) if bar is None else 0; out.append(np.round(np.stack([a, apex - over + side + drop, apex - over * .5 + side, apex + side, apex + over * .5 + side, apex + over + side + drop, c], 1), 4))
    return out


def bag_props(b, clip, grasp, start, yaw0, let_go=None, rest=None):
    """The bag of a movement: it stands, hangs from the right hand from `grasp` on, and from the left shoulder after `let_go`."""
    t = np.array(clip["times"]); n = len(t); g = int(round(grasp * FPS)); own = gripped(b, "handle"); apex, across = with_hand(b, clip, "Right", own); across = across[:, :, 1]; bar = across * b.knuckle * .42; yaw = np.unwrap(np.arctan2(-across[:, 2], across[:, 0])); yaw = yaw + 2 * np.pi * round((yaw0 - yaw[g]) / 2 / np.pi)
    lift = np.array(start, float) + [0, BAG[1] + STAND, 0]; apex[:g] = lift; held = [[grasp, float(t[-1]), "right"]]
    if let_go is not None:
        u = np.clip((t - let_go + .1) / .2, 0, 1)[:, None]; u = u * u * (3 - 2 * u); apex = apex * (1 - u) + rest * u; k = int(round(let_go * FPS)); yaw = np.where(np.arange(n) > k, yaw[k], yaw); held = [[grasp, let_go, "right"], [let_go, float(t[-1]), "shoulder"]]
    middle, y = hanging(b, apex, yaw, g, start); turn = about(UP, y); wide = turn[:, :, 0]; over = np.repeat(wide[g:g + 1] * .05, n, 0); over[g:] = bar[g:] * np.sign((bar[g:] * wide[g:]).sum(1))[:, None]
    if let_go is not None:
        over = over * (1 - u) + wide * .022 * u
    a, c = cords(apex, middle, turn, over)
    return {"bag": {"pieces": [box(BAG, color="#b5523b"), box((BAG[0] * .5, .05, .004), (0, .01, BAG[2] / 2), "#e8d9b0")], "track": rows(middle, turn), "held": held}, "handles": {"cords": [a.tolist(), c.tolist()], "color": "#6e2f22", "radius": .0038}}, apex


STAND = .19  # how high the handles stand over a bag that is not held


def shoulder_top(b, side="Left"):
    """Where a strap lies on a shoulder."""
    s = SIDES[side]; a = b.at(side + "Arm"); x = a[0] - s * .012; near = b.points[(abs(b.points[:, 0] - x) < .015) & (abs(b.points[:, 2] - a[2]) < .03) & (b.points[:, 1] > a[1] - .02) & (b.points[:, 1] < a[1] + .12) & (b.part != "hair")]
    return np.array([x, near[:, 1].max() if len(near) else a[1] + .05, a[2]])


def take_bag(b, top, spot, yaw0, name):
    """Sees the bag, goes down to it, takes it by the handles, brings it before the body, puts the left arm through and pulls it up to the shoulder."""
    start = np.array([spot[0], top, spot[1]]); lift = start + [0, BAG[1] + STAND, 0]; deep = lift[1] < .75; low = .25 if deep else 0; G = 1.35 + low; g = gripped(b, "handle"); left_g = gripped(b, "handle", "Left"); H = g.at; bar0, down = ([.02, .05, 1], [.10, -1, .12]) if deep else ([1, .06, 0], [.10, -.80, .60]); hold0 = lambda p: on_bar(g, p, bar0, down)
    hips = b.at("Hips")[1]; hip_x = b.wide_at(hips)[0]; tip = np.array([hip_x + .03, hips + .13, b.front(hips + .13) + .03]); tip2 = tip + [.05, .03, .06]; lie = b.at("LeftHandMiddle1") - b.at("LeftHand"); own = np.array([b.knuckle * 1.75, 0, 0])
    lf, lp = [-.12, .12, 1], [-1, -.15, 0]; rest = shoulder_top(b); A, B, C = G + 1.15 + .3 * deep, G + 1.75 + .3 * deep, G + 2.35 + .3 * deep; end = C + 1.6; at = lambda p, *k: (np.asarray(p, float), *k)

    def make(u, arm=None, strap=rest + [.03, -.18, .09], line=np.array([-.1, 1, -.25])):
        left = [(0, None), (G + .1, None), (A - .1, tip, lf, lp, own), (A + .2, tip2, lf, lp, own), (B + .1, tip2 + [.03, -.02, .01], [.0, .05, 1], lp, own), (C, tip2 + [.03, -.01, -.02], [-.05, .15, 1], lp, own)]
        left += [(C + .75, *on_bar(left_g, strap, line, HOLDS)), (end, *on_bar(left_g, strap + [0, .002, 0], line, HOLDS))]
        lay = ([.88, .45, -.12], [.35, -.75, -.5]); over = arm or [tip + [0, .06, .07], tip2 + [.01, .06, -.10], rest + [.05, .05, .08], rest + [0, .015, .005]]
        side = [-hip_x - .10, b.high - .36, .20]; right = [(0, None), (.3 + .15 * deep, None), (G - .3 + .06 * deep, *hold0(lift + [0, .07, 0])), (G, *hold0(lift)), (G + .12, *hold0(lift + [0, .004, 0]))]
        if deep:
            right += [(G + .85, side, [.25, -.75, .55], [.8, -.5, -.2], H)]
        right += [(A, over[0] + [0, .02, .03], [.55, .05, .8], [0, -1, .1], H), (A + .3, over[1], [.62, .05, .75], [0, -1, .1], H), (B + .1, over[2], [.85, .15, .4], [0, -1, .15], H), (C, over[3], *lay, H), (C + .12, over[3], *lay, H), (C + .3, over[3] + [-.03, .05, .06], [.8, .5, .2], [.4, -.6, -.7], H), (C + .65, b.before(-.12, .62, .12), [.55, -.2, .8], [.5, -.6, -.5], H), (C + 1.3, None), (end, None)]
        d = .42 * u; e = .85 * u; still = [(0, 0), (.35, 0), (G, 1), (G + .15, 1), (G + .95, 0), (end, 0)]; way = np.sign(spot[0]) * min(1, abs(spot[0]) / .3) * u
        return solve(b, end, {"Right": Hand(right, [(0, "loose"), (G - .5, ready(g, .2)), (G - .16, ready(g, .35)), (G + .04, g.shape), (C + .08, g.shape), (C + .3, ready(g, .3)), (C + .9, "loose"), (end, "loose")], elbow=(.6, -.8, -.25), bulge=.03 + .5 * BELLY * b.belly()),
                               "Left": Hand(left, [(0, "loose"), (A - .3, "loose"), (A, "flat"), (C, "loose"), (C + .5, ready(left_g, .4)), (C + .85, left_g.shape), (end, left_g.shape)], elbow=(.4, -.6, -.9), bulge=.03)},
                     stoop=[(k, e * .55 * v) for k, v in still], bend=[(k, e * .5 * v + (.05 if k == G + .95 else 0)) for k, v in still], tilt=[(k, -.16 * way * v) for k, v in still], twist=[(0, 0), (.4, 0), (G, .35 * u + .06), (G + .9, .04), (A, .32), (B, .28), (C, .22), (C + .9, 0), (end, 0)],
                     hips=[(k, (.10 * way * v, -d * v, -.13 * u * v)) for k, v in still[:-1]] + [(A, (-.01, -.004, 0)), (C, (.018, -.004, 0)), (end, (.012, 0, 0))],
                     look=[(0, (0, 0, 0)), (.35, ("at", start + [0, .25, 0])), (G + .1, ("at", lift)), (G + .8, ("at", tip + [-.1, 0, .1])), (A + .2, ("at", tip2)), (C - .1, ("at", rest + [.1, -.02, .25])), (C + .35, ("at", rest + [.1, -.1, .3])), (C + 1.0, (0, 0, 0)), (end, (0, 0, 0))], seed=21, after=.1)
    u = reached(make, G, steps=6); clip = make(u)
    strap, line = rest + [.03, -.18, .09], np.array([-.1, 1, -.25])
    for _ in range(3):  # the strap goes over the arm where the arm is by then
        hand = lambda t, k: clip["places"]["LeftHand"][int(t * FPS)]; elbow = lambda t: clip["places"]["LeftHand"][int(t * FPS)] * .45 + clip["places"]["LeftArm"][int(t * FPS)] * .55 + [.02, -.05, 0]
        F = lambda t: hand_frame(b, clip, "Left")[1][int(t * FPS)][:, 0]; hung = on_bone(b, clip, "LeftShoulder", rest)
        clip = make(u, [hand(A, 0) + F(A) * (b.knuckle * 1.9 + .05) + [0, .045, 0], hand(A + .3, 0) + F(A + .3) * .02 + [0, .075, 0], elbow(B + .1) + [0, .10, .02], hung[int(C * FPS)] + [0, .012, 0]], strap, line)
        clip["props"], apex = bag_props(b, clip, G, start, yaw0, C + .15, on_bone(b, clip, "LeftShoulder", rest) - [0, .006, 0]); k = [np.array(x)[int((C + .9) * FPS)] for x in clip["props"]["handles"]["cords"]]; k = (k[0] + k[1]) / 2; ahead = max((0, 6), key=lambda j: k[j][2]); near = k[1 if ahead == 0 else 5]; strap = near + (k[ahead] - near) * .62; line = unit(near - k[ahead])
    clip["met"] = {"bag": [G, float(1000 * np.linalg.norm(spot_of(b, clip, "Right", H)[int(round(G * FPS))] - lift))]}; clip["grips"] = [("Right", "handles", g, G + .1, C + .05), ("Left", "strap", left_g, C + .95, end)]
    clip["depth"] = float(u)
    if top > .1:
        size = (.44, .04, .40) if top < .7 else (.9, .04, .45); clip["props"]["seat" if top < .7 else "counter"] = {"pieces": [box(size, (0, -.02, 0), "#8a6a45")] + ([box((.035, top - .04, .035), (x * .19, -.04 - (top - .04) / 2, z * .17), "#6b5034") for x in (-1, 1) for z in (-1, 1)] if top < .7 else [box((.86, top - .04, .40), (0, -.04 - (top - .04) / 2, .01), "#6d7f86")]), "track": rows([start + [0, 0, .02 + (0 if top < .7 else .06)]], np.eye(3))}
    return clip


def bag_floor(b):
    return take_bag(b, 0.0, (-b.wide_at(.3)[0] - .16, .17), -np.pi / 2, "floor")


def bag_chair(b):
    return take_bag(b, .46, (-.10, b.front(.75) + .27), 0.0, "chair")


# ---- the card
def pay(b, tap):
    """Card out of the pocket, into the machine or over it, the number typed, a look at the seller, card back into the pocket."""
    top = .98; lean = .06; yaw = .38; R = about(UP, np.array([yaw]))[0]; near = b.front(top) + .07; stand = .8 * max(0, .42 - b.reach); c = np.array([-.13, top + .055 + stand, near + .27 - .55 * max(0, .46 - b.reach)]); n = R @ np.array([0, np.cos(lean), -np.sin(lean)]); d = R @ np.array([0, -np.sin(lean), -np.cos(lean)]); long = .170
    y = b.at("Hips")[1] - .01; rim, way = b.around(y, 1.15); down = [-.02, -1, .42]; half = [.08, -.75, .65]; T = b.tip("Right", "open", "Middle"); inner = -way; tips = np.array([T[0], T[1] + .004, 0]); dip = rim + way * .012
    g = gripped(b, "card"); card = g.at; far = .043; slot = c + d * (long / 2); sunk = .020; to = lies(n, -d); inn = slot + d * (far - sunk); out = slot + d * (far + .045); push = lambda p: grip.hold(g, p, to); free = lambda p: grip.hold(g, p, lies([.25, 1, 0], [.55, 0, .85]))
    over = c + n * .046 + np.array([-.030, 0, 0]) - d * .035; tapped = lambda p: grip.hold(g, p, lies([.30, 1, .02], [.80, -.26, .52])); I = b.tip("Right", "point"); fk, pk = [.20, -.62, .78], [.05, -.78, -.62]; key = lambda i, j: c + n * .0245 + d * (.028 + .0165 * j) + R @ np.array([(1 - i) * .018, 0, 0])
    right = [(0, None), (.25, None), (.85, dip + [0, .06, -.02] + way * .035, half, inner, tips), (1.15, dip - [0, .055, 0], down, inner, tips), (1.35, dip - [0, .06, 0], down, inner, tips), (1.7, dip + [0, .07, .03] + way * .05, [.1, -.6, .8], inner, tips)]; shape = [(0, "loose"), (.55, "loose"), (.85, "flat"), (1.2, "flat"), (1.42, ready(g, .8)), (1.75, g.shape)]; start = np.array([c[0] - .04, c[1] + .09, near + .06])
    if tap:
        W = 4.0; right += [(2.15, *free(start)), (2.55, *tapped(over + n * .03)), (2.8, *tapped(over)), (3.7, *tapped(over + [0, .003, 0]))]; look = [(2.0, ("at", c)), (2.75, ("at", c)), (3.05, (0, -.02, 0)), (3.55, ("at", c)), (3.8, (0, .02, .03))]; stays = []; taps = {"card": [2.8, 3.7]}
    else:
        right += [(2.2, *push(start)), (2.6, *push(out)), (2.9, *push(inn)), (3.02, *push(inn))]; t = 3.55; stays = [3.02]; shape += [(3.0, g.shape), (3.12, ready(g, .6)), (3.4, "point")]
        for i, j in ((0, 0), (2, 1), (1, 2), (1, 0)):
            k = key(i, j); right += [(t, k + n * .022, fk, pk, I), (t + .10, k - n * .002, fk, pk, I), (t + .16, k - n * .002, fk, pk, I)]; t += .32
        right += [(t, key(1, 1) + n * .035 + d * .02, fk, pk, I), (t + .75, key(1, 1) + n * .037 + d * .025, fk, pk, I), (t + 1.1, *push(inn + d * .030 + n * .012)), (t + 1.25, *push(inn)), (t + 1.34, *push(inn)), (t + 1.7, *push(out))]; shape += [(t + .1, "point"), (t + .7, ready(g, .5)), (t + 1.1, ready(g, .6)), (t + 1.28, g.shape)]; stays.append(t + 1.30)
        look = [(2.1, ("at", slot)), (3.1, ("at", c)), (t - .1, ("at", c)), (t + .25, (0, -.02, 0)), (t + .7, (0, .01, .03)), (t + 1.0, ("at", slot)), (t + 1.6, ("at", slot))]; W = t + 1.85; taps = {"card": [2.95, 3.01], "key": [3.68, 4.0, 4.32, 4.64]}
    right += [(W + .35, dip + [0, .09, .03] + way * .05, [.1, -.65, .75], inner, tips), (W + .7, dip - [0, .045, 0], down, inner, tips), (W + .9, dip - [0, .055, 0], down, inner, tips), (W + 1.2, dip + [0, .06, .01] + way * .04, half, inner, tips), (W + 1.75, None), (W + 2.0, None)]; end = W + 2.0; shape += [(W + .2, g.shape), (W + .7, ready(g, .8)), (W + .9, "flat"), (W + 1.2, "flat"), (W + 1.6, "loose"), (end, "loose")]
    pocket = (-.52, .50, -.02); look = [(0, (0, 0, 0)), (.4, pocket), (1.2, pocket), (1.6, pocket)] + look + [(W + .5, pocket), (W + .95, pocket), (W + 1.5, (0, 0, 0)), (end, (0, 0, 0))]
    left = [(0, None), (1.6, None), (2.4, [b.at("LeftArm")[0] + .11, top + .012, near + .07], [-.25, -.05, 1], [0, -1, 0], [b.knuckle * .9, .024, 0]), (W, [b.at("LeftArm")[0] + .11, top + .012, near + .07], [-.25, -.05, 1], [0, -1, 0], [b.knuckle * .9, .024, 0]), (W + .8, None), (end, None)]
    clip = lambda u: solve(b, end, {"Right": Hand(right, shape, elbow=(.5, -1, -.45), bulge=.03 + .5 * BELLY * b.belly()), "Left": Hand(left, [(0, "loose"), (2.0, "loose"), (2.4, "flat"), (W, "flat"), (W + .6, "loose")], elbow=(.6, -1, -.4), bulge=.03)}, look=look,
                 tilt=[(0, 0), (.5, 0), (1.2, -.05), (1.8, 0), (W + .3, 0), (W + .8, -.05), (W + 1.5, 0), (end, 0)], bend=[(0, 0), (1.8, .01), (2.6, .07 + .3 * u), (W - .2, .06 + .3 * u), (W + .5, 0), (end, 0)], hips=[(0, (0, 0, 0)), (1.2, (.018, -.004, 0)), (2.6, (.01, -.004 - .01 * u, .02 + .04 * u)), (W, (.012, -.004 - .01 * u, .02 + .04 * u)), (W + .9, (.018, -.004, 0)), (end, (0, 0, 0))], twist=[(0, 0), (1.2, -.08), (2.4, .02), (W, .02), (W + .8, -.08), (end, 0)], seed=23, after=.12)
    u = reached(clip, (2.6, W - .15), 1.4, 6); clip = clip(u); clip["depth"] = u
    m = len(clip["times"]); t = np.array(clip["times"]); H, F = hand_frame(b, clip, "Right"); place, turn = with_hand(b, clip, "Right", g); inpocket = (t < 1.38) | (t > W + .82); place[inpocket] = rim - way * .02 - [0, .09, 0]; held = [[1.38, W + .82, "right"]]
    if stays:
        for k, (x, y) in enumerate(((2.62, stays[0]), (t[a_ := int(round(stays[1] * FPS))], t[a_] + .32))):  # in the slot it lies as the slot does: it turns a little between the fingers
            u = np.clip((t - x) / (y - x), 0, 1) if k == 0 else 1 - np.clip((t - x) / (y - x), 0, 1); u = u * u * (3 - 2 * u); u[(t > 4) if k == 0 else (t < 4)] = 0; rel = Rotation.from_matrix(to @ np.swapaxes(turn, 1, 2)).as_rotvec(); near_ = np.linalg.norm(rel, axis=1) < .6
            mid = place + turn @ np.array([0, 0, .0428 - .033]); u = u * near_; turn = Rotation.from_rotvec(rel * u[:, None]).as_matrix() @ turn; place = mid - turn @ np.array([0, 0, .0428 - .033]); place = place + ((inn - place) @ n * u)[:, None] * n
        a, z = (int(round(x * FPS)) for x in stays); place[a:z] = place[a]; turn[a:z] = turn[a]; held = [[1.38, stays[0], "right"], [stays[1], W + .82, "right"]]
    base = about(np.array([1.0, 0, 0]), np.array([-lean]))
    clip["props"] = {"card": {"pieces": things.card(), "track": rows(place, turn), "held": held}, "machine": till(c, yaw, lean, stand), "counter": counter(top, near)}; clip["grips"] = [("Right", "card", g, a, z) for a, z in ([(1.9, W + .2)] if tap else [(1.9, 2.95), (stays[1] + .05, W + .2)])]
    if tap:
        clip["met"] = {"card over machine": [2.8, float(1000 * abs((place[int(3.2 * FPS)] - over) @ n))]}
    else:
        edge = place + turn @ np.array([0, 0, -.0428]); clip["met"] = {"card in slot": [2.95, float(1000 * np.linalg.norm(np.cross(edge[int(2.98 * FPS)] - slot, d)))], "finger on keys": [3.68, float(max(1000 * np.linalg.norm(spot_of(b, clip, "Right", I)[int(round((3.68 + .32 * k) * FPS))] - key(*q)) for k, q in enumerate(((0, 0), (2, 1), (1, 2), (1, 0)))))]}
    return clip


# ---- the door
def door(b, pull):
    """Reaches the handle, presses it, opens. A door that opens to who stands there turns on their right and they stay; one that opens away turns on their left and they go one step with it.
    Nobody goes through the leaf. Pulled, its edge sweeps by whoever stands there: they let go while the arm is still before it, and the hand is back at their side, farther from the hinge than the leaf is wide,
    before it comes by. Pushed, the foot on the side of the handle goes first, where the door is open widest, and the one by the hinge only when it is nearly all open."""
    high, wide, back = 1.02, .80, .07; z = (.62 if pull else .56) - .75 * (1 - min(1, b.reach / .46)); hx = -.24 * min(1, b.reach / .46) if pull else -.23; side = -1.0 if pull else 1.0; hinge = np.array([hx + side * (wide - back), 0, z])
    if pull:  # who has short arms stands near the door: hinge and door go so far off that the edge comes by the right foot, as it is shod, and the hand that hangs
        low = b.high - .975 * b.reach; stand = b.points[np.isin(b.strong, ("RightFoot", "RightToeBase", "RightLeg"))]; stand = np.concatenate([stand, [[-b.side(low - .1, low + .22) - .11, low, .07]]])
        for _ in range(4):
            way = (hinge - stand) * [1, 0, 1]; far = np.linalg.norm(way, axis=1); k = int(far.argmin()); hinge = hinge + way[k] / far[k] * max(0, wide + .045 - far[k])
        hx, z = hinge[0] + wide - back, hinge[2]
    lever = .062; off = .058
    most, held = (1.0, .40 * min(1, b.reach / .46)) if pull else (1.05, .56); end = 4.3 if pull else 4.3; leave = 2.25 if pull else 2.45; t = np.arange(int(round(end * FPS)) + 1) / FPS
    go = track([(0, 0), (1.35, 0), (1.55, .05), (leave, held), (3.60, most * .95), (4.05, most), (end, most)] if pull else [(0, 0), (1.35, 0), (1.6, .09), (leave, held), (3.2, most * .95), (3.8, most), (end, most)], t, .06)[:, 0]; press = track([(0, 0), (1.05, 0), (1.32, .36 if pull else .46), (1.7, .36 if pull else .46), (2.15, 0), (end, 0)], t, .04)[:, 0]
    # the handle in the door's own axes, the hinge at the origin; the door opens to -z of who pulls, to +z of who pushes
    turn = about(UP, go); own = np.array([hx, high, z - off]) - hinge; grip_at = lambda i: hinge + turn[i] @ (own + np.array([side * lever * np.cos(press[i]), -lever * np.sin(press[i]), 0]))
    g = gripped(b, "lever"); H = g.at; near = grip_at(0)

    miss = np.zeros((len(t), 3))

    def on(i, off=(0, 0, 0), dip=.30):  # the hand goes with the lever: it turns with the door and tips as it is pressed
        R = turn[i]; return on_bar(g, grip_at(i) + miss[i] + np.array(off), R @ np.array([np.cos(press[i]), -side * np.sin(press[i]), 0]), R @ np.array([.05, -dip - .2 * press[i], 1]))
    steps = np.arange(1.12, leave + .07, 1 / 15)

    OFF = ((.17, [0, .035, -.02], .6), (.30, [.02, .01, -.09], .8), (.42, [.07, -.10, -.13], 1.2))  # how a hand comes off a handle that comes after it: up and over the bar, the fingers down so that they stay out of the leaf, then back and past its edge

    def reach():
        right = [(0, None), (.25, None), (.8, *on(0, [0, .055, -.045])), (1.02, *on(0))]
        i = int(round(steps[-1] * FPS)); return right + [(x, *on(int(round(x * FPS)))) for x in steps] + ([(leave + x, *on(j, turn[j] @ off, dip)) for x, off, dip in OFF for j in [int(round((leave + x) * FPS))]] + [(leave + .80, None), (end, None)] if pull else [(leave + .28, *on(i, [0, .05, -.04])), (leave + .95, None), (end, None)])
    look = [(0, (0, 0, 0)), (.4, ("at", near)), (1.3, ("at", near + [0, .1, 0])), (2.0, (0, .02, 0)) if not pull else (2.0, ("at", grip_at(int(2.3 * FPS)) + [.2, .25, .2])), (end - .6, (0, 0, 0)), (end, (0, 0, 0))]
    step = 0 if pull else z - .06; feet = None if pull else {"Right": [(0, (0, 0), 0, 0), (1.55, (0, 0), 0, 0), (2.2, (.07, step), 0, 0), (end, (.07, step), 0, 0)], "Left": [(0, (0, 0), 0, 0), (2.2, (0, 0), 0, 0), (2.5, (0, 0), 0, .30), (3.1, (.07, step), 0, 0), (end, (.07, step), 0, 0)]}

    hold = [(1.1, g.shape), (leave + .04, g.shape)]

    def make(u):
        if pull:
            hips = [(0, (0, 0, 0)), (.9, (-.02 - .05 * u, -.004 - .03 * u, .03 + .06 * u)), (1.35, (-.02 - .05 * u, -.004 - .03 * u, .03 + .06 * u)), (2.35, (.02 - .05 * u, -.012 - .02 * u, -.075 + .12 * u)), (2.75, (.02, -.012, -.07 + .06 * u)), (end, (0, 0, 0))]; bend = [(0, 0), (.95, .05 + .3 * u), (1.35, .05 + .3 * u), (2.35, .3 * u), (3.0, 0), (end, 0)]; twist = [(0, 0), (.95, .06 + .4 * u), (1.35, .05 + .4 * u), (2.35, -.22 + .45 * u), (2.75, -.20 + .30 * u), (3.4, -.05), (end, 0)]
        else:
            # who has short arms brings the shoulder to the handle, and not the head, which would go through the leaf: turned and tipped to that side, with the knees a little bent
            hips = [(0, (0, 0, 0)), (.9, (-.02 - .05 * u, -.004 - .06 * u, .02 + .05 * u)), (1.5, (.035 - .05 * u, -.012 - .06 * u, .05 + .04 * u)), (2.2, (.045 - .05 * u, -.030 - .06 * u, .30 - .16 * u)), (2.45, (.04 - .05 * u, -.02 - .06 * u, .15 - .08 * u + step * .42)), (2.8, (.035, -.010, step * .84)), (3.1, (.06, -.006, step)), (end, (.07, 0, step))]
            bend = [(0, 0), (.95, .04 + .2 * u), (1.5, .07 + .2 * u), (2.4, .06 + .2 * u), (2.9, .06), (3.3, .02), (end, 0)]; twist = [(0, 0), (.95, .05 + .3 * u), (1.5, .08 + .3 * u), (2.45, .16 + .3 * u), (3.4, .02), (end, 0)]
        stoop = [(0, 0), (.95, .25 * u), (1.35, .25 * u), (2.35, .22 * u), (3.0, 0), (end, 0)] if pull else [(0, 0), (.95, .2 * u), (2.4, .2 * u), (3.1, 0), (end, 0)]; tilt = [(0, 0)] if pull else [(0, 0), (.95, .25 * u), (2.4, .25 * u), (3.1, 0), (end, 0)]
        return solve(b, end, {"Right": Hand(reach(), [(0, "loose"), (.5, "loose"), (.8, ready(g, .25)), (.98, ready(g, .4)), *hold, (leave + .22, ready(g, .25)), (leave + .8, "loose"), (end, "loose")], elbow=(.7, -.9, -.45) if pull else (.45, -1, -.35), bulge=.03), "Left": Hand([(0, None)], [(0, "loose")], aside=None if pull else track([(0, 0), (2.1, 0), (2.7, .02), (3.1, .02), (3.8, 0), (end, 0)], t, .1)[:, 0])}, look=look, hips=hips, bend=bend, stoop=stoop, tilt=tilt, twist=twist, feet=feet, seed=31, after=.14)
    skin = grip.skin(b, "Right"); palm = skin.of("")

    def sunk(clip):  # how far the bar is in the palm, which the wrist does not let turn all the way with it: the hand comes off it by that much
        out = np.zeros((len(t), 3)); F = hand_frame(b, clip, "Right")[1]
        for k in range(31, int(leave * FPS) + 3):
            H_, T = in_hand(clip, k); out[k] = F[k][:, 1] * max(0, -.0004 - float(grip.placed(grip.bar(.010), H_, T)(skin.posed(clip["shape"]["Right"][k]))[palm].min()))
        return out

    def in_hand(clip, k):
        return lever_in_hand(b, {**clip, "props": {"lever": {"toward": side, "track": handle}}}, k)
    handle = rows(hinge + np.einsum("tij,j->ti", turn, own), turn @ about(FRONT, -side * press))
    away = np.zeros((len(t), 3)); u = reached(lambda u: {"short": {"Right": make(u)["short"]["Right"]}}, (1.0, leave), 1.2, 6); clip = make(u)
    for fit in (0, 0, 1, 0, 1, 0):  # the hand a hair behind the handle, as the door moves: made up for; and the handle turns a little in the hand: the fingers go with it, and the skin of the palm with them
        if fit:
            hold[:] = []; now = grip.flat(g.shape)
            for x in np.arange(1.1, leave, 1 / 15):  # the thumb goes on from where it was: looked for anew each time it changed sides, and went through the bar on its way
                now = grip.again(skin, np.concatenate([grip.flat(g.shape)[:12], now[12:]]), grip.placed(grip.bar(.010), *in_hand(clip, int(round(x * FPS))))); hold.append((x, now))
            hold.append((leave + .07, hold[-1][1]))
        away += sunk(clip); way = spot_of(b, clip, "Right", H) + away; miss[31:int(leave * FPS) + 3] += np.array([grip_at(k) - way[k] for k in range(31, int(leave * FPS) + 3)]); clip = make(u)
    clip["depth"] = u; s = side; leaf = "#7a4f2e"; spin = about(FRONT, -s * press)
    at = hinge + np.einsum("tij,j->ti", turn, own); W = turn @ spin
    clip["props"] = {"door": {"pieces": [box((wide, 2.05, .04), (-s * wide / 2, 1.025, .02), leaf), box((wide * .62, .7, .006), (-s * wide / 2, 1.5, -.002), "#915f38"), box((wide * .62, .6, .006), (-s * wide / 2, .55, -.002), "#915f38"), box((.045, .20, .008), (hx - hinge[0], high - .02, -.004), "#b9bcc0")], "track": rows(np.repeat(hinge[None], len(t), 0), turn)},
                     "lever": {"toward": float(s), "pieces": [tube(.009, off, (0, 0, off / 2), "#d6d8db", "z"), tube(.010, .125, (s * .0575, 0, 0), "#d6d8db", "x")], "track": rows(at, W)},
                     "wall": {"pieces": [box((.09, 2.06, .10), (hinge[0] + s * .045, 1.03, z + .03), "#e9e6df"), box((.09, 2.06, .10), (hinge[0] - s * (wide + .045), 1.03, z + .03), "#e9e6df"), box((wide + .18, .09, .10), (hinge[0] - s * wide / 2, 2.105, z + .03), "#e9e6df")], "track": rows([[0, 0, 0]], np.eye(3))}}
    path = spot_of(b, clip, "Right", H); clip["met"] = {"hand on handle": [1.02, float(max(1000 * np.linalg.norm(path[k] - grip_at(k)) for k in range(int(1.05 * FPS), int(leave * FPS))))]}; clip["grips"] = [("Right", "lever", g, 1.2, leave - .03)]; clip["moved"] = [0 if pull else .07, step]
    return clip


# ---- two people. Everybody goes to the same place, so that any two who did it on their own bodies meet: the other stands `APART` in front, turned to them.
APART, SHAKE = .80, np.array([-.06, 1.05, .40])


def shake_hands(b):
    """The hand out to who stands in front, palm to palm, three shakes, the eyes on the other's."""
    f, p = [.30, -.42, 1], [1, -.05, -.30]; g = gripped(b, "clasp"); grip = g.at; at = SHAKE; keys = [(0, None), (.25, None), (.85, at + [-.028, -.01, -.03], f, [1, .05, -.3], grip), (1.02, at, f, p, grip)]
    for k, (t, y) in enumerate(((1.20, .024), (1.38, -.022), (1.56, .020), (1.74, -.018), (1.92, .010), (2.08, 0))):
        keys.append((t, at + [0, y, 0], [.30, -.42 + 2.2 * y, 1], p, grip))
    keys += [(2.25, at, f, p, grip), (2.45, at + [-.035, -.005, -.05], f, [1, .05, -.3], grip), (3.15, None), (3.5, None)]

    def make(u):
        return solve(b, 3.5, {"Right": Hand(keys, [(0, "loose"), (.4, "loose"), (.75, ready(g, .15)), (.98, ready(g, .3)), (1.15, g.shape), (2.20, g.shape), (2.4, ready(g, .15)), (3.0, "loose"), (3.5, "loose")], elbow=(.15, -1, -.6), bulge=.03 + .5 * BELLY * b.belly())},
                     look=[(0, (0, 0, 0)), (.3, (0, .10, 0)), (.75, (0, .12, 0)), (1.1, (0, -.02, 0)), (1.4, (0, .10, .02)), (1.7, (0, -.02, .03)), (2.3, (0, 0, .02)), (3.5, (0, 0, 0))],
                     bend=[(0, 0), (.95, .04 + .30 * u), (2.2, .03 + .30 * u), (3.0, 0), (3.5, 0)], stoop=[(0, 0), (.95, .10 * u), (2.2, .10 * u), (3, 0), (3.5, 0)], twist=[(0, 0), (.95, .06 + .28 * u), (2.2, .06 + .28 * u), (3, 0), (3.5, 0)], hips=[(0, (0, 0, 0)), (.95, (-.012, -.004 - .01 * u, .015 + .05 * u)), (2.2, (-.012, -.004 - .01 * u, .012 + .05 * u)), (3.1, (0, 0, 0)), (3.5, (0, 0, 0))], seed=41, after=.12)
    u = reached(make, (1.0, 2.25), 1.6, 6); clip = make(u); clip["depth"] = u; clip["partner"] = {"clip": "parleShakeHands", "at": [2 * SHAKE[0], APART], "turn": float(np.pi)}; way = spot_of(b, clip, "Right", grip); clip["met"] = {"palm to the meeting place": [1.02, float(1000 * np.linalg.norm(way[int(round(1.02 * FPS))] - at))]}; clip["grips"] = [("Right", "hand", g, 1.15, 2.2)]; clip["palm"] = np.round(way, 4).tolist(); return clip


# ---- behind the counter and before it
TOP = .90  # a counter to work at


def table(b, top, near, wide=1.2):
    return {"pieces": [box((wide, .04, .5), (0, -.02, .25), "#8a6a45"), box((wide - .04, top - .04, .44), (0, -.04 - (top - .04) / 2, .27), "#5f7f86")], "track": rows([[0, top, near]], np.eye(3))}


def lying(t, clip, b, s, spot, turn, before, after, take, leave, fall=0.0):
    """A thing that lies at `before`, goes with the hand from `take` to `leave` and lies at `after` then; `fall`: how long it is in the air."""
    H, F = hand_frame(b, clip, s); place = H + F @ np.asarray(spot, float); W = F @ turn; a, z = int(round(take * FPS)), int(round(leave * FPS)); place[:a] = before; q = Rotation.from_matrix(W); upright = np.eye(3)
    out = np.empty_like(W); out[:a] = upright; ease = lambda u: float(np.clip(u, 0, 1)) ** 2
    from scipy.spatial.transform import Slerp
    for i in range(a, len(t)):
        if i <= z:
            u = min(1.0, (i - a) / 5); out[i] = Slerp([0, 1], Rotation.from_matrix(np.stack([upright, W[i]])))(u).as_matrix(); place[i] = place[i] * 1.0
        else:
            u = ease((i - z) / max(1, fall * FPS)); place[i] = place[z] * (1 - u) + np.asarray(after) * u; out[i] = Slerp([0, 1], Rotation.from_matrix(np.stack([W[z], upright])))(u).as_matrix()
    return place, out


def into_bag(b):
    """A can from the counter into the bag that the other hand holds open."""
    near, k = edge(b); r, h = .033, .115; w, d, deep = .24, .24, .15; bag = np.array([.10, TOP, near + .17]); can = np.array([-.20, TOP + h / 2, near + .15 * k]); rim = TOP + d; G = np.array([.072 * b.knuckle / .096, .036 + r * .2, -.030]); f, p = [.25, -.08, 1], [1, 0, -.25]; over = np.array([bag[0], rim + .10, bag[2] + .01]); fi, pi = [.15, -.62, .75], [1, -.02, -.2]
    L = np.array([b.knuckle * .85, b.palm() + .003, 0]); left_at = np.array([bag[0] + deep / 2, rim - .055, bag[2] - .02]); lf, lp = [-.20, .12, 1], [-1, 0, -.2]; end = 4.0; back = 1.0
    right = [(0, None), (.3, None), (.85, can + [-.05, .02, -.03], f, p, G), (1.05, can, f, p, G), (1.2, can, f, p, G), (1.6, (can + over) / 2 + [0, .10, -.02], [.25, -.2, 1], p, G), (2.05, over, fi, pi, G), (2.35, over - [0, .085, 0], fi, pi, G), (2.5, over - [0, .088, 0], fi, pi, G), (2.85, over + [-.07, .02, -.07], fi, pi, G), (3.6, None), (end, None)]
    left = [(0, None), (.8, None), (1.6, left_at, lf, lp, L), (2.65, left_at, lf, lp, L), (3.6, None), (end, None)]
    def make(u):
        return solve(b, end, {"Right": Hand(right, [(0, "loose"), (.5, "loose"), (.85, "round"), (1.0, "round"), (1.12, "cup"), (2.42, "cup"), (2.6, "open"), (3.4, "loose"), (end, "loose")], elbow=(.6, -.9, -.3), bulge=.03 + .5 * BELLY * b.belly()), "Left": Hand(left, [(0, "loose"), (1.2, "loose"), (1.6, "open"), (2.9, "open"), (3.5, "loose"), (end, "loose")], elbow=(.7, -.8, -.3), bulge=.03)},
                     look=[(0, (0, 0, 0)), (.35, ("at", can)), (1.15, ("at", can)), (1.7, ("at", bag + [0, d, 0])), (2.6, ("at", bag + [0, d, 0])), (3.3, (0, 0, 0)), (end, (0, 0, 0))], bend=[(0, 0), (1.0, .06 + .25 * u), (1.6, .03 + .2 * u), (2.3, .06 + .3 * u), (2.8, .05 + .2 * u), (3.6, 0), (end, 0)], twist=[(0, 0), (1.0, -.04), (2.2, .10), (3.5, 0), (end, 0)],
                     hips=[(0, (0, 0, 0)), (1.0, (-.022, -.004, .01 + .03 * u)), (2.3, (.02, -.004, .01 + .03 * u)), (3.5, (0, 0, 0)), (end, (0, 0, 0))], seed=51, after=.12)
    u = reached(make, (1.0, 2.8), 1.5, 6); clip = make(u); clip["depth"] = u; t = np.array(clip["times"]); T = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]]); place, turn = lying(t, clip, b, "Right", G, T, can, bag + [0, .006 + r, 0], 1.12, 2.5, .17); paper = "#c79a63"
    clip["props"] = {"can": {"pieces": [tube(r, h, color="#c0392b"), tube(r * .96, .004, (0, h / 2, 0), "#d5d8da")], "track": rows(place, turn), "held": [[1.12, 2.5, "right"]]}, "bag": {"pieces": [box((.004, d, w), (x * deep / 2, d / 2, 0), paper) for x in (-1, 1)] + [box((deep, d, .004), (0, d / 2, z * w / 2), "#b98a55") for z in (-1, 1)] + [box((deep, .004, w), (0, .002, 0), paper)], "track": rows([bag], np.eye(3))}, "counter": table(b, TOP, near)}
    a = int(1.12 * FPS); g = spot_of(b, clip, "Right", G); q = spot_of(b, clip, "Left", L); clip["met"] = {"hand on can": [1.12, float(1000 * np.linalg.norm(g[a] - can))], "hand on bag": [1.7, float(1000 * np.linalg.norm(q[int(2.2 * FPS)] - left_at))]}; return clip


GIFT, SHORT = (.24, .22, .10), .11  # the bag that is given: a paper one with short handles
GIVEN, FACE = np.array([0, 1.10, .41]), .82


def give_bag(b):
    """Holds a bag by its handles, the other hand at its side, holds it out, lets go when it is taken."""
    H = hook(b); near = b.front(1.0); rest = np.array([.0, 1.07, near + .085]); f, p = [.30, -.10, 1], [.05, -1, -.10]; off = np.array([-.028, 0, 0]); half = GIFT[0] / 2; S = np.array([b.knuckle * .85, b.palm(), 0]); lf, lp = [-.25, -.15, 1], [-1, 0, -.25]; side = lambda q: q + [half + .003, -SHORT - .035, 0]; end = 4.0
    way = [(0, rest), (.4, rest), (1.15, GIVEN), (1.35, GIVEN - [0, .006, 0]), (2.0, GIVEN - [0, .006, 0])]; right = [(t, q + off, f, p, H) for t, q in way] + [(2.3, GIVEN + [-.04, .06, -.06], f, p, H), (3.2, None), (end, None)]; left = [(t, side(q), lf, lp, S) for t, q in way[:-1]] + [(1.7, side(GIVEN), lf, lp, S), (2.0, side(GIVEN) + [.05, 0, -.03], lf, lp, S), (2.8, None), (end, None)]
    def make(u):
        return solve(b, end, {"Right": Hand(right, [(0, "hook"), (2.0, "hook"), (2.2, "open"), (3.0, "loose"), (end, "loose")], elbow=(.5, -1, -.35), bulge=.03), "Left": Hand(left, [(0, "open"), (1.8, "open"), (2.8, "loose"), (end, "loose")], elbow=(.6, -1, -.3), bulge=.03)}, look=[(0, (0, .22, 0)), (.4, (0, 0, 0)), (.9, (0, .25, 0)), (1.3, (0, 0, .02)), (2.0, (0, .14, 0)), (2.6, (0, .02, .02)), (end, (0, 0, 0))],
                     bend=[(0, 0), (.4, 0), (1.15, .06 + .35 * u), (2.0, .05 + .35 * u), (3.0, 0), (end, 0)], hips=[(0, (0, 0, 0)), (1.15, (0, -.004, .02 + .05 * u)), (2.0, (.008, -.004, .02 + .05 * u)), (3.0, (0, 0, 0)), (end, (0, 0, 0))], seed=61, after=.05)
    u = reached(make, (1.0, 2.0), 1.5, 6); clip = make(u); clip["depth"] = u; clip["partner"] = {"clip": "parleTakeBag", "at": [0, FACE], "turn": float(np.pi)}; clip["props"] = given(b, clip, "Right", (0, 0), off, f)
    clip["met"] = {"bag at the meeting place": [1.35, float(1000 * np.linalg.norm(spot_of(b, clip, "Right", H)[int(1.6 * FPS)] - GIVEN - off + [0, .006, 0]))]}; return clip


def given(b, clip, s, _, off, f):
    """The given bag, from the hand of who gives (until 2.05 s) or of who takes (from 1.9 s on), each as its own movement knows it."""
    t = np.array(clip["times"]); giver = off[0] < 0 and clip["partner"]["clip"] == "parleTakeBag"; mine = spot_of(b, clip, s, hook(b)) - off; g = int(1.95 * FPS); n = len(t)
    F = hand_frame(b, clip, s)[1]; across = F[:, :, 2]; yaw = np.unwrap(np.arctan2(-across[:, 2], across[:, 0])); yaw = yaw - yaw[g]
    if giver:
        apex = mine; apex[g:] = GIVEN - [0, .006, 0]; yaw[:] = 0; held = [[0, 2.0, "right"]]
    else:
        apex = mine; apex[:g] = GIVEN - [0, .006, 0]; yaw[:g] = 0; held = [[2.0, float(t[-1]), "right"]]
    middle, y = hanging(b, apex, yaw, 0 if giver else g, apex[0] - [0, SHORT + GIFT[1], 0], GIFT, SHORT); turn = about(UP, y); a, c = cords(apex, middle, turn, size=GIFT, loop=.06)
    return {"bag": {"pieces": [box(GIFT, color="#c79a63"), box((.10, .10, .004), (0, 0, GIFT[2] / 2), "#b5523b"), box((.10, .10, .004), (0, 0, -GIFT[2] / 2), "#b5523b")], "track": rows(middle, turn), "held": held}, "handles": {"cords": [a.tolist(), c.tolist()], "color": "#6e4a22", "radius": .004}}


def take_given(b):
    """Takes the bag that is held out, by the handles beside the other's hand, thanks with a nod, and lets it hang at the side."""
    H = hook(b); at = np.array([-GIVEN[0], GIVEN[1] - .006, FACE - GIVEN[2]]); f, p = [.30, -.10, 1], [.05, -1, -.10]; off = np.array([-.028, 0, 0]); end = 4.0; hang = np.array([-(b.wide_at(.75)[0] + .10), b.high - .93 * (b.reach + b.knuckle), .06])
    right = [(0, None), (.7, None), (1.35, at + off + [-.02, .05, -.05], f, p, H), (1.65, at + off, f, p, H), (2.05, at + off, f, p, H), (2.6, [-.22, 1.0, .30], [.1, -.5, .85], [.5, -.8, -.4], H), (3.3, hang, [0, -1, .15], [1, 0, 0], H), (end, hang, [0, -1, .15], [1, 0, 0], H)]
    def make(u):
        return solve(b, end, {"Right": Hand(right, [(0, "loose"), (1.0, "loose"), (1.35, "open"), (1.6, "open"), (1.75, "hook"), (end, "hook")], elbow=(.5, -1, -.4), bulge=.03)}, look=[(0, (0, 0, 0)), (.7, (0, .05, 0)), (1.1, ("at", at)), (1.75, ("at", at)), (2.1, (0, -.02, 0)), (2.4, (0, .16, .02)), (2.75, (0, 0, .03)), (end, (0, 0, 0))],
                     bend=[(0, 0), (.8, 0), (1.6, .05 + .35 * u), (2.1, .04 + .35 * u), (2.8, 0), (end, 0)], twist=[(0, 0), (.8, 0), (1.6, .05 + .2 * u), (2.1, .05 + .2 * u), (2.9, -.05), (end, 0)], tilt=[(0, 0), (2.3, 0), (3.3, .03), (end, .03)], hips=[(0, (0, 0, 0)), (1.6, (-.01, -.004, .02 + .05 * u)), (2.1, (-.01, -.004, .02 + .05 * u)), (3.0, (.02, -.004, 0)), (end, (.018, -.004, 0))], seed=63, after=.12)
    u = reached(make, (1.6, 2.1), 1.5, 6); clip = make(u); clip["depth"] = u; clip["partner"] = {"clip": "parleGiveBag", "at": [0, FACE], "turn": float(np.pi)}; clip["props"] = given(b, clip, "Right", (0, 0), off, f)
    clip["met"] = {"hand on the handles": [1.75, float(1000 * np.linalg.norm(spot_of(b, clip, "Right", H)[int(1.9 * FPS)] - at - off))]}; return clip


def show_id(b):
    """The document out of the pocket, held out for the other to read, and back."""
    y = b.at("Hips")[1] - .01; rim, way = b.around(y, 1.15); down, half = [-.02, -1, .42], [.08, -.75, .65]; T = b.tip("Right", "open", "Middle"); tips = np.array([T[0], T[1] + .004, 0]); dip = rim + way * .012; inner = -way; P = b.tip("Right", "pinch"); card = np.array([P[0] + .020, P[1] + .006, .4 * P[2]])
    at = b.before(-.10, .80, .24 * b.reach / .46 - .01); at[2] = min(at[2], b.at("RightArm")[2] + .74 * (b.reach + .10)); f, p = [.25, .80, .55], [.05, .50, -.85]; end = 5.2
    right = [(0, None), (.25, None), (.85, dip + [0, .06, -.02] + way * .035, half, inner, tips), (1.15, dip - [0, .055, 0], down, inner, tips), (1.35, dip - [0, .06, 0], down, inner, tips), (1.7, dip + [0, .07, .03] + way * .05, [.1, -.6, .8], inner, tips), (2.35, at, f, p, card), (2.6, at + [0, -.004, 0], f, p, card), (3.5, at + [0, -.002, .004], f, p, card), (4.05, dip + [0, .07, .03] + way * .05, [.1, -.65, .75], inner, tips), (4.4, dip - [0, .05, 0], down, inner, tips), (4.55, dip - [0, .05, 0], down, inner, tips), (5.0, None), (end, None)]
    pocket = (-.52, .50, -.02); clip = solve(b, end, {"Right": Hand(right, [(0, "loose"), (.55, "loose"), (.85, "flat"), (1.2, "flat"), (1.42, "pinch"), (4.45, "pinch"), (4.6, "flat"), (5.0, "loose"), (end, "loose")], elbow=(.4, -1, -.4), bulge=.03 + .5 * BELLY * b.belly())},
                 look=[(0, (0, 0, 0)), (.4, pocket), (1.5, pocket), (2.0, ("at", at)), (2.5, (0, 0, 0)), (3.4, (0, .02, .03)), (3.9, pocket), (4.5, pocket), (5.0, (0, 0, 0)), (end, (0, 0, 0))], tilt=[(0, 0), (1.2, -.05), (1.9, 0), (3.9, 0), (4.4, -.05), (end, 0)], twist=[(0, 0), (1.2, -.08), (2.3, .05), (3.5, .05), (4.4, -.08), (end, 0)], hips=[(0, (0, 0, 0)), (1.2, (.018, -.004, 0)), (2.5, (-.008, 0, .012)), (3.5, (-.008, 0, .012)), (4.4, (.018, -.004, 0)), (end, (0, 0, 0))], seed=71, after=.12)
    t = np.array(clip["times"]); H, F = hand_frame(b, clip, "Right"); place = H + F @ card; turn = np.stack([F[:, :, 2], F[:, :, 1], -F[:, :, 0]], -1); hidden = (t < 1.38) | (t > 4.5); place[hidden] = rim - way * .02 - [0, .09, 0]
    clip["props"] = {"id": {"pieces": [box((.060, .0016, .088), color="#dfe9e2"), box((.050, .002, .030), (0, -.0004, -.024), "#6fa287"), box((.022, .0024, .028), (.012, -.0004, .018), "#54707f")], "track": rows(place, turn), "held": [[1.38, 4.5, "right"]]}}; clip["met"] = {"card out": [2.5, 0.0]}; return clip


def lean_counter(b):
    """Stands with the right hand on the counter and goes from one leg to the other. Goes round."""
    top = .98; near = b.front(top) + .05; R = np.array([b.knuckle * .9, b.palm() + .002, 0]); at = np.array([b.at("RightArm")[0] - .10, top, near + .06]); f, p = [.30, -.03, 1], [0, -1, -.05]; end = 9.0
    def make(u):
        return solve(b, end, {"Right": Hand([(0, at, f, p, R), (end, at, f, p, R)], [(0, "flat"), (3.0, "flat"), (3.6, "open"), (4.2, "flat"), (end, "flat")], elbow=(.75, -1, -.45), bulge=0)}, look=[(0, (.10, .02, 0)), (1.6, (.32, .04, .02)), (3.2, (.28, 0, .03)), (4.6, (-.12, .06, 0)), (6.6, (-.18, 0, -.02)), (8.0, (.06, .04, 0)), (end, (.10, .02, 0))],
                     hips=[(0, (-.034, -.012, .01)), (2.2, (-.036, -.012, .012)), (3.4, (.040, -.014, .006)), (6.9, (.038, -.014, .004)), (8.3, (-.032, -.012, .01)), (end, (-.034, -.012, .01))], tilt=[(0, -.045), (2.2, -.045), (3.6, .035), (6.9, .035), (8.4, -.045), (end, -.045)], bend=[(0, .06 + .25 * u), (4.5, .05 + .25 * u), (end, .06 + .25 * u)], twist=[(0, -.04), (3.5, .04), (6.8, .04), (end, -.04)], seed=73, loop=True, after=.03)
    u = reached(make, (.1, end - .1), 1.4, 6); clip = make(u); clip["depth"] = u; way = spot_of(b, clip, "Right", R); clip["props"] = {"counter": table(b, top, near)}; clip["met"] = {"palm on the counter": [0.0, float(1000 * np.linalg.norm(way - at, axis=1).max())]}; return clip


def open_coconut(b):
    """The coconut on the counter in the left hand, three blows of the big knife at its top, the lid comes off and lies beside."""
    near, k = edge(b); r = .078; nut = np.array([.09, TOP + r, near + .19 * k]); L = np.array([b.knuckle * .75, .030, 0]); left_at = nut + r * unit([.90, -.12, -.42]); lf, lp = [-.42, .05, 1], [-1, 0, -.5]; K = np.array([b.knuckle + .002, .034, 0]); end = 5.0

    def held(blade, f):  # the fist round the handle: the blade goes out on the side of the index, forward of straight across
        f = unit(f); a = unit((unit(blade) - .6 * f) / .8); f = unit(f - (f @ a) * a); return f, np.cross(a, f)
    along = lambda f, p: frame(f, p) @ np.array([.6, 0, .8]); down = held([.75, -.02, .65], [.10, -.30, .95]); up = held([.35, .85, -.30], [.10, .78, .55]); lies = held([.72, 0, .70], [.10, -.12, 1]); top = nut + [0, r * .78, 0]; hit = top - along(*down) * .20; high = np.array([b.at("RightArm")[0] - .05, b.high - .02, near + .02]); rest = np.array([-.24, TOP + .022, near + .07])
    right = [(0, None), (.25, None), (.75, rest + [0, .06, -.02], *lies, K), (.95, rest, *lies, K), (1.05, rest, *lies, K)]; blows = (1.75, 2.45, 3.10)
    for n, t in enumerate(blows):
        right += [(t - .28, high - [0, .05 * (n == 1), 0], *up, K), (t, hit, *down, K), (t + .08, hit, *down, K)]
    right += [(3.42, hit + [-.06, .05, -.03], *down, K), (3.95, rest, *lies, K), (4.05, rest, *lies, K), (4.25, rest + [0, .06, -.03], *lies, K), (4.8, None), (end, None)]; left = [(0, None), (.4, None), (1.05, left_at, lf, lp, L), (3.65, left_at, lf, lp, L), (4.4, None), (end, None)]; beat = [(0, 0), (1.0, .05)] + [(t + d, v) for t in blows for d, v in ((-.28, .02), (.0, .10))] + [(3.9, .05), (4.7, 0), (end, 0)]

    def make(u):
        return solve(b, end, {"Right": Hand(right, [(0, "loose"), (.5, "loose"), (.75, "open"), (.92, "open"), (1.02, "fist"), (4.0, "fist"), (4.2, "open"), (4.7, "loose"), (end, "loose")], elbow=(.7, -.8, -.3), bulge=.03), "Left": Hand(left, [(0, "loose"), (.7, "open"), (1.0, "round"), (3.9, "round"), (4.4, "loose"), (end, "loose")], elbow=(.7, -.9, -.3), bulge=.03)},
                     look=[(0, (0, 0, 0)), (.35, ("at", rest)), (.95, ("at", rest)), (1.3, ("at", top)), (3.4, ("at", top)), (3.8, ("at", rest)), (4.2, ("at", top)), (4.7, (0, 0, 0)), (end, (0, 0, 0))], bend=[(t, v + (0 if v == 0 else .3 * u)) for t, v in beat], twist=[(0, 0), (1.0, 0)] + [(t + d, v) for t in blows for d, v in ((-.28, -.12), (0, .08))] + [(4.0, 0), (end, 0)],
                     hips=[(0, (0, 0, 0)), (1.0, (-.012, -.004, .01 + .03 * u)), (3.9, (-.006, -.004, .01 + .03 * u)), (4.8, (0, 0, 0)), (end, (0, 0, 0))], seed=77, after=.08)
    u = reached(make, (.95, 4.05), 1.4, 6); clip = make(u); clip["depth"] = u; t = np.array(clip["times"]); H, F = hand_frame(b, clip, "Right"); a, z = int(1.0 * FPS), int(4.02 * FPS); place = H + F @ K; tilt = np.array([[.6, 0, .8], [0, 1, 0], [-.8, 0, .6]]).T; knife = np.stack([F @ np.array([.6, 0, .8]), -F[:, :, 1], F @ np.cross([.6, 0, .8], [0, -1, 0])], -1)
    place[:a], knife[:a] = place[a], knife[a]; place[z:], knife[z:] = place[z], knife[z]; off = np.clip((t - 3.14) / .45, 0, 1); lid = top + np.array([0, r * .20, 0]) + np.stack([.02 * off, .05 * np.sin(np.pi * off) - (r * 1.78 - .012) * off ** 2, .15 * off], 1)
    clip["props"] = {"coconut": {"pieces": [ball(r, color="#3f8f3a"), tube(r * .46, r * .20, (0, r * .92, 0), "#f3efe0")], "track": rows([nut], np.eye(3))}, "lid": {"pieces": [tube(r * .50, .020, (0, 0, 0), "#3f8f3a")], "track": rows(lid, about(FRONT, -.5 * np.sin(np.pi * off)))},
                     "knife": {"pieces": [box((.12, .022, .020), (0, 0, 0), "#3a2a1c"), box((.27, .050, .003), (.19, -.006, 0), "#c9ced3")], "track": rows(place, knife), "held": [[1.0, 4.02, "right"]]}, "counter": table(b, TOP, near)}
    blade = place + knife @ np.array([.20, 0, 0]); clip["met"] = {"blade on the nut": [blows[0], float(max(1000 * np.linalg.norm(blade[int(round((x + .05) * FPS))] - top) for x in blows))], "hand on the nut": [1.05, float(1000 * np.linalg.norm(spot_of(b, clip, "Left", L)[int(2 * FPS)] - left_at))]}; return clip


def edge(b, top=TOP):
    """Where the near edge of a counter is, and how much nearer things lie for who has short arms."""
    return b.front(top) + .045, min(1.0, b.reach / .46)


def weigh(b):
    """A mango from the counter onto the scale, the hand off, eyes to the number, a nod to the customer."""
    near, k = edge(b); r = .046; scale = np.array([.11, TOP, near + .22 * k + .01]); plate = .095; fruit = np.array([-.18, TOP + r, near + .15 * k]); on = scale + [0, plate + r, -.01]; G = np.array([b.knuckle * .95, .030 + r * .55, 0]); f, p = [.28, -.42, .85], [.05, -.88, -.42]; end = 4.6; up = np.array([0, r * .15, 0])
    right = [(0, None), (.3, None), (.85, fruit + [0, .07, -.02], f, p, G), (1.1, fruit + up, f, p, G), (1.25, fruit + up, f, p, G), (1.65, (fruit + on) / 2 + [0, .10, -.02], f, p, G), (2.05, on + up + [0, .02, 0], f, p, G), (2.2, on + up, f, p, G), (2.32, on + up, f, p, G), (2.6, on + [-.05, .08, -.06], f, p, G), (3.3, None), (end, None)]; left_at = np.array([b.at("LeftArm")[0] + .10, TOP, near + .055]); R = np.array([b.knuckle * .9, b.palm() + .002, 0])
    left = [(0, None), (.8, None), (1.6, left_at, [-.25, -.05, 1], [0, -1, -.05], R), (3.6, left_at, [-.25, -.05, 1], [0, -1, -.05], R), (4.3, None), (end, None)]
    def make(u):
        return solve(b, end, {"Right": Hand(right, [(0, "loose"), (.5, "loose"), (.85, "open"), (1.05, "round"), (1.18, "cup"), (2.24, "cup"), (2.42, "open"), (3.1, "loose"), (end, "loose")], elbow=(.6, -.9, -.3), bulge=.03 + .5 * BELLY * b.belly()), "Left": Hand(left, [(0, "loose"), (1.2, "loose"), (1.6, "flat"), (3.6, "flat"), (4.2, "loose")], elbow=(.6, -1, -.4), bulge=.03)},
                     look=[(0, (0, 0, 0)), (.35, ("at", fruit)), (1.2, ("at", fruit)), (1.8, ("at", on)), (2.4, ("at", scale + [0, .06, -.10])), (3.2, ("at", scale + [0, .06, -.10])), (3.6, (0, -.02, 0)), (3.85, (0, .12, .02)), (4.15, (0, 0, .02)), (end, (0, 0, 0))], bend=[(0, 0), (1.05, .06 + .3 * u), (1.7, .03 + .3 * u), (2.2, .06 + .3 * u), (3.1, .06 + .2 * u), (3.7, 0), (end, 0)],
                     twist=[(0, 0), (1.1, -.03), (2.2, .12), (3.3, .02), (end, 0)], hips=[(0, (0, 0, 0)), (1.1, (-.02, -.004, .01 + .03 * u)), (2.3, (.022, -.004, .01 + .03 * u)), (3.6, (.012, -.004, 0)), (end, (0, 0, 0))], seed=81, after=.12)
    u = reached(make, (1.05, 2.4), 1.5, 6); clip = make(u); clip["depth"] = u; t = np.array(clip["times"]); T = np.array([[0, 0, 1.0], [0, -1, 0], [1, 0, 0]]); place, turn = lying(t, clip, b, "Right", G - [0, r * .15, 0], T, fruit, on, 1.18, 2.26, .10)
    clip["props"] = {"fruit": {"pieces": [ball(r, color="#e0a030"), ball(r * .82, (.012, .006, 0), "#d9772b")], "track": rows(place, turn), "held": [[1.18, 2.26, "right"]]}, "scale": {"pieces": [box((.22, .06, .22), (0, .03, 0), "#e6e8ea"), box((.24, .012, .20), (0, .089, 0), "#b9bfc4"), box((.05, .03, .05), (0, .07, 0), "#8d949a"), box((.09, .03, .004), (0, .032, -.111), "#26352c")], "track": rows([scale], np.eye(3))}, "counter": table(b, TOP, near)}
    clip["met"] = {"hand on fruit": [1.18, float(1000 * np.linalg.norm(spot_of(b, clip, "Right", G)[int(1.2 * FPS)] - fruit - up))], "fruit on scale": [2.26, float(1000 * np.linalg.norm(place[int(2.26 * FPS)] - on))]}; return clip


def offer_taste(b):
    """A little cup held out for the other to try, the free hand open under it, brows and head inviting; waits, and draws it back."""
    k = b.reach / .46; near = b.before(-.06, .62, .10); out = b.before(-.03, .72, .27 * k + .03); f, p = [.45, .02, 1], [1, 0, -.45]; r, h = .026, .05; G = np.array([b.knuckle * 1.18, .040, 0]); lf, lp = [-.65, .02, .8], [-.05, 1, .10]; U = np.array([b.knuckle * .9, b.palm(), 0]); under = np.array([.035, -.075, -.015]); end = 4.4
    right = [(t, q, f, p, G) for t, q in ((0, near), (.45, near), (1.05, out), (1.3, out - [0, .004, .008]), (2.0, out + [0, .002, -.006]), (2.4, out + [0, .006, .016]), (3.1, out), (3.8, near), (end, near))]; left = [(t, q + under, lf, lp, U) for t, q in ((0, near), (.45, near), (1.1, out), (3.1, out), (3.85, near), (end, near))]
    clip = solve(b, end, {"Right": Hand(right, [(0, "cup")], elbow=(.45, -1, -.3), bulge=0), "Left": Hand(left, [(0, "open")], elbow=(.5, -1, -.25), bulge=0)}, look=[(0, (0, .30, 0)), (.4, (0, .05, 0)), (1.0, (0, .0, 0)), (1.5, (.05, .10, .10)), (2.2, (.02, -.02, .08)), (2.6, (0, .10, .05)), (3.1, (0, 0, .05)), (3.8, (0, .28, 0)), (end, (0, .30, 0))], bend=[(0, 0), (.45, 0), (1.1, .10), (3.0, .09), (3.8, 0), (end, 0)], tilt=[(0, 0), (1.5, .03), (2.6, .02), (3.8, 0), (end, 0)], hips=[(0, (0, 0, 0)), (1.1, (.014, -.004, .02)), (3.0, (-.01, -.004, .02)), (3.9, (0, 0, 0)), (end, (0, 0, 0))], seed=83, loop=True, after=.03)
    T = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]]); H, F = hand_frame(b, clip, "Right"); clip["props"] = {"cup": {"pieces": [tube(r, h, color="#f1efe8"), tube(r * .9, .008, (0, h / 2, 0), "#7b2f4a")], "track": rows(H + F @ G, F @ T), "held": [[0, end, "right"]]}}; clip["met"] = {"held out": [1.1, 0.0]}; return clip


# two kisses, as in Rio: first the right cheeks, then the left ones. Everybody brings the cheek to the same place.
NEAR_BY = .56


def two_kisses(b, out=(0.0, 0.0), light=None, lean=.20, high=None, toes=0.0, part=.05):
    """`out`: how far (m) the cheek stays off the middle at each kiss; `light`: [(second, place, fingers, palm)] of the right hand on the other's arm, the left one hanging; `lean`: how far (rad) the trunk leans at least; `high`: how high the cheeks meet (None: as high as this body's come with that lean); `toes`: how far (rad) both heels come up; `part`: how far (m) the hips go back between the two kisses, for the noses to pass.
    A real small step in and out, the legs as long as when standing: only hip joint, back and neck bring the head down."""
    head = b.points[(b.strong == "Head") & (b.part == "skin")]; at_mouth = head[(abs(head[:, 1] - b.mouth[1] - .015) < .012) & (head[:, 2] > b.mouth[2] - .075) & (head[:, 2] < b.mouth[2] - .045)]; x = float(np.percentile(abs(at_mouth[:, 0]), 90)); cheek = lambda s: np.array([s * x, b.mouth[1] + .015, b.mouth[2] - .055])
    K1, K2, end = 1.25, 2.15, 4.0; way = {k: [0.0, .06, lean, 0.0, 0.0] for k in (K1, K2)}  # hips across, ahead; lean; tilt; the head down
    P = np.array([b.knuckle * .9, b.palm() + .004, 0]); early = (1, .8, .4, 1, .4)
    for _ in range(14):
        a, c = np.array(way[K1]), np.array(way[K2]); mid = (a + c) / 2; mid[2] = max(mid[2] - 3 * part, .02); mid[4] = .02; mid[1] -= part; far = float(max(a[1], c[1])); step = float(np.clip(far / .62, .06, .40)); heel = float(np.clip(3.5 * far * far, .03, .50)) + toes
        feet = {"Left": [(0, (0, 0), 0, 0), (.35, (0, 0), 0, 0), (.90, (.02, step), 0, 0), (1.2, (.02, step), 0, toes), (2.3, (.02, step), 0, toes), (2.6, (.02, step), 0, 0), (3.2, (0, 0), 0, 0), (end, (0, 0), 0, 0)], "Right": [(0, (0, 0), 0, 0), (.7, (0, 0), 0, 0), (1.15, (0, 0), 0, heel), (2.3, (0, 0), 0, heel), (2.6, (0, 0), 0, 0), (end, (0, 0), 0, 0)]}
        row = lambda j: [(0, 0), (.4, 0), (K1 - .33, early[j] * a[j]), (K1 - .06, a[j]), (K1 + .14, a[j]), ((K1 + K2) / 2, mid[j]), (K2 - .06, c[j]), (K2 + .14, c[j]), (3.15, 0), (end, 0)]
        hold = [(0, None)] if light is None else [(0, None), (.35, None)] + [(t, q, u, v, P) for t, q, u, v in light] + [(3.1, None), (end, None)]; down = lambda j, k: way[k][4]
        clip = solve(b, end, {"Right": Hand(hold, [(0, "loose"), (.6, "open"), (1.05, "round"), (2.3, "round"), (2.9, "loose"), (end, "loose")] if light is not None else [(0, "loose")], elbow=(.7, -.9, -.2), bulge=.03), "Left": Hand([(0, None)], [(0, "loose")], elbow=(.7, -.9, -.2), bulge=.03)},
                     look=[(0, (0, 0, 0)), (.7, (0, .02, .02)), (K1, (-.16, a[4], .10)), ((K1 + K2) / 2, (0, mid[4], 0)), (K2, (.16, c[4], -.10)), (2.8, (0, .02, .02)), (3.4, (0, 0, .02)), (end, (0, 0, 0))], bend=[(k, .55 * v) for k, v in row(2)], stoop=[(k, .45 * v) for k, v in row(2)], tilt=row(3), hips=[(k[0], (k[1], 0, l[1])) for k, l in zip(row(0), row(1))], feet=feet, seed=91, after=0, upright=True)
        worst = 0; tall = []
        for k, s in ((K1, -1), (K2, 1)):
            is_ = on_bone(b, clip, "Head", cheek(s))[int(round((k + .04) * FPS))]; tall.append(float(is_[1])); e = np.array([-s * out[0 if k == K1 else 1], is_[1] if high is None else high, NEAR_BY / 2]) - is_; worst = max(worst, float(np.linalg.norm(e))); w = way[k]
            w[0] = float(np.clip(w[0] + .25 * e[0], -.04, .04)); w[3] -= 1.1 * e[0]; w[1] = float(np.clip(w[1] + .9 * e[2], -.12, .30))
            if high is not None:
                w[2] = float(np.clip(w[2] - e[1] / (.10 + .5 * np.sin(w[2])), lean, .75)); w[4] = float(np.clip(.6 * (w[2] - lean), 0, .30))
        if worst < .003:
            break
    clip["partner"] = {"clip": "parleTwoKisses", "at": [0, NEAR_BY], "turn": float(np.pi)}; clip["met"] = {"cheek to the meeting place": [K1, 1000 * worst]}; clip["cheeks"] = [np.round(on_bone(b, clip, "Head", cheek(s)), 4).tolist() for s in (-1, 1)]; clip["depth"] = way[K1][2]; clip["high"] = min(tall); clip["way"] = [np.round(way[k], 3).tolist() for k in (K1, K2)] + [round(step, 3)]; return clip


DAILY = {"parleDrinkCup": drink_cup, "parleOpenCoconut": open_coconut, "parleIntoBag": into_bag, "parleGiveBag": give_bag, "parleTakeBag": take_given, "parleShowId": show_id, "parleLeanCounter": lean_counter, "parleWeigh": weigh, "parleOfferTaste": offer_taste, "parleTwoKisses": two_kisses, "parleBagFloor": bag_floor, "parleBagChair": bag_chair, "parlePayCard": lambda b: pay(b, False), "parlePayTap": lambda b: pay(b, True), "parleShakeHands": shake_hands, "parleDoorPull": lambda b: door(b, True), "parleDoorPush": lambda b: door(b, False)}
KEPT = ("times", "turns", "hips", "props", "partner", "met", "palm", "moved", "cheeks", "hold", "depth")


# begun and stopped (2026-12-26): these will be taken from people filmed doing them; they run, but their grips were not repaired and nobody should use them
STOPPED = ("parleIntoBag", "parleGiveBag", "parleTakeBag", "parleShowId", "parleLeanCounter", "parleOpenCoconut", "parleWeigh", "parleOfferTaste", "parleTwoKisses")


# finished as movements, but with a grip that does not keep the limits (four fingers on it, 1 mm, the wrist 21 degrees to the side); to be taken from people filmed doing them
NOT_GOOD = ("parleBagFloor", "parleBagChair", "parleShakeHands")


def made(path, names=()):
    b = Body.read(path); return b, {n: DAILY[n](b) for n in names or [n for n in DAILY if n not in STOPPED]}


TOLD = {  # hand, whether it goes round, when it touches, what it is
    "parleDrinkCup": ("right", True, 1.95, "Beber em pé: a borda no lábio de baixo, a cabeça vai para trás com o copo"),
    "parleBagFloor": ("both", False, 1.60, "Pegar a bolsa do chão pela alça e pôr no ombro esquerdo"),
    "parleBagChair": ("both", False, 1.35, "Pegar a bolsa da cadeira pela alça e pôr no ombro esquerdo"),
    "parlePayCard": ("right", False, 2.95, "Pagar com o cartão: tira do bolso, põe na maquininha, digita a senha, guarda"),
    "parlePayTap": ("right", False, 2.80, "Pagar por aproximação: tira o cartão do bolso, aproxima, espera, guarda"),
    "parleShakeHands": ("right", False, 1.02, "Apertar a mão de quem está na frente (as duas pessoas fazem o mesmo movimento)"),
    "parleDoorPull": ("right", False, 1.02, "Abrir a porta puxando pela maçaneta, sem sair do lugar"),
    "parleDoorPush": ("right", False, 1.02, "Abrir a porta empurrando, com um passo junto com ela"),
    "parleIntoBag": ("both", False, 1.12, "Pôr um produto na sacola que a outra mão segura"),
    "parleGiveBag": ("both", False, 1.35, "Entregar a sacola com as duas mãos"),
    "parleTakeBag": ("right", False, 1.75, "Receber a sacola pela alça e baixar ao lado do corpo"),
    "parleShowId": ("right", False, 2.50, "Mostrar o documento: tira do bolso, mostra, guarda"),
    "parleLeanCounter": ("right", True, 0.0, "Mão apoiada no balcão, trocando o peso de perna"),
    "parleOpenCoconut": ("both", False, 1.75, "Abrir o coco com o facão: três golpes, a tampa sai"),
    "parleWeigh": ("right", False, 1.18, "Pesar a fruta: põe na balança, lê o número, olha para o freguês"),
    "parleOfferTaste": ("both", True, 1.05, "Oferecer um copinho para provar, a outra mão embaixo"),
    "parleTwoKisses": ("both", False, 1.25, "Dois beijinhos, um de cada lado (as duas pessoas fazem o mesmo movimento)"),
}


def for_game(path, folder, names=()):
    """The files the game registers, as `toon_moves` makes them, and beside them what each needs to know: its things, who stands before it, how far it goes."""
    kept = {}

    def by(p, n):
        b, c = made(p, n); kept.update(c); return b, c
    out = game_files(path, folder, names, by, TOLD, "tools/toon_daily.py"); (Path(folder) / "things").mkdir(exist_ok=True)
    for n, c in kept.items():
        (Path(folder) / "things" / f"{n}.json").write_text(json.dumps({k: c[k] for k in ("props", "partner", "moved") if k in c}, separators=(",", ":")))
    return out


def main(argv):
    if argv[0] == "--game":
        print(len(for_game(*argv[1:3], argv[3:])), "movements for the game"); return
    path, out, *names = argv; b, clips = made(path, names); Path(out).write_text(json.dumps({"clips": {n: {k: c[k] for k in KEPT if k in c} for n, c in clips.items()}}))
    for n, c in clips.items():
        print(Path(path).stem, n, "s", round(c["times"][-1], 2), "depth", round(c.get("depth", 0), 2), "short mm", {s[0]: (round(1000 * float(v.max())), round(float(v.argmax()) / FPS, 1)) for s, v in c["short"].items()}, "wrist", {s[0]: (round(float(np.degrees(v.max()))), round(float(v.argmax()) / FPS, 1)) for s, v in ((s, abs(v).max(1)) for s, v in c["wrist"].items())}, "met mm", {k: round(v[1], 1) for k, v in c.get("met", {}).items()})


if __name__ == "__main__":
    main(sys.argv[1:])
