"""
What two people do together, worked out for the very two: hands that hold each other, cheeks, arms round a back. Each person has their own movement; the second one stands `at` before the first, turned to them.

    python tools/toon_pair.py OUTDIR A.glb B.glb [NAME ...]      OUTDIR/A-B/A.json and OUTDIR/A-B/B.json

Then every picture is looked at (`sure`): hands and forearms in the other or in oneself, trunk, head and hair of one in the other, feet that slide, jolts.
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_clear as clear  # noqa: E402
import toon_daily as daily  # noqa: E402
import toon_give as give  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_meet as meet  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_sure as sure_  # noqa: E402
import toon_windows as windows  # noqa: E402
from toon_moves import FPS, SIDES, Hand, frame, solve, unit  # noqa: E402

PI = float(np.pi)
over = lambda p, at: np.asarray(p, float) * [-1, 1, -1] + [at[0], 0, at[1]]  # noqa: E731  a place as the other one sees it


# ---- hands that hold each other
def forearm(b, clip=None, looks=()):
    """Skin and sleeve next to the right hand in its axes, with their normals: as they lie at rest, or as they really lie in pictures `looks` of a clip, where the wrist bends and long fingers reach them."""
    H = b.hand["Right"]; on = np.flatnonzero(np.isin(b.strong, ("RightForeArm", "RightWristHelper")) & (np.linalg.norm(b.points - b.at("RightHand"), axis=1) < .13)); x, n = b.points[on], b.normals[on]
    if clip is None:
        return (x - b.at("RightHand")) @ H, n @ H
    P, W = clip["at"]["Right"]; out = []
    for i in looks:
        q = posed(b.worn, clip, i, on); R = Rotation.align_vectors(q - q.mean(0), x - x.mean(0))[0].as_matrix(); out.append(((q - P[i]) @ W[i], n @ R.T @ W[i]))
    return tuple(np.concatenate(z) for z in zip(*out))


ALONG = .74, .85, .95  # how far from the wrist, as a share of the way to the knuckles, the middle of a palm lies on the other's: well into the hand, and less where the heel of a thick hand would go into the other's


def joined(a, b, f, p, rounds=3, more=None, good=1.0):
    """Two right hands that hold each other (`held_at`), as far into each other as leaves both whole: no deeper than `good` millimetres, or the least deep there is. Gives both grips."""
    best = None
    for along in ALONG:
        made = held_at(a, b, f, p, along, rounds, more); deep = max(g.told["poke"] for g in made)
        if best is None or deep < best[0]:
            best = deep, made
        if deep <= good:
            break
    return best[1]


def held_at(a, b, f, p, along, rounds=3, more=None):
    """Two right hands, palm to palm and thumb over thumb, each closed round the other as it really is. `f`, `p`: how either lies in the world of its owner; `along`: see `ALONG`. Gives both grips."""
    F = np.stack([unit(np.array(f, float)), unit(np.array(p, float) - (np.array(p, float) @ unit(np.array(f, float))) * unit(np.array(f, float)))], 1); F = np.column_stack([F, np.cross(F[:, 0], F[:, 1])]); M = F.T @ np.diag([-1.0, 1, -1]) @ F
    who = (a, b); S = [grip.skin(x, "Right") for x in who]; at = [np.array([x.knuckle * along, .03, 0]) for x in who]; open_ = grip.flat(((.05, .10, .05),) * 4 + ((.75, .45, .35), (.0, .1), .9)); V = [open_.copy(), open_.copy()]

    more = more or [forearm(x) for x in who]

    def far_of(i, v):
        """How far a place, as hand `i` sees it, is from the other hand; below nought inside."""
        j = 1 - i; q, n = S[j].posed(v, True); q, n = np.concatenate([q, more[j][0]]), np.concatenate([n, more[j][1]]); q = (q - at[j]) @ M.T + at[i]; n = n @ M.T; tree = cKDTree(q)

        def far(x):
            d, k = tree.query(x, k=7); inside = (((x[:, None] - q[k]) * n[k]).sum(-1) < 0).mean(1) > .8; d = d[:, 0]; up = abs(((x - q[k[:, 0]]) * n[k[:, 0]]).sum(-1)); d = np.where(d < .006, up, d); return np.where((d < .025) & inside, -d, d)
        return far
    palm = [s.of("") | s.of("Index1") | s.of("Middle1") | s.of("Ring1") | s.of("Pinky1") for s in S]
    lo, hi = 0.0, .06
    for _ in range(14):  # the palms come together till they touch
        at[0][1] = at[1][1] = (lo + hi) / 2; deep = min(far_of(i, V[1 - i])(S[i].posed(V[i])[palm[i]]).min() for i in (0, 1)); lo, hi = (at[0][1], hi) if deep < -.0008 else (lo, at[0][1])
    for r in range(rounds):
        for i in (0, 1):
            far = far_of(i, V[1 - i]); w = grip.close(S[i], V[i], far, start=(-.40, 0, 0), most=(1.2, 1.5, .9), pace=(1.0, .9, .6)); back = S[1 - i].rest["RightHandIndex1"] * [.62, 0, .9] + [0, -.012, 0]
            V[i] = w if r else .5 * (V[i] + w)
            if r == rounds - 1:  # and each finger looks for the bends nearest to these that lie on the other hand
                V[i] = grip.again(S[i], V[i], far, touch=.0012)
            if r % 2 == 0:
                V[i] = grip.oppose(S[i], V[i], far, M @ (back - at[1 - i]) + at[i], (.75, .45, .45, .1, .2), keep=.025)
    V[0] = grip.again(S[0], V[0], far_of(0, V[1]), touch=.0012)  # the first one once more: the second has moved since
    out = []
    for i in (0, 1):
        far = far_of(i, V[1 - i]); g = grip.Grip(V[i], at[i].copy(), np.eye(3), far, grip.judged(S[i], V[i], far)); g.wide = loosened(S[i], V[i], far); out.append(g)
    return out


def loosened(s, v, far):
    """The hand just before it closes and just after it opens: the fingers half open, the thumb lifted off the other hand, nothing in it, nor on the way there. A finger bent back at its root stays so: straightened it would go into the arm it lies on."""
    best, cost = None, 9e9; own = v.copy()
    for k in (.35, .55):
        for a in (-.2, 0, .2, .4):
            for o in (-.4, -.2, 0, .2, .4):
                for c in (0, .2):
                    w = own.copy(); w[:12] = np.where(own[:12] > 0, own[:12] * k, own[:12] - .1); w[12] += a; w[14] += o; w[15:17] = own[15:17] * .5 - c; d = min(float(far(s.posed(w + (own - w) * u)).min()) for u in (0, .4, .7)); x = 400 * max(0, .001 - d) + .3 * (a * a + o * o + c * c) + .2 * k
                    if x < cost:
                        best, cost = w, x
    return best


LOOKS = 38, 41, 50, 60, 69  # pictures of the handshake where the forearms are looked at: as the hands close, at both ends of a shake, and as they open
MEET, LEVEL = meet.PALMS.copy(), .35  # where most meet; how unlike two forearms may slope (radians) before the hands are tilted
DOWN = -.30, -.10, -.20  # how far the fingers point down as two hands meet: the first suits most, but whose wrist it bends to its limit has the hand turned back into the other's arm


def slope(clip):
    """How a right forearm rises towards the hand while the hands are held (radians)."""
    v = (clip["places"]["RightHand"] - clip["places"]["RightForeArm"])[LOOKS[0]:LOOKS[-1]].mean(0); return float(np.arctan2(v[1], np.hypot(v[0], v[2])))


def shake(A, B, good=1.2):
    """Two who shake hands, their fingers pointing as far down (`DOWN`) as leaves the arm of the other whole: measured on what they really do, no deeper than `good` millimetres, or the least deep there is.
    They meet higher where somebody's shoulder is high and the arm short; and where one forearm comes from above and the other from below, both hands are tilted the same way, so that neither wrist takes it all."""
    who = A.body, B.body; meet.PALMS = np.array([MEET[0], max([MEET[1]] + [x.high - .73 * x.reach for x in who]), MEET[2]]); gap = (float(2 * MEET[0]), meet.APART); best = None
    for down in DOWN:
        f, p = np.array([.30, down, 1]), np.array([1, -.05, -.30]); tilt = 0.0

        def moved():
            out = []
            for x, s in zip(who, (-1, 1)):
                T = Rotation.from_rotvec([s * tilt, 0, 0]).as_matrix(); meet.WAY = (T @ f, T @ p); out.append(meet.shake(x))
            return out
        who[0].clasped, who[1].clasped = joined(*who, f, p); out = moved(); a, b = map(slope, out)
        if abs(a - b) > LEVEL:
            tilt = (a - b) / 2; out = moved()
        who[0].clasped, who[1].clasped = joined(*who, f, p, more=[forearm(x, c, LOOKS) for x, c in zip(who, out)]); out = moved()  # again, round the forearms as they then lie
        for c, x in zip(out, who):
            c["told"] = x.clasped.told
        told = sure(A, B, out, gap); worst = max([v[0] for k in "AB" for side in told[k]["hands"].values() for what, v in side.items() if what.startswith("the other's")], default=0)
        if best is None or worst < best[0]:
            best = worst, out
        if worst <= good:
            break
    meet.PALMS = MEET.copy(); return best[1], gap


# ---- arms and bodies near each other
ROUNDS = 16


def settled(A, B, clips, gap, rounds=2, most=5, good=1.2, gain=None):
    """Leads the arms of both out of the other and of themselves, in turns, by `toon_clear`. What the arms do to clear oneself may bring them into the other again, so the end is looked at, and what is not good goes round again; the best is kept. `gain`: a round that makes it better by less than this (mm) is the last, and an arm that was clear before is left alone (`untouched`)."""
    clips = list(clips); begun = list(clips); best = None
    for r in range(most):
        for i, (me, you) in enumerate(((A, B), (B, A))):
            m = len(clips[i]["times"]); new, told = clear.clear(me, clips[i], loop=False, others=sure_.person(you, clips[1 - i], gap, PI, m), rounds=ROUNDS); clips[i] = {**clips[i], **(untouched(me, clips[i], new, told) if gain is not None else new)}
        if r < rounds - 1:
            continue
        clips = [windows.solved(x, c)[0] for x, c in zip((A, B), clips)]; clips = [hung(x, c, o) for x, c, o in zip((A, B), clips, begun)]; told = sure(A, B, clips, gap); worst = max([v[0] for k in "AB" for side in told[k]["hands"].values() for v in side.values()], default=0)
        stuck = gain is not None and best is not None and worst > best[0] - gain
        if best is None or worst < best[0]:
            best = worst, list(clips)
        if worst <= good or stuck:
            break
    return best[1]


def untouched(worn, was, new, told):
    """`toon_clear` leads both arms at once: one that was clear and is not any more, only because the other had to be led away, stays as it was."""
    back = [s for s in SIDES if not told["before"][s] and told["after"][s]]
    if not back:
        return new
    b = worn.body; own = clear.laid_out(b, was)[1]; return {**new, "turns": {**new["turns"], **{n: windows.written(own[:, b.of[n]]) for n in new["turns"] if n in b.of and any(n.startswith(s) and ("Arm" in n or "Hand" in n) for s in back)}}}


def hung(worn, clip, begun, ease=6):
    """The curves that lead an arm out of something reach a little way past it, also to where it still hangs at the start or hangs again at the end: there it goes back to how it hung, if that is better."""
    b, of = worn.body, worn.body.of; t, own, hips = clear.laid_out(b, clip); t0, old, _ = clear.laid_out(b, begun); m = len(t); names = [n for n in clip["turns"] if n in of and any(x in n for x in ("Arm", "Hand"))]
    if len(t0) != m or m < 4 * ease:
        return clip
    deep = lambda x, some: max([float(r[2].max()) for s in SIDES for rows in clear.looked(worn, *clear.walk(b, x, hips), s, some, ()).values() for r in rows] or [0.0]); new = own.copy(); done = False
    for some in (np.arange(ease + 1), m - 1 - np.arange(ease + 1)):  # from the very end inwards
        was = deep(new, some)
        if was < .001:
            continue
        x = new.copy(); u = np.linspace(0, 1, ease + 1); u = u * u * (3 - 2 * u)
        for n in names:
            i = of[n]; x[some, i] = Rotation.from_rotvec(Rotation.from_matrix(new[some, i] @ np.swapaxes(old[some, i], 1, 2)).as_rotvec() * u[:, None]).as_matrix() @ old[some, i]
        if deep(x, some) < was:
            new, done = x, True
    return {**clip, "times": np.round(t, 4).tolist(), "hips": np.round(hips, 5).tolist(), "turns": {**clip["turns"], **{n: windows.written(new[:, of[n]]) for n in clip["turns"] if n in of}}} if done else clip


def posed(worn, clip, i, rows=None):
    """All the points of a person at a picture."""
    _, own, hips = clear.laid_out(worn.body, clip); P, W = clear.walk(worn.body, own, hips); return worn.posed(P, W, i) if rows is None else worn.posed(P, W, i, rows)


def bodies(A, B, clips, gap, frames=None, heads=None):
    """How deep (mm) trunk, head, hair, legs and clothes of either are in the other, picture by picture: {i: (mm, what of whom)}. `heads`: only what is of a head, or only what is not."""
    out = {}; laid = [clear.laid_out(x.body, c) for x, c in zip((A, B), clips)]; walked = [clear.walk(x.body, l[1], l[2]) for x, l in zip((A, B), laid)]
    rows = [np.flatnonzero(~np.isin(x.strong, x.chain["Left"][1:] + x.chain["Right"][1:]) & (True if heads is None else np.isin(x.strong, ("Head", "Neck")) == heads))[::2] for x in (A, B)]; kept = ({}, {})
    for i in (range(len(laid[0][0])) if frames is None else frames):
        worst = (0.0, "")
        for me, you, k in ((A, B, 0), (B, A, 1)):
            p = me.all_posed(*walked[k], i, kept[k]); q = over(you.posed(*walked[1 - k], i, rows[1 - k]), gap)
            q_ = q[q[:, 2] < np.percentile(q[:, 2], 60)]; r_ = rows[1 - k][q[:, 2] < np.percentile(q[:, 2], 60)]
            for name, shell in me.shells["Left"].items():
                if name.rstrip("+") in ("skin", "top", "bottom"):
                    d, _ = shell.deep(p, q_.astype(float)); j = int(d.argmax())
                    if 1000 * d[j] > worst[0]:
                        worst = (round(1000 * float(d[j]), 1), f"{you.strong[r_[j]]} of {'BA'[k]} in {name} of {'AB'[k]}")
        out[i] = worst
    return out


def two_kisses(A, B):
    """As in Rio: the right cheeks, then the left ones, the right hand lightly on the other's arm. The heads come together until they touch, and no farther."""
    at, people, times = (0, daily.NEAR_BY), (A, B), (1.29, 2.19); away = []; lean = .20; look = [int(t * FPS) + k for t in times for k in range(-1, 3)]; rise = [0.0, 0.0]; part = .05
    for _ in range(6):
        own = [daily.two_kisses(x.body, (.05, .05), away, lean, None, r)["high"] for x, r in zip(people, rise)]; low = int(np.argmin(own)); high = own[low]
        if abs(own[0] - own[1]) > .08 and not any(rise):  # far apart in height: the shorter one goes up on the toes
            rise[low] = .30; continue
        one = lambda x, r, o: daily.two_kisses(x.body, tuple(o), away, lean, high, r, part)
        lo, hi = np.zeros(2), np.full(2, .09)
        for _ in range(6):
            mid = (lo + hi) / 2; d = list(bodies(A, B, [one(x, r, mid) for x, r in zip(people, rise)], at, look, True).items())
            for k in (0, 1):
                deep = max(v[0] for i, v in d if abs(i / FPS - times[k]) < .2); lo[k], hi[k] = (lo[k], mid[k]) if deep < 1 else (mid[k], hi[k])
        if max(v[0] for v in bodies(A, B, [one(x, r, hi) for x, r in zip(people, rise)], at, range(24, 80, 3), False).values()) < .8:
            break
        lean += .05  # chests and legs stay clear of each other: more from the hip joint, the hips less far in
    best, first, start = None, hi, lean
    for lean_, more, part_ in ((l, m, p) for m in (0, .002, .004) for l in (0, .08, .16) for p in (.05, .07, .09)):  # between the two the faces pass each other without touching: the hips go back for it, but not so far that chests meet or a knee sinks
        lean, part = start + lean_, part_; now = [one(x, r, first + more) for x, r in zip(people, rise)]; deep = max(v[0] for v in bodies(A, B, now, at, range(26, 82)).values()) + 4 * max(0, max(legs(x, c)[0] for x, c in zip(people, now)) - 15)
        if best is None or deep < best[0] - .05:
            best = deep, lean, first + more, part
        if deep < .8:
            break
    _, lean, hi, part = best
    bare = [one(x, r, hi) for x, r in zip(people, rise)]; best = None
    for room in (0, .006):  # the hand is laid on the arm; if it does not come out of it there, a little farther off
        clips = []
        for k, me in enumerate(people):
            you = people[1 - k]; keys = []; rows = np.flatnonzero(you.strong == "LeftArm")
            for t in (.62, 1.05, 1.40, 1.75, 2.05, 2.35, 2.62):  # the hand goes along with the arm it lies on
                q = over(posed(you, bare[1 - k], int(t * FPS), rows), at); y = np.percentile(q[:, 1], 35); near = q[abs(q[:, 1] - y) < .025]; spot = np.array([near[:, 0].min(), y, near[:, 2].mean() - .01]); off = room + (.07 if t in (.62, 2.62) else .014 if t == 2.35 else .006); keys.append((t, spot - [off, 0, off], [.12, .12, 1], [1, 0, -.12]))
            clips.append(daily.two_kisses(me.body, tuple(hi), keys, lean, high, rise[k], part))
        clips = settled(A, B, clips, at); told = sure(A, B, clips, at); worst = max([v[0] for k in "AB" for side in told[k]["hands"].values() for v in side.values()], default=0)
        if best is None or worst < best[0]:
            best = worst, clips
        if worst <= 1.6:
            break
    return best[1], at


HUG = (0, .66)  # how far apart they stand before they step in
# Where a hand may lie in a hug, the best first. Right, over the shoulder: how far (m) from the middle of the back, how far down behind the shoulder (radians: nought is its top), how much higher and farther out it goes over, how high the elbow is.
RIGHT = [(x, a, up, out, e) for up, out, e in ((0, 0, -.15), (.05, .05, -.15), (.05, .10, .8), (.10, .06, .8)) for x, a in ((.11, .785), (.14, .5), (.11, .4), (.15, .2), (.17, 0))]
# Left, round under the arm: how far (m) from the middle to one's own side, how far under the shoulders, how much wider it goes round.
LEFT = [(x, y, w) for w in (0, .04) for x, y in ((.02, .22), (.07, .24), (.11, .26), (.11, .32), (.15, .28), (.15, .36))]


def hug(A, B):
    """Both step in, the right arm goes over the other's shoulder and the left one round under the arm; the heads go past each other; a pat, and back."""
    T = {"go": .25, "in": 1.25, "off": 2.70, "back": 3.70}; end = 4.2; people = (A, B); stride = [1.0, .02]  # how much of the step the foot goes, and how far aside

    def body(x, ahead, hands=None):
        step, heel = max(.08, ahead / .62) * stride[0], float(np.clip(3.5 * ahead ** 2, .03, .50))
        feet = {"Left": [(0, (0, 0), 0, 0), (.35, (0, 0), 0, 0), (.90, (stride[1], step), 0, 0), (2.78, (stride[1], step), 0, 0), (3.40, (0, 0), 0, 0), (end, (0, 0), 0, 0)], "Right": [(0, (0, 0), 0, 0), (.85, (0, 0), 0, 0), (1.25, (0, 0), 0, heel), (2.65, (0, 0), 0, heel), (2.95, (0, 0), 0, 0), (end, (0, 0), 0, 0)]}
        side = .055; hips = [(0, (0, 0, 0)), (.3, (0, 0, 0)), (T["in"], (side, 0, ahead)), (T["off"], (side, 0, ahead)), (T["back"], (0, 0, 0)), (end, (0, 0, 0))]; row = lambda v: [(0, 0), (.4, 0), (T["in"], v), (T["off"], v), (T["back"] - .1, 0), (end, 0)]
        return solve(x.body, end, hands or {}, look=[(0, (0, 0, 0)), (.6, (0, .02, 0)), (T["in"], (.20, .06, -.10)), (T["off"], (.20, .06, -.10)), (T["off"] + .5, (0, 0, .02)), (end, (0, 0, 0))], bend=row(.10), tilt=row(-.05), hips=hips, feet=feet, seed=95, after=0, sway=.4, upright=True)
    i, j = int(round(T["in"] * FPS)) + 3, int(round(T["off"] * FPS)) - 3; lo, hi = .02, .30
    for _ in range(7):  # in as far as the clothes just touch, and as the knees go along
        mid = (lo + hi) / 2; clips = [body(x, mid) for x in people]; deep = max(v[0] for v in bodies(A, B, clips, HUG, range(i - 3, j + 5, 4)).values()); lo, hi = (mid, hi) if deep < .8 and max(legs(x, c)[0] for x, c in zip(people, clips)) < 15 else (lo, mid)
    ahead = lo; whole = range(0, int(end * FPS) + 1, 2); best = None
    for part, out in ((1.0, .02), (1.0, .05), (.85, .02), (.85, .05), (1.0, .08), (.90, .08), (.85, .08), (.90, .11), (1.0, -.01), (.70, .02), (.70, .05), (.55, .03)):  # on the way in and out the legs pass each other: the foot is set where they do so without touching, and without a knee that sinks
        stride[:] = part, out; now = [body(x, ahead) for x in people]; d = max(v[0] for v in bodies(A, B, now, HUG, whole).values()) + max(0, max(legs(x, c)[0] for x, c in zip(people, now)) - 14)
        if best is None or d < best[0] - .05:
            best = d, part, out
        if d < .8:
            break
    stride[:] = best[1:]; bare = [body(x, ahead) for x in people]; lift = [{s: 0.0 for s in SIDES} for _ in people]
    places = [{"Right": RIGHT[0], "Left": LEFT[0]} for _ in people]

    def held(k, place):
        """One of the two with the arms round the other: `place` says where each hand lies and how wide it goes round."""
        me, you = people[k], people[1 - k]; q = over(posed(you, bare[1 - k], (i + j) // 2), HUG); trunk = np.isin(you.strong, ("Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder")) & (abs(q[:, 1]) < 9); high = you.body.high; b = me.body; (aside, slope, clear_, out_, lift_) = place["Right"]; (nearer, lower, room) = place["Left"]

        def back(x, y):  # the clothes on the back, as I see them
            near = q[trunk & (abs(q[:, 0] - x) < .03) & (abs(q[:, 1] - y) < .03)]; near = near if len(near) else q[trunk & (abs(q[:, 1] - y) < .03)]; return np.array([x, y, near[:, 2].max()])
        mid = float(q[trunk][:, 0].mean()); aside = min(aside, mid - float(q[trunk][:, 0].min()) - .03); near = q[trunk & (abs(q[:, 0] - mid + aside) < .025)]; up_ = near[(near @ [0, np.cos(slope), np.sin(slope)]).argmax()] * [0, 1, 1] + [mid - aside, .004 + .7 * lift[k]["Right"], .004 + .7 * lift[k]["Right"]]; low_ = back(mid + nearer, high - lower) + [0, 0, .006 + lift[k]["Left"]]; P = np.array([b.knuckle * .9, b.palm() + .002, 0]); start = bare[k]["places"]
        S = {s: np.asarray(start[s + "Arm"])[(i + j) // 2] for s in SIDES}
        chest = q[trunk & (abs(q[:, 1] - high + .20) < .04)]; wide, deep = np.ptp(chest[:, 0]) / 2, float(chest[:, 2].mean()); f1, p1, f2, p2 = [.25, -.62, .72], [0, -.75, -.65], [-1, .22, .10], [0, 0, -1]
        above = np.array([mid - aside - .02 - out_, high + .13 + clear_, deep - .02]); beside = np.array([mid + wide + .09 + room, high - lower - .02, deep - .03]); behind = np.array([mid + wide + .02 + room, high - lower, low_[2] + .03 + room]); fa, pa, fb, pb, fc, pc = [.25, -.1, 1], [.5, -.85, 0], [-.35, .1, 1], [-1, 0, -.3], [-.8, .15, .6], [-.5, 0, -.85]  # over the shoulder, and round under the arm: the same way in and out
        right = [(0, None), (T["go"], None), (.72, S["Right"] + [-.12 - out_, .06, .24], [.1, .30, 1], [.7, -.5, -.2], P), (1.02, above, fa, pa, P), (T["in"] + .05, up_, f1, p1, P), (1.75, up_, f1, p1, P), (1.90, up_ + [0, .016, .016], f1, p1, P), (2.05, up_, f1, p1, P), (T["off"] - .1, up_, f1, p1, P), (2.88, above + [0, .01, 0], fa, pa, P), (3.2, S["Right"] + [-.13 - out_, -.02, .20], [.1, .1, 1], [.9, -.3, -.2], P), (T["back"], None), (end, None)]
        left = [(0, None), (T["go"], None), (.75, S["Left"] + [.14, -.26, .18], [-.1, .1, 1], [-1, 0, -.2], P), (1.05, beside, fb, pb, P), *([(1.20, behind, fc, pc, P)] if room else []), (T["in"] + .1, low_, f2, p2, P), (T["off"] - .1, low_, f2, p2, P), *([(2.74, behind, fc, pc, P)] if room else []), (2.88, beside, fb, pb, P), (3.2, S["Left"] + [.14, -.28, .12], [-.1, -.2, 1], [-1, 0, -.2], P), (T["back"], None), (end, None)]
        shape = lambda lies: [(0, "loose"), (.5, "open"), (T["in"], lies), (T["off"], lies), (3.2, "loose"), (end, "loose")]  # noqa: E731
        c = body(me, ahead, {"Right": Hand(right, shape("over"), elbow=(1.0, lift_, .1), bulge=0), "Left": Hand(left, shape("flat"), elbow=(1.0, -.5, 0), bulge=0)}); c["marks"] = T; return c

    def into_other(k, c, other, frames):
        """How deep (mm) each arm is in the other, or (that counts less: it is easier led out) in what I wear myself: while it lies there, and on its way."""
        me, you = people[k], people[1 - k]; _, own, hips = clear.laid_out(me.body, c); K = clear.walk(me.body, own, hips); them = sure_.person(you, other, HUG, PI, len(own)); told = {}
        for s in SIDES:
            deep = {n: max([(1 if name.startswith("the other ") else .4) * 1000 * float(v.max(initial=0)) for name, _, v, _ in rows if not name.startswith("the other's")] or [0]) for n, rows in clear.looked(me, *K, s, frames, them, thin=2).items()}; told[s] = max([v for n, v in deep.items() if i <= n <= j] or [0]), max([v for n, v in deep.items() if not i <= n <= j] or [0])
        return told
    row = [{side: [] for side in SIDES} for _ in people]
    for k in range(2):  # short arms do not come round a broad back, nor over a high shoulder down to the shoulder blade: each hand lies where this arm gets to without going through the other
        for n in range(max(len(RIGHT), len(LEFT))):
            place = {"Right": RIGHT[min(n, len(RIGHT) - 1)], "Left": LEFT[min(n, len(LEFT) - 1)]}; told = into_other(k, held(k, place), bare[1 - k], range(24, 100, 3))
            for s in SIDES:
                worth = told[s][0] + .7 * told[s][1] + .15 * n
                if place[s] not in [p for _, p in row[k][s]]:
                    row[k][s].append((worth, place[s]))
        for s in SIDES:
            row[k][s].sort(key=lambda x: x[0])
        places[k] = {s: row[k][s].pop(0)[1] for s in SIDES}

    def laid():
        for _ in range(4):  # a hand that lies in the other's clothes (short arms come to the shoulder at another slope) is laid higher, as much as it was in them
            out = [held(k, places[k]) for k in range(2)]
            worst = 0.0
            for k, (me, you) in enumerate(((A, B), (B, A))):
                m = len(out[k]["times"]); _, own, hips = clear.laid_out(me.body, out[k]); K = clear.walk(me.body, own, hips); them = sure_.person(you, out[1 - k], HUG, PI, m)
                for s in SIDES:
                    hand = np.char.startswith(me.strong[me.arm[s]].astype(str), s + "Hand"); d = max((float(v[hand[r]].max()) for rows in clear.looked(me, *K, s, [i, (i + j) // 2, j], them).values() for name, r, v, _ in rows if name.startswith("the other") and "arm" not in name and hand[r].any()), default=0.0)
                    lift[k][s] += d + .002 if d > .0008 else 0; worst = max(worst, d)
            if worst < .0008:
                break
        return out
    out = laid()
    best = None
    for turn in range(4):  # what leads the arms out of the other may leave a hand in the air over the back: it is laid as much nearer, and led out again; one that stays in the other where it lies goes to the next best place
        c = settled(A, B, out, HUG, 2, gain=.3); t = sure(A, B, c, HUG); deep = max([v[0] for k in "AB" for x in t[k]["hands"].values() for v in x.values()], default=0); off = [reached(A, B, c, HUG, k) for k in range(2)]; worst = max(max(0, deep - 1), .5 * max(0, max(v for o in off for v in o.values()) - .7 * NEAR["left hand on the other"]))
        if best is None or worst < best[0]:
            best = worst, c
        near = max(v for o in off for v in o.values()) <= .7 * NEAR["left hand on the other"]; moved = False
        if worst == 0 or turn == 3:
            break
        for k in range(2):
            for s in SIDES:
                into_ = max([v[0] for what, v in t["AB"[k]]["hands"][s].items() if what.startswith("the other")], default=0)
                if into_ > 1.6 and row[k][s]:
                    places[k][s] = row[k][s].pop(0)[1]; lift[k][s] = 0.0; moved = True
                elif off[k][s] > 4:
                    lift[k][s] -= .001 * (off[k][s] - 4)
        if near and not moved:  # nothing another turn could do
            break
        out = laid() if moved else [held(k, places[k]) for k in range(2)]
    return best[1], HUG


def reached(A, B, clips, gap, k, t=1.75):
    """How far (mm) each hand of one of the two is from the other while it should lie on them."""
    i = int(round(t * FPS)); here = [posed(A, clips[0], i), over(posed(B, clips[1], i), gap)]; me, you = (A, B)[k], (A, B)[1 - k]; tree = cKDTree(here[1 - k][np.char.find(you.strong.astype(str), "Hand") < 0]); return {s: 1000 * float(tree.query(here[k][np.char.startswith(me.strong.astype(str), s + "Hand")])[0].min()) for s in SIDES}


def air(A, B, clips, gap, cell=.005):
    """How much air (m) is left between the two right hands along the line from one person to the other, at the moment they should touch."""
    m = clips[0]["marks"]; i = int(round((m["touch"] + m["off"]) / 2 * FPS)); rows = [np.flatnonzero(np.char.startswith(w.strong.astype(str), "RightHand")) for w in (A, B)]
    p, q = posed(A, clips[0], i, rows[0]), over(posed(B, clips[1], i, rows[1]), gap); front = {}
    for x in p:
        k = tuple(np.round(x[:2] / cell).astype(int)); front[k] = max(front.get(k, -9), x[2])
    left = [x[2] - front[k] for x in q for k in [tuple(np.round(x[:2] / cell).astype(int))] if k in front]; return float(min(left, default=0.0))


def pressed(A, B, clips, gap, frames):
    """How deep (m) the arms of either go into the other person at these pictures, by the surfaces and not by their points."""
    worst = 0.0
    for k, (me, you) in enumerate(((A, B), (B, A))):
        _, own, hips = clear.laid_out(me.body, clips[k]); K = clear.walk(me.body, own, hips); them = sure_.person(you, clips[1 - k], gap, PI, len(own))
        for s in SIDES:
            worst = max([worst] + [float(v.max(initial=0)) for rows in clear.looked(me, *K, s, frames, them).values() for name, _, v, _ in rows if name.startswith("the other's") or name.startswith("the other ")])
    return worst


def alike(make, apart=meet.APART, aside=meet.PALMS[0], most=.04, soft=.0008):
    """Both do the same, each for themselves. No two hands are alike, so a little air stays between them: the two stand nearer by just that much. The air is told by points up to 8 mm apart, and fingers
    of two sizes may lie between those of the other: where the skins go into each other by more than `soft`, the two stand farther apart again, no farther than they must."""
    def both(A, B):
        clips = [windows.solved(x, make(x.body))[0] for x in (A, B)]; x = float(2 * aside); near = apart - float(np.clip(air(A, B, clips, (x, apart)) - .0005, -most, most)); m = clips[0]["marks"]; frames = list(range(int(m["touch"] * FPS) - 4, int(np.ceil(m["off"] * FPS)) + 5)); deep = lambda z: pressed(A, B, clips, (x, z), frames)
        if deep(near) > soft:
            lo, hi = near, near + .004
            while deep(hi) > soft and hi < near + .03:
                lo, hi = hi, hi + .004
            for _ in range(3):
                mid = (lo + hi) / 2; lo, hi = (lo, mid) if deep(mid) <= soft else (mid, hi)
            near = hi
        return clips, (x, round(near, 4))
    return both


def high_five(A, B):
    """What is measured on a hand alone does not tell whether two different ones meet with fingers and palms: where they do not, the hands lean a little more or less, and the first that is good is taken."""
    best = None
    for before in (.0012, .003, .0045, 0):
        clips, at = alike(functools.partial(meet.high_five, before=before), *meet.FIVE)(A, B); off = max(v / NEAR[k] for k, v in meeting(A, B, clips, at, "parleHighFive").items())
        if best is None or off < best[0]:
            best = off, clips, at
        if off <= 1:
            break
    return best[1:]


PAIR = {"parleShake": shake, "parleTwoKisses": two_kisses, "parleHug": hug, "parleFistBump": alike(meet.fist_bump, aside=meet.FISTS), "parleHighFive": high_five, **give.GIVE}
KEPT = ("times", "turns", "hips", "props", "partner", "marks", "met", "clasp", "told", "cheeks")


def stands(worn, clip):
    """How far (mm) a foot slides while its ball is on the floor, and the hardest jolt of a hand (m/s2)."""
    b = worn.body; _, own, hips = clear.laid_out(b, clip); P, _ = clear.walk(b, own, hips); worst = 0.0
    for s in SIDES:
        q = P[:, b.of[s + "ToeBase"]]; on = q[:, 1] < q[0, 1] + .003; go = np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1) * (on[1:] & on[:-1]); run = 0.0
        for g in go:
            run = run + g if g else 0.0; worst = max(worst, run)
    return round(1000 * worst, 1), round(max(float(np.linalg.norm(np.diff(P[:, b.of[s + "Hand"]], 2, axis=0), axis=1).max()) for s in SIDES) * 900, 1)


def legs(worn, clip):
    """How much more (degrees) a knee is bent than standing while its foot is on the floor, and how much lower (cm) the pelvis comes."""
    b = worn.body; _, own, hips = clear.laid_out(b, clip); P, _ = clear.walk(b, own, hips); most = (0.0, "", 0); of = b.of
    for s in SIDES:
        u, v = P[:, of[s + "UpLeg"]] - P[:, of[s + "Leg"]], P[:, of[s + "Foot"]] - P[:, of[s + "Leg"]]; k = 180 - np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))); toe = P[:, of[s + "ToeBase"]]; on = np.r_[True, np.linalg.norm(np.diff(toe, axis=0), axis=1) < .002]; e = (k - k[0]) * on; most = max(most, (float(e.max()), s, round(float(e.argmax()) / clear.RATE, 2)))
    return round(most[0]), *most[1:], round(100 * float(hips[0, 1] - hips[:, 1].min()), 1)


NEAR = {"fist to fist": 9, "fingers": 9, "palms": 6, "rims": 4, "thing in both hands": 3, "right hand on the other": 10, "left hand on the other": 10}  # mm: farther apart than this they do not meet (the points of a skin lie up to 8 mm apart). Faces have no number here: the heads stop where hair or hat touches, the cheeks stay 3-6 cm apart


def meeting(A, B, clips, gap, name):
    """How far (mm) from each other what has to meet stays, at the moment it should: nothing touching anything is "clean" as well, so this is asked for by itself. {what: mm}"""
    hand = [np.char.startswith(w.strong.astype(str), "RightHand") for w in (A, B)]

    def apart(i, a, b):
        p, q = posed(A, clips[0], i, np.flatnonzero(a)), over(posed(B, clips[1], i, np.flatnonzero(b)), gap); return 1000 * float(cKDTree(q).query(p)[0].min())
    at = lambda t: int(round(t * FPS)); m = clips[0].get("marks", {})
    if name == "parleFistBump":
        out = {"fist to fist": apart(at((m["touch"] + m["off"]) / 2), *hand)}
    elif name == "parleHighFive":
        i = at((m["touch"] + m["off"]) / 2); palm = [w.strong == "RightHand" for w in (A, B)]; out = {"palms": apart(i, *palm), "fingers": apart(i, *(h & ~p for h, p in zip(hand, palm)))}
    elif name == "parleToast":
        low, high, tall = grip.GLASS; a = np.linspace(0, 2 * np.pi, 180); ring = np.stack([high * np.cos(a), np.full(180, tall / 2), high * np.sin(a)], 1); rims = []
        for c in clips:
            r = np.array(c["props"]["glass"]["track"][at((m["touch"] + m["off"]) / 2)], float); rims.append(ring @ Rotation.from_quat(r[3:]).as_matrix().T + r[:3])
        out = {"rims": 1000 * float(cKDTree(over(rims[1], gap)).query(rims[0])[0].min())}
    elif name.startswith("parleGive"):
        p, q = (np.array(c["props"]["thing"]["track"][at(1.83)][:3], float) for c in clips); out = {"thing in both hands": 1000 * float(np.linalg.norm(p - over(q[None], gap)[0]))}
    elif name == "parleTwoKisses":
        face = [(w.strong == "Head") & (w.body.part == "skin") for w in (A, B)]; out = {"faces": max(apart(at(t), *face) for t in (1.29, 2.19))}
    elif name == "parleHug":
        out = {}
        for s in SIDES:
            mine = [np.char.startswith(w.strong.astype(str), s + "Hand") for w in (A, B)]; rest = [np.char.find(w.strong.astype(str), "Hand") < 0 for w in (A, B)]; out[s.lower() + " hand on the other"] = max(apart(at(1.75), mine[0], rest[1]), apart(at(1.75), rest[0], mine[1]))
    else:
        return {}
    return {k: round(v, 1) for k, v in out.items()}


def sure(A, B, clips, gap, clasp=False):
    out = {}; n = len(clips[0]["times"])
    for k, (me, you) in enumerate(((A, B), (B, A))):
        w = {"partner": {"at": list(gap), "turn": PI}}; t = sure_.sure(me, {**clips[k], **w, "props": {n: x for n, x in clips[k].get("props", {}).items() if "flat" in x or n in sure_.FAR}}, (you, clips[1 - k])); slide, jolt = stands(me, clips[k]); out["AB"[k]] = {"hands": {s: {x: v for x, v in t["hands"][s].items()} for s in SIDES}, "wrist": t["wrist"], "slide": slide, "jolt": jolt, "legs": legs(me, clips[k]), **{n: t[n] for n in clips[k].get("props", {}) if n in t}}
    d = bodies(A, B, clips, gap); i = max(d, key=lambda x: d[x][0]); out["bodies"] = [*d[i], round(i / FPS, 2)]; return out


def wrong(told):
    """What is not good in what `sure` and `meeting` measured, by the limits of tests/test_toon_pair.py."""
    out = [f"{k} {side} hand {v[0]} mm in {what}" for k in "AB" for side, x in told[k]["hands"].items() for what, v in x.items() if v[0] > 1.7]
    for k in "AB":
        t = told[k]; out += [f"{k} {side} wrist {v}" for side, v in t["wrist"].items() if v > 45] + ([f"{k} foot slides {t['slide']}"] if t["slide"] > 10 else []) + ([f"{k} knee {t['legs'][0]}"] if t["legs"][0] > 15 else [])
    return out + ([f"{told['bodies'][0]} mm: {told['bodies'][1]}"] if told["bodies"][0] > 1 else []) + [f"{what} {v} mm apart" for what, v in told.get("meet", {}).items() if v > NEAR.get(what, 1e9)]


def main(argv):
    out, ga, gb, *names = argv; A, B = clear.Worn.read(ga), clear.Worn.read(gb); a, b = (Path(g).stem.replace("-jogo", "") for g in (ga, gb)); folder = Path(out) / f"{a}-{b}"; folder.mkdir(parents=True, exist_ok=True)
    for w in (A, B):
        w.body.worn = w; shop.at_rest(w.body)
    for name in names or PAIR:
        clips, gap = PAIR[name](A, B)
        for x, c in zip((a, b), clips):
            c["partner"] = {"clip": name, "at": list(gap), "turn": PI}; f = folder / f"{x}.json"; made = json.loads(f.read_text()) if f.exists() else {"clips": {}}; made["clips"][name] = {k: c[k] for k in KEPT if k in c}; f.write_text(json.dumps(made, separators=(",", ":"), default=lambda o: o.tolist()))
        print(a, b, name, "apart", gap, [c.get("told") for c in clips], json.dumps({**sure(A, B, clips, gap), "meet": meeting(A, B, clips, gap, name)}, default=float), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
