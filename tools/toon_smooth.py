"""
Turns in time: no trembling, no joint that flips over in a single picture, no way round that is the long one. What was even stays the very same, and so do the beats of a dance.

    from toon_smooth import repaired
    clip, told = repaired(worn, clip, name)

or  python tools/toon_smooth.py BODY.glb CLIPS.json OUT.json [NAME ...]

A clip is {"times", "turns": {bone: [[x, y, z, w]]}, "hips"} in the axes of the GLB. It is looked at 30 times a second and comes out so when something was put right, else it is given back as it came.

What is looked for in each joint, in the turn it makes against the bone above it:
- a wild picture: for a few pictures the joint is somewhere else, or goes nearly all the way round and is back. Those pictures are not believed; the way between the good ones beside them is.
- trembling: there, back and there again within a seventh of a second. Nobody means that: the quickest that people wave or shake a limb on purpose is four or five times a second.
- a flip: in one picture the joint turns much farther than in the picture before and the one after.

- a wrung wrist: what turns the palm is the whole forearm, but recorded clips lay all of it on the joint of the hand, and there the skin is twisted like the paper of a sweet. The forearm takes its part
  (`unwrung`); the hand stays where it was, to the last degree.

- a sole that lies on the floor (`grounded`) is not to pay for the leg that is evened: such a leg is evened by the way of its foot (`led`), which stays where it stands, and what is quick is even before it comes down and after it has left.
  Evened as if there were no floor, the snap of a knee as a runner's foot comes down puts the heel 10 to 20 mm into it.

Only at a fault the turns are evened (`evened`): a curve that keeps to what was recorded and whose bend changes as little as can be, the stiffer the longer the fault stays. Its pull ends a few pictures beside the
fault, so an accent elsewhere keeps its speed to the last degree. Such a curve lets slow and quick gestures through and stops only what is quicker than people are.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, RotationSpline

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

RATE = 30
# Degrees a picture: so much trembling nobody sees, and so much farther than beside it a joint may go in one picture.
TREMBLE, FLIP = 1.4, 5.0
# Once it is evened it is evened well: down to this part of that.
GOOD = 0.7
# A wild picture: at least so many degrees away, for so many pictures at most.
WILD, FEW = 25.0, 4
# How stiff the curve is at first, how much stiffer each time, how many times, and how many pictures its pull reaches past the fault.
STIFF, MORE, TIMES, REACH = 0.4, 1.7, 16, 2.0
# From so many degrees on a wrist is wrung; then of what is over `EASY` the forearm takes this part, begun within `SOON` degrees.
WRUNG, EASY, PART, SOON = 75.0, 40.0, 0.45, 15.0
# What a foot has gone from its place is given back as far as it is slower than so many pictures, with the leg stretched to this part of its length at most.
SLOW, STRAIGHT = 2.0, 0.995
# A sole whose lowest point is no farther than this (m) from the floor, for so many pictures at least, lies on it; there the way of a foot is believed so much more than elsewhere.
LIES, STAYS, KEPT = 0.002, 3, 1e6
# So many times what else is let through a leg may keep where the foot would leave its place otherwise: that little (2.4 degrees of trembling in a picture, a flip of 8.5) is seen less than a sole in the floor.
BEARS = 1.7
# Whose turn follows that of another bone by the half (`toon_start.HELPERS`): (above, below, helper).
HELPERS = [(s + a, s + b, s + h) for s in ("Left", "Right") for a, b, h in (("Shoulder", "Arm", "ShoulderHelper"), ("Arm", "ForeArm", "ElbowHelper"), ("ForeArm", "Hand", "WristHelper"))]


def signed(q):
    """The same turns, each written with the sign that is nearer to the one before."""
    return q * np.concatenate([[1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))])[:, None]


def angle(p, q):
    """Degrees between turns, the short way."""
    return np.degrees(2 * np.arccos(np.clip(abs((p * q).sum(-1)), 0, 1)))


def steps(q):
    """The turn from each picture to the next, as (pictures - 1, 3) degrees."""
    r = Rotation.from_quat(q)
    return np.degrees((r[:-1].inv() * r[1:]).as_rotvec())


def wild(q):
    """Which pictures are not to be believed: the joint is far off for a few of them (or runs nearly all the way round) and is then where it was, or near it."""
    out = np.zeros(len(q), bool); go = angle(q[:-1], q[1:]); past = np.concatenate([[0], np.cumsum(go)]); before, after = (np.concatenate([[0], go[:-1]]), np.concatenate([go[1:], [0]]))
    # It leaves with a leap and comes back with one. (An arm that is flung out in a dance is as fast, but it gathers its speed and loses it again.)
    leaves, comes = (go >= WILD) & (go > 3 * before), (go >= WILD) & (go > 3 * after)
    for i in np.flatnonzero(leaves):
        for j in range(i + 2, min(i + FEW + 2, len(q))):
            if comes[j - 1] and past[j] - past[i] > 3 * float(angle(q[i], q[j])) + WILD:
                out[i + 1:j] = True
                break
    return out


def trembling(v):
    """(degrees, the last picture) for each picture where a there, back and there again within a seventh of a second begins in the steps `v`: the smallest of the three; 0 where none does."""
    e, n = np.linalg.norm(v, axis=1), len(v); much, last = np.zeros(n), np.arange(n)
    back = {k: (v[:-k] * v[k:]).sum(1) < -.5 * e[:-k] * e[k:] for k in range(1, 4) if n > k}  # whether a step and the one `k` later go against each other
    for x in back:
        for y in range(x + 1, 5):
            m = n - y
            if m > 0:
                least = np.where(back[x][:m] & back[y - x][x:x + m], np.minimum(np.minimum(e[:m], e[x:x + m]), e[y:]), 0); more = least > much[:m]
                much[:m][more] = least[more]; last[:m][more] = np.arange(y, n)[more]
    return much, last


def flips(v):
    """How much farther the joint turns in each step than in the greater of the two beside it, degrees."""
    e = np.linalg.norm(v, axis=1); beside = np.pad(e, 1, mode="edge")
    return e - np.maximum(beside[:-2], beside[2:])


def faults(q, loop=False):
    """How far each picture is over what is let through (1: just as much as that), and the worst trembling and flip."""
    n = len(q) - 1; over = np.zeros(n + 1); round_ = min(6, n) if loop else 0; worst = 0.0
    if round_:  # the end of a loop goes on with its beginning
        q = np.concatenate([q, q[1:1 + round_] * (1 if q[0] @ q[-1] > 0 else -1)])
    for some in (q, (q[1:] + q[:-1]) / 2):  # also as somebody sees it who looks half a picture later
        much, last = trembling(steps(some)); worst = max(worst, float(much.max(initial=0)))
        for i in np.flatnonzero(much > GOOD * TREMBLE / 2):
            at = np.arange(i, last[i] + 2); at = at % n if loop else np.minimum(at, n); over[at] = np.maximum(over[at], much[i] / TREMBLE)
    flip = flips(steps(q))
    if round_:
        flip[0] = flip[n]; flip = flip[:n]
    for i in np.flatnonzero(flip > GOOD * FLIP / 2):
        at = np.arange(i - 1, i + 3); at = at % n if loop else at[(at >= 0) & (at <= n)]; over[at] = np.maximum(over[at], flip[i] / FLIP)
    if loop:
        over[-1] = over[0] = max(over[0], over[-1])
    return over, worst, float(flip.max(initial=0))


def evened(q, stiff, sure=None):
    """The curve through the turns `q` (written with signs that go on) that keeps to them where they are `sure` and whose bend changes little where it is `stiff` (a number a picture)."""
    out = curve(q, stiff, sure)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def curve(q, stiff, sure=None):
    """The same for rows of any kind."""
    n = len(q); sure = np.ones(n) if sure is None else sure; d = np.array([-1.0, 3.0, -3.0, 1.0]); band = np.zeros((4, n)); band[3] = sure
    pull = (stiff[1:-2] + stiff[2:-1]) / 2
    for a in range(4):
        for b in range(a, 4):  # the upper half of the sum of `pull` times the third differences by themselves, row by row
            band[3 - (b - a), b:b + n - 3] += pull * d[a] * d[b]
    return solveh_banded(band, q * sure[:, None])


def calmed(q, loop=False):
    """One joint: its turns with the faults evened out, and what was wrong and is: {"wild", "tremble", "flip"} or None when nothing was."""
    q = signed(q); bad = wild(q); was = faults(q, loop)
    if not bad.any() and was[0].max() <= 1:
        return q, None
    if bad[[0, -1]].any() or bad.sum() > len(q) - 4:
        bad[:] = False
    if bad.any():  # over the bad ones by the way of the good ones: the sign is that of the last good one
        good = np.flatnonzero(~bad); q = np.stack([np.interp(np.arange(len(q)), good, c) for c in signed(q[good]).T], 1); q /= np.linalg.norm(q, axis=1, keepdims=True)
    many = min(12, len(q) - 1) if loop else 0
    around = lambda x: np.concatenate([x[-1 - many:-1], x, x[1:1 + many]]) if many else x
    turn = 1.0 if not many or q[0] @ q[-1] > 0 else -1.0  # (a joint that goes once round in a loop comes back with the other sign)
    wide = np.concatenate([q[-1 - many:-1] * turn, q, q[1:1 + many] * turn]) if many else q
    stiff, sure = np.zeros(len(q)), np.where(bad, 1e-4, 1.0); stiff[np.convolve(bad, np.ones(5), "same") > 0] = STIFF * MORE ** 4; best = q
    for _ in range(TIMES + 1):
        if stiff.any():
            pull = gaussian_filter1d(around(stiff), REACH) * 1.5; best = evened(wide, np.where(pull > 1e-3, pull, 0), around(sure))[many:many + len(q)]
        over = faults(best, loop)[0]
        if over.max() <= GOOD:
            break
        wrong = over > GOOD; stiff[wrong] = np.maximum(stiff[wrong] * MORE, STIFF)
    if loop:  # its two ends are one picture
        best = best.copy(); best[-1] = best[0] * turn
    now = faults(best, loop)
    return best, {"wild": int(bad.sum()), "tremble": (round(was[1], 1), round(now[1], 1)), "flip": (round(was[2], 1), round(now[2], 1))}


def between(q, stays, loop=False):
    """One joint evened only between the pictures in which it `stays` as it is: there somebody has put it. Where no way between them can do it, the best that was found."""
    q = signed(q); many = min(12, len(q) - 1) if loop else 0; turn = -1.0 if many and q[0] @ q[-1] < 0 else 1.0; free = np.convolve(np.pad(~stays, 1, mode="edge"), np.ones(3), "valid") > 0
    around = lambda x, sign=1.0: np.concatenate([x[-1 - many:-1] * sign, x, x[1:1 + many] * sign]) if many else x
    stiff, sure, best = np.zeros(len(q)), np.where(stays, KEPT, 1.0), q; over = faults(q, loop)[0]; least = over.max()
    for _ in range(TIMES):
        wrong = (over > GOOD) & free
        if not wrong.any():
            break
        stiff[wrong] = np.maximum(stiff[wrong] * MORE, STIFF); pull = gaussian_filter1d(around(stiff), REACH) * 1.5
        now = evened(around(q, turn), np.where(pull > 1e-3, pull, 0), around(sure))[many:many + len(q)]; now[stays] = q[stays]; over = faults(now, loop)[0]
        if over.max() < .98 * least:
            best, least = now, over.max()
    return best


def closes(first, last):
    """Whether the last picture of a clip is its first one again: all joints within 3 degrees of it."""
    return bool(angle(first, last).max() < 3)


def even_times(times):
    """Whole pictures at 30 a second for a clip of these times. The clip becomes as long as that by the hundredth part of a second, so that its last picture stands as long as all others."""
    return np.arange(max(int(round((times[-1] - times[0]) * RATE)), 1) + 1) / RATE


def pictures(times, q, at):
    """Turns told at `times`, at other times (shares of the whole, 0 to 1): with even speed over the keys, not at a constant one from key to key."""
    if len(q) == len(at) and np.allclose((times - times[0]) / (times[-1] - times[0]), at, atol=1e-3):
        return q
    q, share = signed(q), (times - times[0]) / (times[-1] - times[0])
    if np.abs(q - q[0]).max() < 1e-7:
        return np.repeat(q[:1], len(at), 0)
    return signed(RotationSpline(share, Rotation.from_quat(q))(at).as_quat())


def half(first, own):
    """What a helper turns when the bone below it lies `first` at rest and `own` now: half of the way."""
    q = (Rotation.from_quat(first).inv() * Rotation.from_quat(own)).as_quat(); q = q * np.where(q[:, 3:] < 0, -1, 1) + (0, 0, 0, 1)
    return (Rotation.from_quat(first) * Rotation.from_quat(q)).as_quat()


def round_it(q, first, along, before):
    """How far (degrees) a bone is turned round the way `along` since it lay at rest as `first`; seen from the bone above it (`before`) or from itself."""
    since = Rotation.from_quat(q) * Rotation.from_quat(first).inv() if before else Rotation.from_quat(first).inv() * Rotation.from_quat(q)
    q = since.as_quat(); a = np.degrees(np.unwrap(2 * np.arctan2(q[:, :3] @ along, q[:, 3])))
    return a - 360 * np.round(np.median(a) / 360)


def unwrung(fore, hand, first, along):
    """Forearm and hand with a part of the hand's turn round the forearm given to that, and how far the wrist was and is wrung at most (degrees). `first`: both as they lie at rest, `along`: the way from elbow to
    wrist. What the forearm has already counts, so that doing it twice is doing it once."""
    along = np.asarray(along, float) / np.linalg.norm(along)
    own, wrist = round_it(fore, first[0], along, False), round_it(hand, first[1], along, True); whole = own + wrist; was = float(abs(wrist).max())
    over = np.maximum(abs(whole) - EASY, 0); give = np.sign(whole) * np.maximum(PART * over ** 2 / (over + SOON) - np.sign(whole) * own, 0)
    if abs(whole).max() <= WRUNG or abs(give).max() < 1:
        return fore, hand, (was, was)
    by = Rotation.from_rotvec(np.radians(give)[:, None] * along)
    return signed((Rotation.from_quat(fore) * by).as_quat()), signed((by.inv() * Rotation.from_quat(hand)).as_quat()), (was, float(abs(wrist - give).max()))


def walked(body, turns, hips):
    """Places and turns of all bones for turns told by name."""
    import toon_clear

    full = np.repeat(body.turn[None], len(hips), 0)
    for n, q in turns.items():
        if n in body.of:
            full[:, body.of[n]] = Rotation.from_quat(q).as_matrix()
    return toon_clear.walk(body, full, hips)


def grounded(worn, turns, hips):
    """{side: in which pictures the sole lies on the floor}, neither over it nor in it: there somebody has put it. Nothing for a body whose points are not known."""
    out = {}
    if not hasattr(worn, "posed"):
        return out
    P, W = walked(worn.body, turns, hips)
    for side in ("Left", "Right"):
        rows = np.flatnonzero(np.isin(worn.strong, (side + "Foot", side + "ToeBase")))
        if not len(rows):
            continue
        rows = rows[worn.points[rows, 1] < worn.points[rows, 1].min() + .03]; rows = rows[::max(len(rows) // 400, 1)]
        lies = np.array([abs(worn.posed(P, W, i, rows)[:, 1].min()) < LIES for i in range(len(P))]); edge = np.flatnonzero(np.diff(np.r_[0, lies, 0]))
        for a, b in zip(edge[::2], edge[1::2]):
            if b - a < STAYS and a > 0 and b < len(lies):
                lies[a:b] = False
        if lies.any():
            out[side] = lies
    return out


def put(body, side, hip, knee, foot, W, above, goal, lie):
    """The own turns of a leg that lies so (`hip`, `knee`, `foot`, turns `W`) once its foot is at `goal` and turned as `lie`: {bone: turns}. The knee keeps its plane. `above`: how the pelvis lies then."""
    import toon_clear

    i, j = (body.of[side + n] for n in ("UpLeg", "Leg")); a, b = (np.linalg.norm(body.local[body.of[side + n]]) for n in ("Leg", "Foot")); far = np.linalg.norm(foot - hip, axis=1); want = np.clip(np.linalg.norm(goal - hip, axis=1), abs(a - b) + 1e-4, np.maximum(far, STRAIGHT * (a + b)))
    bend = [np.arccos(np.clip((a * a + b * b - d * d) / (2 * a * b), -1, 1)) for d in (far, want)]; axis = np.cross(knee - hip, foot - knee); axis /= np.maximum(np.linalg.norm(axis, axis=1), 1e-9)[:, None]
    shin = Rotation.from_rotvec(axis * (bend[0] - bend[1])[:, None]).as_matrix(); new = knee + np.einsum("tij,tj->ti", shin, foot - knee); leg = toon_clear.least(new - hip, goal - hip); world = [above, leg @ W[:, i], leg @ shin @ W[:, j], lie]
    return {side + n: signed(Rotation.from_matrix(world[m].transpose(0, 2, 1) @ world[m + 1]).as_quat()) for m, n in enumerate(("UpLeg", "Leg", "Foot"))}


def led(body, was, own, hips, side, lies, loop=False):
    """A leg whose sole `lies` on the floor in some pictures, evened by the way of its foot instead of joint by joint: hip and knee of who runs go against each other so that the foot goes straight, and evened each for itself they take
    it a hand's breadth away and into the floor. Where it lies the foot stays to the hair; between that its way and its turn get as stiff as it takes. Gives ({bone: turns}, how far the worst picture is over what is let through)."""
    P0, W0 = walked(body, was, hips); P, W = walked(body, own, hips); i, j, k = (body.of[side + n] for n in ("UpLeg", "Leg", "Foot")); go = P[:, i] - P0[:, i]; n = len(hips); many = min(12, n - 1) if loop else 0
    around = lambda x: np.concatenate([x[-1 - many:-1], x, x[1:1 + many]]) if many else x
    q = signed(Rotation.from_matrix(W0[:, k]).as_quat()); turn = -1.0 if many and q[0] @ q[-1] < 0 else 1.0; wide = np.concatenate([q[-1 - many:-1] * turn, q, q[1:1 + many] * turn]) if many else q; sure = np.where(lies, KEPT, 1.0); free = np.convolve(around(~lies), np.ones(5), "same")[many:many + n] > 0
    stiff, best, least = np.zeros(n), None, np.inf
    for _ in range(TIMES + 1):
        goal, lie = P0[:, k], W0[:, k]
        if stiff.any():
            pull = gaussian_filter1d(around(stiff), REACH) * 1.5; pull = np.where(pull > 1e-3, pull, 0); cut = slice(many, many + n)
            goal, lie = curve(around(goal), pull, around(sure))[cut], Rotation.from_quat(evened(wide, pull, around(sure))[cut]).as_matrix()
        turned = put(body, side, P[:, i], P0[:, j] + go, P0[:, k] + go, W0, W[:, body.parent[i]], goal, lie); over = np.max([faults(x, loop)[0] for x in turned.values()], axis=0)
        if over.max() < .98 * least:
            best, least = turned, float(over.max())
        wrong = (over > GOOD) & free  # (what lies wholly in the pictures that stay no way between them can better)
        if not wrong.any():
            break
        stiff[wrong] = np.maximum(stiff[wrong] * MORE, STIFF)
    return best, least


def stood(body, was, own, hips, loop=False):
    """The legs of `own` once more, with the feet where they were in `was`. The joints of a leg are evened each for itself, and what one gave the next does not take back: a foot that stood would wander. What a foot
    has gone from its place and its lie is given back, but only the slow part of it, so that no trembling comes back with it."""
    import toon_clear

    def slow(x):
        return gaussian_filter1d(x[:-1], SLOW, axis=0, mode="wrap")[np.r_[:len(x) - 1, 0]] if loop else gaussian_filter1d(x, SLOW, axis=0, mode="nearest")

    P0, W0 = walked(body, was, hips); P, W = walked(body, own, hips); out = dict(own)
    for side in ("Left", "Right"):
        names = [side + n for n in ("UpLeg", "Leg", "Foot")]
        if any(n not in own or n not in body.of for n in names):
            continue
        i, j, k = (body.of[n] for n in names); hip, knee, foot = P[:, i], P[:, j], P[:, k]; a, b = (np.linalg.norm(body.local[n]) for n in (j, k))
        goal = foot + slow(P0[:, k] - foot); lie = Rotation.from_rotvec(slow(Rotation.from_matrix(W0[:, k] @ W[:, k].transpose(0, 2, 1)).as_rotvec())).as_matrix() @ W[:, k]
        turned = put(body, side, hip, knee, foot, W, W[:, body.parent[i]], goal, lie)
        if all(now <= max(before, most * GOOD) for n in names for now, before, most in zip(faults(turned[n], loop)[1:], faults(own[n], loop)[1:], (TREMBLE, FLIP))):
            out.update(turned)
    return out


def repaired(worn, clip, name=""):
    """The clip without trembling and flips (the very same one when there was none), and what was found: {"joints": {bone: ...}}. `worn`: a `toon_clear.Worn`, or anything with its `body` (then nobody knows where its soles are, and `stood` alone cares for the feet)."""
    times = np.array(clip["times"], float)
    if len(times) < 5 or times[-1] - times[0] < .15:
        return clip, {"joints": {}}
    new = even_times(times); share = new / new[-1]; turns = {n: np.array(q, float) for n, q in clip["turns"].items()}
    own, wrong = {}, {}
    for n, q in turns.items():
        if n.endswith("Helper") or len(q) != len(times):
            continue
        q = signed(q / np.linalg.norm(q, axis=1, keepdims=True)); bad = wild(q)
        if bad.any() and not bad[[0, -1]].any() and (~bad).sum() > 4:  # before anything is drawn through them
            good = ~bad; q = signed(RotationSpline(times[good], Rotation.from_quat(signed(q[good])))(times).as_quat()); wrong[n] = int(bad.sum())
        own[n] = pictures(times, q, share)
    if not own:
        return clip, {"joints": {}}
    loop = closes(*(np.stack([q[i] for q in own.values()]) for i in (0, -1))); told, raw = {}, dict(own)
    even = {n: calmed(q, loop) for n, q in own.items()}
    hips = np.array(clip["hips"], float); at = (times - times[0]) / (times[-1] - times[0])  # (as the turns: with straight lines here and curves there a foot that stands would tremble)
    hips = hips if len(hips) == len(share) and np.allclose(at, share, atol=1e-3) else CubicSpline(at, hips)(share) if len(hips) == len(times) else np.repeat(hips[:1], len(share), 0)
    lies = grounded(worn, raw, hips) if any(what for n, (_, what) in even.items() if n == "Hips" or "Leg" in n or "Foot" in n or "Toe" in n) else {}
    for n, (q, what) in even.items():
        own[n] = q
        if what or n in wrong:
            told[n] = {**(what or {"tremble": (0.0, 0.0), "flip": (0.0, 0.0)}), "wild": wrong.get(n, 0) + (what["wild"] if what else 0)}
    body, wrists = worn.body, {}
    for side in ("Left", "Right"):
        fore, hand = side + "ForeArm", side + "Hand"
        if hand in own and hand in body.of:
            if fore not in own:
                own[fore] = np.repeat(turns[fore][:1] if fore in turns else Rotation.from_matrix(body.turn[body.of[fore]]).as_quat()[None], len(share), 0)
            own[fore], own[hand], (was, now) = unwrung(own[fore], own[hand], [Rotation.from_matrix(body.turn[body.of[n]]).as_quat() for n in (fore, hand)], body.local[body.of[hand]])
            if now < was:
                wrists[side] = round(was, 1), round(now, 1)
    if not told and not wrists:
        return clip, {"joints": {}}
    legs = own if {"Hips", *(side + n for side in ("Left", "Right") for n in ("UpLeg", "Leg", "Foot"))}.isdisjoint(told) else stood(body, raw, own, hips, loop)
    for side, on in lies.items():
        names = [side + n for n in ("UpLeg", "Leg", "Foot")]
        if legs is own or any(n not in own or n not in body.of for n in names):
            continue
        (P0, _), (P, _) = walked(body, raw, hips), walked(body, legs, hips); far = np.linalg.norm((P - P0)[:, body.of[side + "Foot"]], axis=1)[on].max(); turned, over = led(body, raw, own, hips, side, on, loop)
        if over <= 1 or over <= BEARS and far > LIES:
            legs = {**legs, **turned, **({side + "ToeBase": raw[side + "ToeBase"]} if side + "ToeBase" in raw else {})}
    given, own = {n for n in own if legs[n] is not own[n]}, legs
    for n in given & set(told):  # what is left in a leg that was given its place back
        left = faults(own[n], loop); told[n] |= {"tremble": (told[n]["tremble"][0], round(left[1], 1)), "flip": (told[n]["flip"][0], round(left[2], 1))}
    for _, below, helper in HELPERS:
        if helper in turns and below in own and below in body.of:
            own[helper] = half(Rotation.from_matrix(body.turn[body.of[below]]).as_quat(), own[below])
    out = {**clip, "times": np.round(new, 4).tolist(), "hips": np.round(hips, 5).tolist(),
           "turns": {n: np.round(signed(own[n]) if n in own else np.repeat(q[:1], len(new), 0), 6).tolist() for n, q in {**{n: q for n, q in own.items() if n not in turns}, **turns}.items()}}
    if len(times) == len(new) and np.allclose(times, new, atol=1e-3):  # what was not touched keeps its very numbers
        touched = set(told) | given | {side + word for side in wrists for word in ("ForeArm", "Hand")}; touched |= {helper for _, below, helper in HELPERS if below in touched}
        touched |= {n for n, q in turns.items() if ((q[1:] * q[:-1]).sum(1) < 0).any()}
        out.update(times=clip["times"], hips=clip["hips"], turns={n: q if n in touched or n not in clip["turns"] else clip["turns"][n] for n, q in out["turns"].items()})
    return out, {"joints": told, "loop": loop, **({"wrists": wrists} if wrists else {})}


def lively(body, clip):
    """How lively a movement is: for hands, feet and head the greatest speeds (m/s: the highest, and the mean of the ten highest beats) and how far each gets from the hips (m)."""
    import toon_clear

    _, own, hips = toon_clear.laid_out(body, clip); P, _ = toon_clear.walk(body, own, hips); out = {}
    for n in ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"):
        p = P[:, body.of[n]]; v = np.linalg.norm(np.diff(p, axis=0), axis=1) * RATE; beats = np.sort(v[1:-1][(v[1:-1] >= v[:-2]) & (v[1:-1] >= v[2:])])[-10:]
        out[n] = {"most": round(float(v.max()), 2), "beats": round(float(beats.mean()), 2) if len(beats) else 0.0, "reach": round(float(np.linalg.norm(p - P[:, 0], axis=1).max()), 3), "high": round(float(p[:, 1].max()), 3)}
    return out


def main(argv):
    from toon_clear import Worn
    glb, clips, out, *names = argv; src = json.loads(Path(clips).read_text())["clips"]; worn = Worn.read(glb); body = worn.body; done = {}
    for name in names or src:
        done[name], told = repaired(worn, src[name], name); a, b = lively(body, src[name]), lively(body, done[name])
        print(f"{name:20}", " ".join(f"{n} {w['tremble'][0]}>{w['tremble'][1]} {w['flip'][0]}>{w['flip'][1]}{' wild ' + str(w['wild']) if w['wild'] else ''};" for n, w in told["joints"].items() if "Hand" not in n[5:]) or "even", *(f"{side} wrist {was}>{now}" for side, (was, now) in told.get("wrists", {}).items()),
              "| speed", " ".join(f"{n} {a[n]['beats']}>{b[n]['beats']}" for n in a), "| reach", " ".join(f"{a[n]['reach']}>{b[n]['reach']}" for n in a), flush=True)
    Path(out).write_text(json.dumps({"clips": done}))


if __name__ == "__main__":
    main(sys.argv[1:])
