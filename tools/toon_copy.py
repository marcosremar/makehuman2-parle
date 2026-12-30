"""
Movements taken from people filmed doing them (`toon_seen`) and laid on a body so that the hand gets exactly to the thing of the game.

From the film come the timing, the speed curve and the shape of the way of the wrist, the elbow, and how far trunk and hips go along. From the body come where the way begins and ends and the grip.
Between the two the way is bent, not redrawn: what is missing at each end is added in the measure in which the hand has gone its way, so a hand that hurries in the film hurries here.
What the film does NOT give, and is worked out here: how the hand is turned, the fingers, the eyes (when the head of the filmed one says too little), the legs behind a counter.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_things as things  # noqa: E402
from toon_moves import FPS, SIDES, UP, Hand, about, counter, frame, gripped, ready, solve, with_hand  # noqa: E402

TOP = 1.02
SIZE = grip.GLASS


def gone(way):
    """The share of a way that is done, frame by frame."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]); return s / max(s[-1], 1e-6)


def stretched(x, many):
    at = np.linspace(0, len(x) - 1, many); return np.stack([np.interp(at, np.arange(len(x)), c) for c in x.reshape(len(x), -1).T], 1).reshape(many, *x.shape[1:])


def bent_to(way, a, z, first=(1, 1, 1)):
    """A filmed way made to begin at `a` and to end at `z`. `first`: under 1 what is missing that way (across, up, ahead) is made good early, over 1 late."""
    s = gone(way)[:, None] ** np.array(first, float); far, want = way[-1] - way[0], z - a; share = np.clip(want * far / np.maximum(far ** 2, .03 ** 2), .25, 1.25)  # a filmed way that goes farther, or elsewhere, is first made smaller
    out = (way - way[0]) * share; return a + out + (want - out[-1]) * s


def before_body(b):
    """Where a taken glass is held: before the belly, and always clear above the counter, however low the body is."""
    p = b.before(-.11, .36, .14); p[1] = max(p[1], TOP + SIZE[2] / 2 + .09); return p


def sunk(clip):
    """How deep the foot of the glass goes into the counter at the worst frame (mm)."""
    q = np.array(clip["props"]["glass"]["track"], float); up = Rotation.from_quat(q[:, 3:]).as_matrix()[:, :, 1]; low = q[:, 1] - SIZE[2] / 2 * abs(up[:, 1]) - SIZE[0] * np.sqrt(np.maximum(0, 1 - up[:, 1] ** 2)); return float(1000 * max(0.0, (TOP - low).max()))


def take(b, seen, side, begin, touch, lift, end, spot=None, way_of="stand", deep=0.0, yaw=None):
    """Takes a glass from the counter. `begin`, `touch`, `lift`, `end`: the seconds of the film at which the hand sets off, is at the thing, leaves with it, and has it before the body."""
    if side == "Left":
        seen = seen.flipped()
    f = lambda x: int(round(x * FPS)); k = min(1.0, b.reach / .46); near = b.front(TOP) + .045; tall = SIZE[2]; spot = np.array([-.17, TOP + tall / 2, near + .17 * k]) if spot is None else np.asarray(spot, float); g = gripped(b, way_of); held = before_body(b)
    S = b.at("RightArm"); w = seen.joints["Right"]; wrist = S + (w[:, 2] - w[:1, 0]) * b.reach * .98; line = w[:, 2] - w[:, 0]; line = line / np.linalg.norm(line, axis=1, keepdims=True); elbow = w[:, 1] - w[:, 0]; elbow = elbow - (elbow * line).sum(1, keepdims=True) * line  # how far it stands off the line from shoulder to hand, and to where: next to nothing when the arm is straight
    turn = lambda a: about(UP, np.array([a]))[0]; want = {}
    for name, at, a in (("spot", spot, yaw), ("held", held, yaw)):
        place, along, palm, _ = grip.hold(g, at, turn(a)); want[name] = (place - frame(along, palm) @ g.at, frame(along, palm))
    arm = sum(b.arm["Right"]); hang = np.array([-(max(b.side(b.high - arm - .1, b.high - arm + .22) + .060, abs(S[0]) + .02)), b.high - .97 * arm, S[2] + .035])
    F0 = frame([-.12, -1, .1], [1, -.12, -.12]); r0, r1, r2 = (Rotation.from_matrix(x) for x in (F0, want["spot"][1], want["held"][1])); soft = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    going = lambda s: (Rotation.from_rotvec((r1 * r0.inv()).as_rotvec() * soft(s * 1.3)[:, None]) * r0).as_matrix()  # how the hand lies on its way to the thing
    parts = [(begin, touch), (touch, lift), (lift, end)]; ways, turns, many = [], [], []
    for i, (p, q) in enumerate(parts):
        cut = wrist[f(p):f(q) + 1]
        if i == 1:  # the hand is on the thing: it stays there as long as in the film
            many.append(max(4, len(cut))); ways.append(np.repeat(want["spot"][0][None], many[-1], 0)); turns.append(np.repeat(r1.as_matrix()[None], many[-1], 0)); continue
        a, z = (hang, want["spot"][0]) if i == 0 else (want["spot"][0], want["held"][0]); new = bent_to(cut, a, z, (1, .7, 1.6) if i == 0 else (1, .8, 1.2)); s = gone(new); turn_ = going(s) if i == 0 else (Rotation.from_rotvec((r2 * r1.inv()).as_rotvec() * s[:, None]) * r1).as_matrix()
        if i == 0:
            new = new - turn_[:, :, 0] * (min(.115, .24 * b.reach) * soft(s / .4) * (1 - soft((s - .55) / .45)))[:, None]  # open hand first, then on to the thing along the fingers: never sideways through it
            d = new - S; ahead = np.sqrt(np.maximum((.66 * b.reach) ** 2 - d[:, 0] ** 2 - d[:, 1] ** 2, 0)); lack = np.where(ahead > 0, np.maximum(0, ahead - d[:, 2]), 0) * soft(s / .15) * (1 - soft((s - .8) / .2)); fine = np.linspace(0, 1, 60); lack = np.interp(s, fine, gaussian_filter1d(np.interp(fine, s, lack), 4, mode="nearest")); new = new + lack[:, None] * [0, 0, 1]  # up in a bow before the body, not straight up to the armpit
        longer = np.sqrt(np.linalg.norm(np.diff(new, axis=0), axis=1).sum() / max(1e-6, np.linalg.norm(np.diff(cut, axis=0), axis=1).sum())); many.append(int(round(len(cut) * float(np.clip(longer, .65, 1.9)))))  # a longer way than the filmed one takes longer and a shorter one less, as it does with people: by the root
        done, at = stretched(gone(cut)[:, None], many[-1])[:, 0], gone(new); ways.append(np.stack([np.interp(done, at, c) for c in new.T], 1)); s = np.interp(done, at, s)  # at each moment as far along as the filmed hand: its speed curve, on our way
        turns.append(going(s) if i == 0 else (Rotation.from_rotvec((r2 * r1.inv()).as_rotvec() * s[:, None]) * r1).as_matrix())
    still, rest = f(.30), f(.55); film = np.concatenate([np.zeros(still), stretched(np.arange(f(begin), f(touch) + 1), many[0]), stretched(np.arange(f(touch), f(lift) + 1), many[1]), stretched(np.arange(f(lift), f(end) + 1), many[2]), np.full(rest, f(end))]); film[:still] = f(begin)
    way = np.concatenate([np.repeat(ways[0][:1], still, 0), *ways, np.repeat(ways[2][-1:], rest, 0)]); way = gaussian_filter1d(way, 1.0, axis=0, mode="nearest"); n = len(way); t = np.arange(n) / FPS; T = {"begin": still / FPS, "touch": (still + many[0]) / FPS, "lift": (still + many[0] + many[1]) / FPS, "end": (still + sum(many)) / FPS}
    of = lambda x, much: gaussian_filter1d(np.interp(film, np.arange(len(x)), x) - x[f(begin)], 3, mode="nearest") * much * np.clip(t / .5, 0, 1)  # what the trunk of the filmed one does, from where it was
    s1, s2 = gone(ways[0]), gone(ways[2]); reach = np.concatenate([np.zeros(still), s1, np.ones(many[1]), 1 - s2, np.zeros(rest)]); reach = gaussian_filter1d(reach, 2, mode="nearest")
    lies_ = np.concatenate([np.repeat(turns[0][:1], still, 0), *turns, np.repeat(turns[2][-1:], rest, 0)]); keys = [(t[i], way[i] + lies_[i] @ g.at, lies_[i][:, 0], lies_[i][:, 1], g.at) for i in range(n)]
    e = np.stack([np.interp(film, np.arange(len(elbow)), c) for c in elbow.T], 1); e = gaussian_filter1d(e, 3, axis=0, mode="nearest"); d = way - S; low = soft((-d[:, 1] / np.linalg.norm(d, axis=1) - .5) / .4)[:, None]; pole = gaussian_filter1d(1.2 * e * [-1, 1, 1] * (1 - low) + np.array([.42, -.85, -.30]) * (1 - low) + np.array([.35, -.1, -1.0]) * low, 2, axis=0, mode="nearest"); hx, lean, tilt, twist = of(seen.shift[:, 0], .6 * b.reach), np.clip(of(seen.lean, .7), -.05, .25), np.clip(of(seen.tilt, .6), -.12, .12), np.clip(of(seen.yaw, .6), -.25, .25)
    size = [(0, "loose"), (T["begin"] + .05, "loose"), (T["begin"] + .62 * (T["touch"] - T["begin"]), ready(g, .30)), (T["touch"] - .10, ready(g, .55)), (T["touch"] + .08, g.shape), (t[-1], g.shape)]
    look = [(0, (0, 0, 0)), (T["begin"] - .12, (0, 0, 0)), (T["begin"] + .22, ("at", spot)), (T["touch"], ("at", spot)), (T["lift"] + .10, ("at", held)), (T["end"], (0, .10, 0)), (t[-1], (0, .02, 0))]; line = lambda v: [(t[i], v[i]) for i in range(0, n, 2)]
    clip = solve(b, t[-1], {"Right": Hand(keys, size, elbow=pole, bulge=0)}, look=look, bend=line(lean + deep * reach), twist=line(twist + .10 * reach), tilt=line(tilt), hips=[(t[i], (hx[i] - .012 * reach[i], -.004 * reach[i], .03 * deep * reach[i])) for i in range(0, n, 2)], seed=101, after=0)
    at, lies = with_hand(b, clip, "Right", g); a = f(T["touch"] + .06); at[:a] = at[a]; lies[:a] = lies[a]
    clip["props"] = {"glass": {"pieces": things.glass(SIZE), "track": things.rows(at, lies), "held": [[T["touch"] + .06, float(t[-1]), "right"]]}, "counter": counter(TOP, near)}; clip["marks"] = T; clip["film"] = film; clip["missed"] = float(1000 * np.linalg.norm(at[a] - spot)); clip["leans"] = float(np.degrees(np.arccos(np.clip(lies[a:, 1, 1], -1, 1))).max()); return clip


def best(b, seen, side, *when, **more):
    """`take` with the hand round the glass where the wrist is straightest, and the trunk no deeper than the arm asks for."""
    found = None
    for way_of, yaw in [(g, y) for g in ("stand", "low") for y in (-.6, -.2, .2, .6, 1.0)]:
        low = 0.0
        for deep in (0.0, .08, .16, .24, .32, .40):
            c = take(b, seen, side, *when, way_of=way_of, yaw=yaw, deep=deep, **more); low = deep
            if c["short"]["Right"][int(c["marks"]["touch"] * FPS) - 2:].max() < .003:
                break
        a, z = (int(c["marks"][x] * FPS) for x in ("touch", "end")); worth = np.degrees(abs(c["wrist"]["Right"][a:z]).sum(1).max()) + 2 * c["leans"] + c["missed"] + 40 * low
        if found is None or worth < found[0]:
            found = (worth, c, {"grip": way_of, "yaw": yaw, "deep": low, "wrist": np.degrees(abs(c["wrist"]["Right"][a:z]).max(0)).round().tolist(), "leans": round(c["leans"], 1), "missed": round(c["missed"], 1)})
    return found[1], found[2]


def by_hand(b, copied, told):
    """The same thing taken to the same place in the same time, from keys set by hand as our movements were made so far: to compare."""
    T = copied["marks"]; g = gripped(b, told["grip"]); k = min(1.0, b.reach / .46); near = b.front(TOP) + .045; spot = np.array([-.17, TOP + SIZE[2] / 2, near + .17 * k]); held = before_body(b); end = copied["times"][-1]; turn = about(UP, np.array([told["yaw"]]))[0]; at = lambda p: grip.hold(g, p, turn)
    keys = [(0, None), (T["begin"], None), (T["begin"] + .72 * (T["touch"] - T["begin"]), *at(spot + [-.03, .02, -.05])), (T["touch"], *at(spot)), (T["lift"], *at(spot)), (T["end"], *at(held)), (end, *at(held))]; u = told["deep"]
    c = solve(b, end, {"Right": Hand(keys, [(0, "loose"), (T["begin"], "loose"), (T["touch"] - .25, ready(g, .5)), (T["touch"] + .08, g.shape), (end, g.shape)], elbow=(.42, -.85, -.30), bulge=.03)}, look=[(0, (0, 0, 0)), (T["begin"], (0, 0, 0)), (T["begin"] + .3, ("at", spot)), (T["lift"], ("at", spot)), (T["end"], (0, .1, 0)), (end, (0, 0, 0))],
              bend=[(0, 0), (T["begin"], 0), (T["touch"], .06 + u), (T["lift"], .06 + u), (T["end"], 0), (end, 0)], twist=[(0, 0), (T["touch"], .05), (T["end"], 0)], hips=[(0, (0, 0, 0)), (T["touch"], (-.012, -.004, .01 + .03 * u)), (T["end"], (0, 0, 0))], seed=101, after=.12)
    p, w = with_hand(b, c, "Right", g); a = int(round((T["touch"] + .06) * FPS)); p[:a] = p[a]; w[:a] = w[a]; c["props"] = {**copied["props"], "glass": {**copied["props"]["glass"], "track": things.rows(p, w)}}; c["marks"] = T; return c


# whom it is taken from: file of `toon_seen`, from, to (seconds of the film), hand, then sets off, touches, leaves, has it (seconds from `from`)
TAKES = {"A": ("laura-439", 5.0, 7.0, "Left", (.45, 1.28, 1.36, 1.97)), "B": ("tkg-103.5", 109.0, 111.3, "Right", (.10, 1.24, 1.68, 2.25)), "C": ("fish-27.3", 27.4, 30.2, "Left", (.30, 1.45, 1.66, 2.60))}
