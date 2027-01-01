"""
Our own movements for names of the game that no other movement of ours answers to: a firm yes and a glad one, a no with the whole trunk, a phone that is typed on, sheets that are looked through, a drink that is held level, a seat with nothing to do.

    python tools/toon_named.py OUT.json BODY.glb [NAME ...]          the movements on this body

Most of them are those of `toon_talk`, `toon_moods` and `toon_moves`, done otherwise where a picture of them did not say at once what they are. All stand as `toon_moves.stance` has it, all have a face (`toon_faces`).
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_clear as clear  # noqa: E402
import toon_faces as faces  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_moods as moods  # noqa: E402
import toon_moves as moves  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_street as street  # noqa: E402
import toon_talk as talk  # noqa: E402
import toon_things as things  # noqa: E402
import toon_walk as walk  # noqa: E402
from toon_moods import CLOSE, LOW, at_pictures, at_rest, by_ways, chosen, clock, finished, freed, gaze, given, held_at, holding, laid, on_seat, one, seated_on, spread, trunk, turned, typing  # noqa: E402,F401
from toon_moves import CUP, FPS, LOWER, SHAPES, SIDES, UP, Hand, about, gripped, solve, track, unit, with_hand  # noqa: E402
from toon_outing import PHONE, eyes_of, felt, off_body, phone, shown  # noqa: E402
from toon_talk import CHEST, EASY, HANGS, OPEN, SOFT, Arm, Lies, act, asker, feel, living, spot_on  # noqa: E402
from toon_walk import breath, soft, waves  # noqa: E402


def nod_firm(b):
    """A firm yes: the chin up for a moment, then two deep nods, quick down and held there for a blink, chest and shoulders going along, and the head comes to rest a little over where it was."""
    end = 2.6; who = asker(b)
    c = act(b, end, {s: living(b, s, end, [(.24, -.05, .03), (.52, .14, .16 + d), (.86, -.03, .05), (1.16, .15, .18 + d), (1.60, -.04, .03), (2.0, 0, .01)]) for s, d in (("Right", .03), ("Left", 0))},
            [(0, (0, 0, 0)), (.22, ("at", who, 0)), (.26, (.0, -.16, 0)), (.50, (0, .58, 0)), (.60, (0, .58, 0)), (.86, (0, -.15, 0)), (1.12, (0, .62, 0)), (1.26, (0, .61, 0)), (1.60, (0, -.12, 0)), (1.95, (0, .03, 0)), (2.3, (0, 0, 0)), (end, (0, 0, 0))],
            bend=[(0, 0), (.24, -.07), (.58, .25), (.90, -.04), (1.22, .31), (1.34, .30), (1.68, -.05), (2.04, .01), (end, 0)], lifted={s: [(0, 0), (.24, .07), (.54, -.05), (.88, .05), (1.18, -.06), (1.62, .03), (2.1, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (.5, .25), (1.3, .25), (2.2, 0), (end, 0)], seed=221)
    return feel(c, mouthPress=[(0, 0), (.2, .0), (.5, .35), (1.2, .35), (1.7, 0), (end, 0)], mouthSmile=[(0, 0), (1.2, .2), (1.7, .55), (2.2, .4), (end, 0)], browInnerUp=[(0, 0), (.1, 0), (.26, .7), (.55, .3), (.88, .7), (1.2, .3), (1.6, .6), (2.3, 0), (end, 0)], browOuterUp=[(0, 0), (.26, .6), (.55, .2), (.88, .6), (1.2, .2), (1.6, .5), (2.3, 0), (end, 0)])


def gladly(b):
    """Yes, I hear you: not the two firm nods of `nod_firm`, but one slow deep bow of the head, laid over to the side and held a moment, a mere echo after it, and an open hand that comes up before the waist, palm up, and gives the word back."""
    end = 3.2; who = asker(b); out = .30 + .5 * b.belly()
    low = unit([.34 + .4 * b.belly(), -.93, .16]).tolist(), unit([out, -.10, .90]).tolist(), [-.45, .85, .10], (-.05, 0); high = low[0], unit([out + .16, .10, .90]).tolist(), [-.30, .92, .10], (-.12, 0)
    hand = Arm([(0, HANGS), (.25, HANGS), (.60, unit([.34 + .3 * b.belly(), -.94, .08]).tolist(), unit([.30 + .5 * b.belly(), -.72, .56]).tolist(), [-.95, .10, .10], (0, 0)), (1.00, *low), (1.35, *high), (1.85, *high), (2.20, *low), (2.52, unit([.32 + .3 * b.belly(), -.95, .08]).tolist(), unit([.28 + .5 * b.belly(), -.80, .46]).tolist(), [-.95, .0, .10], (0, 0)), (2.90, HANGS), (end, HANGS)], [(0, "loose"), (.55, SOFT), (1.15, OPEN), (1.95, OPEN), (2.50, EASY), (2.95, "loose"), (end, "loose")])
    c = act(b, end, {"Right": hand, "Left": living(b, "Left", end, [(.35, -.03, .02), (1.10, .08, .12), (1.70, .03, .10), (2.4, 0, .03)])},
            [(0, (0, 0, 0)), (.25, ("at", who, .03)), (.42, (.03, -.08, .06)), (1.05, (.08, .46, .20)), (1.40, (.08, .46, .21)), (1.95, (.03, -.02, .13)), (2.25, (.03, .13, .10)), (2.60, (.01, 0, .05)), (3.0, (0, 0, 0)), (end, (0, 0, 0))],
            bend=[(0, 0), (.42, -.03), (1.20, .20), (1.45, .20), (2.05, .02), (2.35, .05), (2.8, 0), (end, 0)], twist=[(0, 0), (1.2, .09), (1.9, .07), (2.7, 0), (end, 0)], lifted={s: [(0, 0), (.42, .05), (1.2, -.02), (1.9, .03), (2.6, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (1.1, -.6), (1.9, -.5), (2.8, 0), (end, 0)], seed=227)
    return feel(c, mouthSmile=[(0, 0), (.2, .1), (.9, .6), (2.2, .7), (2.8, .4), (end, 0)], cheekSquint=[(0, 0), (.5, 0), (1.1, .4), (2.2, .4), (2.8, 0), (end, 0)], eyeBlink=[(0, 0), (.85, 0), (1.10, .8), (1.35, .8), (1.65, 0), (end, 0)], browInnerUp=[(0, 0), (.08, 0), (.32, .8), (.9, .6), (1.6, .75), (2.3, .5), (2.9, 0), (end, 0)], browOuterUp=[(0, 0), (.08, 0), (.32, .6), (.9, .45), (1.6, .55), (2.3, .35), (2.9, 0), (end, 0)])


def shake_no(b):
    """A no for the whole of its time: the eyes first, the head far to one side and the other six times, the chest coming after it by a third, the shoulders and the hanging arms after the chest."""
    end = 3.6; d = .07; beats = [(.42, .66), (.88, -.72), (1.34, .72), (1.80, -.70), (2.26, .66), (2.72, -.52), (3.12, .22)]
    c = act(b, end, {s: living(b, s, end, [(t + .12, -k * .16 * v, .10) for t, v in beats]) for s, k in SIDES.items()}, [(0, (0, 0, 0)), (.10, (0, .02, 0)), *[(t, (v, d, .08 * v)) for t, v in beats], (3.40, (0, .01, 0)), (end, (0, 0, 0))], twist=[(0, 0), (.14, 0), *[(t + .09, .30 * v) for t, v in beats], (3.45, 0), (end, 0)],
            lifted={s: [(0, 0), (.5, .12), (2.7, .10), (3.4, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (.6, -.5), (1.6, -.3), (2.8, -.45), (3.4, 0), (end, 0)], bend=[(0, 0), (.4, -.035), (2.8, -.03), (3.4, 0), (end, 0)], seed=223)
    line = lambda sign: [(0, 0)] + [(t - .12, .75 * max(0, sign * v)) for t, v in beats] + [(3.4, 0), (end, 0)]
    c = feel(c, mouthPress=[(0, 0), (.4, .5), (2.8, .45), (3.4, 0), (end, 0)], mouthFrown=[(0, 0), (.4, .25), (2.8, .25), (3.4, 0), (end, 0)], browInnerUp=[(0, 0), (.3, .65), (2.8, .55), (3.4, 0), (end, 0)], browOuterUp=[(0, 0), (.3, .35), (2.8, .3), (3.4, 0), (end, 0)])
    t = np.arange(len(c["times"])) / FPS; left, right = (np.clip(one(t, *line(sign)), 0, 1).tolist() for sign in (1, -1)); c["face"].update(eyeLookOutLeft=left, eyeLookInRight=left, eyeLookInLeft=right, eyeLookOutRight=right); return c


def on_breastbone(b):
    """How high a palm lies on the breastbone under the collar: a little under the joint of the arm, but never so near to the neck that it lies at the throat, as it did where the shoulders stand high (Kátia, 2027-01-01)."""
    return min(b.high - .036 * b.reach / .46, b.at("Neck")[1] - .158)


def thanks(b):
    """`toon_talk.thanks` with the hand higher, flat on the breastbone under the collar, where no chest keeps it off the cloth, the fingers up towards the other shoulder: so the elbow hangs by the ribs. (Where a breast falls away steeply under the collar the hand lies more across it: upright the fingers stand in the air.)"""
    end = 3.9; who = asker(b); y = on_breastbone(b); steep = float(np.clip((b.front(y - .02) - b.front(y + .07) - .035) / .03, 0, 1)); flat_ = (*OPEN[:6], .95)
    heart = Lies(.95, 3.10, CHEST, lambda b: [spot_on(b, x, h) for h in (y, y - .02, y + .02) for x in (.0, -.025, .02)], [-.64 - .22 * steep, .76 - .36 * steep, .1], [.05, -1, -.10], press=flat_, rolls=(-.25, -.1, .05, .2))
    heart.taps = [(1.0, 1.95, .002)]
    wide = .3 * b.belly(); hip, waist = ((unit([.30 + wide, -.94, z]).tolist(), unit(f).tolist(), palm, (0, 0)) for z, f, palm in ((.14, [.10 + wide, -.66, .74], [-.97, .05, .10]), (.24, [-.34, .16, .92], [-.80, .05, -.55])))   # the elbow by the ribs and a little before them all the way: led by the wrist alone it shot out behind the back
    arm = Arm([(0, HANGS), (.12, HANGS), (.42, *hip), (.64, *waist), (.77, "lies", .05), (.95, "lies"), (3.10, "lies"), (3.24, "lies", .035), (3.34, *waist), (3.54, *hip), (3.80, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (.70, EASY), (.88, "lies"), (3.10, "lies"), (3.26, EASY), (3.55, "loose"), (end, "loose")], lies=heart)
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (.95, -.05, .05), (1.55, .12, .10), (2.4, .02, .08), (3.1, -.02, .02)])}, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.90, ("at", who, .05)), (1.45, (.02, .36, .08)), (1.75, (.02, .34, .09)), (2.20, ("at", who, .12)), (2.85, ("at", who, .08)), (3.3, (0, .02, .01)), (end, (0, 0, 0))], bend=[(0, 0), (.6, -.02), (1.45, .18), (1.75, .17), (2.3, .00), (3.2, 0), (end, 0)], twist=[(0, 0), (.9, .05), (2.2, .02), (3.2, 0), (end, 0)], weight=[(0, 0), (1.0, .5), (2.5, .2), (3.4, 0), (end, 0)], lifted={s: [(0, 0), (.9, 0), (1.45, .07), (2.1, .0), (end, 0)] for s in SIDES}, seed=211); c["lies"] = heart.told
    return feel(c, mouthSmile=[(0, 0), (.3, .35), (.9, .8), (1.7, .75), (2.2, 1), (3.2, .8), (end, 0)], cheekSquint=[(0, 0), (.5, 0), (1.1, .4), (2.8, .45), (3.4, 0), (end, 0)], browInnerUp=[(0, 0), (.3, .2), (.85, .7), (2.8, .65), (3.5, 0), (end, 0)], browOuterUp=[(0, 0), (.3, .1), (.85, .5), (2.8, .5), (3.5, 0), (end, 0)], eyeBlink=[(0, 0), (1.10, 0), (1.45, .75), (1.70, .75), (2.0, 0), (end, 0)])


# ---- with a phone
INDEX = ((-.18, -.26, -.14), (1.32, 1.58, .90), (1.36, 1.60, .92), (1.38, 1.58, .92), (.35, 1.1, .50), (1.1, .38), .6)  # quite straight (more than at rest, where every finger is bent a little), and the others a closed fist under it, the thumb over them


def there(b):
    """`toon_street.point_ahead` more to the side: who stands before them sees the whole finger by itself, and shoulder and chest go with the arm. The eyes are on it till the arm comes down."""
    return street.point(b, "Right", [-1.0, .08, .50], INDEX, (2.95, 3.45), (.999, .993))


def texting(b):
    """Types on a phone: it stands upright before the breast, over the belly and not under the chin, its glass to the eyes and its back to who looks at them, the elbow at the ribs, the thumb of the same hand going from letter to letter, head and eyes down on it; once the eyes go up, as one who thinks what to say. Goes round. (`toon_moods.texting`, with the phone nearer to the middle and upright. Lying between both hands it is a line from the front, and they seem to carry a tray.)"""
    end = 6.6; t = clock(end); w = one(t, (0, .25), (1.2, .30), (2.6, .25), (4.0, -.60), (5.2, -.55), (6.3, .2), (end, .25), even=.16); w += (.25 - w[0]) * soft(1 - t / .4) + (.25 - w[-1]) * soft(1 - (end - t) / .4); up = one(t, (0, 0), (3.10, 0), (3.50, 1), (4.00, .95), (4.35, 0), (end, 0), even=.07); air = breath(t, 3.3); q = waves(t, 31, 4, True)
    bend = .06 + .02 * one(t, (0, 0), (1.4, 1), (2.8, 0), (3.6, -1.6), (4.6, 0), (5.5, 1), (end, 0)); base = trunk(b, t, w, np.zeros((len(t), 3)), bend, .03 + .02 * q[:, 0], 33); own = laid(b, base); chest, P2 = turned(b, own, "Spine2"), own["all"][0][:, b.of["Spine2"]]; S = b.at("RightArm"); reach = b.reach

    def way(x, y, z, back):
        at = np.array([S[0] * x, S[1] - y * reach, 0]); at[2] = max(S[2] + z * reach, b.front(at[1]) + .055); lies = shown(at, eyes_of(b) + [.6 * at[0], -.03, .02], 0, back)
        at = off_body(b, at, lies, PHONE, .045); half = Rotation.from_rotvec(.6 * Rotation.from_matrix(chest).as_rotvec()).as_matrix(); place = P2 + np.einsum("tij,j->ti", half, at - b.at("Spine2")) + np.stack([.008 * q[:, 1], .004 * air + .008 * q[:, 2] - .030 * up, .006 * q[:, 3]], 1); return place, half @ about([1.0, 0, 0], .05 * q[:, 1] + .28 * up) @ about(UP, .07 * q[:, 2]) @ lies
    slants = sorted((.8, 1.0, 1.2, .6), key=lambda x: round(max(0, typing(b, x).told["poke"] - .4) + .3 * max(0, 12 - typing(b, x).told["apart"])))[:3]
    few = [0, len(t) // 2]; ways = [((x, y, z, back, slant), 4 * (y - .26) ** 2 + 1.2 * (back + .35) ** 2 + 1.5 * (z - .62) ** 2 + 1.2 * (x - .25) ** 2) for x in (.10, .30) for y in (.20, .28) for z in (.54, .64) for back in (-.30, -.22) for slant in slants]

    def put(what):
        return {"Right": tuple(x[few] for x in holding(b, typing(b, what[4]), *way(*what[:4])))}
    best = chosen(b, base, few, ways, put, CLOSE, LOW); g = typing(b, best[0][4])
    place, lies = way(*best[0][:4]); yaw, down = gaze(b, base, place, .48); base.head[:, 0] += yaw * (1 - up) + .32 * up; base.head[:, 1] += down * (1 - up) - .06 * up; base.head[:, 2] += .05 * one(t, (0, .4), (1.8, 1), (3.4, -.6), (4.6, -.9), (6.2, .4), (end, .4)); tapped = []
    for now, many in moods.TYPED:
        for i in range(many):
            tapped.append((now, g.taps[(2 * i + i // 3) % 3])); now += moods.PACE * (1 + .22 * np.sin(2.7 * i))
    x, F = holding(b, g, place, lies); p = given(base, "Right", x, F, spread(best[1], LOW, CLOSE)); keys = [(0, g.taps[0][0])]
    for a, (off, on) in tapped:
        keys += [(a - .09, off), (a - .012, on), (a + .035, on), (a + .11, off)]
    clean = []; [clean.append(k) for k in keys if not clean or k[0] > clean[-1][0] + .008]; loose = np.repeat(grip.flat(SHAPES["loose"])[None], len(t), 0); shape = {"Right": track(sorted([*clean, (3.25, g.rests), (4.40, g.rests), (end - .15, g.taps[0][0]), (end, g.taps[0][0])], key=lambda k: k[0]), t, .014), "Left": loose}
    p = freed(b, replace(p, shape=shape), ("Right",), wide=CLOSE); clip = finished(b, laid(b, p), loop=True, shape=shape); at, W = held_at(b, clip, "Right", g)
    clip.update(props={"phone": {"pieces": phone(), "track": things.rows(at, W), "flat": PHONE, "held": [[0, end, "right"]]}}, grips={"Right": g}, tapped={"Right": [a for a, _ in tapped]}, met={"way": best}, eyes=(at, 1 - up))
    clip["face"] = felt(end, mouthSmile=[(0, 0), (1.0, .1), (2.2, .5), (3.0, .35), (3.5, .2), (4.8, .3), (5.8, .5), (end, 0)], browInnerUp=[(0, 0), (3.1, 0), (3.5, .7), (4.1, .5), (4.5, 0), (end, 0)], eyeLookUp=[(0, 0), (3.2, 0), (3.5, .6), (3.95, .5), (4.2, 0), (end, 0)]); return clip


def papers(b):
    """`toon_moods.sort_papers` with the eyes on the sheet that is looked at, and sheets that have something on their back too, where others see them."""
    clip = moods.sort_papers(b); rows = np.asarray(clip["props"]["sheet 1"]["track"], float); all_ = np.stack([np.asarray(clip["props"][f"sheet {j}"]["track"], float)[:, :3] for j in (1, 2, 3)]); each = (len(rows) - 1) / 3
    on = np.minimum((np.arange(len(rows)) / each).astype(int), 2); place = all_[on, np.arange(len(rows))]; place = gaussian_filter1d(place, 3, axis=0, mode="wrap"); clip["eyes"] = (place, np.ones(len(place)))
    for j in (1, 2, 3):
        pieces = clip["props"][f"sheet {j}"]["pieces"]; wide, thick, long = moods.SHEET; y = -thick / 2 - .0001
        pieces += [things.box((.9 * wide * part, .0002, .0030), (0, y, long * (-.36 + .085 * i)), "#a9adb6") for i, part in enumerate((.55, .9, .9, .8, .9, .9, .6, .85, .5))]
    return clip


# ---- with a cup
def drink(b):
    """Standing with a glass in the hand, two swallows, as `toon_moves.drink_cup`; but the glass that waits stands level, before the lower chest on its own side, the elbow by the ribs, and goes straight up to the lips from there."""
    best = None
    for yaw in (.0, .3, .6, .9):
        for spot in ((-.17, .60, .09), (-.17, .68, .08), (-.16, .76, .08)):
            lips = lambda t: b.mouth
            for n in range(4):
                clip = cup(b, lips, yaw, spot); H = clip["world"]["Head"] @ b.world[b.of["Head"]].T; way = clip["places"]["Head"] + H @ (b.mouth + LOWER - b.at("Head")); lips = lambda t, way=way: way[int(round(t * FPS))]
                if n == 1 and best is not None and clip["off"] > best[0] * 1.3:
                    break
            best = (clip["off"], clip) if best is None or clip["off"] < best[0] else best
    return best[1]


def cup(b, lips, yaw, spot):
    g = gripped(b, "glass"); low, wide, high = CUP; rest = b.before(*spot); mid = .5 * (rest + b.before(-.08, 1.0, .12)); side = about(UP, np.array([yaw]))[0]

    def held(t, tipped, off=(0, 0, 0), at=None):
        turn = about([1, 0, 0], np.array([-tipped]))[0]; return grip.hold(g, lips(t) + np.array(off) - turn @ [0, high / 2, -wide] if at is None else at, turn @ side)
    keys = [(0, *held(0, 0, at=rest)), (.8, *held(0, 0, at=rest + [0, .004, 0])), (1.35, *held(0, .06, at=mid)), (1.80, *held(1.80, .34, (0, -.003, .004)))]
    keys += [(t, *held(t, k, (0, .002, -.006))) for t, k in ((2.0, .46), (2.2, .62), (2.4, .74), (2.6, .82), (2.8, .86), (3.0, .88), (3.2, .70))] + [(3.45, *held(3.45, .34, (0, -.010, .022))), (3.95, *held(0, .06, at=mid)), (4.55, *held(0, 0, at=rest)), (5.6, *held(0, 0, at=rest))]
    clip = solve(b, 5.6, {"Right": Hand(keys, [(0, g.shape)], elbow=(.15, -1, -.25), tuck=.02)}, look=[(0, (.08, 0, 0)), (.9, (-.02, .16, 0)), (1.6, (0, .10, 0)), (1.95, (0, .0, 0)), (2.4, (0, -.24, 0)), (2.7, (0, -.32, 0)), (3.0, (0, -.33, 0)), (3.5, (0, .04, 0)), (4.3, (.08, 0, .04)), (5.6, (.08, 0, 0))],
                 bend=[(0, 0), (1.6, .02), (2.7, -.04), (3.5, 0), (5.6, 0)], seed=13, loop=True, after=.05)
    at, turn = with_hand(b, clip, "Right", g); i = [int(t * FPS) for t in (2.2, 2.6, 3.0)]; want = [held(t, k) for t, k in ((2.2, .62), (2.6, .82), (3.0, .88))]
    leans = float(np.degrees(np.arccos(np.clip(turn[[0, 15, -20]][:, 1, 1], -1, 1))).max())
    clip["off"] = float(sum(np.degrees(np.arccos(np.clip(((turn[j] @ [0, 1, 0]) @ (np.stack([w[1], w[2], np.cross(w[1], w[2])], 1) @ g.turn @ [0, 1, 0])), -1, 1))) for j, w in zip(i, want)) + np.degrees(abs(clip["wrist"]["Right"][i[0]:i[2]]).max()) + 150 * max(0, clip["places"]["RightForeArm"][i[1]][1] - b.high + .13)) + 3 * leans
    clip["props"] = {"glass": {"pieces": things.glass(CUP), "track": things.rows(at, turn), "held": [[0, 5.6, "right"]]}}; clip["level"] = round(leans, 1)
    t = np.arange(len(at)) / FPS; clip["eyes"] = (at, one(t, (0, 0), (.5, 0), (.9, 1), (1.7, .7), (2.0, 0), (5.6, 0)))
    clip["face"] = felt(5.6, mouthPucker=[(0, 0), (1.5, 0), (1.8, .35), (3.3, .35), (3.5, 0), (5.6, 0)], jawOpen=[(0, 0), (1.5, 0), (1.8, .20), (3.2, .20), (3.45, 0), (5.6, 0)], eyeBlink=[(0, 0), (2.1, 0), (2.4, .6), (3.0, .6), (3.4, 0), (5.6, 0)], mouthSmile=[(0, 0), (3.5, 0), (4.0, .6), (4.9, .5), (5.6, 0)]); return clip


# ---- seated
@seated_on
def sit(b):
    """Sits well back on a chair, the hands on the thighs, and waits: breathes, the weight goes a little from one side to the other, the head after it. Goes round. (The seat of `toon_moods.sit_look`.)"""
    end = 8.0; t = clock(end); yaw = one(t, (0, 0), (1.6, .10), (3.0, .14), (4.6, -.12), (6.2, -.08), (end, 0), even=.2); down = .03 + .03 * one(t, (0, 0), (2.0, 1), (4.2, -.5), (6.0, .8), (end, 0), even=.2)
    p, c, front = on_seat(b, t, np.stack([yaw, down, -.25 * yaw], 1), one(t, (0, 0), (1.8, .8), (3.4, .7), (5.2, -.8), (6.6, -.6), (end, 0), even=.2), .022 * np.sin(2 * np.pi * t / end), .6 * yaw, 57); p = at_rest(b, p, c)
    return finished(b, laid(b, p), loop=True, sit=np.ones(len(t)), front=front, shape=p.shape, props={"seat": walk.chair(front)}, face=felt(end, mouthSmile=[(0, 0), (2.2, .1), (3.4, .35), (5, .2), (end, 0)]))


# ---- who walks: the cycle of `toon_walk`, on a leg that opens as it takes the weight and stays so while it carries
MANS = walk.Gait(pace=1.27, long=1.46, sway=.014, roll=.040, yaw=.070, counter=.22, lean=.085, swing=(.03, .38), bend=(.22, .15), hand=.20, wide=.018)
WOMANS = walk.Gait(pace=1.10, long=1.22, sway=.036, roll=.135, yaw=.150, counter=.12, lean=.045, swing=(-.02, .27), bend=(.36, .13), hand=.04, wrist=.06)
AFTER = {"chest": .045, "head": .085}  # (s) so much later than the pelvis the chest of who walks does its part, and the head
OPENS, TAKEN, PRESS = 6.0, .9, .0045  # degrees the knee that carries is bent at least, how much of what it has more is taken from it, and metres the thighs of somebody broad may press each other in


def knees_open(b, p):
    """The hips as high over the foot that carries as a leg nearly straight has them, all round and softly (so it is done some times over: each leaves a part of it): they go over it in a bow, and the knee no longer sinks under the weight."""
    told = walk.laid(b, p); P, _ = told["all"]; rises = []
    for s in SIDES:
        up, low = b.long(s + "UpLeg", s + "Leg"), b.long(s + "Leg", s + "Foot"); d = P[:, b.of[s + "Foot"]] - P[:, b.of[s + "UpLeg"]]; long = np.sqrt(up ** 2 + low ** 2 + 2 * up * low * np.cos(np.radians(OPENS))); rises.append(np.sqrt(np.maximum(long ** 2 - d[:, 0] ** 2 - d[:, 2] ** 2, 1e-6)) + d[:, 1])
    more = np.minimum(*rises)[:-1]; more = gaussian_filter1d(np.minimum(more, gaussian_filter1d(more, 1.5, mode="wrap")), 1.2, mode="wrap"); more = TAKEN * np.append(more, more[0]); go = p.hips.copy(); go[:, 1] += more; return replace(p, hips=go)


def one_after_another(p, tilt=0.0):
    """Who walks is no block: what the pelvis does the chest does a little later, and the head after that."""
    t, T = p.t, p.t[-1]; later = lambda row, by: np.stack([np.interp((t - by) % T, t, x) for x in np.asarray(row, float).T], 1)
    return replace(p, chest=later(p.chest, AFTER["chest"]), head=later(p.head, AFTER["head"]) + [0, 0, tilt])


def half_on(clip):
    """A cycle that goes round begun at its other heel: from the left of who looks at them the feet are then seen apart at the beginning, and not in one line."""
    many = len(clip["times"]) - 1; turn = lambda v: np.roll(np.asarray(v, float)[:-1], -(many // 2), 0); close = lambda v: np.concatenate([v, v[:1]]); out = {**clip, "hips": close(turn(clip["hips"])).tolist(), "turns": {}}
    for bone, q in clip["turns"].items():
        q = close(turn(q)); q *= np.concatenate([[1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))])[:, None]; out["turns"][bone] = q.round(5).tolist()
    return out


def walking(b, manner):
    """One cycle on the spot in this manner, the feet as near to the line as broad legs pass each other."""
    told, was = None, getattr(b, "stride_half", None)
    for half in np.arange(.08, max(.10, b.at("LeftFoot")[0]), .0125) if getattr(b, "worn", None) is not None else [None]:
        if half is not None:
            b.stride_half = float(half)
        p, speed, told = walk.gait(b, manner)
        if half is None or walk.crossing(b, walk.laid(b, p), 2).max() < PRESS:
            break
    b.__dict__.pop("stride_half", None)
    if was is not None:
        b.stride_half = was
    p = one_after_another(p); clip = walk.laid(b, walk.aloof(b, knees_open(b, knees_open(b, knees_open(b, p))), True)); clip = half_on({k: clip[k] for k in ("times", "turns", "hips")}); clip.update(speed=[0, 0, round(speed, 4)], loop=True, told=told); return clip


NAMED = {"parleWalkMan": lambda b: walking(b, MANS), "parleWalkWoman": lambda b: walking(b, WOMANS), "parlePointThere": there, "parleNodFirm": nod_firm, "parleGladYes": gladly, "parleShakeNo": shake_no, "parleHandOnHeart": thanks, "parleTextUpright": texting, "parleLookThrough": papers, "parleDrinkLevel": drink, "parleSitBack": sit}


def main(argv):
    out, glb, *names = argv; worn = clear.Worn.read(glb); b = worn.body; b.worn = worn; shop.at_rest(b); clips = {}
    for name in names or NAMED:
        b.__dict__.pop("hung", None); c = NAMED[name](b); told = {k: c[k] for k in ("level", "met") if k in c}; c = faces.given(b, c, on=c.get("eyes")); clips[name] = {k: c[k] for k in moods.KEPT if k in c}; print(name, json.dumps(told, default=float), flush=True)
        Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=lambda v: np.asarray(v).tolist()))


if __name__ == "__main__":
    main(sys.argv[1:])
