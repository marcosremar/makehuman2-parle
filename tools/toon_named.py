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
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_clear as clear  # noqa: E402
import toon_faces as faces  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_moods as moods  # noqa: E402
import toon_moves as moves  # noqa: E402
import toon_rest as rest  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_street as street  # noqa: E402
import toon_talk as talk  # noqa: E402
import toon_things as things  # noqa: E402
import toon_walk as walk  # noqa: E402
from toon_moods import CLOSE, LOW, at_pictures, at_rest, by_ways, chosen, clock, finished, freed, gaze, given, held_at, holding, laid, on_seat, one, seated_on, spread, trunk, turned, typing  # noqa: E402,F401
from toon_moves import CUP, FPS, SHAPES, SIDES, UP, Hand, about, gripped, solve, track, unit, with_hand  # noqa: E402
from toon_outing import PHONE, at_edge, eyes_of, felt, off_body, phone, phone_grip, shown  # noqa: E402
from toon_talk import CHEST, EASY, HANGS, OPEN, SOFT, Arm, Lies, act, asker, feel, living, spot_on  # noqa: E402
from toon_walk import breath, soft, waves  # noqa: E402


def at_sides(b, *told, **more):
    """`toon_talk.act` of somebody whose arms only hang: not led out of the clothes there. `toon_answer.eased` lays them at the side of this body afterwards; looked for twice, a sleeve that lies against the flank whatever the arm does sent the arm farther and farther out (Tião's stood off like a wing, 2027-01-02)."""
    worn = b.__dict__.pop("worn", None)
    try:
        return act(b, *told, **more)
    finally:
        if worn is not None:
            b.worn = worn


def nod_firm(b):
    """A firm yes: the chin up for a moment, then two deep nods, quick down and held there for a blink, chest and shoulders going along, and the head comes to rest a little over where it was."""
    end = 2.6; who = asker(b)
    c = at_sides(b, end, {s: living(b, s, end, [(.24, -.05, .03), (.52, .14, .16 + d), (.86, -.03, .05), (1.16, .15, .18 + d), (1.60, -.04, .03), (2.0, 0, .01)]) for s, d in (("Right", .03), ("Left", 0))},
            [(0, (0, 0, 0)), (.22, ("at", who, 0)), (.26, (.0, -.16, 0)), (.50, (0, .58, 0)), (.60, (0, .58, 0)), (.86, (0, -.15, 0)), (1.12, (0, .62, 0)), (1.26, (0, .61, 0)), (1.60, (0, -.12, 0)), (1.95, (0, .03, 0)), (2.3, (0, 0, 0)), (end, (0, 0, 0))],
            bend=[(0, 0), (.24, -.07), (.58, .25), (.90, -.04), (1.22, .31), (1.34, .30), (1.68, -.05), (2.04, .01), (end, 0)], lifted={s: [(0, 0), (.24, .07), (.54, -.05), (.88, .05), (1.18, -.06), (1.62, .03), (2.1, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (.5, .25), (1.3, .25), (2.2, 0), (end, 0)], seed=221)
    return feel(c, mouthPress=[(0, 0), (.2, .0), (.5, .35), (1.2, .35), (1.7, 0), (end, 0)], mouthSmile=[(0, 0), (1.2, .2), (1.7, .55), (2.2, .4), (end, 0)], browInnerUp=[(0, 0), (.1, 0), (.26, .7), (.55, .3), (.88, .7), (1.2, .3), (1.6, .6), (2.3, 0), (end, 0)], browOuterUp=[(0, 0), (.26, .6), (.55, .2), (.88, .6), (1.2, .2), (1.6, .5), (2.3, 0), (end, 0)])


# An open hand that gives the word back: a flat one, each finger only a little more bent than the one before it.
GIVES = ((.02, .06, .04), (.03, .08, .05), (.05, .11, .06), (.08, .14, .07), (.68, .60, .10), (.04, .08), .6)


def gladly(b):
    """Yes, I hear you: not the two firm nods of `nod_firm`, but one slow deep bow of the head, laid over to the side and held a moment, a mere echo after it, and an open hand that comes up before the waist, the palm half up and half to the other side, in the line of the forearm, and gives the word back."""
    end = 3.2; who = asker(b); out = .30 + .5 * b.belly()
    low = unit([.34 + .4 * b.belly(), -.93, .16]).tolist(), unit([out, -.10, .90]).tolist(), [-.80, .55, -.10], (.02, 0); high = low[0], unit([out + .16, .04, .90]).tolist(), [-.40, .92, -.04], (.0, 0)
    hand = Arm([(0, HANGS), (.25, HANGS), (.60, unit([.34 + .3 * b.belly(), -.94, .08]).tolist(), unit([.30 + .5 * b.belly(), -.72, .56]).tolist(), [-.95, .10, .10], (0, 0)), (1.00, *low), (1.35, *high), (1.85, *high), (2.20, *low), (2.52, unit([.32 + .3 * b.belly(), -.95, .08]).tolist(), unit([.28 + .5 * b.belly(), -.80, .46]).tolist(), [-.95, .0, .10], (0, 0)), (2.90, HANGS), (end, HANGS)], [(0, "loose"), (.55, SOFT), (1.15, GIVES), (1.95, GIVES), (2.50, EASY), (2.95, "loose"), (end, "loose")])
    c = act(b, end, {"Right": hand, "Left": living(b, "Left", end, [(.35, -.03, .02), (1.10, .08, .12), (1.70, .03, .10), (2.4, 0, .03)])},
            [(0, (0, 0, 0)), (.25, ("at", who, .03)), (.42, (.03, -.08, .06)), (1.05, (.08, .46, .20)), (1.40, (.08, .46, .21)), (1.95, (.03, -.02, .13)), (2.25, (.03, .13, .10)), (2.60, (.01, 0, .05)), (3.0, (0, 0, 0)), (end, (0, 0, 0))],
            bend=[(0, 0), (.42, -.03), (1.20, .20), (1.45, .20), (2.05, .02), (2.35, .05), (2.8, 0), (end, 0)], twist=[(0, 0), (1.2, .09), (1.9, .07), (2.7, 0), (end, 0)], lifted={s: [(0, 0), (.42, .05), (1.2, -.02), (1.9, .03), (2.6, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (1.1, -.6), (1.9, -.5), (2.8, 0), (end, 0)], seed=227)
    return feel(c, mouthSmile=[(0, 0), (.2, .1), (.9, .6), (2.2, .7), (2.8, .4), (end, 0)], cheekSquint=[(0, 0), (.5, 0), (1.1, .4), (2.2, .4), (2.8, 0), (end, 0)], eyeBlink=[(0, 0), (.50, 0), (.64, .95), (.80, .2), (1.35, .2), (1.65, 0), (end, 0)], browInnerUp=[(0, 0), (.08, 0), (.32, .8), (.9, .6), (1.6, .75), (2.3, .5), (2.9, 0), (end, 0)], browOuterUp=[(0, 0), (.08, 0), (.32, .6), (.9, .45), (1.6, .55), (2.3, .35), (2.9, 0), (end, 0)])


def shake_no(b):
    """A no for the whole of its time: the eyes first, the head far to one side and the other six times, the chest coming after it by a third, the shoulders and the hanging arms after the chest."""
    end = 3.6; d = .07; beats = [(.42, .66), (.88, -.72), (1.34, .72), (1.80, -.70), (2.26, .66), (2.72, -.52), (3.12, .22)]
    c = at_sides(b, end, {s: living(b, s, end, [(t + .12, -k * .16 * v, .10) for t, v in beats]) for s, k in SIDES.items()}, [(0, (0, 0, 0)), (.10, (0, .02, 0)), *[(t, (v, d, .08 * v)) for t, v in beats], (3.40, (0, .01, 0)), (end, (0, 0, 0))], twist=[(0, 0), (.14, 0), *[(t + .09, .30 * v) for t, v in beats], (3.45, 0), (end, 0)],
            lifted={s: [(0, 0), (.5, .12), (2.7, .10), (3.4, 0), (end, 0)] for s in SIDES}, weight=[(0, 0), (.6, -.5), (1.6, -.3), (2.8, -.45), (3.4, 0), (end, 0)], bend=[(0, 0), (.4, -.035), (2.8, -.03), (3.4, 0), (end, 0)], seed=223)
    line = lambda sign: [(0, 0)] + [(t - .12, .75 * max(0, sign * v)) for t, v in beats] + [(3.4, 0), (end, 0)]
    c = feel(c, mouthPress=[(0, 0), (.4, .5), (2.8, .45), (3.4, 0), (end, 0)], mouthFrown=[(0, 0), (.4, .25), (2.8, .25), (3.4, 0), (end, 0)], browInnerUp=[(0, 0), (.3, .65), (2.8, .55), (3.4, 0), (end, 0)], browOuterUp=[(0, 0), (.3, .35), (2.8, .3), (3.4, 0), (end, 0)])
    t = np.arange(len(c["times"])) / FPS; left, right = (np.clip(one(t, *line(sign)), 0, 1).tolist() for sign in (1, -1)); c["face"].update(eyeLookOutLeft=left, eyeLookInRight=left, eyeLookInLeft=right, eyeLookOutRight=right); return c


def on_breastbone(b):
    """How high a palm lies on the breastbone under the collar: a little under the joint of the arm, but never so near to the neck that it lies at the throat, as it did where the shoulders stand high (Kátia, 2027-01-01)."""
    return min(b.high - .036 * b.reach / .46, b.at("Neck")[1] - .158)


def thanks(b):
    """`toon_talk.thanks` with the hand higher, flat on the breastbone under the collar, where no chest keeps it off the cloth, the fingers up towards the other shoulder: so the elbow hangs by the ribs. (Where a breast falls away steeply under the collar the palm looks down along it and the elbow is kept in: with the hand higher and across the breast the forearm was a level bar under the chin.)"""
    end = 3.9; who = asker(b); y = on_breastbone(b); steep = float(np.clip((spot_on(b, 0, y)[1][1] - .24) / .2, 0, 1)); down = unit(np.mean([spot_on(b, 0, y + h)[1] for h in (-.03, -.01, .01, .03)], axis=0) * [0, 1, 1]); flat_ = (*OPEN[:6], .95)
    heart = Lies(.95, 3.10, CHEST, lambda b: [spot_on(b, x, h) for h in (y, y - .02 * (1 - steep), y + .02) for x in (.02 * steep, -.025 * (1 - steep), .02)], [-.64 + .06 * steep, .76 + .08 * steep, .1], [.05 - .25 * steep, -1, -.10], press=flat_, rolls=(-.25, -.1, .05, .2), facing=tuple(-down) if steep > 0 else None)
    heart.taps = [(1.0, 1.95, .002)]
    wide = .3 * b.belly(); hip, waist = ((unit([.30 + wide, -.94, z]).tolist(), unit(f).tolist(), palm, (0, 0)) for z, f, palm in ((.02, [.06 + wide, -.90, .42], [-.92, .05, -.38]), (.10, [-.62, .10, .78], [-.66, .0, -.75])))   # the elbow by the ribs and a little before them all the way: led by the wrist alone it shot out behind the back
    arm = Arm([(0, HANGS), (.12, HANGS), (.42, *hip), (.64, *waist), (.77, "lies", .05), (.95, "lies"), (3.10, "lies"), (3.24, "lies", .035), (3.34, *waist), (3.54, *hip), (3.80, HANGS), (end, HANGS)], [(0, "loose"), (.40, SOFT), (.70, EASY), (.88, "lies"), (3.10, "lies"), (3.26, EASY), (3.55, "loose"), (end, "loose")], lies=heart)
    c = act(b, end, {"Right": arm, "Left": living(b, "Left", end, [(.4, 0, 0), (.95, -.05, .05), (1.55, .12, .10), (2.4, .02, .08), (3.1, -.02, .02)])}, [(0, (0, 0, 0)), (.25, ("at", who, 0)), (.90, ("at", who, .05)), (1.45, (.02, .36, .08)), (1.75, (.02, .34, .09)), (2.20, ("at", who, .12)), (2.85, ("at", who, .08)), (3.3, (0, .02, .01)), (end, (0, 0, 0))], bend=[(0, 0), (.6, -.02), (1.45, .18), (1.75, .17), (2.3, .00), (3.2, 0), (end, 0)], twist=[(0, 0), (.9, .05), (2.2, .02), (3.2, 0), (end, 0)], weight=[(0, 0), (1.0, .5), (2.5, .2), (3.4, 0), (end, 0)], lifted={s: [(0, 0), (.9, 0), (1.45, .07), (2.1, .0), (end, 0)] for s in SIDES}, seed=211); c["lies"] = heart.told
    return feel(c, mouthSmile=[(0, 0), (.3, .35), (.9, .8), (1.7, .75), (2.2, 1), (3.2, .8), (end, 0)], cheekSquint=[(0, 0), (.5, 0), (1.1, .4), (2.8, .45), (3.4, 0), (end, 0)], browInnerUp=[(0, 0), (.3, .2), (.85, .7), (2.8, .65), (3.5, 0), (end, 0)], browOuterUp=[(0, 0), (.3, .1), (.85, .5), (2.8, .5), (3.5, 0), (end, 0)], eyeBlink=[(0, 0), (.48, 0), (.62, .95), (.78, 0), (1.10, 0), (1.45, .2), (1.70, .2), (2.0, 0), (end, 0)])


# ---- who talks. Three movements that say with both hands, or with one, what is said: the elbow stays near the ribs, bent about square, and the forearm opens to the side, for one that points at who looks on is a stump; one hand leads, the other answers later and lower; no two beats alike, and between them the hands rest, low and half turned, and do not stand in the air.
OPENED, TURNED = [-.34, .90, .20], [-.62, .70, .26]   # where a palm looks that gives something, and one that is half turned to the other


def says(b, out, up, palm=OPENED, near=0.0, bend=(0, 0)):
    """An arm of who talks, in the words of a key: the forearm so far to the side (0 ahead, 1 quite) and so high; `near`: how much farther the elbow is from the ribs, as in a big beat."""
    belly = b.belly(); out = min(.86, out + .18 * belly); return unit([.30 + .5 * belly + near, -.94, .06 + .3 * near]).tolist(), unit([out, up, np.sqrt(max(.10, 1 - out * out))]).tolist(), palm, bend


def comes(b):
    """On the way between the side and the front: the wrist beside the hip, led by the elbow, the forearm at the flank and not through it."""
    out = .30 + .8 * b.belly(); return unit([.32 + .5 * b.belly(), -.94, .04]).tolist(), unit([out, -.66, .62]).tolist(), [-.92, .16, .20], (.06, 0)


def chat(b):
    """Tells something, in three sentences: the right hand opens, lays it out once more, smaller, and the left one joins it lower; they rest; the left one has the other side of it, wide, the chest and the weight going there, the right one only turns up to it; they rest; and both come open for what follows from it, the biggest, the shoulders a little up and the head aside, and sink. Goes round from standing to standing."""
    end = 10.0; who = asker(b); low = lambda out=.42, up=-.24: says(b, out, up, TURNED)
    right = [(0, HANGS), (.30, HANGS), (.72, *comes(b)), (1.12, *says(b, .66, .36, near=.10)), (1.50, *says(b, .64, .22)), (1.84, *says(b, .46, .02, TURNED)), (2.14, *says(b, .64, .26, near=.06)), (2.60, *says(b, .64, .16, near=.05)), (3.15, *low(.20, -.26)), (4.05, *low(.14, -.36)), (4.60, *low(.34, -.12)), (4.98, *low(.28, -.20)), (5.50, *low(.22, -.32)), (6.05, *low(.18, -.26)), (6.55, *says(b, .68, .56, near=.20)), (6.95, *says(b, .72, .48, near=.17)), (7.35, *says(b, .70, .34, near=.10)), (7.85, *says(b, .66, .10, near=.06)), (8.40, *comes(b)), (9.05, HANGS), (end, HANGS)]
    left = [(0, HANGS), (1.30, HANGS), (1.75, *comes(b)), (2.34, *says(b, .52, -.10)), (2.80, *says(b, .36, -.24)), (3.30, *low(.20, -.38)), (3.72, *low(.18, -.34)), (4.18, *says(b, .72, .46, near=.17)), (4.58, *says(b, .72, .34, near=.12)), (4.90, *says(b, .50, .04, TURNED)), (5.20, *says(b, .66, .22, near=.04)), (5.70, *low(.26, -.24)), (6.25, *low(.20, -.34)), (6.82, *says(b, .50, .12, near=.02)), (7.25, *says(b, .46, .03)), (7.68, *says(b, .32, -.14)), (8.10, *low(.34, -.32)), (8.60, *comes(b)), (9.30, HANGS), (end, HANGS)]
    shape = lambda a, beats, z: [(0, "loose"), (a, "loose"), *[(t, v) for x in beats for t, v in ((x, GIVES), (x + .85, GIVES))], (z, SOFT), (z + .6, "loose"), (end, "loose")]
    look = [(0, (0, 0, 0)), (.35, ("at", who, 0)), (.95, (.0, -.06, .04)), (1.20, (-.06, .10, .13)), (1.90, ("at", who, .12)), (2.20, (-.02, .12, .10)), (2.90, ("at", who, .0)), (3.55, (.10, .0, -.03)), (4.20, (.26, .10, -.17)), (4.75, (.20, .02, -.16)), (5.20, ("at", who, -.14)), (5.90, ("at", who, 0)), (6.20, (.0, .10, .0)), (6.62, (-.05, -.07, .20)), (7.25, ("at", who, .20)), (7.80, (.0, .14, .12)), (8.50, ("at", who, .02)), (9.3, (0, .01, 0)), (end, (0, 0, 0))]
    c = act(b, end, {"Right": Arm(right, shape(.45, (1.12, 2.14, 4.60, 6.55), 8.3), late=.07, own=.012), "Left": Arm(left, shape(1.45, (2.34, 4.18, 5.20, 6.78), 8.5), late=.08, own=.012)}, look, loop=True, seed=241, aside=.078, tip=-.065,
            twist=[(0, 0), (.50, .02), (1.20, .10), (1.9, .06), (2.3, .08), (3.2, .0), (3.65, -.03), (4.25, -.15), (4.9, -.10), (5.3, -.11), (6.1, .0), (6.65, .05), (7.3, .03), (8.4, 0), (end, 0)], bend=[(0, 0), (.9, -.03), (1.20, .05), (1.75, .0), (2.2, .05), (3.1, .01), (4.25, .05), (4.9, .01), (5.25, .04), (6.15, .05), (6.65, -.05), (7.3, -.03), (7.9, .03), (8.8, 0), (end, 0)],
            lifted={"Right": [(0, 0), (.95, .05), (1.5, 0), (6.15, 0), (6.6, .07), (7.2, .05), (7.9, 0), (end, 0)], "Left": [(0, 0), (3.8, 0), (4.2, .05), (4.8, 0), (end, 0)]}, weight=[(0, 0), (.4, 0), (1.3, -.75), (2.9, -.55), (4.1, .80), (5.4, .70), (6.6, -.70), (7.6, -.80), (9.0, 0), (end, 0)])
    return feel(c, mouthSmile=[(0, .3), (1.0, .5), (2.9, .6), (4.2, .4), (5.6, .55), (6.7, .62), (8.2, .6), (9.4, .3), (end, .3)], browInnerUp=[(0, .5), (.9, .8), (1.9, .5), (4.1, .85), (5.0, .5), (6.5, .95), (7.5, .7), (8.6, .5), (end, .5)], browOuterUp=[(0, .3), (.9, .6), (1.9, .3), (4.1, .65), (5.0, .3), (6.5, .75), (7.5, .5), (8.6, .3), (end, .3)])


def lays_out(b):
    """Lays it before the other: a small beat of the right hand, the left one coming after it, lower; both sink a little, and then wide open, the chest lifted and the head aside; and down. Goes round from standing to standing."""
    end = 3.2; who = asker(b)
    right = [(0, HANGS), (.06, HANGS), (.34, *comes(b)), (.66, *says(b, .60, .32)), (.98, *says(b, .40, -.04, TURNED)), (1.38, *says(b, .72, .52, near=.20)), (1.72, *says(b, .76, .42, near=.17)), (2.10, *says(b, .66, .20, near=.05)), (2.50, *comes(b)), (2.92, HANGS), (end, HANGS)]
    left = [(0, HANGS), (.16, HANGS), (.48, *comes(b)), (.84, *says(b, .44, .08)), (1.18, *says(b, .36, -.26)), (1.64, *says(b, .58, .10, near=.03)), (1.98, *says(b, .60, .03, near=.02)), (2.20, *says(b, .36, -.20)), (2.46, *comes(b)), (2.92, HANGS), (end, HANGS)]
    shape = lambda d: [(0, "loose"), (.10 + d, "loose"), (.56 + d, GIVES), (1.0 + d, GIVES), (1.42 + d, GIVES), (1.85 + d, GIVES), (2.3 + d, SOFT), (2.75 + d, "loose"), (end, "loose")]
    c = act(b, end, {"Right": Arm(right, shape(0), late=.06), "Left": Arm(left, shape(.12), late=.07)}, [(0, (0, 0, 0)), (.16, ("at", who, 0)), (.50, (.0, -.05, -.02)), (.74, (.05, .12, -.13)), (1.08, ("at", who, -.10)), (1.50, (-.04, -.08, .18)), (1.90, ("at", who, .18)), (2.20, (.0, .11, .06)), (2.70, (0, .02, .01)), (end, (0, 0, 0))], loop=True, seed=243,
            twist=[(0, 0), (.25, .02), (.72, .10), (1.10, .05), (1.46, -.05), (1.9, -.05), (2.6, 0), (end, 0)], bend=[(0, 0), (.45, -.02), (.72, .06), (1.05, .05), (1.44, -.05), (1.85, -.03), (2.2, .04), (2.8, 0), (end, 0)], lifted={"Right": [(0, 0), (1.05, 0), (1.42, .07), (1.8, .04), (2.3, 0), (end, 0)], "Left": [(0, 0), (end, 0)]}, weight=[(0, 0), (.18, 0), (.70, .80), (1.0, .65), (1.5, -.85), (2.0, -.75), (2.72, 0), (end, 0)], aside=.078, tip=-.065)
    return feel(c, mouthSmile=[(0, .3), (.7, .5), (1.5, .62), (2.3, .6), (3.0, .3), (end, .3)], browInnerUp=[(0, .5), (.45, .7), (.9, .5), (1.4, .95), (1.9, .7), (2.6, .5), (end, .5)], browOuterUp=[(0, .3), (.45, .5), (.9, .3), (1.4, .75), (1.9, .5), (2.6, .3), (end, .3)])


def over_there(b):
    """Shows something at the side: the eyes go there, then the head, then the open hand, between waist and chest and well off the trunk, the palm up; it opens once more, wider, as the eyes come back to ask whether the other sees it; and down. The other arm hangs and lives. Goes round from standing to standing."""
    end = 3.5; who = asker(b); belly = .4 * b.belly(); palm = [-.12, .94, .34]
    there_ = lambda out, up, ahead, near: (unit([.46 + belly + near, -.84, .16]).tolist(), unit([out, up, ahead]).tolist(), palm, (0, 0))
    right = [(0, HANGS), (.16, HANGS), (.50, *comes(b)), (.86, *there_(.60, .0, .76, -.06)), (1.20, *there_(.78, .10, .58, .0)), (1.60, *there_(.92, .24, .32, .15)), (1.95, *there_(.90, .06, .40, .09)), (2.30, *there_(.80, -.16, .58, .02)), (2.70, *comes(b)), (3.14, HANGS), (end, HANGS)]   # goes on all the time, in a bow from before them out to the side: a hand that waits there is a tray
    c = act(b, end, {"Right": Arm(right, [(0, "loose"), (.20, "loose"), (.90, GIVES), (1.22, EASY), (1.60, GIVES), (2.05, GIVES), (2.5, SOFT), (3.0, "loose"), (end, "loose")], late=.07), "Left": living(b, "Left", end, [(.5, .02, .04), (1.1, -.06, .10), (1.7, .10, .22), (2.3, .04, .12), (2.9, 0, .02)])},
            [(0, (0, 0, 0)), (.12, (-.02, 0, 0)), (.52, (-.56, .12, -.02)), (1.20, (-.60, .15, -.04)), (1.40, (-.52, .12, -.02)), (1.78, ("at", who, .12)), (2.20, ("at", who, .13)), (2.50, (.0, .10, .07)), (3.0, (0, .01, 0)), (end, (0, 0, 0))], loop=True, seed=245,
            twist=[(0, 0), (.20, 0), (.80, -.20), (1.25, -.17), (1.62, -.24), (2.1, -.12), (2.8, 0), (end, 0)], bend=[(0, 0), (.5, -.02), (.95, .04), (1.25, .02), (1.62, -.03), (2.1, .0), (2.45, .04), (3.0, 0), (end, 0)], lifted={"Right": [(0, 0), (1.25, 0), (1.62, .08), (2.1, .03), (2.6, 0), (end, 0)], "Left": [(0, 0), (end, 0)]}, weight=[(0, 0), (.12, 0), (.60, .25), (1.25, -.85), (1.7, -1), (2.2, -.8), (3.0, 0), (end, 0)], aside=.078, tip=-.065)
    t = np.arange(len(c["times"])) / FPS; aside = np.clip(one(t, (0, 0), (.10, 0), (.24, .75), (.46, .50), (.60, .34), (1.40, .30), (1.50, 0), (end, 0), even=.03), 0, 1); back = np.clip(one(t, (0, 0), (1.42, 0), (1.54, .55), (1.74, .10), (1.84, 0), (end, 0), even=.03), 0, 1)
    c = feel(c, mouthSmile=[(0, .3), (.6, .4), (1.7, .62), (2.4, .6), (3.2, .3), (end, .3)], browInnerUp=[(0, .5), (.4, .7), (1.1, .5), (1.7, .95), (2.3, .7), (2.9, .5), (end, .5)], browOuterUp=[(0, .3), (.4, .5), (1.1, .3), (1.7, .75), (2.3, .5), (2.9, .3), (end, .3)])
    c["face"].update(eyeLookInLeft=aside.tolist(), eyeLookOutRight=aside.tolist(), eyeLookOutLeft=back.tolist(), eyeLookInRight=back.tolist()); return c


# ---- with a phone
INDEX = ((-.18, -.26, -.14), (1.32, 1.58, .90), (1.36, 1.60, .92), (1.38, 1.58, .92), (.35, 1.1, .50), (1.1, .38), .6)  # quite straight (more than at rest, where every finger is bent a little), and the others a closed fist under it, the thumb over them


def there(b):
    """`toon_street.point_ahead` more to the side: who stands before them sees the whole finger by itself. The chest turns there as well, and not the neck alone, and the elbow is not locked. The eyes are on it till the arm comes down."""
    return street.point(b, "Right", [-1.0, .08, .50], INDEX, (2.95, 3.45), (.988, .978), chest=(.71, -.24), over=.6, tips=.02)


LETTERS = (.30, .58, .86, 1.14, 1.36, 1.79, 2.03, 2.28, 2.57, 2.90, 4.68, 4.92, 5.15, 5.42, 5.72, 6.01)   # when (s) the thumb comes down on one: in bursts, as people write, none as long after the last as another


def texting(b):
    """Types on a phone: it stands upright before the breast, over the belly and not under the chin, its glass to the eyes and its back, broad, to who looks at them all the time (high enough for that, and it does not lie down when the eyes leave it), the elbow at the ribs, the thumb of the same hand going from letter to letter, head and eyes down on it; once the eyes go up, as one who thinks what to say. Goes round. (`toon_moods.texting`, with the phone nearer to the middle and upright. Lying between both hands it is a line from the front, and they seem to carry a tray.)"""
    end = 6.6; t = clock(end); w = one(t, (0, .25), (1.2, .30), (2.6, .25), (4.0, -.60), (5.2, -.55), (6.3, .2), (end, .25), even=.16); w += (.25 - w[0]) * soft(1 - t / .4) + (.25 - w[-1]) * soft(1 - (end - t) / .4); up = one(t, (0, 0), (3.10, 0), (3.50, 1), (4.00, .95), (4.35, 0), (end, 0), even=.07); air = breath(t, 3.3); q = waves(t, 31, 4, True)
    bend = .06 + .02 * one(t, (0, 0), (1.4, 1), (2.8, 0), (3.6, -1.6), (4.6, 0), (5.5, 1), (end, 0)); base = trunk(b, t, w, np.zeros((len(t), 3)), bend, .03 + .02 * q[:, 0], 33); own = laid(b, base); chest, P2 = turned(b, own, "Spine2"), own["all"][0][:, b.of["Spine2"]]; S = b.at("RightArm"); reach = b.reach

    def way(x, y, z, back):
        at = np.array([S[0] * x, S[1] - y * reach, 0]); at[2] = max(S[2] + z * reach, b.front(at[1]) + .055); eyes = eyes_of(b) + [.6 * at[0], -.03, .02]; high = float(np.arcsin(unit(eyes - at)[1])); lies = shown(at, eyes, 0, float(np.clip(back - high, -.70, 0)))  # `back`: so far (radians) it lies back from upright, whatever the eyes ask, or its back is a dark edge from the front
        at = off_body(b, at, lies, PHONE, .045); half = Rotation.from_rotvec(.6 * Rotation.from_matrix(chest).as_rotvec()).as_matrix(); place = P2 + np.einsum("tij,j->ti", half, at - b.at("Spine2")) + np.stack([.008 * q[:, 1], .004 * air + .008 * q[:, 2] - .030 * up, .006 * q[:, 3]], 1); return place, half @ about([1.0, 0, 0], .03 * q[:, 1] - .04 * up) @ about(UP, .07 * q[:, 2]) @ lies
    slants = sorted((.8, 1.0, 1.2, .6), key=lambda x: round(max(0, typing(b, x).told["poke"] - .4) + .3 * max(0, 12 - typing(b, x).told["apart"])))[:3]
    few = [0, len(t) // 2]; ways = [((x, y, z, back, slant), 4 * (y - .12) ** 2 + 1.2 * (back - .60) ** 2 + 1.5 * (z - .78) ** 2 + 1.2 * (x - .25) ** 2) for x in (.10, .30) for y in (.12, .17) for z in (.68, .78) for back in (.54, .58) for slant in slants]

    def put(what):
        return {"Right": tuple(x[few] for x in holding(b, typing(b, what[4]), *way(*what[:4])))}
    best = chosen(b, base, few, ways, put, CLOSE, LOW); g = typing(b, best[0][4])
    place, lies = way(*best[0][:4]); yaw, down = gaze(b, base, place, .48); base.head[:, 0] += yaw * (1 - up) + .32 * up; base.head[:, 1] += down * (1 - up) - .06 * up; base.head[:, 2] += .05 * one(t, (0, .4), (1.8, 1), (3.4, -.6), (4.6, -.9), (6.2, .4), (end, .4)); tapped = []
    hold = phone_grip(b, best[0][4]); at_edge(b, hold); skin, _, face, _, aside = hold.ways; out = moods.moved(skin, g, g.taps[1][0], face - aside * (PHONE[0] / 2 + .020), .006)   # (only the thumb goes, and no higher than it has to: a thumb up in the air presses nothing)
    for i, now in enumerate(LETTERS):   # (it lies on the glass where it was last, as thumbs do, and only just before the next letter it lifts and goes out beside the edge: so it is on the glass at nearly every moment one looks, and one sees it type all the same)
        over, on = g.taps[(2 * i + i // 3) % 3]; tapped.append((now, (over if i % 3 == 1 else out, on)))
    x, F = holding(b, g, place, lies); p = given(base, "Right", x, F, spread(best[1], LOW, CLOSE)); lay = tapped[-1][1][1]; keys = [(0, lay)]
    for a, (off, on) in tapped:
        keys += [(max(a - .16, keys[-1][0] + .01), lay), (a - .085, off), (a - .03, on), (a + .05, on)]; lay = on
    clean = []; [clean.append(k) for k in keys if not clean or k[0] > clean[-1][0] + .008]; loose = np.repeat(grip.flat(SHAPES["loose"])[None], len(t), 0); shape = {"Right": track(sorted([*clean, (end - .15, lay), (end, lay)], key=lambda k: k[0]), t, .014), "Left": loose}
    p = freed(b, replace(p, shape=shape), ("Right",), wide=CLOSE); clip = finished(b, laid(b, p), loop=True, shape=shape); at, W = held_at(b, clip, "Right", g)
    clip.update(props={"phone": {"pieces": phone(), "track": things.rows(at, W), "flat": PHONE, "held": [[0, end, "right"]]}}, grips={"Right": g}, tapped={"Right": [a for a, _ in tapped]}, met={"way": best}, eyes=(at, 1 - up))
    clip["face"] = felt(end, mouthSmile=[(0, 0), (1.0, .1), (2.2, .5), (3.0, .35), (3.5, .2), (4.8, .3), (5.8, .5), (end, 0)], browInnerUp=[(0, 0), (3.1, 0), (3.5, .7), (4.1, .5), (4.5, 0), (end, 0)], eyeLookUp=[(0, 0), (3.2, 0), (3.5, .6), (3.95, .5), (4.2, 0), (end, 0)]); return clip


def papers(b):
    """`toon_moods.sort_papers` with the eyes on the sheet that is looked at. What is written is on the side of who reads it; who stands before them sees white backs."""
    clip = moods.sort_papers(b); rows = np.asarray(clip["props"]["sheet 1"]["track"], float); all_ = np.stack([np.asarray(clip["props"][f"sheet {j}"]["track"], float)[:, :3] for j in (1, 2, 3)]); each = (len(rows) - 1) / 3
    on = np.minimum((np.arange(len(rows)) / each).astype(int), 2); place = all_[on, np.arange(len(rows))]; place = gaussian_filter1d(place, 3, axis=0, mode="wrap"); clip["eyes"] = (place, np.ones(len(place)))
    return clip


# ---- with a cup
def drink(b):
    """Standing with a glass in the hand, two swallows, as `toon_moves.drink_cup`; but the glass that waits stands level, before the lower chest on its own side, the elbow by the ribs, and goes straight up to the lips from there."""
    best = None
    for yaw in (.0, .3, .6, .9):
        for spot in ((-.17, .60, .09), (-.17, .68, .08), (-.16, .76, .08)):
            lips = lambda t: b.mouth
            for n in range(4):
                clip = cup(b, lips, yaw, spot); H = clip["world"]["Head"] @ b.world[b.of["Head"]].T; way = clip["places"]["Head"] + H @ (b.mouth + moods.SIPS - b.at("Head")); lips = lambda t, way=way: way[int(round(t * FPS))]
                if n == 1 and best is not None and clip["off"] > best[0] * 1.3:
                    break
            best = (clip["off"], clip) if best is None or clip["off"] < best[0] else best
    return best[1]


def cup(b, lips, yaw, spot):
    g = gripped(b, "glass"); low, wide, high = CUP; rest = b.before(*spot); mid = .5 * (rest + b.before(-.08, 1.0, .12)); side = about(UP, np.array([yaw]))[0]

    def held(t, tipped, off=(0, 0, 0), at=None):
        turn = about([1, 0, 0], np.array([-tipped]))[0]; return grip.hold(g, lips(t) + np.array(off) - turn @ [0, high / 2, -wide] if at is None else at, turn @ side)
    keys = [(0, *held(0, 0, at=rest)), (.8, *held(0, 0, at=rest + [0, .004, 0])), (1.35, *held(0, .06, at=mid)), (1.80, *held(1.80, .34, (0, -.003, .004)))]
    keys += [(t, *held(t, k, (-.0015, .003, 0))) for t, k in ((2.0, .46), (2.2, .62), (2.4, .74), (2.6, .82), (2.8, .86), (3.0, .88), (3.2, .70))] + [(3.45, *held(3.45, .34, (0, -.010, .022))), (3.95, *held(0, .06, at=mid)), (4.55, *held(0, 0, at=rest)), (5.6, *held(0, 0, at=rest))]
    clip = solve(b, 5.6, {"Right": Hand(keys, [(0, g.shape)], elbow=(.15, -1, -.25), tuck=.02)}, look=[(0, (.08, 0, 0)), (.9, (-.02, .16, 0)), (1.6, (0, .10, 0)), (1.95, (0, .0, 0)), (2.4, (0, -.24, 0)), (2.7, (0, -.32, 0)), (3.0, (0, -.33, 0)), (3.5, (0, .04, 0)), (4.3, (.08, 0, .04)), (5.6, (.08, 0, 0))],
                 bend=[(0, 0), (1.6, .02), (2.7, -.04), (3.5, 0), (5.6, 0)], seed=13, loop=True, after=.05)
    at, turn = with_hand(b, clip, "Right", g); i = [int(t * FPS) for t in (2.2, 2.6, 3.0)]; want = [held(t, k) for t, k in ((2.2, .62), (2.6, .82), (3.0, .88))]
    leans = float(np.degrees(np.arccos(np.clip(turn[[0, 15, -20]][:, 1, 1], -1, 1))).max())
    clip["off"] = float(sum(np.degrees(np.arccos(np.clip(((turn[j] @ [0, 1, 0]) @ (np.stack([w[1], w[2], np.cross(w[1], w[2])], 1) @ g.turn @ [0, 1, 0])), -1, 1))) for j, w in zip(i, want)) + np.degrees(abs(clip["wrist"]["Right"][i[0]:i[2]]).max()) + 150 * max(0, clip["places"]["RightForeArm"][i[1]][1] - b.high + .13)) + 3 * leans + 10 * moods.off_nose(b, g, at[i], turn[i], clip["world"]["Head"][i] @ b.world[b.of["Head"]].T, clip["places"]["Head"][i])
    clip["props"] = {"glass": {"pieces": things.glass(CUP), "track": things.rows(at, turn), "held": [[0, 5.6, "right"]]}}; clip["level"] = round(leans, 1)
    t = np.arange(len(at)) / FPS; clip["eyes"] = (at, one(t, (0, 0), (.5, 0), (.9, 1), (1.7, .7), (2.0, 0), (5.6, 0)))
    clip["face"] = felt(5.6, mouthPucker=[(0, 0), (1.5, 0), (1.8, .35), (3.3, .35), (3.5, 0), (5.6, 0)], jawOpen=[(0, 0), (1.4, 0), (1.75, moods.PARTED), (3.2, moods.PARTED), (3.5, 0), (5.6, 0)], eyeBlink=[(0, 0), (1.15, 0), (1.29, .95), (1.45, 0), (2.1, 0), (2.4, .3), (3.0, .3), (3.4, 0), (5.6, 0)], mouthSmile=[(0, 0), (3.5, 0), (4.0, .6), (4.9, .5), (5.6, 0)]); return clip


# ---- seated
@seated_on
def sit(b):
    """Sits well back on a chair, the hands on the thighs, and waits: breathes, the weight goes a little from one side to the other, the head after it. Goes round. (The seat of `toon_moods.sit_look`.)"""
    end = 8.0; t = clock(end); yaw = one(t, (0, 0), (1.6, .10), (3.0, .14), (4.6, -.12), (6.2, -.08), (end, 0), even=.2); down = .03 + .03 * one(t, (0, 0), (2.0, 1), (4.2, -.5), (6.0, .8), (end, 0), even=.2)
    p, c, front = on_seat(b, t, np.stack([yaw, down, -.25 * yaw], 1), one(t, (0, 0), (1.8, .8), (3.4, .7), (5.2, -.8), (6.6, -.6), (end, 0), even=.2), .022 * np.sin(2 * np.pi * t / end), .6 * yaw, 57); p = at_rest(b, p, c)
    return finished(b, laid(b, p), loop=True, sit=np.ones(len(t)), front=front, shape=p.shape, props={"seat": walk.chair(front)}, face=felt(end, mouthSmile=[(0, 0), (2.2, .1), (3.4, .35), (5, .2), (end, 0)]))


# ---- who walks: the cycle of `toon_walk`, on a leg that opens as it takes the weight and stays so while it carries; the heel of the foot behind is well up before the other one strikes, or both soles lie flat in the middle of a long step
MANS = walk.Gait(pace=1.22, long=1.38, heel=.42, sway=.014, roll=.040, yaw=.095, counter=.29, lean=.085, swing=(.03, .29), bend=(.25, .17), hand=.20, wrist=.12, wide=.018)
WOMANS = walk.Gait(pace=1.10, long=1.22, heel=.42, sway=.036, roll=.135, yaw=.165, counter=.21, lean=.045, swing=(-.02, .23), bend=(.36, .11), hand=.04, wrist=.16)
AFTER = {"chest": .045, "head": .085}  # (s) so much later than the pelvis the chest of who walks does its part, and the head
OPENS, TAKEN, PRESS = 6.0, .9, .0045  # degrees the knee that carries is bent at least, how much of what it has more is taken from it, and metres the thighs of somebody broad may press each other in

INWARD = .45   # radians a forearm is turned in as it comes ahead: the thumb leads and the palm looks at the thigh, and nobody before them is shown it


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


FARTHER, STRAIGHTER = (.05, .14), .35   # of short arms: how much farther ahead the middle of their swing is, and how much wider it is (radians), and how much of the bend at the elbow they leave out
TURNED_IN, BEHIND, EASES = 14.0, -3.0, .0004   # degrees the whole arm is turned in about itself, so that the bent forearm goes before the thigh and not out beside it, when it is farthest ahead (behind: not at all); how far in of where it hangs the upper arm may come; and metres of cloth a hand may press


def swung(b, p):
    """`toon_walk.laid` of arms that may be turned about their own length too (`turned` of an arm: radians, inwards)."""
    clip = walk.laid(b, p); turns = dict(clip["turns"])
    for s, k in SIDES.items():
        if "turned" in p.arms.get(s, {}):
            way = unit(b.local[b.of[s + "ForeArm"]]); turns[s + "Arm"] = (Rotation.from_quat(turns[s + "Arm"]) * Rotation.from_rotvec(k * np.broadcast_to(p.arms[s]["turned"], (len(p.t),))[:, None] * way)).as_quat().round(5).tolist()
    for bone, q in grip.mated(b, "Right", grip.flat(rest.LOOSE)).items():   # (the right hand as the left one: with the same numbers its fingers stand apart)
        up = b.parent[b.of[bone]]; held_by = np.eye(3) if b.names[up] == "RightHand" else before; turns[bone] = [Rotation.from_matrix(b.world[up].T @ held_by.T @ q @ b.world[b.of[bone]]).as_quat().round(5).tolist()] * len(p.t); before = q
    clip = {**clip, "turns": turns}; clip["all"] = clear.walk(b, *clear.laid_out(b, clip)[1:]); return clip


def close_by(b, p, loop, rest=False, on=None):
    """The arms as near to the body as each picture has room for, and not as far out all round as the one that needs most: `toon_walk.aloof` holds them out by half of that through the whole cycle, and who walks looks like a penguin. `rest`: slowly, and the sleeve may press the cloth in where they hang. `on`: how much of it a picture takes (at the seam with the walk: nothing)."""
    if getattr(b, "worn", None) is None:
        return p
    least = BEHIND * np.pi / 180 if not rest else 0.0; steps = np.arange(least, .56, .05); ends = "wrap" if loop else "nearest"; press = walk.LIES if rest else 0; cut = (lambda v: v[:-1]) if loop else (lambda v: v); full = (lambda v: np.append(v, v[0])) if loop else (lambda v: v); wide, even = (25, 7) if rest else (3, 2)
    to = lambda more: replace(p, arms={s: {**p.arms[s], "out": p.arms[s]["out"] + more[s]} for s in SIDES}); deep = lambda more, step=1: {s: np.maximum(0, d - press) for s, d in walk.deep_arms(b, swung(b, to(more)), step=step).items()}
    found = [deep({s: x for s in SIDES}) for x in steps]; more = {}
    for s in SIDES:
        d = np.array([cut(f[s]) for f in found]); clear_ = np.flip(np.logical_and.accumulate(np.flip(d < EASES, 0), 0), 0); need = np.where(clear_.any(0), steps[np.where(clear_.any(0), clear_.argmax(0), 0)], steps[d.argmin(0)]); need = np.where(need > least, need + .004 / b.reach, need); more[s] = gaussian_filter1d(maximum_filter1d(need, wide, mode=ends), even, mode=ends)
        more[s] = full(more[s]) * (1 if on is None else on)
    for _ in range(6):   # every picture is looked at, and what is still in goes out a little more
        d = deep(more)
        if max(v.max() for v in d.values()) < 2 * EASES:
            break
        for s in SIDES:
            x = gaussian_filter1d(maximum_filter1d(cut(d[s]) * 2.0 / b.reach + .008 * (cut(d[s]) > EASES), wide, mode=ends), even, mode=ends); more[s] = more[s] + full(x) * (1 if on is None else soft(on / .15))
    return to(more)


def short_arms(b):
    """How short (0 to 1) the arms of somebody are for the height of the shoulders: beside hips as broad as anybody's the same angles take such a hand half as far, and turned in with its forearm it goes out of sight behind the edge of the shirt."""
    return float(np.clip((.335 - b.reach / b.high) / .05, 0, 1))


def as_far(b, manner):
    """This manner for the arms of this body: short ones swing farther, before the body and behind it, and nearly straight, so that the hand goes to and fro and not the elbow out."""
    short = short_arms(b); return replace(manner, swing=(manner.swing[0] + FARTHER[0] * short, manner.swing[1] + FARTHER[1] * short), bend=(manner.bend[0] * (1 - STRAIGHTER * short), manner.bend[1])) if short else manner


def strolled(b, manner):
    """One cycle of this manner from the strike of the left heel, the feet as near to the line as broad legs pass each other: (Pose, speed, told). Made once for a body."""
    kept = b.__dict__.setdefault("strolls", {})
    if str(manner) in kept:
        return kept[str(manner)]
    called, manner = str(manner), as_far(b, manner); inward = 1 - short_arms(b); told, was = None, getattr(b, "stride_half", None)
    for half in np.arange(.08, max(.10, b.at("LeftFoot")[0]), .0125) if getattr(b, "worn", None) is not None else [None]:
        if half is not None:
            b.stride_half = float(half)
        p, speed, told = walk.gait(b, manner)
        if half is None or walk.crossing(b, walk.laid(b, p), 2).max() < PRESS:
            break
    b.__dict__.pop("stride_half", None)
    if was is not None:
        b.stride_half = was
    ahead = {k: soft((np.asarray(arm["swing"], float) - manner.swing[0] + manner.swing[1]) / (2 * manner.swing[1])) for k, arm in p.arms.items()}; p = replace(p, arms={k: {**arm, "spin": INWARD * inward * soft((np.asarray(arm["swing"], float) + .05) / (sum(manner.swing) + .05)) + (Rotation.from_matrix(grip.rolled(b)).as_rotvec()[0] if k == "Right" else 0), "turned": np.radians(TURNED_IN) * inward * ahead[k]} for k, arm in p.arms.items()})
    p = replace(one_after_another(p), shape={s: np.repeat(grip.flat(rest.LOOSE)[None], len(p.t), 0) for s in SIDES}); kept[called] = close_by(b, knees_open(b, knees_open(b, knees_open(b, p))), True), speed, told; return kept[called]


def walking(b, manner):
    """One cycle on the spot in this manner."""
    p, speed, told = strolled(b, manner); clip = swung(b, p); clip = half_on({k: clip[k] for k in ("times", "turns", "hips")}); clip.update(speed=[0, 0, round(speed, 4)], loop=True, told=told); return clip


# ---- the beginning and the end of a walk. Both really go over the floor (`went`: metres to the left and ahead); where they meet the cycle they are it, to the picture.
FIRST, SETS_OFF, LEAVES, LANDS = .36, .04, .48, .88    # the first step in strides (a whole one is half a stride), and when (s) the hips set off, the left foot leaves the floor and comes down
BRAKES, CLOSES, AT_REST, STOPS = .30, .13, 1.30, 2.00  # the last step in strides; the other foot leaves so long after it and closes up; when the hips are at rest; and how long it all lasts


def quintic(t, a, z, one_, two):
    """From (place, speed, pull) at `a` to the same at `z`."""
    w = z - a; u = np.clip((t - a) / w, 0, 1); (p0, v0, a0), (p1, v1, a1) = ((p, v * w, q * w * w) for p, v, q in (one_, two)); d = p1 - p0
    return p0 + u * (v0 + u * (.5 * a0 + u * (10 * d - 6 * v0 - 4 * v1 - 1.5 * a0 + .5 * a1 + u * (-15 * d + 8 * v0 + 7 * v1 + 1.5 * a0 - a1 + u * (6 * d - 3 * (v0 + v1) - .5 * (a0 - a1))))))


def set_off(b, manner, ends=False):
    """Who stands sets off: the weight goes over to the right leg, the body falls ahead and the left foot catches it, then the right one, and with its heel on the floor the walk is there as it goes on. With `ends` the other way: from that heel on a shorter step that brakes, the other foot closes up, and the arms come to rest after the hips."""
    p, speed, told = strolled(b, manner); N = len(p.t) - 1; T = N / FPS; stride = told["stride"]; half = told["half"]; v = told["fit"]; g = manner; carry = v[8:12].reshape(2, 2); hip = b.at("LeftUpLeg")[2]
    down = int(round(LANDS * FPS)); seam = 0 if ends else down + N // 2; n = int(round(STOPS * FPS)) if ends else seam; t = np.arange(n + 1) / FPS; fine = np.arange(n * walk.FINE + 1) / FPS / walk.FINE; zero = -T / 2 if ends else down / FPS   # the strike of the left heel the cycle counts from
    ankle = {s: b.soles[s].A for s in SIDES}; strike = lambda s, i: (SIDES[s] * half - ankle[s][0], v[7] - ankle[s][2] + hip + stride * i); carries = lambda s, i: walk.Stand(zero + i * T, zero + (i + g.stance) * T, strike(s, i), 0.0, g.land, g.off, g.flat * T, g.heel * T)
    if ends:
        rest = strike("Right", .5)[1] + BRAKES * stride; lands = zero + T; leaves = lands + CLOSES
        stands = {"Right": [carries("Right", -.5), replace(carries("Right", .5), z=leaves, off=-.62, heel=.26), walk.Stand(leaves + .40, n / FPS + 1, (0, rest), 0, -.10, 0, .12)], "Left": [carries("Left", 0), walk.Stand(lands, n / FPS + 1, (0, rest), 0, .16, 0, .14)]}
    else:
        rest = strike("Left", 0)[1] - FIRST * stride
        stands = {"Left": [walk.Stand(-1, LEAVES, (0, rest), 0, 0, -.56, .1, .24), carries("Left", 0), carries("Left", 1)], "Right": [walk.Stand(-1, zero + (g.stance - .5) * T, (0, rest), 0, 0, g.off, .1, g.heel * T), carries("Right", .5)]}
    feet = {s: tuple(q[::walk.FINE] for q in walk.stepping(b.soles[s], stands[s], fine, g.lift, carry)) for s in SIDES}
    at = (np.round((t - zero) * FPS).astype(int)) % N; whole = lambda row: np.asarray(row, float)[at]; x = (t - zero) / T
    # How much of it is the walk: of the trunk, and of the arms, that begin with the first step and end later.
    much = lambda a, z: soft((t - a) / (z - a)); trunk_, arms_ = (1 - much(.25, 1.45), 1 - much(.25, 1.90)) if ends else (much(.10, LANDS + .12), much(LEAVES - .22, LANDS + .06)); mix = lambda row, k, whole=whole: whole(row) * (k[:, None] if np.ndim(row) > 1 else k)
    pelvis, chest, head = (mix(row, trunk_) for row in (p.pelvis, p.chest, p.head)); go = mix(p.hips, trunk_)
    along = p.hips[:-1, 2]; z_of = lambda i: along[i % N] + stride * i / N; k0 = (N // 2 + 3) if ends else int(round(.24 * N)); rate = (z_of(k0 + 1) - z_of(k0 - 1)) * FPS / 2; pull = (z_of(k0 + 1) - 2 * z_of(k0) + z_of(k0 - 1)) * FPS ** 2; when = zero + k0 / FPS
    path = np.array([z_of(i) for i in np.round((t - zero) * FPS).astype(int)]); here = (z_of(k0), rate, pull); go[:, 2] = np.where(t < when, path, quintic(t, when, AT_REST, here, (rest, 0, 0))) if ends else np.where(t > when, path, quintic(t, SETS_OFF, when, (rest, 0, 0), here))
    if ends:
        # It does not stand dead with the last step: the trunk goes on over the feet, comes back, the weight settles on one leg with the knees giving way, and goes to the middle last.
        go[:, 0] += .060 * one(t, (0, 0), (.55, 0), (.85, .6), (1.38, -1), (1.68, -.8), (1.92, 0), (STOPS, 0), even=.06); go[:, 1] -= .012 * one(t, (0, 0), (1.0, 0), (1.27, 1), (1.56, .1), (1.86, 0), (STOPS, 0), even=.05); pelvis[:, 2] -= .075 * one(t, (0, 0), (1.0, 0), (1.38, 1), (1.69, .8), (1.92, 0), (STOPS, 0), even=.06)
        chest[:, 1] += one(t, (0, 0), (.25, 0), (.70, -.10), (1.17, .11), (1.48, -.06), (1.71, .03), (1.9, 0), (STOPS, 0), even=.06); chest[:, 0] += .16 * one(t, (0, 0), (1.0, 0), (1.41, 1), (1.71, .6), (1.93, 0), (STOPS, 0), even=.06); chest[:, 2] += .05 * one(t, (0, 0), (1.05, 0), (1.45, 1), (1.71, .8), (1.93, 0), (STOPS, 0), even=.06); head[:, 1] += one(t, (0, 0), (.4, 0), (.95, .05), (1.27, .05), (1.53, -.04), (1.75, .02), (1.9, 0), (STOPS, 0), even=.06)
    else:
        # It falls before it steps: the whole body tips ahead from the ankles, hips and chest over the toes, while both soles are still down.
        go[:, 0] += one(t, (0, 0), (.08, 0), (.20, .012), (.46, -.034), (.80, 0), (n / FPS, 0), even=.04); chest[:, 1] += .17 * one(t, (0, 0), (.02, 0), (.26, 1), (.54, .9), (1.06, 0), (n / FPS, 0), even=.05); pelvis[:, 1] += .07 * one(t, (0, 0), (.02, 0), (.26, 1), (.54, .8), (1.02, 0), (n / FPS, 0), even=.05); head[:, 1] += .07 * one(t, (0, 0), (.04, 0), (.32, 1), (.58, .7), (1.06, 0), (n / FPS, 0), even=.05); go[:, 2] += .030 * one(t, (0, 0), (.02, 0), (.28, 1), (.50, .7), (.92, 0), (n / FPS, 0), even=.05)
    # No higher than the legs reach: from the picture on that the walk is left, for who brakes keeps the heel down longer than who walks on, and on hips that went on as high the sole that carried hung in the air.
    R = walk.turn_of(*pelvis.T); hung = walk.hanging(b)["hips"]; free = soft(t / .15) if ends else soft((1 - trunk_) / .2); knees = np.radians(4)
    for _ in range(3):
        high = np.full(len(t), np.inf)
        for s in SIDES:
            up, low = b.long(s + "UpLeg", s + "Leg"), b.long(s + "Leg", s + "Foot"); far = np.sqrt(up ** 2 + low ** 2 + 2 * up * low * np.cos(knees)); d = feet[s][0] - (b.at("Hips") + hung + go + np.einsum("tij,j->ti", R, b.at(s + "UpLeg") - b.at("Hips"))); high = np.minimum(high, d[:, 1] + np.sqrt(np.maximum(far ** 2 - d[:, 0] ** 2 - d[:, 2] ** 2, .25 * far ** 2)))
        over = maximum_filter1d(np.maximum(-high, 0), 5, mode="nearest"); go[:, 1] -= free * gaussian_filter1d(over, 1.5, mode="nearest")
    # Who sets off brings the arms with the first step straight to where the walk has them as the heel strikes: in step with the walk from the beginning they went half the wrong way first, hung, and then flew.
    late = t - zero; late = late + (.5 * (np.sqrt(late ** 2 + .10 ** 2) - late)) * (1 - soft(late / .35)); swings = whole if ends else lambda row: np.stack([np.interp(late % T, p.t, x) for x in np.atleast_2d(np.asarray(row, float).T)], -1).reshape(len(t), *np.shape(row)[1:])
    arms = {s: {key: mix(row, arms_, swings) for key, row in p.arms[s].items()} for s in SIDES}; loose = {s: np.broadcast_to(walk.easy(1, 0), (len(t), np.shape(p.shape[s])[1])) for s in SIDES}; shape = {s: loose[s] + arms_[:, None] * (swings(p.shape[s]) - loose[s]) for s in SIDES}
    new = walk.Pose(t, go, pelvis, chest, head, feet, arms, shape); led = close_by(b, new, False, rest=True); new = replace(new, arms={s: {**arms[s], "out": arms[s]["out"] + (1 - arms_) * (np.asarray(led.arms[s].get("out", 0.0)) - arms[s]["out"])} for s in SIDES})
    first = stride / 2 if ends else rest; new.hips[:, 2] -= first; new = replace(new, feet={s: (f[0] - [0, 0, first], *f[1:]) for s, f in new.feet.items()}); clip = swung(b, new)
    clip.update(went=[0.0, round(float(rest - stride / 2 if ends else stride / 2 - rest), 4)], rests=(1 - arms_).round(4).tolist(), speed_then=round(speed, 4), pose=new); return clip


NAMED = {"parleChat": chat, "parleLayOut": lays_out, "parleOverThere": over_there, "parleWalkMan": lambda b: walking(b, MANS), "parleWalkWoman": lambda b: walking(b, WOMANS), "parleSetOffMan": lambda b: set_off(b, MANS), "parleSetOffWoman": lambda b: set_off(b, WOMANS), "parleComeToRestMan": lambda b: set_off(b, MANS, True), "parleComeToRestWoman": lambda b: set_off(b, WOMANS, True), "parlePointThere": there, "parleNodFirm": nod_firm, "parleGladYes": gladly, "parleShakeNo": shake_no, "parleHandOnHeart": thanks, "parleTextUpright": texting, "parleLookThrough": papers, "parleDrinkLevel": drink, "parleSitBack": sit}


def main(argv):
    out, glb, *names = argv; worn = clear.Worn.read(glb); b = worn.body; b.worn = worn; shop.at_rest(b); clips = {}
    for name in names or NAMED:
        b.__dict__.pop("hung", None); c = NAMED[name](b); told = {k: c[k] for k in ("level", "met") if k in c}; c = faces.given(b, c, on=c.get("eyes")); clips[name] = {k: c[k] for k in moods.KEPT if k in c}; print(name, json.dumps(told, default=float), flush=True)
        Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=lambda v: np.asarray(v).tolist()))


if __name__ == "__main__":
    main(sys.argv[1:])
