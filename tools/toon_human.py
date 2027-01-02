"""How real people move while they talk and while they listen, in numbers, and the same numbers of a gesture made on one of our bodies (numpy and scipy).

    python tools/toon_human.py BODY.glb CLIPS.json [NAME ...]
    from toon_human import beside; beside(body, clip)            # {number: (ours, low, middle, high)}, and which stand outside

Measured on 97 people: 76 on film (pose, hand and face detectors of MediaPipe, run on our own machine) and 21 with markers on the body and a phone on the face. Films: NASA Image and Video Library and Voice of America Learning English (public domain), and films of the Internet Archive and of public bodies under CC0, CC BY or CC BY-SA. Markers: the dataset BEAT (Apache License 2.0). Nobody is named, no picture was kept:
only the numbers below are here. `low` and `high` hold eight people in ten, each person counted once.

The same sums are taken of a person on film, of one with markers and of ours: seen from the front, hands smoothed at 3.5 and the rest at 3 to 5 steps a second, in windows of two seconds. Lengths are in widths of the shoulders (a real one is about 36 cm), angles in degrees.
How wrong the detectors are was tried on pictures of our own people, whose bones are known: they tell places of wrists, elbows, shoulders and head to 0.03 to 0.07 widths and 1 to 3 degrees, and blinks to 0.02 s; they tell the line of the shoulders a third too small; of fingers and of the bend of a wrist they tell nothing worth having: those come from the markers alone.

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from toon_moves import FINGERS, FPS, SIDES, unit  # noqa: E402
from toon_natural import walked  # noqa: E402

# number: (what it is, low, middle, high, people) while they talk
TALK = {"shoulders_tip": ("the line of the shoulders tips in 2 s, degrees", 0.744, 1.84, 5.01, 83), "shoulders_sway": ("the shoulders go in 2 s, widths", 0.0157, 0.0388, 0.203, 83), "head_tips": ("the head tips sideways in 2 s, degrees", 1.61, 4.25, 10.9, 95), "head_nods": ("the head nods in 2 s, degrees", 2.45, 5.75, 13.9, 95), "head_turns": ("the head turns in 2 s, degrees", 2.91, 6.61, 17.1, 95),
        "dips": ("the chin dips by more than 2 degrees, times a minute", 3.85, 17.9, 36, 82), "stroke": ("a stroke of a hand goes, widths", 0.211, 0.314, 0.452, 51), "stroke_takes": ("a stroke of a hand takes, seconds", 0.267, 0.367, 0.5, 51), "pace": ("usual speed of a hand that moves, widths a second", 0.536, 0.676, 1.02, 51), "fastest": ("speed of its fastest tenth, widths a second", 1.17, 1.52, 2.7, 51), "up": ("at least one hand is up, share of the time", 0.458, 0.994, 1, 54),
        "under_eyes": ("the wrist is under the eyes while it moves, widths", 0.963, 1.24, 1.57, 54), "both": ("both hands move, share of the time one does", 0.38, 0.537, 0.697, 48), "after": ("one hand comes after the other, seconds", 0.0454, 0.086, 0.16, 20), "higher": ("one hand is higher than the other, widths", 0.0344, 0.0707, 0.138, 41), "wrist": ("usual bend of a wrist, degrees", 14.5, 20.9, 28.6, 21), "wrist_most": ("bend not passed 95 % of the time, degrees", 33.8, 38.7, 55.2, 21),
        "fingers_alike": ("neighbouring fingers bend alike, r", 0.657, 0.809, 0.93, 20), "fingers_apart": ("the four fingers are bent unlike each other, sd, degrees", 9.14, 12.4, 15.5, 20), "fingers_go": ("a finger bends and stretches in 2 s, degrees", 11.7, 28.4, 48.9, 20)}
# and while they do not
LISTEN = {"shoulders_tip": (TALK["shoulders_tip"][0], 0.562, 1.09, 4.81, 32), "shoulders_sway": (TALK["shoulders_sway"][0], 0.00938, 0.0244, 0.299, 32), "head_tips": (TALK["head_tips"][0], 0.447, 1.19, 6.43, 33), "head_nods": (TALK["head_nods"][0], 0.826, 1.45, 5.14, 33), "head_turns": (TALK["head_turns"][0], 0.456, 1.37, 11.2, 33), "dips": (TALK["dips"][0], 0, 5.08, 20.2, 30), "up": (TALK["up"][0], 0.349, 1, 1, 13), "wrist": (TALK["wrist"][0], 6.81, 20, 26.9, 12),
          "fingers_apart": (TALK["fingers_apart"][0], 8.36, 10.2, 15.7, 12), "fingers_go": (TALK["fingers_go"][0], 6.19, 11, 40, 11)}
# of the face, which our gestures leave to the game: blinks, looks, brows, mouth (the face is 100 high, from the forehead to the chin)
FACE = {"blinks": ("a minute", 12.8, 35, 54.2, 69), "blink_takes": ("seconds, from a third shut to a third shut", 0.111, 0.19, 0.273, 79), "blink_uneven": ("sd / mean of how long they take", 0.197, 0.474, 0.832, 72), "looks": ("jumps of the eyes by more than 4 degrees, a minute", 22.9, 69.5, 106, 21), "look_stays": ("seconds", 0.333, 0.467, 0.727, 20), "looks_listening": ("a minute", 21.3, 54.5, 86.2, 9), "look_stays_listening": ("seconds", 0.253, 0.45, 0.773, 9),
        "brow_goes": ("in 2 s", 0.874, 1.6, 3.26, 74), "brow_raises": ("by more than 1, a minute", 7.64, 20.9, 35.7, 61), "brow_raise": ("one raise", 1.27, 1.69, 2.82, 66), "mouth_opens": ("the widest twentieth", 6.73, 8.94, 12.7, 74), "mouth_pace": ("openings a second", 1.56, 1.87, 2.21, 61), "corner_goes": ("a corner of the mouth in 2 s", 0.968, 1.55, 2.42, 74)}
HIGH = -1.3  # a hand is up over this height under the shoulders (widths): one that hangs is at about -1.5


def smooth(x, pace):
    return sosfiltfilt(butter(2, pace / (FPS / 2), output="sos"), np.asarray(x, float), axis=0, padlen=min(15, len(x) - 2))


def ranges(x, ok=None, seconds=2.0):
    """How far x goes (5 to 95 % of it) in every window of two seconds, a second apart; the whole of it when it is shorter."""
    ok = np.ones(len(x), bool) if ok is None else ok; n = min(len(x), int(seconds * FPS)); told = [np.subtract(*np.percentile(x[i:i + n], [95, 5])) for i in range(0, len(x) - n + 1, FPS) if ok[i:i + n].all()]; return float(np.median(told)) if told else np.nan


def strokes(at, go):
    """[(seconds, length)] of the strokes of a hand: from rest or the slowest moment to the next, round each clear top of its speed, where `go`."""
    v = np.linalg.norm(np.gradient(at, axis=0), axis=1) * FPS; out = []
    for p in find_peaks(v, height=.8, prominence=.5)[0]:
        i = j = p
        while i > 0 and v[i - 1] < v[i] and v[i] > .12 * v[p]:
            i -= 1
        while j < len(v) - 1 and v[j + 1] < v[j] and v[j] > .12 * v[p]:
            j += 1
        if go[i:j + 1].any() and j - i > 2:
            out.append(((j - i) / FPS, float(np.trapezoid(v[i:j + 1]) / FPS)))
    return out


def numbers(body, clip, head=True):
    """{number: ours} for a clip on a body. `head`: False for a game that turns the heads itself."""
    P, W = walked(body, clip); T = len(clip["times"]); seen = lambda p: p[:, :2] * [1, 1]; L, R = (seen(P[s + "Arm"]) for s in SIDES); wide = float(np.median(np.linalg.norm(L - R, axis=1))); mid = .5 * (L + R); eyes = seen(P["Head"]) + [0, .6 * float(np.linalg.norm(body.place[body.of["Head"]] - body.place[body.of["Neck"]]))]; out = {}
    tip = smooth(np.degrees(np.arctan2((L - R)[:, 1], (L - R)[:, 0])), 3); out["shoulders_tip"] = ranges(tip); c = smooth(mid / wide, 3); out["shoulders_sway"] = float(np.hypot(ranges(c[:, 0]), ranges(c[:, 1])))
    if head:
        own = W["Head"] @ body.world[body.of["Head"]].T; out["head_tips"] = ranges(smooth(np.degrees(np.arcsin(np.clip(own[:, 1, 0], -1, 1))), 5)); nod = smooth(np.degrees(np.arcsin(np.clip(own[:, 1, 2], -1, 1))), 5); out["head_nods"] = ranges(nod); out["head_turns"] = ranges(smooth(np.degrees(np.arctan2(own[:, 0, 2], own[:, 2, 2])), 5)); out["dips"] = len(find_peaks(-nod, prominence=2, width=(2, 24))[0]) / (T / FPS) * 60
    at = {s: smooth((seen(P[s + "Hand"]) - mid) / wide, 3.5) for s in SIDES}; v = {s: np.linalg.norm(np.gradient(at[s], axis=0), axis=1) * FPS for s in SIDES}; up = {s: at[s][:, 1] > HIGH for s in SIDES}; out["up"] = float((up["Left"] | up["Right"]).mean()); near = {s: np.convolve(up[s], np.ones(31), "same") > 0 for s in SIDES}
    done = [x for s in SIDES for x in strokes(at[s], near[s])]; goes = np.concatenate([v[s][up[s] & (v[s] > .3)] for s in SIDES]); eye = (eyes[:, 1] - mid[:, 1]) / wide; low = np.concatenate([(eye - at[s][:, 1])[up[s] & (v[s] > .3)] for s in SIDES])
    if done:
        out["stroke_takes"], out["stroke"] = (float(np.median(x)) for x in zip(*done))
    if len(goes) > 5:
        out["pace"], out["fastest"], out["under_eyes"] = float(np.median(goes)), float(np.percentile(goes, 90)), float(np.median(low))
    any_, all_ = (v["Left"] > .3) | (v["Right"] > .3), (v["Left"] > .3) & (v["Right"] > .3); seen_ = up["Left"] | up["Right"]; out["both"] = float(all_[any_ & seen_].mean()) if (any_ & seen_).any() else np.nan; two = up["Left"] & up["Right"]
    if two.sum() > 15:
        out["higher"] = float(np.median(abs(at["Left"][two, 1] - at["Right"][two, 1])))
    bend, apart, far, alike = [], [], [], []
    for s in SIDES:
        line = lambda a, b: unit(P[b] - P[a]); palm = line(s + "Hand", s + "HandMiddle1"); k = up[s]; b = np.degrees(np.arccos(np.clip((line(s + "ForeArm", s + "Hand") * palm).sum(1), -1, 1))); bend.extend(b[k]); curl = []
        for f in FINGERS:
            d = [palm] + [W[f"{s}Hand{f}{j}"] @ unit(body.local[body.of[f"{s}Hand{f}{min(j + 1, 3)}"]]) for j in (1, 2, 3)]; curl.append(sum(np.degrees(np.arccos(np.clip((x * y).sum(1), -1, 1))) for x, y in zip(d, d[1:])))
        curl = smooth(np.stack(curl, 1), 6); apart.extend(curl.std(1)[k]); far.extend(ranges(curl[:, i], k if k.sum() > 2 * FPS else None) for i in range(4)); w = np.gradient(curl, axis=0) * FPS; go = k & (abs(w).max(1) > 20)
        if go.sum() > 15:
            alike.extend(np.corrcoef(w[go].T)[(0, 1, 2), (1, 2, 3)])
    if len(bend) > 15:
        out["wrist"], out["wrist_most"], out["fingers_apart"] = float(np.median(bend)), float(np.percentile(bend, 95)), float(np.median(apart)); out["fingers_go"] = float(np.nanmedian(far))
    if alike:
        out["fingers_alike"] = float(np.mean(alike))
    return {k: round(x, 3) for k, x in out.items() if np.isfinite(x)}


def beside(body, clip, table=TALK, head=True):
    """({number: (ours, low, middle, high)}, [numbers outside of eight people in ten])."""
    ours = numbers(body, clip, head); told = {k: (ours[k], *table[k][1:4]) for k in table if k in ours}; return told, [k for k, (x, low, _, high) in told.items() if not low <= x <= high]


def main(argv):
    import toon_clear as clear
    body = clear.Worn.read(argv[0]).body; clips = json.loads(Path(argv[1]).read_text()); clips = clips.get("clips", clips)
    for name in argv[2:] or clips:
        c = {k: (np.array(v) if k != "turns" else {b: np.array(q) for b, q in v.items()}) for k, v in clips[name].items() if k in ("times", "turns", "hips")}; quiet = "Listen" in name or "Stand" in name or "Hear" in name; told, out = beside(body, c, LISTEN if quiet else TALK); print(f"{name}: {len(told) - len(out)} of {len(told)} as people do" + (", not so:" if out else ""))
        for k in out:
            x, low, mid, high = told[k]; print(f"    {(LISTEN if quiet else TALK)[k][0]}: {x:g} (people {mid:g}, eight in ten {low:g} to {high:g})")


if __name__ == "__main__":
    main(sys.argv[1:])
