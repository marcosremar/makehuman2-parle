"""The movements of a person, finished: the one door to all that puts a movement right on a body (numpy and scipy).

      python tools/toon_motion.py BODY.glb CLIPS.json OUT [--clips NAME ...] [--part K/N] [--glb] [--again]

    from toon_motion import finished, person
    clip, about = finished(worn, clip, name)        # one movement of one person (`toon_clear.Worn`)
    person("somebody.glb", "clips.json", "out")     # all of them, and the files

BODY.glb is a dressed person, CLIPS.json the movements laid on its bones ({"clips": {name: {"times", "turns", "hips"}}}, in the axes of the GLB). Each goes through the steps of `STEPS` in order; a step whose
file is not there is left out, and the list says so. Then it is measured (`toon_ruler`, `toon_limits`): what does not reach `GOOD` is named, never hidden.

In OUT, for one person:

    motion.json          the list: for each movement how long it is, whether it goes round, its kind, the speed of the floor, the seat, what a hand touches and when, what may follow it, and how good it is (`listed`)
    clips/NAME.clip.json the movement as the web game reads one today (`toon_moves.wire`), few keys
    clips.glb            with `--glb`: the bones and all the movements in one file, nothing else (a third of the size)
    parts/NAME.json      what was worked out: with it the work goes on where it stopped, also when several share it (`--part`)

Whatever the game did to a clip while it ran (laying it on the bones, arms led out, collar bones and backs held) is in these already: it only plays them. docs/cartoon/movimentos.md tells the game's side.

License information: data/licenses/makehuman_license.txt
"""
import ast
import functools
import importlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_answer  # noqa: E402
import toon_clear as clear  # noqa: E402
import toon_faces  # noqa: E402
import toon_limits as limits  # noqa: E402
import toon_moves as moves  # noqa: E402
import toon_ruler as ruler  # noqa: E402

SIDES = ("Left", "Right")
# The steps, and where each is: the first of the places that is there does it. All take (worn, clip, name) and give (clip, told), the very same clip when they found nothing.
STEPS = (
    ("smooth", ("toon_smooth.repaired",)),                                # the recording made clean: wild pictures, trembling
    ("limits", ("toon_limits.repaired",)),                                # nothing a person's joints cannot do
    ("steps", ("toon_steps.repaired",)),                                  # feet that stand, legs beside each other
    ("seat", ("toon_seat.repaired",)),                                    # who sits, sits on one seat (and is seated before the feet are set: `in_order`)
    ("stand", ("toon_stand.repaired",)),                                  # who stands does it with knees nearly straight, the hips over the feet (the arms after it: they ride on the trunk)
    ("answer", ("toon_answer.repaired",)),                                # the whole body answers what an arm does, and a hand shows what it means: waves, points, hangs and swings as people do it
    ("collars", ("toon_collars.repaired",)),                              # no shoulder higher than its arm asks
    ("arms", ("toon_arms.repaired", "toon_free.freed")),                  # arms free of the body, for the whole movement
    ("windows", ("toon_windows.repaired", "toon_windows.solved")),        # and exactly, where a hand is still in something
    ("side", ("toon_rest.beside",)),                                      # an arm that hangs, hung at the side again: each of those before gave it more room than it needs
    ("hands", ("toon_answer.in_line",)),                                   # a hand in the air goes on where its forearm went, which those before it turned
    ("weight", ("toon_weight.carried",)),                                  # who stands does it on two legs: hips that go over, a knee that gives, an arm and fingers that are never quite still
    ("limits", ("toon_limits.kept",)),                                    # once more: what the others did stays possible too
    ("smooth", ("toon_smooth.repaired",)),                                # what all of them left behind, evened. (It is the last: a range is soft at its edge, so the degree it may cost there is nothing to see, but a trembling is.)
)
GOOD = 9.0
# The last smoothing goes over what the steps before it have put exactly right. When it costs a mark more than this, the step whose work it spoilt runs once more after it, and of all these states the best one stays (`mended`).
COSTS = 0.4
# Steps that take a minute and more run only when what they are for is not right yet; and what they give back is not taken when the movement is worse with it.
ONLY_FOR = {"windows": ("body", "hands")}
# What an arm that hangs is laid at the side by is not taken either when the movement is below `GOOD` and worse for it by more than a mark: who sits down or turns has nothing there to hang beside.
NOT_WORSE = {"side": 1.0}
# Before that it is done once more with so many degrees more room for the arm that lies too deep, and the first that is good enough is taken. Given up altogether for a hair, a finger that is a little wider, both arms stood off from the body as the
# steps before had left them.
WITH_ROOM = {"toon_rest.beside": (1.5, 3.0, 4.5, 6.0, 8.0)}
MENDS = {"slide": ("steps", "seat"), "jolt": ("steps",), "floor": ("steps", "seat"), "legs": ("steps", "windows"), "body": ("windows",), "hands": ("windows",)}
# Two movements follow each other without a jump when hands, feet, elbows, knees and head are no farther apart than the first (m); with the game's usual going over (0.4 s) up to the second.
NO_JUMP, BLENDS = 0.06, 0.35
GOES_ROUND = 0.03          # so near (m) the end of a movement is to its beginning when it can be played round and round
TOUCHES, LASTS = 0.012, 0.25   # a hand is on something from this near (m) on, and for so long (s) at least
LOOKED = 6                 # pictures a second in which that is looked at
# How exact the tracks are written: a key is left out when the way between its neighbours tells the turn to so many degrees, or the place of the hips to so many metres.
DEGREES, METRES = 0.10, 0.0003
WHERE = {"Head": "head", "Neck": "neck", "Spine2": "chest", "Spine1": "belly", "Spine": "belly", "Hips": "hip", "UpLeg": "thigh", "Leg": "shin", "Shoulder": "chest", "Arm": "arm", "ForeArm": "arm", "Foot": "foot"}
POINTS = ("Hips", "Head") + tuple(side + word for side in SIDES for word in ("Hand", "ForeArm", "Foot", "Leg"))


# ---- the steps

def step(places):
    """(the place, the function) of a step: the first that is there; (None, None) when none is."""
    for place in places:
        module, _, function = place.partition(".")
        if not (Path(__file__).resolve().parent / f"{module}.py").exists():
            continue
        found = getattr(importlib.import_module(module), function, None)
        if found:
            return place, found
    return None, None


def missing():
    return [name for name, places in STEPS if step(places)[0] is None]


def sits(worn, clip):
    """Whether somebody sits in this movement, at least for a while: by the balance, as the step that seats them knows it."""
    if not (Path(__file__).resolve().parent / "toon_seat.py").exists():
        return False
    import toon_seat
    _, own, hips = clear.laid_out(worn.body, clip)
    return bool(toon_seat.sits(worn, *clear.walk(worn.body, own, hips)).any())


def in_order(worn, clip, steps):
    """The steps as this movement wants them. Who sits is seated first and has the feet set after that: the seat gives back the way from standing to the chair, which was taken out of the hips. Set before, the feet slide with nobody going
    anywhere, that is taken for a walk, half of the way comes back as a swing about the middle, and the seat can no longer tell where one stood. Who stands or walks has the feet set first, as they are written."""
    names = [what for what, _ in steps]
    if "seat" not in names or "steps" not in names or names.index("seat") < names.index("steps") or not sits(worn, clip):
        return steps
    out = list(steps)
    out.insert(names.index("steps"), out.pop(names.index("seat")))
    return tuple(out)


def finished(worn, clip, name="", steps=STEPS):
    """The movement as this person can do it, and all that is known of it: {"was": the marks it came with, "marks", "steps": {step: what it told},
    "seconds": {step: how long it took}, "missing", "broken", "spoilt": {step: {what: [value before it, after it]}}, "undone": {step: [quality without it, with it]}, "mended": what was done about the last smoothing}."""
    measure = worn.__dict__.setdefault("_ruler", None) or ruler.Ruler(worn)
    worn._ruler = measure
    clip = toon_answer.unhurried(worn, clip)   # (before anything is measured by it)
    recorded = ruler.Motion(worn.body, clip)
    kept, before, last = clip, clip, measure.marks(recorded, recorded)
    about = dict(was=last, steps={}, seconds={}, missing=[], broken={}, spoilt={}, undone={})
    for number in range(len(steps)):
        if steps[number][0] == "steps":  # (by now the recording is clean)
            try:
                steps = in_order(worn, clip, steps)
            except Exception as wrong:
                about["broken"]["the order"] = repr(wrong)
        what, places = steps[number]
        what = what if what not in [name for name, _ in steps[:number]] else what + " again"
        place, function = step(places)
        if function is None:
            about["missing"].append(what)
            continue
        if what in ONLY_FOR and all(last[key][1] >= GOOD for key in ONLY_FOR[what]):
            about["steps"][what] = "nothing left to do"
            continue
        clip = through(worn, clip, name, what, place, function, about)
        if clip is not before:
            now = measure.marks(clip, recorded)
            worse = lambda marks: what in NOT_WORSE and ruler.total(marks) < min(GOOD, ruler.total(last) - NOT_WORSE[what])
            for more in WITH_ROOM.get(place, ()) if worse(now) else ():
                nearly = through(worn, before, name, what, place, lambda *given: function(*given, more=more), about)
                marks = measure.marks(nearly, recorded)
                if nearly is not before and not worse(marks):
                    clip, now = nearly, marks
                    break
            if what in ONLY_FOR and ruler.total(now) < ruler.total(last) or worse(now):
                about["undone"][what] = [ruler.total(last), ruler.total(now)]
                clip = before
                continue
            before = clip
            spoilt = {key: [last[key][0], now[key][0]] for key in now if key in last and now[key][1] < min(last[key][1], GOOD) - COSTS}
            if spoilt:
                about["spoilt"][what] = spoilt
            if what == "smooth again" and set(spoilt) & set(MENDS):
                clip, now = mended(worn, name, measure, recorded, (kept, last), (clip, now), spoilt, steps, about)
                before = clip
            kept, last = clip, now
    about["marks"] = last
    about["beyond"] = limits.measured(worn.body, clip)
    return clip, about


def through(worn, clip, name, what, place, function, about):
    """One step: the movement as it gives it back, with the helpers of the joints it turned. One that breaks must not cost the movement: it is told, and the others go on from what was there."""
    began = time.time()
    try:
        now, told = function(worn, clip) if place.endswith((".solved", ".freed")) else function(worn, clip, name)
        if now is not clip:
            changed = {bone for bone, keys in now["turns"].items() if clip["turns"].get(bone) is not keys}
            now = {**now, "turns": {bone: keys if isinstance(keys, list) else np.asarray(keys).tolist() for bone, keys in limits.helped(worn.body, now["turns"], changed).items()}}
        sound(worn.body, now)
        clip = now
        about["steps"][what] = plain(told)
    except Exception as wrong:
        about["broken"][what] = repr(wrong)
    about["seconds"][what] = round(time.time() - began, 1)
    return clip


def mended(worn, name, measure, recorded, before, after, spoilt, steps, about):
    """What to do when the last smoothing has cost something. `before` and `after`: (movement, marks). Runs the steps that put it right again, and gives the best of the three states and its marks."""
    clip, again = after[0], []
    names = [what for what, _ in steps]
    for what in sorted({step_ for key in spoilt for step_ in MENDS.get(key, ())} & set(names), key=names.index):
        place, function = step(dict(steps).get(what, ()))
        if function:
            clip = through(worn, clip, name, what + " after smooth", place, function, about)
            again.append(what)
    if again:
        clip = through(worn, clip, name, "limits after smooth", "toon_limits.kept", limits.kept, about)
    states = {"before the last smoothing": before, "after it": after, "after it, and " + ", ".join(again) + " once more": (clip, measure.marks(clip, recorded))}
    best = max(states, key=lambda one: (ruler.total(states[one][1]), np.mean([mark for _, mark in states[one][1].values()])))  # (what is worst holds all of them down alike: then the rest tells)
    about["mended"] = dict(spoilt=spoilt, run_again=again, kept=best, quality={one: ruler.total(marks) for one, (_, marks) in states.items()})
    return states[best]


def sound(body, clip):
    """A movement that is whole: as many keys as times, all of them numbers."""
    many = len(clip["times"])
    for bone, keys in (*clip["turns"].items(), ("the place of the hips", clip["hips"])):
        if len(keys) != many or not np.isfinite(np.asarray(keys, float)).all():
            raise ValueError(f"{bone}: {len(keys)} keys for {many} times, or some that are no numbers")


def plain(told):
    """What a step told, in what JSON knows."""
    if isinstance(told, dict):
        return {str(key): plain(value) for key, value in told.items()}
    if isinstance(told, (list, tuple, set, np.ndarray)):
        return [plain(value) for value in told]
    return told.item() if isinstance(told, np.generic) else told


# ---- what the game wants to know of a movement

def posture(body, P):
    """How somebody holds themselves in each picture: "standing", "seated" or "lying"."""
    row = body.of
    trunk = moves.unit(P[:, row["Neck"]] - P[:, row["Hips"]])
    thighs = np.stack([moves.unit(P[:, row[side + "Leg"]] - P[:, row[side + "UpLeg"]]) for side in SIDES])
    hips = (P[:, row["LeftUpLeg"]] + P[:, row["RightUpLeg"]]) / 2
    feet = (P[:, row["LeftFoot"]] + P[:, row["RightFoot"]]) / 2
    stands = (body.at("LeftUpLeg") - body.at("LeftFoot"))[1]
    level = (np.abs(thighs[:, :, 1]) < np.sin(np.radians(38))).any(axis=0)
    behind = np.linalg.norm((hips - feet)[:, [0, 2]], axis=1) > 0.17
    out = np.full(len(P), "standing", object)
    out[level & behind & ((hips - feet)[:, 1] < 0.8 * stands)] = "seated"
    out[trunk[:, 1] < np.cos(np.radians(60))] = "lying"
    return out


def seat_under(measure, motion, on):
    """How high (m) that is on which somebody sits: the underside of thighs and seat, in the pictures `on`."""
    body, out = measure.body, []
    rows = np.flatnonzero(np.isin(np.array(body.names, object)[measure.strong], ("Hips", "LeftUpLeg", "RightUpLeg")) & np.isin(body.part, ("skin", "top", "bottom")))
    for picture in on[::max(len(on) // 7, 1)]:
        points = measure.posed(motion, picture)[0][rows]
        hips = motion.at("LeftUpLeg")[picture] / 2 + motion.at("RightUpLeg")[picture] / 2
        near = points[np.linalg.norm((points - hips)[:, [0, 2]], axis=1) < 0.16]
        if len(near) > 20:
            out.append(np.percentile(near[:, 1], 2))
    return round(float(np.median(out)), 3) if out else None


def touched(measure, motion):
    """What the hands lie on and when: [{"hand", "on", "from", "to"}], in seconds."""
    body, out = measure.body, []
    names = np.array(body.names, object)
    where = {side: np.array([WHERE.get(name.removeprefix(side).removeprefix(other), "hand" if "Hand" in name or "Wrist" in name else "arm" if "Elbow" in name or "ShoulderHelper" in name else None)
                             if not (name.startswith(side) and any(word in name for word in ("Arm", "Hand", "Wrist", "Elbow", "Shoulder"))) else None for name in names], object)[measure.strong]
             for side, other in zip(SIDES, SIDES[::-1])}
    walls = {side: np.flatnonzero((where[side] != None) & (body.part != "eyes") & (body.part != "mouth")) for side in SIDES}  # noqa: E711
    pictures = np.unique(np.linspace(0, motion.many - 1, max(int(motion.length * LOOKED) + 1, 2)).astype(int))
    on = {side: [] for side in SIDES}
    for picture in pictures:
        points, _ = measure.posed(motion, picture)
        for side in SIDES:
            hand = points[measure.sets["hand" + side]]
            wall = walls[side][np.all(np.abs(points[walls[side]] - hand.mean(axis=0)) < 0.25, axis=1)]
            there = {}
            if len(wall):
                far, near = cKDTree(points[wall]).query(hand, distance_upper_bound=TOUCHES)
                kinds, many = np.unique(where[side][wall[near[np.isfinite(far)]]].astype(str), return_counts=True)
                there = {kind for kind, count in zip(kinds, many) if count >= max(4, 0.02 * len(hand))}
            on[side].append(there)
    for side, rows in on.items():
        for kind in sorted(set().union(*rows)):
            held = np.array([kind in row for row in rows])
            # (A hand that lifts for one picture has not let go.)
            held[1:-1] |= held[:-2] & held[2:]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], held.astype(int), [0]])))
            for first, last in zip(edges[::2], edges[1::2]):
                begin, end = motion.times[pictures[first]], motion.times[pictures[last - 1]]
                if end - begin >= LASTS or first == 0 and last == len(rows):
                    out.append({"hand": side.lower(), "on": kind, "from": round(float(begin), 2), "to": round(float(end), 2)})
    return sorted(out, key=lambda one: (one["from"], one["hand"], one["on"]))


def ends(body, motion):
    """The pose at both ends, for `follows`: the places of `POINTS` seen from the hips, as if everybody looked ahead; and how far the person has turned (degrees) and gone (m) in between."""
    out, faces = [], []
    for picture in (0, -1):
        ahead = motion.since("Hips")[picture] @ np.array([0.0, 0.0, 1.0])
        yaw = np.arctan2(ahead[0], ahead[2])
        places = np.stack([motion.at(bone)[picture] for bone in POINTS])
        places = places - places[0] * (1, 0, 1)
        out.append(np.round(places @ Rotation.from_rotvec([0, yaw, 0]).as_matrix(), 3).tolist())
        faces.append(yaw)
    turned = float((np.degrees(faces[1] - faces[0]) + 180) % 360 - 180)
    return out, turned, (motion.P[-1, 0] - motion.P[0, 0])[[0, 2]]


def described(worn, clip, about):
    """What the list says of a movement (all but what may follow it: that needs the others)."""
    measure = worn._ruler
    body, motion = worn.body, ruler.Motion(worn.body, clip)
    found = ruler.stances(motion, measure.soles)
    floor = ruler.floor_speed(found)
    held, told = posture(body, motion.P), about["steps"]
    sits, many = held == "seated", motion.many
    pose, turned, went = ends(body, motion)
    round_ = ruler.apart(motion) / 100 < GOES_ROUND and abs(turned) < 20
    hands = np.mean([np.linalg.norm(np.diff(motion.at(side + "Hand") - motion.at("Hips"), axis=0), axis=1).mean() / motion.step for side in SIDES])
    lifted = max(float(np.percentile(motion.at(side + "Hand")[:, 1] - motion.at("Hips")[:, 1], 90)) for side in SIDES)
    kind = "lying" if (held == "lying").mean() > 0.6 else "seated" if sits.mean() > 0.6 else "walking" if floor.any() and not sits.any() else "gesture" if hands > 0.12 or lifted > 0.12 or sits.any() else "standing"
    out = dict(seconds=round(motion.length, 3), repeats=bool(round_), kind=kind, starts=held[0], ends=held[-1])
    if kind == "walking":
        out["speed"] = round(float(np.linalg.norm(floor)), 3)
        way = float(np.degrees(np.arctan2(-floor[0], -floor[1])))
        if abs(way) > 12:
            out["way"] = round(way)
    if sits.any():
        seat = told.get("seat", {}).get("seat")
        out["seat"] = seat if seat is not None else seat_under(measure, motion, np.flatnonzero(sits))
    if abs(turned) > 20:
        out["turned"] = round(turned)
    if np.linalg.norm(went) > 0.10:
        out["went"] = [round(float(v), 3) for v in went]
    if "travel" in told.get("seat", {}):
        out["travel"] = told["seat"]["travel"]
    out["contacts"] = touched(measure, motion)
    steps = {side.lower(): sorted({(round(first * motion.step, 2), round(last * motion.step, 2)) for (foot, _, first, last), _ in found if foot == side}) for side in SIDES} if kind == "walking" else {}
    if steps:
        out["feet"] = {side: joined(rows) for side, rows in steps.items()}
    out["quality"], out["was"] = ruler.total(about["marks"]), ruler.total(about["was"])
    out["marks"] = {what: list(one) for what, one in about["marks"].items()}
    out["failed"] = [what for what, (_, one) in about["marks"].items() if one < GOOD] + [f"limits: {bone} {far} degrees" for bone, far in about["beyond"].items() if far > 2] + [f"{what} broke: {wrong}" for what, wrong in about["broken"].items()]
    return out, pose


def joined(rows):
    """Stretches of time that touch each other made one."""
    out = []
    for first, last in rows:
        if out and first <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], last)
        else:
            out.append([first, last])
    return out


def follows(rows, poses):
    """{movement: (those that begin where it ends, those the game can go over to)}, the nearest first."""
    names = list(rows)
    last, first = (np.array([poses[name][end] for name in names]) for end in (1, 0))
    out = {}
    for number, name in enumerate(names):
        far = np.linalg.norm(first - last[number], axis=2).max(axis=1)
        same = [rows[name]["ends"] == rows[other]["starts"] for other in names]
        order = [other for other in np.argsort(far, kind="stable") if same[other] and (other != number or rows[name]["repeats"])]
        out[name] = [names[other] for other in order if far[other] <= NO_JUMP], [names[other] for other in order if NO_JUMP < far[other] <= BLENDS]
    return out


# ---- the files

def thinned(times, keys, most):
    """Which keys are needed so that what goes straight between them is never farther than `most` from what was there. `keys`: turns (n x 4, degrees) or places (n x 3)."""
    keys = np.asarray(keys, float)
    turns = keys.shape[1] == 4
    if turns:
        keys = keys * np.concatenate([[1.0], np.cumprod(np.where((keys[1:] * keys[:-1]).sum(axis=1) < 0, -1.0, 1.0))])[:, None]
    off = lambda now, was: np.degrees(4 * np.arcsin(np.clip(np.linalg.norm(now - was, axis=1) / 2, 0, 1))) if turns else np.linalg.norm(now - was, axis=1)
    if off(keys, np.broadcast_to(keys[0], keys.shape)).max() <= most:
        return np.array([0]), keys
    kept, todo = {0, len(keys) - 1}, [(0, len(keys) - 1)]
    while todo:
        a, z = todo.pop()
        if z - a < 2:
            continue
        share = ((times[a + 1:z] - times[a]) / (times[z] - times[a]))[:, None]
        way = keys[a] + share * (keys[z] - keys[a])
        way = moves.unit(way) if turns else way
        far = off(way, keys[a + 1:z])
        worst = int(far.argmax())
        if far[worst] > most:
            kept.add(a + 1 + worst)
            todo += [(a, a + 1 + worst), (a + 1 + worst, z)]
    return np.array(sorted(kept)), keys


def wired(body, name, clip, speed=0.0, thin=True):
    """The movement as the web game reads one (`toon_moves.wire`), with only the keys it needs."""
    out = moves.wire(body, name, {**clip, "times": np.round(clip["times"], 4).tolist()})
    times = np.asarray(clip["times"], float)
    for track in out["clip"]["tracks"]:
        turns = track["type"] == "quaternion"
        keys = np.reshape(track["values"], (len(times), -1))
        rows, keys = thinned(times, keys, DEGREES if turns else METRES) if thin else (np.arange(len(times)), keys)
        track["times"], track["values"] = np.round(times[rows], 4).tolist(), np.round(keys[rows], 5).ravel().tolist()
    out["groundSpeed"] = speed
    return out


def packed(body, clips):
    """All movements in one GLB with the bones and no body: turns in 16 bits (a hundredth of a degree), and only the keys that are needed. three.js and Godot read it as it is."""
    data, views, accessors, known = bytearray(), [], [], {}

    def add(values, kind, code, **more):
        raw = values.tobytes()
        if (kind, code, raw) not in known:
            data.extend(b"\0" * (-len(data) % 4))
            views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
            data.extend(raw)
            accessors.append({"bufferView": len(views) - 1, "componentType": code, "count": len(values), "type": kind, **more})
            known[kind, code, raw] = len(accessors) - 1
        return known[kind, code, raw]

    def when(times):
        times = np.asarray(times, "<f4")
        return add(times, "SCALAR", 5126, min=[float(times[0])], max=[float(times[-1])])

    nodes = [{"name": name, "translation": np.round(place, 6).tolist(), "rotation": np.round(Rotation.from_matrix(turn).as_quat(), 6).tolist()} for name, place, turn in zip(body.names, body.local, body.turn)]
    for number, above in enumerate(body.parent):
        if above >= 0:
            nodes[above].setdefault("children", []).append(number)
    animations = []
    for name, clip in clips.items():
        times, channels, samplers = np.asarray(clip["times"], float), [], []
        for bone, path, keys in [("Hips", "translation", clip["hips"])] + [(bone, "rotation", keys) for bone, keys in clip["turns"].items() if bone in body.of]:
            rows, keys = thinned(times, keys, METRES if path == "translation" else DEGREES)
            # The length of a movement is that of its longest track: the hips always have their last key.
            rows = np.array([0, len(times) - 1]) if path == "translation" and len(rows) == 1 else rows
            if path == "translation":
                output = add(np.asarray(keys[rows], "<f4"), "VEC3", 5126)
            else:
                output = add(np.round(np.clip(keys[rows], -1, 1) * 32767).astype("<i2"), "VEC4", 5122, normalized=True)
            channels.append({"sampler": len(samplers), "target": {"node": body.of[bone], "path": path}})
            samplers.append({"input": when(times[rows]), "output": output, "interpolation": "LINEAR"})
        animations.append({"name": name, "channels": channels, "samplers": samplers})
    data.extend(b"\0" * (-len(data) % 4))
    doc = {"asset": {"version": "2.0", "generator": "tools/toon_motion.py"}, "scene": 0, "scenes": [{"nodes": [body.parent.index(-1)]}], "nodes": nodes, "animations": animations,
           "buffers": [{"byteLength": len(data)}], "bufferViews": views, "accessors": accessors}
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(data), 0x004E4942) + bytes(data)


def put(path, data):
    """Writes a file whole or not at all: another part may be reading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    beside.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(beside, path)


@functools.lru_cache(maxsize=None)
def names_in(text):
    """The modules that a file names in its imports, those inside of functions too."""
    out = set()
    for node in ast.walk(ast.parse(text)):
        out |= {one.name.partition(".")[0] for one in node.names} if isinstance(node, ast.Import) else {node.module.partition(".")[0]} if isinstance(node, ast.ImportFrom) and node.module and not node.level else set()
    return out


def made_of(folder=None):
    """The files of tools/ that have a hand in a movement: this one, those of the steps, and all that these import."""
    folder = Path(folder or Path(__file__).resolve().parent)
    todo, found = {"toon_motion"} | {place.partition(".")[0] for place in {step(places)[0] for _, places in STEPS} - {None}}, {}
    while todo:
        name = todo.pop()
        path = folder / f"{name}.py"
        if name not in found and path.exists():
            found[name] = path
            todo |= names_in(path.read_bytes())
    return [found[name] for name in sorted(found)]


def stamp(body_file, clip, folder=None):
    """Tells one state of a movement, its body and the steps from another: what was worked out before is good as long as it is the same."""
    total = zlib.crc32(body_file)
    for path in made_of(folder):
        total = zlib.crc32(path.read_bytes(), total)
    return zlib.crc32(json.dumps(clip, sort_keys=True).encode(), total)


def person(glb, clips, out, names=(), part=(0, 1), glb_too=False, again=False, say=print):
    """Finishes the movements of a person and writes the files. Gives the list back when all the movements asked for are there (the others may still be with another part), else None."""
    glb, out = Path(glb), Path(out)
    source = json.loads(Path(clips).read_text(encoding="utf-8"))["clips"] if not isinstance(clips, dict) else clips
    names = list(names) or list(source)
    unknown = [name for name in names if name not in source]
    if unknown:
        raise SystemExit(f"no such movement in {clips}: {', '.join(unknown)}")
    file, worn, stamps = glb.read_bytes(), None, {name: stamp(glb.read_bytes(), source[name]) for name in names}
    done = lambda name: (lambda path: json.loads(path.read_text(encoding="utf-8")) if path.exists() else None)(out / "parts" / f"{name}.json")
    # The longest first, so that the parts end about together.
    for name in sorted(names, key=lambda one: -source[one]["times"][-1])[part[0]::part[1]]:
        there = done(name)
        if there and there["stamp"] == stamps[name] and not again:
            continue
        worn = worn or clear.Worn.read(glb)
        began = time.time()
        clip, about = finished(worn, source[name], name)
        clip = clip if "face" in clip else toon_faces.given(worn.body, clip, name)   # (no mark is given for it, and no step touches it)
        row, pose = described(worn, clip, about)
        put(out / "parts" / f"{name}.json", json.dumps(dict(stamp=stamps[name], clip=clip, row=row, pose=pose, about=plain(about)), separators=(",", ":")))
        say(f"{glb.stem} {name:22s} {row['was']:4.1f} -> {row['quality']:4.1f}  {time.time() - began:5.0f} s  {', '.join(row['failed'])}")
    parts = {name: done(name) for name in names}
    if any(one is None or one["stamp"] != stamps[name] for name, one in parts.items()):
        return None
    return gathered(moves.Body.read(glb) if worn is None else worn.body, glb.stem, out, parts, glb_too)


def gathered(body, who, out, parts, glb_too=False):
    """Writes what the game loads out of what was worked out, and gives the list."""
    rows = {name: one["row"] for name, one in parts.items()}
    after = follows(rows, {name: one["pose"] for name, one in parts.items()})
    for name, one in parts.items():
        text = json.dumps(wired(body, name, one["clip"], rows[name].get("speed", 0.0)), separators=(",", ":"))
        put(out / "clips" / f"{name}.clip.json", text)
        rows[name] = {**{key: value for key, value in rows[name].items() if key not in ("quality", "was", "marks", "failed")}, "next": after[name][0], "next_blended": after[name][1],
                      **{key: rows[name][key] for key in ("quality", "was", "marks", "failed")}, "file": f"clips/{name}.clip.json", "bytes": len(text)}
    if glb_too:
        put(out / "clips.glb", packed(body, {name: one["clip"] for name, one in parts.items()}))
    left_out = sorted({name for one in parts.values() for name in one["about"]["missing"]})
    told = dict(person=who, made_by="tools/toon_motion.py", good=GOOD, steps_left_out=left_out, mean=round(float(np.mean([row["quality"] for row in rows.values()])), 2),
                good_ones=sum(row["quality"] >= GOOD - 0.05 for row in rows.values()), clips=rows)
    put(out / "motion.json", json.dumps(told, ensure_ascii=False, indent=1) + "\n")
    return told


def main(argv):
    argv, part, names = list(argv), (0, 1), []
    glb_too, again = ("--glb" in argv), ("--again" in argv)
    argv = [word for word in argv if word not in ("--glb", "--again")]
    if "--part" in argv:
        at = argv.index("--part")
        part = tuple(map(int, argv[at + 1].split("/")))
        del argv[at:at + 2]
    if "--clips" in argv:
        at = argv.index("--clips")
        names = argv[at + 1:]
        del argv[at:]
    if len(argv) != 3 or not 0 <= part[0] < part[1]:
        raise SystemExit("wanted: BODY.glb CLIPS.json OUT [--part K/N] [--glb] [--again] [--clips NAME ...] (parts count from 0)")
    if missing():
        print("left out, no file for it yet:", ", ".join(missing()))
    told = person(*argv, names=names, part=part, glb_too=glb_too, again=again, say=lambda line: print(line, flush=True))
    if told:
        print(f"{told['person']}: {len(told['clips'])} movements, mean {told['mean']}, {told['good_ones']} of them at {GOOD:.0f} or more")
    else:
        print("this part is done; the last one to end writes motion.json")


if __name__ == "__main__":
    main(sys.argv[1:])
