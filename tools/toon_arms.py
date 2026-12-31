"""Arms that stay out of the body in every clip (numpy and scipy).

      python tools/toon_arms.py <finished.glb> [<result.glb>]
      python tools/toon_arms.py <with clips.glb> --settings <arms.json> female|male

The clips were made on a slim figure. On a broad one a forearm that hangs goes into the T-shirt, and a hand that lies on the thigh into the thigh. For each clip and each side the smallest
turn of the whole arm at the shoulder is looked for, out to the side and to the front, that leaves the arm outside: one and the same for the whole clip, so that nothing in it jerks. Where no
one turn does it in a gesture (the hands meet for a moment and hang for the rest of it) the turn goes slowly from one to another in time (`over_time`).
A hand must stay out of the face too: our heads are larger than the one the clips were made on, and with a telephone or a glass the fingers went into the cheek.
The clips of the file get it, and beside the file `<result>.arms.json` tells it, with what the game wants for walking and standing (`locomotion`, radians: its `armAbductionRad`).

The game lays the clips of its own packs on a body while it runs. For that it asks for each body for one turn that serves all walking, standing and sitting, and for one a gesture, both
arms alike: `--settings` writes those in the words of its cast (`armAbductionRad`, `gestureAbduction` with `byClip`), from a file whose clips are laid with no turn at all (`settings`).

License information: data/licenses/makehuman_license.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import toon_game  # noqa: E402
import toon_glb  # noqa: E402
import toon_held  # noqa: E402

# The turns that are tried (degrees): out to the side, and to the front. Far to the front only what no turn to the side brings out: a hand on the chest or the belly of somebody stout.
OUT, AHEAD = np.arange(0, 27, 2.0), np.array((0.0, 4.0, 8.0, 12.0, 18.0, 24.0, 30.0, 36.0))
# So deep an arm may lie on what it touches (metres), and in who stands: no hand may be seen going into cloth.
TOUCHES = STANDS = 0.003
# What a degree costs against a millimetre too deep.
A_DEGREE = 0.8
MOMENTS = 13
# Where the turn changes in time: so many moments a second are looked at, and this is what a degree more or less from one to the next costs (times the degrees once more), against a millimetre too deep.
# A turn that is there only while it is needed may be larger: a degree of it costs less.
A_SECOND, A_CHANGE, A_DEGREE_THERE = 4, 0.05, 0.4
WALKS = ("idle", "walk", "maleWalk")
# The clips for which the game has one turn a body and not one a clip.
TOGETHER = re.compile(r"[wW]alk|^turn|Turn180|jogging|running|^stairs|^idle(Breathing|Female|WeightShift)?$|^sit(ting)?(Idle|Chair|Look|Impatient|Bench)")
# Of these the hands of who sits are laid on the thighs by the game itself afterwards: they touch there, and say nothing about the turn.
SITS = re.compile(r"^sit")
# What only the other sex does in the game says nothing about this body.
NOT_OF = {"male": re.compile(r"^(walk|startWalk|stopWalk|walkF.*|turn180|idleFemale)$"), "female": re.compile(r"^(male.*|walkStrut|idleBreathing)$")}
# Hands that come so near to each other in a clip (metres from wrist to wrist) are meant to meet: there the arms go out by no more than so many degrees, or the clap is one in the air.
# And a hand that goes to the head (a telephone, a cup, a yawn) leaves the ear for the mouth when its arm goes out by more than the third.
MEET, MEETING = 0.17, 4.0
# (Of who runs they only pass each other.)
PASS = re.compile(r"^(jogging|running)$")
HEAD_NEAR, AT_HEAD = 0.30, 14.0
# Nor may such a hand go farther to the front than this.
AT_HEAD_AHEAD = 12.0
# An arm that hangs may lie in the side of the trunk (`toon_free.GIVES`) till the ruler finds it deeper there than this (millimetres: its mark 9 is at 8): where it does, less is allowed there and
# so many seconds about it, at the most so many times. `HANDS`: so deep (millimetres, by `toon_free`) a hand may be left in anything. And from `EXACT` (metres) on the exact way is worth its many minutes:
# what is less and still seen by the ruler comes to `toon_windows` as a step of its own.
CLEAN, AGAIN, ABOUT, HANDS, EXACT = 5.5, 4, 0.6, 9.0, 0.014
# How an arm hangs that does nothing (`hung`): so far ahead and aside from the shoulder to the hand, and the elbow bent so much (degrees); one whose hand goes to and fro by less than the first of `SWINGS` only hangs, by more than
# the second it swings. It comes there and goes from there within `SOON` seconds.
# `DOWN`: how steep both its bones are (`toon_free.hanging`).
HANGS, SWINGS, SOON, DOWN = np.array((3.0, 7.0, 12.0)), (10.0, 20.0), 0.3, (0.50, 0.62)
TRUNK, ARM = ("Hips", "Spine", "UpLeg", "Leg"), ("ForeArm", "Hand")
# In the axes of Blender (the face to -y): what turns the left arm out, and what brings either to the front.
SIDE, FRONT = np.array((0.0, -1.0, 0.0)), np.array((-1.0, 0.0, 0.0))


def turn(axis, degrees):
    """The matrix that turns round an axis."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s], [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def swing(side, out, ahead):
    """The turn of an arm at the shoulder, as the body rests; `side` 1 for the left one, -1 for the right."""
    # (In the order of the game: first out, then ahead.)
    return turn(FRONT, ahead) @ turn(SIDE, side * out)


def shares(figure, words, side=""):
    """How much of each point hangs on the bones whose names have one of the words (and that side)."""
    whole = figure.whole
    mine = np.array([name.startswith(side) and any(word in name for word in words) and not ("Leg" not in words and "Leg" in name) for name in figure.bones.names])
    return (mine[whole.bones] * whole.weights).sum(axis=1)


def faces_out(figure, some):
    """Which of the points `some` of trunk and legs look away from the bones inside: the lining of a garment does not. (A hand beside a hem that stands off lay "behind" the lining: 10 cm deep in nothing.)"""
    whole, places = figure.whole, figure.bones.places
    names = [figure.bones.names[number] for number in whole.bones[some, whole.weights[some].argmax(axis=1)]]
    ends = {}
    for name in set(names):
        below = {"LeftUpLeg": "LeftLeg", "LeftLeg": "LeftFoot", "RightUpLeg": "RightLeg", "RightLeg": "RightFoot"}.get(name)
        ends[name] = (places[name], places[below]) if below in places else (places["Hips"], places["Neck"] if "Neck" in places else places["Hips"] + (0, 0, 0.5))
    first, last = (np.array([ends[name][end] for name in names], float).reshape(-1, 3) for end in (0, 1))
    along = last - first
    share = np.clip(((whole.points[some] - first) * along).sum(axis=1) / np.maximum((along ** 2).sum(axis=1), 1e-9), 0, 1)
    away = whole.points[some] - first - share[:, None] * along
    return (away * whole.normals[some]).sum(axis=1) > -0.2 * np.linalg.norm(away, axis=1)


def depths(figure, clip, some=700):
    """{side: how deep (metres) the arm lies in the body, or the hand in the face, at the worst of some moments of the clip, for each of OUT and AHEAD}."""
    return {side: deep.max(axis=0) for side, deep in depths_at(figure, clip, np.linspace(0, 1, MOMENTS), some).items()}


def depths_at(figure, clip, moments, some=700):
    """The same for each of the `moments` (shares of the clip): {side: moments x OUT x AHEAD}."""
    from scipy.spatial import cKDTree

    whole, names = figure.whole, list(figure.bones.names)
    trunk = np.flatnonzero(shares(figure, TRUNK) > 0.6)
    trunk = trunk[faces_out(figure, trunk)]
    upper = {side: shares(figure, ("Arm",), side) for side in ("Left", "Right")}
    skin = np.concatenate([np.full(where.stop - where.start, piece.part == "skin") for piece, where, _ in whole.spans])
    face, arms, hands = np.flatnonzero(skin & (shares(figure, ("Head",)) > 0.6)), {}, {}
    for side in ("Left", "Right"):
        there = np.flatnonzero(shares(figure, ARM, side) > 0.5)
        lower = figure.bones.places[f"{side}ForeArm"], figure.bones.places[f"{side}Arm"]
        # The lower half of the upper arm too: higher up it is one with the shoulder.
        along = (whole.points - lower[0]) @ (lower[1] - lower[0]) / ((lower[1] - lower[0]) @ (lower[1] - lower[0]))
        arms[side] = np.concatenate([there, np.flatnonzero((upper[side] > 0.9) & (along < 0.5))])
        arms[side] = np.unique(arms[side])[::max(len(np.unique(arms[side])) // some, 1)]
        hand = np.flatnonzero(shares(figure, ("Hand",), side) > 0.5)
        hands[side] = hand[::max(len(hand) // some, 1)]
    length = figure.clip(clip).length
    worst = {side: np.zeros((len(moments), len(OUT), len(AHEAD))) for side in arms}
    for moment, share in enumerate(moments):
        bones = figure.pose(clip, share * length)
        points = figure.posed(bones)
        walls = []
        for wall, parts in ((trunk, arms), (face, hands)):
            if len(wall):
                strongest = whole.bones[wall, whole.weights[wall].argmax(axis=1)]
                ways = np.einsum("vab,vb->va", bones[strongest][:, :3, :3], whole.normals[wall])
                walls.append((points[wall], ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9), cKDTree(points[wall]), parts))
        for side in arms:
            above = bones[names.index(f"{side}Shoulder" if f"{side}Shoulder" in names else "Spine2")][:3, :3].astype(float)
            above /= np.cbrt(np.linalg.det(above))
            arm = names.index(f"{side}Arm")
            shoulder = bones[arm][:3, :3] @ figure.bones.places[f"{side}Arm"] + bones[arm][:3, 3]
            turns = np.array([[above @ swing(1 if side == "Left" else -1, out, ahead) @ above.T for ahead in AHEAD] for out in OUT])
            for wall, ways, tree, parts in walls:
                if not len(parts[side]):
                    continue
                tried = np.einsum("oaxy,vy->oavx", turns, points[parts[side]] - shoulder) + shoulder
                far, near = tree.query(tried.reshape(-1, 3), distance_upper_bound=0.12)
                found = np.isfinite(far)
                deep = np.zeros(len(far))
                gap = wall[near[found]] - tried.reshape(-1, 3)[found]
                along = (gap * ways[near[found]]).sum(axis=1)
                deep[found] = np.where(along > 0.5 * far[found], along, 0.0)
                worst[side][moment] = np.maximum(worst[side][moment], np.percentile(deep.reshape(len(OUT), len(AHEAD), -1), 98, axis=2))
    return worst


def most_out(figure, clip):
    """How far (degrees) the arms may go out in the clip before it says something else: hardly where the hands come together, a little where one is at the head."""
    return float(most_at(figure, clip, np.linspace(0, 1, 25)).min())


def most_at(figure, clip, moments):
    """The same for each of the `moments` (shares of the clip)."""
    names, places, out = list(figure.bones.names), figure.bones.places, []
    left, right, head = (names.index(name) for name in ("LeftHand", "RightHand", "Head"))
    for share in moments:
        bones = figure.pose(clip, share * figure.clip(clip).length)
        one, two, skull = (bones[bone][:3, :3] @ places[names[bone]] + bones[bone][:3, 3] for bone in (left, right, head))
        near = min(float(np.linalg.norm(hand - skull)) for hand in (one, two))
        out.append(MEETING if np.linalg.norm(one - two) < MEET and not PASS.search(clip) else AT_HEAD if near < HEAD_NEAR else 90.0)
    return np.array(out)


def priced(worst, most=90.0, degree=A_DEGREE):
    """What each turn costs that goes no farther out than `most` degrees; the others are barred."""
    barred = (OUT[:, None] > most) | (most == AT_HEAD) & (AHEAD > AT_HEAD_AHEAD)
    return np.where(barred, np.inf, costs(worst, degree))


def chosen(worst, most=90.0):
    """The turn that costs least and goes no farther out than `most` degrees: (out, ahead, how deep it was, how deep it is)."""
    cost = priced(worst, most)
    out, ahead = np.unravel_index(cost.argmin(), cost.shape)
    return float(OUT[out]), float(AHEAD[ahead]), float(worst[0, 0]), float(worst[out, ahead])


def cheapest(cost, loop=False, pinned=None):
    """The way through the turns (moments x (out, ahead), degrees) that costs least with what the changes cost; at the moments of `pinned` ({moment: number of the turn}) it is where that says.
    Of a `loop` the end is the beginning."""
    many, turns = len(cost), np.stack(np.meshgrid(OUT, AHEAD, indexing="ij"), axis=-1).reshape(-1, 2)
    cost = cost.reshape(many, -1).copy()
    for moment, number in (pinned or {}).items():
        cost[moment] = np.where(np.arange(len(turns)) == number, 0.0, np.inf)
    change = A_CHANGE * ((turns[:, None] - turns[None]) ** 2).sum(axis=-1)
    # (Three times round, and the middle one is taken: there the end knows of the beginning.)
    round_ = np.concatenate([cost[:-1]] * 3 + [cost[-1:]]) if loop else cost
    best, back = round_[0], []
    for one in round_[1:]:
        whole = best[:, None] + change
        back.append(whole.argmin(axis=0))
        best = whole.min(axis=0) + one
    way = [int(best.argmin())]
    for one in reversed(back):
        way.append(int(one[way[-1]]))
    way = np.array(way[::-1])
    if loop:
        way = way[many - 1:2 * many - 1]
        way[-1] = way[0]
    return way, turns[way]


def over_time(figure, clip):
    """{side: (moments in seconds, out, ahead, how deep it was, how deep it is)}: the turns of both arms where they change in time. While the hands meet both arms turn alike."""
    length = figure.clip(clip).length
    moments = np.linspace(0, 1, max(int(np.ceil(length * A_SECOND)) + 1, 5))
    deep, most = depths_at(figure, clip, moments, 250), most_at(figure, clip, moments)
    first, last = (figure.pose(clip, share * length)[:, :3, :3] for share in (0, 1))
    loop = bool(np.abs(first - last).max() < 0.05)
    # Shortly before and after a moment the hands are still near each other.
    meets = most == MEETING
    if loop:
        meets[0] = meets[-1] = meets[0] or meets[-1]
    price = lambda table: np.stack([priced(one, limit, A_DEGREE_THERE) for one, limit in zip(table, np.where(meets, MEETING, most))])
    both, _ = cheapest(price(np.maximum(*deep.values())), loop)
    out = {}
    for side, table in deep.items():
        way, turns = cheapest(price(table), loop, {moment: both[moment] for moment in np.flatnonzero(meets)})
        now = table.reshape(len(moments), -1)[np.arange(len(moments)), way]
        out[side] = moments * length, turns[:, 0], turns[:, 1], float(table[:, 0, 0].max()), float(now.max())
    return out


def eased(times, values, wanted, soft=0.10):
    """Numbers told at some `times`, at others: with no corners, `soft` seconds wide."""
    fine = np.arange(-0.5, times[-1] + 0.5, 0.02)
    whole = np.interp(np.clip(fine, times[0], times[-1]), times, values)
    kernel = np.exp(-0.5 * (np.arange(-15, 16) * 0.02 / soft) ** 2)
    return np.interp(wanted, fine, np.convolve(np.pad(whole, 15, mode="edge"), kernel / kernel.sum(), mode="valid"))


def turned_over(doc, binary, clip, bone, above, by, length):
    """`turned` with a turn that changes: `by` gives the turn (3 x 3, as the body rests) at a time in seconds. A bone that lay still gets keys of its own."""
    entry = next(item for item in doc["animations"] if item["name"] == clip)
    for channel in entry["channels"]:
        if channel["target"]["path"] != "rotation" or doc["nodes"][channel["target"]["node"]]["name"].split(":")[-1] != bone:
            continue
        sampler = entry["samplers"][channel["sampler"]]
        times, keys = (toon_glb.accessor(doc, binary, sampler[word]).astype(float) for word in ("input", "output"))
        times = times.ravel()
        wanted = np.linspace(0, length, max(int(round(length * 30)) + 1, 2)) if len(times) < length * 15 else times
        keys = keys * np.concatenate([[1.0], np.cumprod(np.where((keys[1:] * keys[:-1]).sum(axis=1) < 0, -1.0, 1.0))])[:, None]
        keys = np.stack([np.interp(wanted, times, keys[:, number]) for number in range(4)], axis=1)
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        x, y, z, w = np.array([quaternion(above.T @ by(at) @ above) for at in wanted]).T
        keys = times_before((x, y, z, w), keys)
        for word, values, kind in (("input", wanted, "SCALAR"), ("output", keys, "VEC4")):
            values = np.ascontiguousarray(values, np.float32)
            binary.extend(b"\0" * (-len(binary) % 4))
            doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": values.nbytes})
            binary.extend(values.tobytes())
            entry_ = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(values), "type": kind}
            if word == "input":
                entry_ |= {"min": [float(values.min())], "max": [float(values.max())]}
            doc["accessors"].append(entry_)
            sampler[word] = len(doc["accessors"]) - 1


def times_before(turn_, keys):
    """The turns `keys` (n x 4: x, y, z, w) with another one before them."""
    x, y, z, w = turn_
    a, b, c, d = keys.T
    return np.stack([w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d, w * d - x * a - y * b - z * c], axis=1)


def turned(doc, binary, clip, bone, above, by):
    """The turns of a bone in a clip with one more turn before them: `by` (3 x 3) as the body rests, `above` how the parent of the bone lies there."""
    one = quaternion(above.T @ by @ above)
    entry = next(item for item in doc["animations"] if item["name"] == clip)
    for channel in entry["channels"]:
        if channel["target"]["path"] != "rotation" or doc["nodes"][channel["target"]["node"]]["name"].split(":")[-1] != bone:
            continue
        sampler = entry["samplers"][channel["sampler"]]
        keys = toon_glb.accessor(doc, binary, sampler["output"]).astype(float)
        keys = times_before(one, keys).astype(np.float32)
        # (Two clips may share one row of numbers: this one gets its own.)
        doc["accessors"].append(dict(doc["accessors"][sampler["output"]]))
        sampler["output"] = len(doc["accessors"]) - 1
        toon_game.put(doc, binary, sampler["output"], keys)


def quaternion(matrix):
    """A turn as x, y, z, w."""
    w = 0.5 * np.sqrt(max(1 + np.trace(matrix), 1e-12))
    return np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1], 4 * w * w]) / (4 * w)


def fitted(path, result):
    """Writes the file with the clips as this body can do them, and what was turned beside it; gives that back."""
    from core.toon.figure import TO_BLENDER, Figure

    figure = Figure.read(path, images=False)
    doc, binary = toon_glb.read(path)
    binary, told, lying = bytearray(binary), {}, figure.bones.lying[:, :3, :3]
    for clip in figure.clips:
        rows, most, deep = {}, most_out(figure, clip), depths(figure, clip)
        # Hands that meet go the same way, or they would clap past each other: one turn for both, by the deeper of the two.
        both = chosen(np.maximum(*deep.values()), most)[:2] if most == MEETING else None
        one = {side: chosen(worst, most) for side, worst in deep.items()}
        if both:
            at = np.flatnonzero(OUT == both[0])[0], np.flatnonzero(AHEAD == both[1])[0]
            one = {side: (*both, float(worst[0, 0]), float(worst[at])) for side, worst in deep.items()}
        ways = {}
        # (Of walking and standing clips one goes over into another, and an arm that opens in one of them alone would swing.)
        if max(row[3] for row in one.values()) > TOUCHES and not TOGETHER.search(clip) and figure.clip(clip).length > 0.5:
            ways = over_time(figure, clip)
            if max(way[4] for way in ways.values()) >= max(row[3] for row in one.values()):
                ways = {}
        for side in deep:
            arm = figure.bones.names.index(f"{side}Arm")
            above = lying[figure.bones.parent[arm]]
            above, back = above / np.linalg.norm(above, axis=0), TO_BLENDER[:3, :3]
            as_is = lambda out, ahead, side=side: back.T @ swing(1 if side == "Left" else -1, out, ahead) @ back
            if ways:
                times, outs, aheads, was, now = ways[side]
                rows[side.lower()] = dict(out=float(outs.max()), ahead=float(aheads.max()), was_mm=round(1000 * was, 1), now_mm=round(1000 * now, 1), changes=True)
                turned_over(doc, binary, clip, f"{side}Arm", above, lambda at: as_is(eased(times, outs, at), eased(times, aheads, at)), figure.clip(clip).length)
                continue
            out, ahead, was, now = one[side]
            rows[side.lower()] = dict(out=out, ahead=ahead, was_mm=round(1000 * was, 1), now_mm=round(1000 * now, 1))
            if out or ahead:
                turned(doc, binary, clip, f"{side}Arm", above, as_is(out, ahead))
        told[clip] = rows
    walks = [row["out"] for clip in WALKS if clip in told for row in told[clip].values()]
    about = dict(locomotion=round(float(np.radians(max(walks, default=0.0))), 3), clips=told)
    toon_glb.write(result, doc, binary)
    Path(result).with_suffix(".arms.json").write_text(json.dumps(about, indent=1), encoding="utf-8")
    return about


def costs(worst, degree=A_DEGREE):
    """What each turn costs (`chosen`), as a table."""
    return 1000 * np.maximum(worst - TOUCHES, 0) + degree * np.hypot(*np.meshgrid(OUT, AHEAD, indexing="ij"))


def tables(figure, clips=None):
    """{clip: (how deep the deeper of both arms lies with each turn, how far out they may go in it)}."""
    return {clip: (np.maximum(*depths(figure, clip).values()), most_out(figure, clip)) for clip in clips or figure.clips}


def settings(told, sex):
    """The turns of a body in the words of the game's cast, out of `tables`: one for all that walks and stands, one for a gesture nobody measured, and one each for those that want another."""
    walks = [table for clip, (table, _) in told.items() if TOGETHER.search(clip) and not SITS.search(clip) and not NOT_OF[sex].search(clip)]
    gestures = {clip: one for clip, one in told.items() if not TOGETHER.search(clip)}
    one = lambda rows, places: np.unravel_index(sum(rows).argmin(), places)
    if walks:
        # By all of them together: by the worst alone, one who runs or reads a telephone would make a stout man stand like a penguin. What stays in something is led out by `toon_windows`.
        # (One that no angle frees has no say while others can be freed.)
        free = [table for table in walks if table[:, 0].min() <= STANDS]
        left = np.mean([1000 * np.maximum(table[:, 0] - STANDS, 0) for table in free or walks], axis=0)
        walking = float(OUT[(left + A_DEGREE * OUT).argmin()])
    else:
        walking = 0.0
    said = lambda out, ahead: dict(armRad=round(float(np.radians(out)), 3), forearmRad=0, forwardRad=round(float(np.radians(ahead)), 3))
    out, ahead = one([costs(table) for table, _ in gestures.values()], (len(OUT), len(AHEAD))) if gestures else (0, 0)
    usual, own = said(OUT[out], AHEAD[ahead]), {}
    for clip, (table, most) in sorted(gestures.items()):
        mine = said(*chosen(table, most)[:2])
        if mine != usual:
            own[clip] = mine
    return dict(armAbductionRad=round(float(np.radians(walking)), 3), shoulderRelax=0, gestureAbduction=dict(**usual, byClip=own))


def lying(measure, clip):
    """How deep (millimetres, as the ruler sees it) each arm is in the trunk at every picture of a movement: {side: n}."""
    import toon_ruler

    motion = toon_ruler.Motion(measure.body, clip)
    # (Often enough: a hand that is raised beside the hem of a shirt has a finger in it for one picture.)
    pictures = np.unique(np.linspace(0, motion.many - 1, int(np.clip(motion.length * 30, 20, 120))).astype(int))
    out = {side: [] for side in toon_ruler.SIDES}
    for picture in pictures:
        points, ways = measure.posed(motion, picture)
        for side, rows in out.items():
            rows.append(toon_ruler.deep(points, ways, measure.sets["trunk"], measure.sets["arm" + side]))
    return {side: np.interp(np.linspace(0, motion.many - 1, len(clip["times"])), pictures, rows) for side, rows in out.items()}


def hung(worn, clip):
    """An arm that only hangs hangs at the side: how it hung on the body the movement was made for is taken out of it, and all it does stays.

    Somebody with a trunk that stands out more or less, or who leaned, has the hands before the thighs or away from them for as long as nothing happens; laid on another body that is no longer the trunk's doing but looks like
    somebody who waits to be grabbed. So it is looked how the arm hangs on the mean of the time it does (`HANGS`: from the shoulder to the hand ahead and aside, and the bend of the elbow), and what is more than that is taken off,
    evenly, as long as it hangs. An arm that swings, as of who walks, is left alone. The way round hips and belly is not looked at here: that is for `toon_free`.
    """
    import toon_clear
    import toon_free

    body, times = worn.body, np.asarray(clip["times"], float)
    if len(times) < 4 or times[-1] - times[0] < 0.1:
        return clip, {}
    _, own, hips = toon_clear.laid_out(body, clip, (len(times) - 1) / times[-1])
    places, world = toon_clear.walk(body, own, hips)
    since = np.einsum("tbij,bkj->tbik", world, body.world)
    # (Hanging is a matter of the ground; ahead and aside are the chest's.)
    front = since[:, body.of["Spine2"], :, 2] * (1, 0, 1)
    front /= np.linalg.norm(front, axis=1, keepdims=True)
    left = np.cross((0.0, 1.0, 0.0), front)
    loop = bool(np.linalg.norm((places[0] - places[0, 0]) - (places[-1] - places[-1, 0]), axis=1).max() < 0.02)
    turns, told = dict(clip["turns"]), {}
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        shoulder, elbow, hand = (places[:, body.of[side + word]] for word in ("Arm", "ForeArm", "Hand"))
        hangs = toon_free.even(toon_free.hanging(places, since, body.of, side, times, loop, DOWN), times, SOON, loop)
        # (Beside a chair arms hang otherwise, and most hands lie on something.)
        hangs = hangs * (1 - toon_free.even(toon_free.level(places, body.of).any(axis=1).astype(float), times, SOON, loop))
        wholly = hangs > 0.9
        if wholly.sum() < 4:
            continue
        way = hand - shoulder
        upper, fore = (way_ / np.linalg.norm(way_, axis=1, keepdims=True) for way_ in (elbow - shoulder, hand - elbow))
        down = -way[:, 1]
        angles = np.degrees([np.arctan2((way * front).sum(axis=1), down), np.arctan2(sign * (way * left).sum(axis=1), down), np.arccos(np.clip((upper * fore).sum(axis=1), -1, 1))])
        # (Of who bows the arm goes to and fro on the ground, but not on the chest; of who leans back and forth with loose arms the other way about.)
        there = np.einsum("tji,tj->ti", since[:, body.of["Spine2"]], way)
        goes = min(np.ptp(np.percentile(one[wholly], (10, 90))) for one in (angles[0], np.degrees(np.arctan2(there[:, 2], -there[:, 1]))))
        still = 1 - np.clip((goes - SWINGS[0]) / (SWINGS[1] - SWINGS[0]), 0, 1)
        ahead, out, bent = np.radians(still * np.maximum(np.median(angles[:, wholly], axis=1) - HANGS, 0))
        if max(ahead, out, bent) < np.radians(0.5):
            continue
        told[side.lower()] = dict(ahead=round(float(np.degrees(ahead)), 1), out=round(float(np.degrees(out)), 1), elbow=round(float(np.degrees(bent)), 1))
        hinge = np.cross(upper, fore)
        hinge /= np.maximum(np.linalg.norm(hinge, axis=1, keepdims=True), 1e-9)
        about = lambda axis, much: Rotation.from_rotvec(axis * (much * hangs)[:, None]).as_matrix()
        # A straighter elbow brings the hand back or forward by itself: half of it is the upper arm's.
        whole = about(left, ahead) @ about(front, -sign * out)
        spread = {side + "Arm": whole @ about(hinge, bent / 2), side + "ForeArm": whole @ about(hinge, -bent / 2)}
        above = world[:, body.of[side + "Shoulder"]]
        for bone in (side + "Arm", side + "ForeArm", side + "Hand"):
            now = spread.get(bone, whole) @ world[:, body.of[bone]]
            keys = Rotation.from_matrix(np.swapaxes(above, 1, 2) @ now).as_quat()
            keys *= np.cumprod(np.concatenate([[1.0], np.where((keys[1:] * keys[:-1]).sum(axis=1) < 0, -1.0, 1.0)]))[:, None]
            turns[bone], above = np.round(keys, 6).tolist(), now
    return ({**clip, "turns": turns}, told) if told else (clip, told)


def repaired(worn, clip, name=""):
    """The step of `toon_motion`: both arms out of clothes, body and each other over the whole movement (`toon_free`), and what is still in something afterwards exactly (`toon_windows`)."""
    import toon_free
    import toon_ruler
    import toon_windows

    if len(worn.points) == len(worn.body.points):  # (the ruler knows only clothes that are points of the body)
        measure = worn.__dict__.setdefault("_ruler", None) or toon_ruler.Ruler(worn)
        worn._ruler = measure
    else:
        measure = None
    clip, rests = hung(worn, clip)
    clip, laps = toon_held.on_thighs(worn, clip)
    gives, best, begin = None, None, None
    for last in np.arange(1 + AGAIN) == AGAIN:
        if last:  # (nothing helped: then the body gives way nowhere, and the arm is looked for anew)
            gives, begin = {side: np.zeros(len(clip["times"])) for side in ("Left", "Right")}, None
        new, told = toon_free.freed(worn, clip, told_all=True, gives=gives, begin=begin)
        if new is clip:
            best = best or (0.0, new, told)
            break
        lies = lying(measure, new) if measure else {"Left": np.zeros(1), "Right": np.zeros(1)}
        deep = max(float(one.max()) for one in lies.values())
        begin = told.get("knots")
        # (And hands that are deeper in something than `toon_windows` lets pass would cost minutes there: another turn here costs seconds.)
        wrong = max(deep - CLEAN, 0) + max(max(told["deep"][1], default=0) - HANDS, 0)
        if best is None or wrong < best[0]:
            best = wrong, new, {key: value for key, value in told.items() if key not in ("each", "worst", "q", "knots")} | {"lies": round(deep, 1)}
        if not wrong:
            break
        times = np.asarray(clip["times"], float)
        less = {side: toon_free.even(np.clip(1 - 0.9 * CLEAN / np.maximum(one, 1e-6), 0, 0.7), times, ABOUT, told.get("loop", False), True) for side, one in lies.items()}
        gives = {side: (1.0 if gives is None else gives[side]) * (1 - less[side]) for side in lies}
    _, new, told = best
    exact, rest = toon_windows.repaired(worn, new, name, EXACT)
    return exact, told | {"windows": rest} | ({"hung": rests} if rests else {}) | ({"on_thighs": laps} if laps else {})


def main(words):
    if len(words) == 4 and words[1] == "--settings" and words[3] in NOT_OF:
        from core.toon.figure import Figure

        figure = Figure.read(words[0], images=False)
        Path(words[2]).write_text(json.dumps(settings(tables(figure), words[3]), indent=1), encoding="utf-8")
        return
    if len(words) not in (1, 2):
        raise SystemExit("wanted: <finished.glb> [<result.glb>], or <with clips.glb> --settings <arms.json> female|male")
    about = fitted(words[0], words[-1])
    for clip, rows in about["clips"].items():
        print(f"  {clip:18s}" + "   ".join(f"{side} {row['out']:4.0f} out {row['ahead']:3.0f} ahead, {row['was_mm']:5.1f} -> {row['now_mm']:4.1f} mm deep" for side, row in rows.items()))
    print(f"{Path(words[-1]).name}: arms {about['locomotion']} radians out for walking and standing")


if __name__ == "__main__":
    main(sys.argv[1:])
