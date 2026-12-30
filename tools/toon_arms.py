"""Arms that stay out of the body in every clip (numpy and scipy).

      python tools/toon_arms.py <finished.glb> [<result.glb>]
      python tools/toon_arms.py <with clips.glb> --settings <arms.json> female|male

The clips were made on a slim figure. On a broad one a forearm that hangs goes into the T-shirt, and a hand that lies on the thigh into the thigh. For each clip and each side the smallest
turn of the whole arm at the shoulder is looked for, out to the side and to the front, that leaves the arm outside: one and the same for the whole clip, so that nothing in it jerks.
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

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import toon_game  # noqa: E402
import toon_glb  # noqa: E402

# The turns that are tried (degrees): out to the side, and to the front.
OUT, AHEAD = np.arange(0, 27, 2.0), np.array((0.0, 4.0, 8.0, 12.0))
# So deep an arm may lie on what it touches (metres), and in who stands: no hand may be seen going into cloth.
TOUCHES = STANDS = 0.003
# What a degree costs against a millimetre too deep.
A_DEGREE = 0.8
MOMENTS = 13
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
HEAD_NEAR, AT_HEAD = 0.30, 14.0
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
    worst = {side: np.zeros((len(OUT), len(AHEAD))) for side in arms}
    for share in np.linspace(0, 1, MOMENTS):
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
                worst[side] = np.maximum(worst[side], np.percentile(deep.reshape(len(OUT), len(AHEAD), -1), 98, axis=2))
    return worst


def most_out(figure, clip):
    """How far (degrees) the arms may go out in the clip before it says something else: hardly where the hands come together, a little where one is at the head."""
    names, places = list(figure.bones.names), figure.bones.places
    left, right, head = (names.index(name) for name in ("LeftHand", "RightHand", "Head"))
    apart = to_head = 9.0
    for share in np.linspace(0, 1, 25):
        bones = figure.pose(clip, share * figure.clip(clip).length)
        one, two, skull = (bones[bone][:3, :3] @ places[names[bone]] + bones[bone][:3, 3] for bone in (left, right, head))
        apart = min(apart, float(np.linalg.norm(one - two)))
        to_head = min(to_head, *(float(np.linalg.norm(hand - skull)) for hand in (one, two)))
    return MEETING if apart < MEET else AT_HEAD if to_head < HEAD_NEAR else 90.0


def chosen(worst, most=90.0):
    """The turn that costs least and goes no farther out than `most` degrees: (out, ahead, how deep it was, how deep it is)."""
    far = np.hypot(*np.meshgrid(OUT, AHEAD, indexing="ij"))
    cost = np.where(OUT[:, None] > most, np.inf, 1000 * np.maximum(worst - TOUCHES, 0) + A_DEGREE * far)
    out, ahead = np.unravel_index(cost.argmin(), cost.shape)
    return float(OUT[out]), float(AHEAD[ahead]), float(worst[0, 0]), float(worst[out, ahead])


def turned(doc, binary, clip, bone, above, by):
    """The turns of a bone in a clip with one more turn before them: `by` (3 x 3) as the body rests, `above` how the parent of the bone lies there."""
    x, y, z, w = quaternion(above.T @ by @ above)
    entry = next(item for item in doc["animations"] if item["name"] == clip)
    for channel in entry["channels"]:
        if channel["target"]["path"] != "rotation" or doc["nodes"][channel["target"]["node"]]["name"].split(":")[-1] != bone:
            continue
        sampler = entry["samplers"][channel["sampler"]]
        keys = toon_glb.accessor(doc, binary, sampler["output"]).astype(float)
        a, b, c, d = keys.T
        keys = np.stack([w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a, w * c + x * b - y * a + z * d, w * d - x * a - y * b - z * c], axis=1).astype(np.float32)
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
        rows, most = {}, most_out(figure, clip)
        for side, worst in depths(figure, clip).items():
            out, ahead, was, now = chosen(worst, most)
            rows[side.lower()] = dict(out=out, ahead=ahead, was_mm=round(1000 * was, 1), now_mm=round(1000 * now, 1))
            if out or ahead:
                arm = figure.bones.names.index(f"{side}Arm")
                above = lying[figure.bones.parent[arm]]
                above = above / np.linalg.norm(above, axis=0)
                back = TO_BLENDER[:3, :3]
                turned(doc, binary, clip, f"{side}Arm", above, back.T @ swing(1 if side == "Left" else -1, out, ahead) @ back)
        told[clip] = rows
    walks = [row["out"] for clip in WALKS if clip in told for row in told[clip].values()]
    about = dict(locomotion=round(float(np.radians(max(walks, default=0.0))), 3), clips=told)
    toon_glb.write(result, doc, binary)
    Path(result).with_suffix(".arms.json").write_text(json.dumps(about, indent=1), encoding="utf-8")
    return about


def costs(worst):
    """What each turn costs (`chosen`), as a table."""
    return 1000 * np.maximum(worst - TOUCHES, 0) + A_DEGREE * np.hypot(*np.meshgrid(OUT, AHEAD, indexing="ij"))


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
