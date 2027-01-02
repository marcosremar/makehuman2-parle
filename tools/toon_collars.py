"""The collar bones of a movement: how far a shoulder goes up with the arm that hangs on it (numpy and scipy).

    from toon_collars import repaired
    clip, told = repaired(worn, clip, name)        # a step like those of `toon_motion.STEPS`: after "answer", before "arms"

Of somebody who lifts an arm the arm does nearly all of it up to the height of the shoulder, and the collar bone follows late: some ten degrees by then, and thirty only with the hand straight up. The
recordings of the game lift it by thirty degrees while the upper arm still points down. On somebody broad, whose collar bones are long and whose neck is short, that set the whole shoulder up against the jaw as a
lump, and a sleeve on top of it as a flat shelf. Here it goes up as far as the arm asks for, whatever the recording does, and the arm does the rest: the hand stays where it was.

License information: data/licenses/makehuman_license.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import toon_limits as limits  # noqa: E402
from toon_limits import Pose, brought_back, pressed, swapped  # noqa: E402

SIDES = ("Left", "Right")
# How far ahead (degrees, from how the body is made) a collar bone goes freely, and where that ends, by how much the upper arm points ahead of the chest (-1 straight behind, 1 straight ahead); and the same back. The recordings
# have it where it lay in whoever they were made on: in one of ours 30 degrees back, and the arm of who waved hung behind the chest, its sleeve swallowed by the bust; in another 25 ahead, and he stood with his shoulders rounded.
POINTS, AHEAD, BACK = (-0.6, 0.0, 0.4, 1.0), ((2, 3, 4, 16), (4, 6, 8, 24)), ((9, 4, 4, 2), (15, 8, 7, 4))
# How far up (degrees, from how the body is made) a collar bone goes freely, by how far the upper arm is lifted from hanging down along the chest; and how much more it gets at the most, ever less willingly.
# (About a third of what the arm is lifted over thirty degrees. With six degrees for a level arm the shoulder lay still under a hand that waved, and the sleeve met the trunk in a square corner.)
LIFTED, FREE, MORE = (0, 40, 90, 130, 180), (1, 3, 20, 29, 35), 3.0
# And how far up it is at the least, for a recording that forgets it: nothing is asked of an arm that is not lifted well off the chest.
LEAST = (45, 90, 130, 180), (0, 13.5, 22, 29)
# An arm that hangs all the time is never lifted by more than this (degrees); so far (degrees) either way its collar bone goes with the breath.
RESTS, BREATHES = 30.0, 1.8


def measured(pose, side):
    """How far (radians, a row for each picture) the collar bone of a side is up from how the body is made, and its upper arm lifted from hanging down the chest."""
    body, collar, arm, fore = pose.body, side + "Shoulder", side + "Arm", side + "ForeArm"
    chest = pose.world("Spine2") @ body.world[body.of["Spine2"]].T
    bone = body.at(arm) - body.at(collar)
    way = np.einsum("tji,tj->ti", chest, pose.at(arm) - pose.at(collar))
    upper = np.einsum("tji,tj->ti", chest, pose.at(fore) - pose.at(arm))
    up = lambda v: np.arctan2(v[..., 1], np.hypot(v[..., 0], v[..., 2]))
    return up(way) - up(bone), np.arccos(np.clip(-upper[:, 1] / np.linalg.norm(upper, axis=1), -1, 1)), way, chest


def turned_ahead(pose, side, way, chest):
    """How far (radians) the collar bone of a side is ahead of how the body is made, and how far it goes at the most where its upper arm points."""
    body, collar, arm, fore = pose.body, side + "Shoulder", side + "Arm", side + "ForeArm"
    sign, bone = (1 if side == "Left" else -1), body.at(arm) - body.at(collar)
    far = lambda v: np.arctan2(v[..., 2], sign * v[..., 0])
    ahead, upper = far(way) - far(bone), np.einsum("tji,tj->ti", chest, pose.at(fore) - pose.at(arm))
    points = np.clip(upper[:, 2] / np.linalg.norm(upper, axis=1), POINTS[0], POINTS[-1])
    told = lambda rows: [np.radians(PchipInterpolator(POINTS, row)(points)) for row in rows]
    return ahead, np.where(ahead > 0, pressed(ahead, *told(AHEAD)), -pressed(-ahead, *told(BACK)))


def missing(up, lifted):
    """How much farther up (radians) a collar bone has to be that is `up` with an arm lifted so far: by LEAST, all of it only from a level arm on, so that it begins softly."""
    lifted = np.clip(np.degrees(lifted), LEAST[0][0], LEAST[0][-1])
    share = np.clip((lifted - LEAST[0][0]) / (LEAST[0][1] - LEAST[0][0]), 0, 1)
    return share * share * (3 - 2 * share) * np.maximum(np.radians(PchipInterpolator(*LEAST)(lifted)) - up, 0)


def repaired(worn, clip, name=""):
    """The movement with its collar bones as far up as its arms ask for, no farther and not much less, and neither far ahead nor far back of where they lie, both hands where they were and as they lay; the very same one where nothing was too far. Also tells, for each side, by
    how many degrees a collar bone came down, went up, came back and went ahead at the most, and how far (mm) a hand is from where it was."""
    body = getattr(worn, "body", worn)
    pose, told, changed = Pose(body, clip), {}, set()
    for side in SIDES:
        collar, upper, lower, end = (side + word for word in ("Shoulder", "Arm", "ForeArm", "Hand"))
        if not all(bone in pose.joints for bone in (collar, upper, lower, end)):
            continue
        up, lifted, bone, chest = measured(pose, side)
        most = np.radians(PchipInterpolator(LIFTED, FREE)(np.degrees(lifted)))
        down = np.maximum(up - most - pressed(up - most, 0.0, np.radians(MORE)), 0)
        down = down - missing(up - down, lifted)
        if np.degrees(lifted).max() < RESTS:   # (the shoulders of who just stands go up and down with the breath: they are brought down by as much all the time)
            down = down - np.clip(down - np.median(down), -np.radians(BREATHES), np.radians(BREATHES))
        ahead, keeps_to = turned_ahead(pose, side, bone, chest)
        aside = ahead - keeps_to
        if max(np.abs(down).max(), np.abs(aside).max()) < np.radians(0.5):
            continue
        goal, lay, keeps = pose.at(end), pose.world(end), pose.world(upper)
        # Down (or up) in the plane it stands in: round the level line across it; and then round the upright one back (or ahead) to where it may be.
        across = np.stack([-bone[:, 2], 0 * bone[:, 0], bone[:, 0]], axis=1)
        by = limits.Rotation.from_rotvec(-down[:, None] * across / np.linalg.norm(across, axis=1, keepdims=True))
        by = (limits.Rotation.from_rotvec((aside * (1 if side == "Left" else -1))[:, None] * (0, 1, 0)) * by).as_matrix()
        bent = np.maximum(pose.joints[lower].told(pose.since(lower))[0], 0)
        pose.turn_all(collar, chest @ by @ swapped(chest))
        pose.lie(upper, keeps)
        for _ in range(4):
            brought_back(pose, upper, lower, end, goal, bent)
        pose.lie(end, lay)
        changed |= {collar, upper, lower, end}
        told[side] = dict(down=round(float(np.degrees(max(down.max(), 0))), 1), up=round(float(np.degrees(max(-down.min(), 0))), 1), back=round(float(np.degrees(max(aside.max(), 0))), 1), ahead=round(float(np.degrees(max(-aside.min(), 0))), 1), hand=round(1000 * float(np.linalg.norm(pose.at(end) - goal, axis=1).max()), 1))
    if not changed:
        return clip, {}
    turns = dict(clip["turns"])
    for bone in changed:
        keys = limits.Rotation.from_matrix(pose.own[:, body.of[bone]]).as_quat()
        flips = np.cumprod(np.append(1.0, np.where((keys[1:] * keys[:-1]).sum(axis=1) < 0, -1.0, 1.0)))
        turns[bone] = (keys * flips[:, None]).tolist()
    turns = {bone: keys if isinstance(keys, list) else np.asarray(keys).tolist() for bone, keys in limits.helped(body, turns, changed).items()}
    return {**clip, "turns": turns}, told
