"""How much a gesture moves as people do, measured in the movement as it is written (numpy and scipy). `toon_ruler` tells whether a movement is sound; this tells whether it is alive.

    python tools/toon_natural.py BODY.glb CLIPS.json [NAME ...]
    from toon_natural import measured; measured(body, clip)

after      how long (ms) the forearm comes after the upper arm, and the hand after the forearm (`lag` of how fast their ways go, seen from the chest): in people the nearer joint leads
chain      how far apart (ms) the first and the last of the four fingers are when a hand opens or closes
still      the longest time (s) in which a lifted hand stands dead still (slower than `DEAD`), seen from the chest
collar     how far (degrees) the collar bone goes up with the arm
pull       the hardest acceleration of a wrist (m/s2)
mirror     how alike (0 to 1) the ways of two lifted hands are, the one in the mirror
uneven     how far the left of the face is from the right, as a share of what it does
parts      how far apart (ms) brows, lids, cheeks and mouth set out for their first look
blinks     how many a minute; `shut`: how long (ms) one takes from half shut to half open; `gaps`: how uneven the time between them is (deviation over mean)
looks      how many times a minute the eyes jump to another place

A clip is {"times", "turns", "hips", "face"} as everywhere.

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from toon_moves import FINGERS, FPS, SIDES, unit  # noqa: E402

DEAD = .012  # m/s
LIFTED = .12  # a hand so far (m) from where it hangs does something
PARTS = {"brows": ("brow",), "lids": ("eyeWide", "eyeSquint"), "cheeks": ("cheek",), "mouth": ("mouthSmile", "mouthFrown", "mouthPress", "mouthStretch")}


def walked(body, clip):
    """{bone: (places, turns)} over time."""
    P, W, n = {}, {}, len(clip["times"])
    for i, (name, j) in enumerate(zip(body.names, body.parent)):
        own = Rotation.from_quat(clip["turns"][name]).as_matrix() if name in clip["turns"] else np.tile(body.turn[i], (n, 1, 1)); up = body.names[j]
        W[name] = own if j < 0 else W[up] @ own; P[name] = np.array(clip["hips"], float) if j < 0 else P[up] + np.einsum("tij,j->ti", W[up], body.local[i])
    return P, W


def lag(a, b, most=.35):
    """How much later (seconds) `b` does what `a` did: where the two lie best on each other, told between the pictures too."""
    a, b = (gaussian_filter1d(np.asarray(x, float), 1) for x in (a, b)); a, b = a - a.mean(), b - b.mean(); m = int(most * FPS); n = len(a); go = np.arange(-m, m + 1)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    c = np.array([(a[max(0, -k):n - max(0, k)] * b[max(0, k):n + min(0, k)]).sum() / np.sqrt((a[max(0, -k):n - max(0, k)] ** 2).sum() * (b[max(0, k):n + min(0, k)] ** 2).sum() + 1e-12) for k in go]); i = int(c.argmax())
    if 0 < i < len(c) - 1:
        x, y, z = c[i - 1:i + 2]; return float((go[i] + .5 * (x - z) / (x - 2 * y + z)) / FPS)
    return float(go[i] / FPS)


def fast(W):
    """How fast something turns (radians a second)."""
    return (Rotation.from_matrix(W[:-1]).inv() * Rotation.from_matrix(W[1:])).magnitude() * FPS


def jumps(x, y, least=.06):
    """How often the eyes set out for another place: a step of two shares that is over in a few pictures."""
    v = np.hypot(np.diff(x), np.diff(y)) > least / 2; return int((np.diff(v.astype(int), prepend=0) == 1).sum())


def measured(body, clip):
    P, W = walked(body, clip); chest = W["Spine2"] @ body.world[body.of["Spine2"]].T; see = lambda p: np.einsum("tji,tj->ti", chest, p - P["Spine2"]); out = {}; way = {}; length = clip["times"][-1]
    for s, k in SIDES.items():
        hand = see(P[s + "Hand"]); up = np.linalg.norm(hand - hand[0], axis=1) > LIFTED; way[s] = hand * [k, 1, 1], up
        if up.sum() < 15:
            continue
        rel = lambda a, b: np.swapaxes(W[a], 1, 2) @ W[b]; way_of = lambda a, z: unit(np.einsum("tji,tj->ti", chest, P[s + z] - P[s + a])); pace = lambda d: np.linalg.norm(np.diff(d, axis=0), axis=1); u, f, h = (pace(way_of(*x)) for x in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "HandMiddle1")))
        v = np.linalg.norm(np.diff(gaussian_filter1d(hand, .5, axis=0), axis=0), axis=1) * FPS; dead = (v < DEAD) & up[1:]; edge = np.flatnonzero(np.diff(np.r_[0, dead.astype(int), 0])); run = (edge[1::2] - edge[::2]).max(initial=0) / FPS
        curl = {d: np.sum([Rotation.from_matrix(rel(s + "Hand" if j == 1 else f"{s}Hand{d}{j - 1}", f"{s}Hand{d}{j}")).magnitude() * 1 for j in (1, 2, 3)], 0) for d in (*FINGERS, "Thumb")}; late = [lag(curl["Middle"], curl[d], .25) for d in FINGERS if np.ptp(curl[d]) > .15]
        bone = body.place[body.of[s + "Arm"]] - body.place[body.of[s + "Shoulder"]]; rise = np.degrees(np.arcsin(unit(np.einsum("tji,tj->ti", chest, P[s + "Arm"] - P[s + "Shoulder"]))[:, 1])) - np.degrees(np.arcsin(unit(bone)[1])); pull = np.linalg.norm(np.diff(P[s + "Hand"], 2, axis=0), axis=1).max() * FPS ** 2
        goes = np.linalg.norm(np.ptp(way_of("Arm", "ForeArm"), axis=0)) > .35  # an upper arm that hardly moves leads nothing
        out[s] = {"after": [round(1000 * lag(u, f)) if goes else None, round(1000 * lag(f, h))], "chain": round(1000 * (max(late) - min(late))) if late else 0, "still": round(float(run), 2), "collar": round(float(np.ptp(rise)), 1), "pull": round(float(pull), 1)}
    both = way["Left"][1] & way["Right"][1]
    if both.sum() > 20:
        a, b = (np.diff(way[s][0][both], axis=0) for s in SIDES); out["mirror"] = round(float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-12)), 2)
    face = {n: np.asarray(v, float) for n, v in clip.get("face", {}).items()}
    if face:
        pairs = [(face[n], face.get(n[:-4] + "Right", 0 * face[n])) for n in face if n.endswith("Left") and not n.startswith(("eyeLook", "eyeBlink"))]; out["uneven"] = round(float(sum(abs(a - b).sum() for a, b in pairs) / max(1e-9, sum(np.maximum(a, b).sum() for a, b in pairs))), 3)
        sets = {}
        for part, names in PARTS.items():
            v = sum([x for n, x in face.items() if n.startswith(names)], np.zeros(len(clip["times"]))); top = v.max()
            if top > .12:
                sets[part] = float(np.argmax(v > .5 * top)) / FPS
        out["parts"] = round(1000 * (max(sets.values()) - min(sets.values()))) if len(sets) > 1 else 0
        lid = face.get("eyeBlinkLeft", np.zeros(2)); shut = lid > .5; edge = np.flatnonzero(np.diff(np.r_[0, shut.astype(int), 0])); a, z = edge[::2], edge[1::2]; out["blinks"] = round(len(a) / length * 60, 1); gaps = np.diff(a)
        out["shut"] = round(1000 * float(np.mean(z - a)) / FPS) if len(a) else 0; out["gaps"] = round(float(gaps.std() / gaps.mean()), 2) if len(gaps) > 1 else 0
        x = face.get("eyeLookOutLeft", 0) - np.asarray(face.get("eyeLookInLeft", 0)); y = np.asarray(face.get("eyeLookUpLeft", 0)) - face.get("eyeLookDownLeft", 0); out["looks"] = round(jumps(x, y) / length * 60) if np.ndim(x) and np.ndim(y) else 0
    return out


def main(argv):
    from toon_moves import Body
    glb, clips, *names = argv; body = Body.read(glb); clips = json.loads(Path(clips).read_text())["clips"]
    for n in names or clips:
        print(Path(glb).stem, n, json.dumps(measured(body, clips[n])), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
