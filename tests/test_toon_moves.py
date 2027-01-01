"""Our own movements: the hand is where it says, nothing jerks, the feet stay, and what goes round has no seam: run with `python tests/test_toon_moves.py`."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parents[1])]
import toon_moves as M  # noqa: E402
from toon_dressed import run_all  # noqa: E402

NAMES = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
PARENT = [-1, 0, 1, 2, 3, 4]
PLACE = [[0, .95, 0], [0, 1.03, 0], [0, 1.12, 0], [0, 1.22, 0], [0, 1.40, 0], [0, 1.48, .01]]


def limb(names, start, places):
    for n, p in zip(names, places):
        PARENT.append(NAMES.index(start)); NAMES.append(n); PLACE.append(p); start = n


for S, x in (("Left", 1), ("Right", -1)):
    limb([S + "Shoulder", S + "Arm", S + "ForeArm", S + "Hand"], "Spine2", [[.05 * x, 1.36, 0], [.17 * x, 1.36, 0], [.33 * x, 1.16, 0], [.48 * x, .97, .02]])
    for f, z in zip(("Index", "Middle", "Ring", "Pinky"), (.03, .01, -.01, -.03)):
        limb([f"{S}Hand{f}{j}" for j in (1, 2, 3)], S + "Hand", [[(.54 + .02 * j) * x, .89 - .025 * j, .02 + z] for j in range(3)])
    limb([f"{S}HandThumb{j}" for j in (1, 2, 3)], S + "Hand", [[(.49 + .01 * j) * x, .95 - .02 * j, .05 + .015 * j] for j in range(3)])
    limb([S + "UpLeg", S + "Leg", S + "Foot", S + "ToeBase"], "Hips", [[.09 * x, .90, 0], [.10 * x, .49, .01], [.11 * x, .08, -.01], [.11 * x, .02, .1]])


def hands_of(place):
    """The skin of made-up hands: a round piece about every bone of a finger, a flat one for the palm. Gives places, the ways out, and the bone of each."""
    at = lambda n: place[NAMES.index(n)]; p, out, whose = [], [], []; a = np.linspace(0, 2 * np.pi, 10, endpoint=False)

    def round_(bone, start, end, wide, thick, flat=(1.0, 1.0), hint=np.array([0, 0, 1.0])):
        d = (end - start) / np.linalg.norm(end - start); u = hint - (hint @ d) * d; u /= np.linalg.norm(u); v = np.cross(d, u)
        for k in np.linspace(-.1, 1.0, 9):
            for x in a:
                n = np.cos(x) * u / flat[0] + np.sin(x) * v / flat[1]; p.append(start + (end - start) * k + np.cos(x) * u * wide + np.sin(x) * v * thick); out.append(n / np.linalg.norm(n)); whose.append(bone)
        for x in a[::2]:  # the round end
            n = d * .8 + .6 * (np.cos(x) * u + np.sin(x) * v); p.append(end + thick * d * .8 + .6 * (np.cos(x) * u * wide + np.sin(x) * v * thick)); out.append(n); whose.append(bone)
    for s in ("Left", "Right"):
        mid = at(s + "HandMiddle1"); round_(s + "ForeArm", at(s + "ForeArm"), at(s + "Hand"), .028, .022); round_(s + "Hand", at(s + "Hand"), mid * .97 + at(s + "Hand") * .03, .038, .013, (.038, .013))
        for f in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
            joints = [at(f"{s}Hand{f}{j}") for j in (1, 2, 3)]; joints.append(joints[2] + (joints[2] - joints[1]) * .8)
            for j in range(3):
                round_(f"{s}Hand{f}{j + 1}", joints[j], joints[j + 1], .008, .008)
    return np.array(p), np.array(out), np.array(whose, object)


def skinned(body, own, normals):
    """Tells a body whose bone each of its points goes with, as a real one has it."""
    body.sharers = list(body.names); body.shared = np.array([[body.of[b]] for b in body.strong]); body.shares = np.ones((len(body.points), 1)); body.normals = np.zeros((len(body.points), 3)); body.normals[own] = normals; return body


def somebody():
    """A made-up person: bones without turns of their own, an oval trunk, a mouth."""
    place = np.array(PLACE, float); local = np.array([p - (place[j] if j >= 0 else 0) for p, j in zip(place, PARENT)]); a = np.linspace(0, 2 * np.pi, 48)
    trunk = np.concatenate([np.stack([.16 * np.sin(a), np.full(48, y), .11 * np.cos(a)], 1) for y in np.arange(.88, 1.40, .02)]); lips = np.array([[x, 1.55, .11 - x * x] for x in np.linspace(-.02, .02, 9)]); feet = np.array([[.11, 0, .1], [-.11, 0, .1]])
    hand, out, whose = hands_of(place); points = np.concatenate([trunk, lips, lips - [0, 0, .02], feet, hand]); strong = np.concatenate([np.array(["Spine1"] * len(trunk) + ["Head"] * 18 + ["LeftFoot", "RightFoot"], object), whose]); part = np.array(["skin"] * (len(trunk) + 9) + ["mouth"] * 9 + ["skin"] * (2 + len(hand)), object)
    return skinned(M.Body(NAMES, PARENT, local, np.tile(np.eye(3), (len(NAMES), 1, 1)), points, strong, part), np.arange(len(points)) >= len(points) - len(hand), out)


BODY = somebody()


def walked(body, clip):
    """Every bone's place and turn over time, worked out from what is written in the movement."""
    P, W = {}, {}; t = len(clip["times"])
    for i, (n, j) in enumerate(zip(body.names, body.parent)):
        own = Rotation.from_quat(clip["turns"][n]).as_matrix() if n in clip["turns"] else np.tile(body.turn[i], (t, 1, 1))
        W[n] = own if j < 0 else W[body.names[j]] @ own; P[n] = np.array(clip["hips"]) if j < 0 else P[body.names[j]] + np.einsum("tij,j->ti", W[body.names[j]], body.local[i])
    return P, W


def test_a_movement_stands_still_flows_and_comes_back():
    for name in M.MOVES:
        good(BODY, name)


def good(body, name):
    clip = M.MOVES[name](body); P, _ = walked(body, clip)
    for s in M.SIDES:
        assert np.linalg.norm(P[s + "Foot"] - body.stand(s + "Foot"), axis=1).max() < .004
        assert np.linalg.norm(np.diff(P[s + "Hand"], 2, axis=0), axis=1).max() * M.FPS ** 2 < 25
    for n in ("LeftHand", "RightHand", "Head"):
        assert np.linalg.norm(P[n][0] - P[n][-1]) < .01
        assert np.allclose(P[n], clip["places"][n], atol=2e-3)
    assert clip["times"][-1] == round((len(clip["times"]) - 1) / M.FPS, 4) and M.TOLD[name][2] < clip["times"][-1]


def test_one_stands_with_the_feet_under_the_hips_and_the_hands_at_the_thighs():
    """Every movement begins like this: legs that stand straight down with soft knees, the arms beside the body, the palms to it and a little back, the fingers curled more and more."""
    for name in ("parleSoSo", "parleThumbUp"):
        clip = M.MOVES[name](BODY); P, W = walked(BODY, clip)
        for s, k in M.SIDES.items():
            hip, knee, foot, wrist = (P[s + x][0] for x in ("UpLeg", "Leg", "Foot", "Hand")); assert .95 < foot[0] / hip[0] < 1.2, (s, foot[0], hip[0])
            u, v = M.unit(knee - hip), M.unit(foot - knee); assert 5 < np.degrees(np.arccos(u @ v)) < 22, (s, np.degrees(np.arccos(u @ v)))
            H = W[s + "Hand"][0] @ BODY.world[BODY.of[s + "Hand"]].T @ BODY.hand[s]; assert -k * H[0, 1] > .85 and H[2, 1] < -.1 and H[1, 0] < -.9, (s, H[:, :2].round(2)); assert abs(wrist[0]) - BODY.side(wrist[1] - .1, wrist[1] + .2) < .075, (s, wrist)
            v = clip["shape"][s][0]; assert (np.diff(v[[0, 3, 6, 9]]) > 0).all() and v[[0, 3, 6, 9]].max() < .5


def test_the_cup_and_the_straw_meet_the_lips():
    body = BODY
    cup, nut = M.drink_cup(body), M.drink_coconut(body)
    a = np.linspace(0, 2 * np.pi, 60); low, wide, high = M.CUP; rim = np.stack([wide * np.cos(a), np.full(60, high / 2), wide * np.sin(a)], 1); tip = np.array([[0, M.COCONUT + M.STRAW[0], -M.STRAW[1]]])
    for clip, thing, spots in ((cup, "glass", rim), (nut, "coconut", tip)):
        for t in (2.2, 2.6, 3.0):
            x = np.array(clip["props"][thing]["track"][int(t * M.FPS)]); there = x[:3] + spots @ Rotation.from_quat(x[3:]).as_matrix().T
            assert np.linalg.norm(there - M.lips_at(body, clip, t), axis=1).min() < .02, (thing, t)


def held_well(body, name, clip, most=1.0, aside=21):
    """Every thing is held: fingers on it, none through it, and no wrist bent farther than a wrist goes."""
    for g in M.told_grips(body, clip):
        assert g["touch"] >= {"card": 2, "note": 1}.get(g["thing"], 4), (name, g)
        assert g["poke"] <= most, (name, g)
    for (side, *_), s in [(g, g[0]) for g in clip.get("grips", [])]:
        a, z = (int(x * M.FPS) for x in next(g[3:] for g in clip["grips"] if g[0] == side)); assert (abs(np.degrees(clip["wrist"][s][a:z])).max(0) <= [36, aside]).all(), (name, s, abs(np.degrees(clip["wrist"][s][a:z])).max(0))


def test_things_are_held_by_the_skin_of_the_fingers():
    for name in ("parleTapToPay", "parleDrinkCup", "parleDrinkCoconut", "parleCountMoney"):
        held_well(BODY, name, M.MOVES[name](BODY))


def test_the_sizes_are_real():
    span = lambda pieces: np.ptp(np.concatenate([np.array(p["points"]) for p in pieces]), axis=0) * 1000
    assert np.allclose(sorted(span(M.things.card()))[1:], [54, 85.6], atol=.5) and np.allclose(sorted(span(M.things.note()))[1:], [65, 142], atol=1)


def test_the_files_for_the_game():
    body, tmp_path, read = BODY, Path(tempfile.mkdtemp(prefix="toon-moves-")), M.Body.read; M.Body.read = lambda path: body
    rows = M.for_game("x.glb", tmp_path, ["parleSoSo", "parleDrinkCup"]); M.Body.read = read; told = json.loads((tmp_path / "parle/parle-clips.json").read_text(encoding="utf8"))["clips"]
    assert [r["file"] for r in told] == ["parle-drink-cup.glb", "parle-so-so.glb"] and [r["loop"] for r in rows] == [True, False]
    raw = (tmp_path / "parle/parle-so-so.glb").read_bytes(); assert raw[:4] == b"glTF" and int.from_bytes(raw[8:12], "little") == len(raw)
    wire = json.loads((tmp_path / "clips/parleSoSo.clip.json").read_text()); assert wire["groundSpeed"] == 0 and len(wire["bindRotations"]) == len(body.names)


if __name__ == "__main__":
    run_all(globals(), "toon_moves")
