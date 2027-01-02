"""The gestures of speech and of the counter that the Parle game had made from words, and how one is laid on a body of ours (numpy and scipy).

    python tools/toon_kimodo.py OUT.json BODY.glb [NAME ...]          the gestures on this body, each with its measures
    python tools/toon_kimodo.py --jobs JOBS.json [NAME ...]           the words they were made from, for `tools/kimodo/gen.py`

    from toon_kimodo import laid, names, read
    clip = laid(body, read("talk-neutro"))                            # {"times", "turns", "hips"}, as every movement here

They lie in data/movements/kimodo, one file each, exactly as the game (babylon-cinema, frontend/game/assets/animations/kimodo) has them: here is where they are kept and changed, the game gets them from here.
Nobody was filmed for them: the model Kimodo-SOMA-RP-v1.1 of NVIDIA drew them from one sentence (Rempe et al. 2026, arXiv:2603.15546). Its weights are under the NVIDIA Open Model License, by which NVIDIA claims no
rights in what the model gives. `source` of each file tells the sentence, the seed and which of the tries was taken; the name tells the situation and the manner (`contido` an elderly man, `expansivo` a lively young
woman, `neutro` anybody).

As in the game only the trunk, the head and the arms are theirs: the model gives no fingers, and its feet slide. Legs, hips and fingers are those of somebody of ours who stands.

To make another: `--jobs`, then `gen.py` on a machine with a graphics card (the package `kimodo`), `to_clip.py` for each, and `ease.py` where a hand begins or ends up in the air.

License information: data/licenses/makehuman_license.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import toon_grip as grip  # noqa: E402
from toon_moves import FPS, SHAPES, SIDES, frame, solve, unit  # noqa: E402

FOLDER = ROOT / "data" / "movements" / "kimodo"
MODEL = "Kimodo-SOMA-RP-v1.1"
TRUNK = ("Spine", "Spine1", "Spine2", "Neck", "Head")
ARM = ("Shoulder", "Arm", "ForeArm", "Hand")
EASED = re.compile(r"(entrada|saída) suave de (\d+) quadros")


def names():
    return sorted(p.name.removesuffix(".clip.json") for p in FOLDER.glob("*.clip.json"))


def read(name):
    return json.loads((FOLDER / f"{name}.clip.json").read_text(encoding="utf-8"))


def words(name):
    """What a gesture was made from: {"prompt", "seed", "samples", "seconds", "model"}; `seconds` without what was eased in and out afterwards."""
    told = read(name); parts = told["source"].split(" · "); tries = re.search(r"amostra \d+ de (\d+)", told["source"]); eased = sum(int(n) for _, n in EASED.findall(told["source"]))
    return {"name": name, "model": MODEL, "prompt": next(p for p in parts if p.startswith(("A ", "An "))), "seed": int(re.search(r"seed (\d+)", told["source"])[1]), "samples": int(tries[1]) if tries else 1, "seconds": round((told["frames"] - eased) / told["fps"], 2)}


def straight(body):
    """{bone: the turn that brings it from how it rests on the body to the T its gestures count from}; who is not named rests alike in both."""
    out = {}
    for s, side in SIDES.items():
        way = np.array([side, 0.0, 0.0]); u, f = body.at(s + "ForeArm") - body.at(s + "Arm"), body.at(s + "Hand") - body.at(s + "ForeArm"); hinge = np.cross(u, f)
        for bone, along in (("Arm", u), ("ForeArm", f)):
            out[s + bone] = frame(way, np.cross(way, [0, 0, 1.0])) @ frame(along, hinge).T
        out[s + "Hand"] = frame(way, [0, -1.0, 0]) @ body.hand[s].T
    return out


def worlds(told):
    """{bone: its turn in the world over time (T, 3, 3)} of a gesture as it is written."""
    out = {}
    for bone, parent in zip(told["bones"], told["parents"]):
        own = Rotation.from_quat(np.reshape(told["quaternions"][bone], (-1, 4))).as_matrix(); out[bone] = own if parent < 0 else out[told["bones"][parent]] @ own
    return out


def laid(body, told):
    """A gesture on a body: {"times", "turns", "hips"}."""
    end = (told["frames"] - 1) / told["fps"]; stands = solve(body, end, {}); at = np.array(stands["times"]); given = np.arange(told["frames"]) / told["fps"]; W = worlds(told); first = straight(body); turns = dict(stands["turns"]); own = {"Hips": stands["world"]["Hips"]}
    if len(at) != len(given):
        raise ValueError(f"{len(given)} pictures at {told['fps']} a second, and ours go at {FPS}")
    for bone in (*TRUNK, *(s + x for s in SIDES for x in ARM)):
        own[bone] = W[bone] @ first.get(bone, np.eye(3)) @ body.world[body.of[bone]]; parent = own[body.names[body.parent[body.of[bone]]]]; q = Rotation.from_matrix(np.swapaxes(parent, 1, 2) @ own[bone]).as_quat()
        flip = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0); turns[bone] = np.round(q * np.concatenate([[1.0], np.cumprod(flip)])[:, None], 5).tolist()
    for s in SIDES:  # a helper turns half as far as its joint
        for bone, helper in (("Arm", "ShoulderHelper"), ("ForeArm", "ElbowHelper"), ("Hand", "WristHelper")):
            if s + helper in body.of:
                rest = Rotation.from_matrix(body.turn[body.of[s + bone]]); half = Rotation.from_rotvec((rest.inv() * Rotation.from_quat(turns[s + bone])).as_rotvec() / 2); turns[s + helper] = np.round((Rotation.from_matrix(body.turn[body.of[s + helper]]) * half).as_quat(), 5).tolist()
        hand = body.world[body.of[s + "Hand"]]
        for name, r in grip.digits(body, s, grip.flat(SHAPES["loose"])[None]).items():
            parent = body.names[body.parent[body.of[name]]]; up = hand if parent == s + "Hand" else kept[parent]; kept = {**(kept if parent != s + "Hand" else {}), name: r[0] @ body.world[body.of[name]]}
            turns[name] = np.repeat(Rotation.from_matrix(up.T @ kept[name]).as_quat().round(5)[None], len(at), 0).tolist()
    return {"times": stands["times"], "turns": turns, "hips": stands["hips"]}


def main(argv):
    if argv[0] == "--jobs":
        Path(argv[1]).write_text(json.dumps([words(n) for n in argv[2:] or names()], indent=1), encoding="utf-8"); return
    import toon_clear as clear
    import toon_motion as motion
    out, glb, *wanted = argv; worn = clear.Worn.read(glb); worn.body.worn = worn; clips = {}
    for name in wanted or names():
        clip, about = motion.finished(worn, laid(worn.body, read(name)), name); clips[name] = clip; print(Path(glb).stem, name, json.dumps(motion.plain(about), default=str)[:300], flush=True)
    Path(out).write_text(json.dumps({"clips": clips}, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main(sys.argv[1:])
