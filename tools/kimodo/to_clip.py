import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

SIDES = ("Left", "Right")
TRUNK = [("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Chest"),
         ("Neck2", "Neck1"), ("Head", "Neck2")]
FACE = [("Jaw", "Head"), ("LeftEye", "Head"), ("RightEye", "Head")]

def chain(names: list[str], root: str) -> list[tuple[str, str]]:
    return [(name, names[i - 1] if i else root) for i, name in enumerate(names)]

def arm(side: str, fingers: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return chain([f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm", f"{side}Hand"], "Chest") + fingers

def fingers77(side: str) -> list[tuple[str, str]]:
    hand = f"{side}Hand"
    return [bone for finger, count in (("Thumb", 3), ("Index", 4), ("Middle", 4), ("Ring", 4), ("Pinky", 4))
            for bone in chain([f"{hand}{finger}{k}" for k in range(1, count + 1)] + [f"{hand}{finger}End"], hand)]

def leg(side: str, toe_end: bool) -> list[tuple[str, str]]:
    names = [f"{side}Leg", f"{side}Shin", f"{side}Foot", f"{side}ToeBase"] + ([f"{side}ToeEnd"] if toe_end else [])
    return chain(names, "Hips")

SOMA = {
    30: TRUNK + FACE + [b for s in SIDES for b in arm(s, [(f"{s}HandThumbEnd", f"{s}Hand"), (f"{s}HandMiddleEnd", f"{s}Hand")])]
        + [b for s in SIDES for b in leg(s, False)],
    77: TRUNK + [("HeadEnd", "Head")] + FACE + [b for s in SIDES for b in arm(s, fingers77(s))]
        + [b for s in SIDES for b in leg(s, True)],
}

MIXAMO_FROM_SOMA = [
    ("Hips", "Hips"), ("LeftUpLeg", "LeftLeg"), ("RightUpLeg", "RightLeg"), ("Spine", "Spine1"), ("LeftLeg", "LeftShin"),
    ("RightLeg", "RightShin"), ("Spine1", "Spine2"), ("LeftFoot", "LeftFoot"), ("RightFoot", "RightFoot"), ("Spine2", "Chest"),
    ("LeftToeBase", "LeftToeBase"), ("RightToeBase", "RightToeBase"), ("Neck", "Neck1"), ("LeftShoulder", "LeftShoulder"),
    ("RightShoulder", "RightShoulder"), ("Head", "Head"), ("LeftArm", "LeftArm"), ("RightArm", "RightArm"),
    ("LeftForeArm", "LeftForeArm"), ("RightForeArm", "RightForeArm"), ("LeftHand", "LeftHand"), ("RightHand", "RightHand"),
]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
FPS = 30
SMOOTH_WINDOW, SMOOTH_ORDER = 9, 3

def continuous(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    for t in range(1, len(out)):
        out[t][(out[t] * out[t - 1]).sum(-1) < 0] *= -1
    return out

def smooth(q: np.ndarray) -> np.ndarray:
    if len(q) < SMOOTH_WINDOW:
        return q
    out = savgol_filter(q, SMOOTH_WINDOW, SMOOTH_ORDER, axis=0, mode="nearest")
    return out / np.linalg.norm(out, axis=-1, keepdims=True)

def convert(npz_path: str, out_path: str, source: str) -> dict:
    data = np.load(npz_path, allow_pickle=False)
    world, joints = data["global_rot_mats"].astype(np.float64), data["posed_joints"].astype(np.float64)
    frames, count = joints.shape[:2]
    skeleton = SOMA[count]
    index = {name: j for j, (name, _) in enumerate(skeleton)}

    forward = world[0, 0] @ np.array([0.0, 0, 1])
    fix = Rotation.from_euler("y", -np.arctan2(forward[0], forward[2])).as_matrix()
    world, joints = fix @ world, joints @ fix.T
    joints[..., [0, 2]] -= joints[0, 0, [0, 2]]

    rest = np.zeros((count, 3))
    for j, (_, parent) in enumerate(skeleton):
        if parent is None:
            continue
        p = index[parent]
        offsets = np.einsum("tji,tj->ti", world[:, p], joints[:, j] - joints[:, p])
        assert offsets.std(0).max() < 5e-3, f"{skeleton[j][0]}: osso não rígido, a ordem das juntas do SOMA mudou"
        rest[j] = rest[p] + offsets.mean(0)
    rest[:, 1] -= rest[:, 1].min()

    bones = [bone for bone, _ in MIXAMO_FROM_SOMA]
    picked = [index[soma] for _, soma in MIXAMO_FROM_SOMA]
    local = np.stack([world[:, j] if PARENTS[b] < 0 else np.swapaxes(world[:, picked[PARENTS[b]]], -1, -2) @ world[:, j]
                      for b, j in enumerate(picked)], axis=1)
    quats = smooth(continuous(Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(frames, len(bones), 4)))

    bind = {bone: (rest[j] - (rest[picked[PARENTS[b]]] if PARENTS[b] >= 0 else 0)).round(5).tolist()
            for b, (bone, j) in enumerate(zip(bones, picked))}
    for side in SIDES:
        tip = index.get(f"{side}HandMiddle1", index[f"{side}HandMiddleEnd"])
        bind[f"{side}HandMiddle1"] = (rest[tip] - rest[index[f"{side}Hand"]]).round(5).tolist()

    clip = {
        "source": source,
        "fps": FPS,
        "frames": frames,
        "bones": bones,
        "parents": PARENTS,
        "bindPositions": bind,
        "restHipsY": float(rest[0][1]),
        "quaternions": {bone: quats[:, b].round(6).reshape(-1).tolist() for b, bone in enumerate(bones)},
        "hipsWorld": joints[:, 0].round(5).reshape(-1).tolist(),
        "jointsWorld": joints[:, picked].round(5).reshape(-1).tolist(),
    }
    Path(out_path).write_text(json.dumps(clip))
    return clip

if __name__ == "__main__":
    npz, out = sys.argv[1], sys.argv[2]
    result = convert(npz, out, sys.argv[3] if len(sys.argv) > 3 else "Kimodo (NVIDIA) · SOMA")
    print(f"{out}: {result['frames']} quadros, {len(result['bones'])} ossos, pelve em repouso a {result['restHipsY']:.3f} m")
