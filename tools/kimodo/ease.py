import json, sys, re
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

UPPER = re.compile(r"^(Spine\d?|Neck|Head|(Left|Right)(Shoulder|Arm|ForeArm|Hand))$")

def fk(d, quats, hips):
    bones, parents = d["bones"], d["parents"]
    out = np.zeros((len(quats[bones[0]]) // 4, len(bones), 3)); rots = [None] * len(bones)
    for i, b in enumerate(bones):
        local = R.from_quat(np.array(quats[b]).reshape(-1, 4)); p = parents[i]
        if p < 0: rots[i] = local; out[:, i] = np.array(hips).reshape(-1, 3)
        else: rots[i] = rots[p] * local; out[:, i] = out[:, p] + rots[p].apply(np.array(d["bindPositions"][b]))
    return out

def smooth(t): return t * t * (3 - 2 * t)

def ease(path, rest_path, frames, lead, tail, cut):
    d = json.load(open(path)); rest = json.load(open(rest_path))
    err = np.abs(fk(d, d["quaternions"], d["hipsWorld"]).reshape(-1) - np.array(d["jointsWorld"])).max(); assert err < 0.02, err
    n = d["frames"] - cut
    tin = smooth(np.linspace(0, 1, frames, endpoint=False)); tout = smooth(np.linspace(0, 1, frames + 1)[1:])
    for b in d["bones"]:
        q = np.array(d["quaternions"][b]).reshape(-1, 4)[:n]
        pose = np.array(rest["quaternions"][b][:4]) if UPPER.match(b) else None
        parts = []
        if lead: parts.append(Slerp([0, 1], R.from_quat(np.stack([pose, q[0]])))(tin).as_quat() if pose is not None else np.repeat(q[:1], frames, 0))
        parts.append(q)
        if tail: parts.append(Slerp([0, 1], R.from_quat(np.stack([q[-1], pose])))(tout).as_quat() if pose is not None else np.repeat(q[-1:], frames, 0))
        d["quaternions"][b] = [round(float(v), 4) for v in np.concatenate(parts).reshape(-1)]
    h = np.array(d["hipsWorld"]).reshape(-1, 3)[:n]
    d["hipsWorld"] = [round(float(v), 4) for v in np.concatenate(([np.repeat(h[:1], frames, 0)] if lead else []) + [h] + ([np.repeat(h[-1:], frames, 0)] if tail else [])).reshape(-1)]
    middle = np.array(d["jointsWorld"]).reshape(d["frames"], -1)[:n]
    d["frames"] = n + frames * (lead + tail)
    joints = fk(d, d["quaternions"], d["hipsWorld"]).reshape(d["frames"], -1)
    a = frames if lead else 0
    d["jointsWorld"] = [round(float(v), 3) for v in np.concatenate([joints[:a], middle, joints[a + n:]]).reshape(-1)]
    notes = ([f"cortado em {cut} quadros no fim"] if cut else []) + ([f"entrada suave de {frames} quadros"] if lead else []) + ([f"saída suave de {frames} quadros"] if tail else [])
    d["source"] += "".join(f" · {note}" for note in notes)
    json.dump(d, open(path, "w"), separators=(",", ":"))
    print(path.split("/")[-1], d["frames"], "fk erro", round(float(err), 4))

if __name__ == "__main__":
    path, rest, lead, tail, cut = sys.argv[1], sys.argv[2], "lead" in sys.argv, "tail" in sys.argv, next((int(a[4:]) for a in sys.argv if a.startswith("cut=")), 0)
    ease(path, rest, 15, lead, tail, cut)
