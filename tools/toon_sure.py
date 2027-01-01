"""
Whether a movement with a thing in it is sound, looked at on every one of its pictures, in the movement as it is written:

    python tools/toon_sure.py BODY.glb CLIPS.json [MATE.glb MATE_CLIPS.json] [--only NAME ...]

hands      how deep (mm) each forearm and hand goes into clothes, skin, the other arm, counter and shelf, and the other person with their arms
poke       how deep the hand is in the thing at the worst picture, also on the way to it and away from it; `touch`: the fewest fingers that lie on it while it is held
slip       how far the thing wanders in the hand while held (mm, degrees); `jump`: how far it goes from one picture to the next as it is taken and let go (mm)
sunk       how deep the thing goes into counter or shelf; `gap`: how far above it it stands at rest; `in body`: how deep it goes into the person
feet       how far a foot wanders (mm), one that steps (`feet` of the clip, `toon_moves.stepped`) while it stands; `aloft`: how long (s) none of the two stands; `pull`: the hardest acceleration of a wrist (m/s2); `wrist`: how far it is bent at most
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_things as things  # noqa: E402
import toon_till as till  # noqa: E402

FAR = {"glass": grip.cone(*grip.GLASS), "can": grip.cone(*shop.CAN), "bottle": grip.cone(*shop.BOTTLE), "parcel": grip.slab(shop.PARCEL), "pot": grip.cone(*till.POT)}

EDGE = 2  # pictures at either end of a stand in which the foot already rolls off, or still comes down: `toon_moves.stepped` rounds its corners by so much


def person(other, clip, at, turn, m):
    """The other person as things to stay out of, their arms too."""
    out = clear.beside(other, clip, at, turn, m); pts = out[0][1]; return out + [(f"the other's {'right' if s == 'Left' else 'left'} arm", pts, other.shells[s]["other arm"]) for s in clear.SIDES]


def stands(clip, side, n):
    """[(from, to)], in pictures, where a foot stands: the whole movement, unless the clip says that its feet step."""
    keys = [k for k in clip.get("feet", {}).get(side, ())]; last = n - 1
    if len(keys) < 2:
        return [(0, last)]
    at = [min(last, int(round(k[0] * 30))) for k in keys]; out = [[0, at[0]]]
    for i, j, k, m in zip(at, at[1:], keys, keys[1:]):
        if np.allclose(np.hstack(k[1:]), np.hstack(m[1:])):
            out[-1][1] = j
        else:
            out.append([j, j])
    out[-1][1] = last; return [tuple(x) for x in out]


def footed(b, P, clip):
    """How far (mm) the feet wander while they stand, and how long (s) none of the two does."""
    n = len(P); far, on = 0.0, np.zeros(n, bool)
    for s in clear.SIDES:
        for i, j in stands(clip, s, n):
            on[i:j + 1] = True; m = (i + j) // 2; i, j = min(i + EDGE, m) if i else i, max(j - EDGE, m) if j < n - 1 else j; far = max(far, *(float(np.ptp(P[i:j + 1, b.of[s + x]], axis=0).max()) for x in ("Foot", "ToeBase")))
    return {"feet": round(1000 * far, 2), **({"aloft": round(float((~on).sum()) / 30, 2)} if clip.get("feet") else {})}


def sure(worn, clip, mate=None):
    """`mate`: (Worn, their movement)."""
    b = worn.body; t, own, hips = clear.laid_out(b, clip); P, W = clear.walk(b, own, hips); n = len(t); solid = clear.around(things.fine(clip, clear.SOLID), n, t); w = clip.get("partner"); others = person(mate[0], mate[1], w["at"], w["turn"], n) if mate and w else []; kept = {}; out = {}
    out["hands"] = {s: clear.summed(clear.looked(worn, P, W, s, range(n), solid + others, kept), t, .0005) for s in clear.SIDES}; out.update(footed(b, P, clip))
    out["pull"] = {s: round(float(np.linalg.norm(np.diff(P[:, b.of[s + "Hand"]], 2, axis=0), axis=1).max()) * 900, 1) for s in clear.SIDES}; bends = {s: np.degrees(np.linalg.norm(grip.bend_of(W[:, b.of[s + "Hand"]] @ (b.world[b.of[s + "Hand"]].T @ b.hand[s]), grip.unit(P[:, b.of[s + "Hand"]] - P[:, b.of[s + "ForeArm"]])), axis=1)) for s in clear.SIDES}; out["wrist"] = {s: round(float(x.max())) for s, x in bends.items()}
    out["met"] = clip.get("met", {})
    for name, x in clip.get("props", {}).items():
        if not x.get("held"):
            continue
        if name not in FAR and name != "card" and "flat" not in x:  # never passed over in silence
            out[name] = {"unknown": True}; continue
        q = np.array(x["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); [(a, z, who)] = x["held"]; i, j = int(round(a * 30)), min(n - 1, int(round(z * 30))); sides = clear.SIDES if who == "both" else (who.capitalize(),); r = out[name] = {}; points = np.unique(np.concatenate([np.array(p["points"]) for p in x["pieces"]]).round(4), axis=0); poke, touch, slip, spin = (0, 0), 9, 0.0, 0.0
        for s in sides:
            skin = grip.skin(b, s); far = FAR.get(name) or grip.leaf(skin, x.get("flat", grip.CARD), np.zeros(3), np.eye(3)); root = b.of[s + "Hand"]; rel = np.einsum("tji,tj->ti", W[:, root], q[:, :3] - P[:, root])[i:j + 1]; lies = np.einsum("tji,tjk->tik", W[:, root], R)[i:j + 1]
            slip = max(slip, 1000 * float(np.linalg.norm(rel - rel[0], axis=1).max())); spin = max(spin, float(np.degrees(Rotation.from_matrix(lies @ lies[0].T).magnitude()).max()))
            for k in range(n):
                p = np.zeros_like(skin.points)
                for c, bone in enumerate(skin.bones):
                    T = W[k, b.of[bone]] @ b.world[b.of[bone]].T; p += skin.weights[:, c:c + 1] * ((skin.points @ b.hand[s].T + b.at(s + "Hand") - b.at(bone)) @ T.T + P[k, b.of[bone]])
                d = far((p - q[k, :3]) @ R[k]); poke = max(poke, (round(-1000 * float(d.min()), 2), round(k / 30, 2)))
                if i + 3 <= k <= j - 3:
                    touch = min(touch, sum(d[skin.of(f)].min() < grip.TOUCH for f in (*grip.FINGERS, "Thumb")))
        step = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) * 1000; r.update(**({"flat": True} if "flat" in x else {}), poke=poke, touch=touch, slip=[round(slip, 2), round(spin, 2)], jump=round(max([float(step[max(0, k - 1):k + 1].max()) for k in ([i] if i else []) + ([j] if j < n - 1 and not w else [])] or [0]), 2))
        sunk, gap, body = 0.0, None, 0.0
        for k in range(n):
            at = points @ R[k].T + q[k, :3]
            for _, pts, sh in solid:
                d = sh.deep(pts[k], at, signed=True)[0]; sunk = max(sunk, 1000 * float(d.max(initial=0)))
                if (k == 0 and i or k == n - 1 and j < n - 1) and (d < 0).any():
                    gap = min(gap if gap is not None else 99, round(-1000 * float(d[d != 0].max()), 2))
            if k % 2 == 0:
                full = worn.all_posed(P, W, k, kept)
                for what, sh in list(worn.shells[sides[0]].items()):
                    if what != "other arm" or who != "both":
                        body = max(body, 1000 * float(sh.deep(full, at)[0].max()))
        r.update(sunk=round(sunk, 2), gap=gap, **{"in body": round(body, 2)})
    return out


def wrong(told):
    """What is not good enough, in words."""
    out = [f"{s} hand {k} {v[0]} mm @{v[1]}s" for s, x in told["hands"].items() for k, v in x.items() if v[0] > 1]
    for name, r in told.items():
        if isinstance(r, dict) and "unknown" in r:
            out.append(f"{name} is not measured")
        if isinstance(r, dict) and "poke" in r:
            out += [f"{name} {k}" for k, bad in (("poke", r["poke"][0] > 2), ("touch", r["touch"] < (2 if name == "card" or r.get("flat") else 4)), ("slip", r["slip"][0] > 1 or r["slip"][1] > 1), ("jump", r["jump"] > 3), ("sunk", r["sunk"] > 1), ("gap", (r["gap"] or 0) > 1.5), ("in body", r["in body"] > 1)) if bad]
    return out + ([f"feet {told['feet']}"] if told["feet"] > 1 else []) + ([f"no foot on the floor for {told['aloft']} s"] if told.get("aloft") else []) + [f"{s} wrist {x}" for s, x in told["wrist"].items() if x > 45] + [f"{k} missed by {mm} mm" for k, (_, mm) in told["met"].items() if mm > 2]


def main(argv):
    only = argv[argv.index("--only") + 1:] if "--only" in argv else []; argv = argv[:argv.index("--only")] if only else argv; worn = clear.Worn.read(argv[0]); clips = json.loads(Path(argv[1]).read_text())["clips"]; other = (clear.Worn.read(argv[2]), json.loads(Path(argv[3]).read_text())["clips"]) if len(argv) > 3 else None
    for name, c in clips.items():
        if not only or name in only:
            told = sure(worn, c, (other[0], other[1][c["partner"]["clip"]]) if other and "partner" in c else None); print(Path(argv[0]).stem, name, json.dumps(told, default=float), "\n   WRONG:" if wrong(told) else "\n   good", "; ".join(wrong(told)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
