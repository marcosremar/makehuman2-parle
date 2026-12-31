"""
`toon_clear` only where it is needed: the stretches of a movement in which a hand is in something are solved by themselves and eased in and out; all the rest stays as it was.

    python tools/toon_windows.py BODY.glb CLIPS.json OUTDIR [--part K/N] [--runs MEASURED.json] [NAME ...]      a file each; what is there already is left alone

A stretch that still has something in something afterwards is solved once more with more room round it. What fails then is told as failing.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402

EASE, FINE = 10, .001  # pictures (a third of a second) in which a change comes and goes; how deep is still the noise of measuring
WORTH = .006  # so deep (m) something must be for a stretch to be opened round it, after `toon_arms.repaired`: a sleeve that lies on the side for a whole movement is no reason to solve all of it
ARM = ("Arm", "ForeArm", "Hand")


def hits(worn, P, W, frames, things=(), step=3):
    """How deep the arms are at the worst (m), picture by picture: every third one, and all of them near something."""
    deep = np.zeros(len(P)); done = set(); lo, hi = frames[0], frames[-1]; new = sorted(set(range(lo, hi + 1, step)) | {hi})
    while new:
        kept = {}
        for s in clear.SIDES:
            for i, rows in clear.looked(worn, P, W, s, new, things, kept).items():
                deep[i] = max(deep[i], max(float(r[2].max()) for r in rows))
        done |= set(new); new = sorted({j for i in new if deep[i] > .0005 for j in range(max(lo, i - 3), min(hi, i + 3) + 1)} - done)
    return deep


def windows(deep, room, over=FINE):
    """[(from, to)] round what is too deep (deeper than `over`, m), those that meet made one."""
    out = []; m = len(deep)
    for i in np.flatnonzero(deep > over):
        a, z = max(0, i - room), min(m - 1, i + room)
        if out and a <= out[-1][1] + 6:
            out[-1][1] = max(out[-1][1], z)
        else:
            out.append([a, z])
    return [tuple(map(int, w)) for w in out]


def share(deep, a, z, go, loop, wide=1):
    """How much of the change each picture from `a` to `z` gets: all of it where something was wrong, and back to nothing beside it, slower the farther (`go`, m) the hand was led."""
    m = len(deep); bad = np.flatnonzero(deep > (1.5 * FINE if deep.max() > 1.5 * FINE else FINE)); i = np.arange(a, z + 1); far = abs(i[:, None] - bad); far = (np.minimum(far, m - 1 - far) if loop else far).min(1); room = wide * np.clip(np.ceil(clear.RATE * np.sqrt(1.92 * go)), EASE, 3 * EASE); u = np.clip(1 - (far - 6) / room, 0, 1); return gaussian_filter1d(u ** 3 * (10 - 15 * u + 6 * u ** 2), 2.5, mode="nearest")  # no corner half way between two of them


def written(own):
    q = Rotation.from_matrix(own).as_quat(); f = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0); return np.round(q * np.concatenate([[1.0], np.cumprod(f)])[:, None], 5).tolist()


def quiet(deep, over=FINE):
    """The picture of a loop that is farthest from anything wrong: where to cut it open. Its last picture is the first one again."""
    n = len(deep) - 1; bad = np.flatnonzero(deep > over) % n; i = np.arange(n); far = abs(i[:, None] - bad); return int(np.minimum(far, n - far).min(1).argmax())


def solved(worn, clip, over=FINE):
    """The movement with its hands out of everything, and what was done. The very same movement when nothing was wrong. `over`: only round what is deeper than this (m) a stretch is opened, and nothing less makes it a wider one."""
    b, of = worn.body, worn.body.of; t, own, hips = clear.laid_out(b, clip); m = len(t); P, W = clear.walk(b, own, hips); things = clear.around(clip, m, t); deep = hits(worn, P, W, range(m), things, 1); was = 1000 * float(deep.max())
    if was <= 1000 * over:
        return clip, {"before": round(was, 1), "after": round(was, 1), "windows": 0}
    if m < 3:  # one that stands still, as a movement of a few pictures all alike
        long = {**clip, "times": (np.arange(9) / clear.RATE).tolist(), "hips": [clip["hips"][0]] * 9, "turns": {n: [q[0]] * 9 for n, q in clip["turns"].items()}}; got, told = solved(worn, long, over)
        return clip if got is long else {**clip, "turns": {n: [q[4]] * len(clip["times"]) for n, q in got["turns"].items()}, "hips": [got["hips"][4]] * len(clip["times"])}, told
    loop = bool(m > 9 and np.linalg.norm((P[0] - P[0, 0]) - (P[-1] - P[-1, 0]), axis=1).max() < .02); arms = [of[s + n] for s in clear.SIDES for n in ARM]; names = {n for n in clip["turns"] if n in of} | {s + n for s in clear.SIDES for n in ARM + tuple(h for *_, h in clear.HELPERS) if s + n in of}
    roll = quiet(deep, over) if loop and max(deep[:EASE + 3].max(), deep[-EASE - 3:].max()) > over else 0; turned = lambda x, k: np.concatenate([np.roll(x[:-1], -k, axis=0), x[k:k + 1]]) if k else x; own_, hips_, deep = (turned(x, roll) for x in (own, hips, deep))
    new = own_.copy(); P_ = clear.walk(b, own_, hips_)[0]; tries = {}; now, seen = deep.copy(), np.zeros(m, bool); told = []; todo = [(w, EASE) for w in windows(deep, EASE + 2, over)]; count = 0
    for _ in range(2):
        while todo:
            (a, z), room = todo.pop(0); count += 1; n = z - a + 1; whole = a == 0 and z == m - 1; cut = slice(a, z + 1); part = {"times": (np.arange(n) / clear.RATE).tolist(), "hips": hips_[cut].tolist(), "turns": {x: written(own_[cut, of[x]]) for x in names}}
            got, r = clear.clear(worn, part, loop=loop if whole else False); free = clear.laid_out(b, got)[1]; up = np.clip(np.arange(n) / room, 0, 1); up = up ** 3 * (10 - 15 * up + 6 * up ** 2); u = (up if a else 1) * (up[::-1] if z < m - 1 else np.ones(n)); go = max(float(np.linalg.norm((lambda p: p[:, of[s + "Hand"]] - p[:, 0])(clear.walk(b, free, hips_[cut])[0]) - P_[cut][:, of[s + "Hand"]] + P_[cut][:, 0], axis=1)[deep[cut] > 1.5 * FINE].max(initial=0)) for s in clear.SIDES); u = np.minimum(u, share(deep, a, z, go, loop, tries.get((a, z), 1))); new[cut] = own_[cut]
            for i in arms:
                old = own_[cut, i]; new[cut, i] = Rotation.from_rotvec(Rotation.from_matrix(free[:, i] @ np.swapaxes(old, 1, 2)).as_rotvec() * u[:, None]).as_matrix() @ old
            new[cut] = clear.helped(b, new[cut])
            P1, W1 = clear.walk(b, new, hips_); now[a:z + 1] = hits(worn, P1, W1, range(a, z + 1), (), 1)[a:z + 1]; seen[a:z + 1] = True; left = 1000 * float(now[a:z + 1].max()); again = left > max(1.5, 1000 * over) and (tries.get((a, z), 1) < 9 if whole else room == EASE); told.append({"from": a, "to": z, "mm": round(left, 1), "again": again, **{k: r[k] for k in ("moved", "jerk_added", "gap", "apart", "slid", "off") if k in r}})
            if again:
                to = (max(0, a - 15), min(m - 1, z + 15)); tries[to] = 9 if whole else 2; todo.insert(0, (to, 2 * EASE))  # at the last one and the same change for the whole of it
        P1, W1 = clear.walk(b, new, hips_)
        for s in clear.SIDES:  # and once every picture outside of them
            for i, rows in clear.looked(worn, P1, W1, s, np.flatnonzero(~seen), () if roll else things).items():
                now[i] = max(now[i], max(float(r[2].max()) for r in rows))
        deep = np.where(seen, deep, np.maximum(deep, now)); todo = [(w, EASE) for w in windows(np.where(seen, 0, now), EASE + 2, over)]  # what is over within two pictures shows only now
        if not todo:
            break
    after = now
    new, own_, hips_ = (turned(x, (m - 1 - roll) % (m - 1)) if roll else x for x in (new, own_, hips_)); P1, W1 = clear.walk(b, new, hips_); go = [P1[:, of[s + "Hand"]] - P[:, of[s + "Hand"]] for s in clear.SIDES]; most = lambda p: round(float(max(np.degrees(clear.bend(p, of, s)).max() for s in clear.SIDES)), 1)
    return {**clip, "times": np.round(t, 4).tolist(), "hips": np.round(hips_, 5).tolist(), "turns": {**clip["turns"], **{x: written(new[:, of[x]]) for x in names}}}, {
        "before": round(was, 1), "after": round(1000 * float(after.max()), 1), "bad_pictures": int((after > .0015).sum()), "moved": round(1000 * max(float(np.linalg.norm(g, axis=1).max()) for g in go), 1), "jerk_added": round(max(float(np.linalg.norm(np.diff(g, 2, axis=0), axis=1).max(initial=0)) for g in go) * clear.RATE ** 2, 1), "wrist_most": [most(P), most(P1)], "windows": count, "solved_s": round(sum(w["to"] - w["from"] + 1 for w in told) / clear.RATE, 1), "each": told}


def repaired(worn, clip, name="", over=.010):
    """The step after `toon_arms.repaired`: only a movement that still has an arm deeper than `over` in something is worth a minute."""
    t, own, hips = clear.laid_out(worn.body, clip); P, W = clear.walk(worn.body, own, hips); deep = float(hits(worn, P, W, range(len(t)), clear.around(clip, len(t), t), 2).max(initial=0))
    if deep <= over:
        return clip, {"deep": round(1000 * deep, 1)}
    new, told = solved(worn, clip, min(over, WORTH)); return (new, told) if told["after"] < 1000 * deep - 1 else (clip, {"deep": round(1000 * deep, 1), "kept": told["after"]})


def main(argv):
    part, runs = (0, 1), None
    for word in ("--part", "--runs"):
        if word in argv:
            i = argv.index(word); v = argv[i + 1]; argv = argv[:i] + argv[i + 2:]; part, runs = (tuple(map(int, v.split("/"))), runs) if word == "--part" else (part, json.loads(Path(v).read_text()))
    glb, clips, out, *names = argv; out = Path(out); out.mkdir(parents=True, exist_ok=True); src = json.loads(Path(clips).read_text())["clips"]; worn = None
    for name in (names or sorted(src, key=lambda c: src[c]["times"][-1]))[part[0]::part[1]]:
        f = out / f"{name}.json"
        if f.exists() or runs and runs[name]["mm"] <= 1000 * FINE:
            continue
        worn = worn or clear.Worn.read(glb); start = time.time()
        try:
            new, told = solved(worn, src[name])
        except Exception as e:
            print("BROKEN", Path(glb).stem, name, repr(e), flush=True); continue
        told["s"] = round(time.time() - start); g = f.with_suffix(".tmp"); g.write_text(json.dumps({"told": told, "clip": None if new is src[name] else new}, separators=(",", ":"))); os.replace(g, f); print(Path(glb).stem, name, json.dumps(told), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
