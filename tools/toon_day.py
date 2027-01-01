"""
What the movements of a day (`toon_serve`, `toon_street`, `toon_house`, `toon_talk`, `toon_outing`) share: they are made on a body and looked at on every picture as those of the shop are (`toon_sure`), with what is new about their things: a flat round plate, tongs with an arm that moves, a hand that leans. Those of the whole body (`toon_walk`) are measured in their own way (`checked`).

    python tools/toon_day.py OUT.json BODY.glb [NAME ...]          all of them, or those named: made, checked, written
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_things as things  # noqa: E402

TOUCH = {"document": 2, "plate": 4, "pick": 2, "tongs": 2, "drink": 4}  # the fewest fingers that hold it
PULL = 60.0  # m/s2: harder than this a hand jerks


def weighed(keys, call, aside=.035, tilt=.05, stoop=None):
    """`call()` with the weight going from leg to leg: `keys` [(second, from -1, the right leg, to 1, the left)]. The shoulders stay nearly over the feet. `stoop` [(second, radians)]: bent at the hips, which go back, on nearly straight legs: no half squat."""
    from toon_moves import track
    old = shop.solve

    def solve(b, length, hands, **k):
        t = np.arange(int(round(length * shop.FPS)) + 1) / shop.FPS; w = track(keys, t, .16)[:, 0]; s = track(stoop or [(0, 0)], t, .10)[:, 0]; hips = track(list(k.pop("hips")), t, .02); lean = track(list(k.pop("tilt")), t, .02)[:, 0]
        return old(b, length, hands, hips=[(x, (h[0] + aside * v, h[1] - .006 * v * v - (.16 * np.sin(q)) ** 2 / 1.5 - .004 * np.sin(q), h[2] - .16 * np.sin(q))) for x, h, v, q in zip(t, hips, w, s)], stoop=list(zip(t, s)), tilt=[(x, y + tilt * v) for x, y, v in zip(t, lean, w)], **k)
    shop.solve = solve
    try:
        return call()
    finally:
        shop.solve = old


def looked(worn, clip):
    """`toon_sure` on a movement of a day. Gives (what was measured, what is not good)."""
    import toon_clear as clear
    import toon_serve as serve
    import toon_sure as sure
    b = worn.body; s = grip.skin(b, "Right"); sure.FAR.update(document=grip.leaf(s, serve.DOCUMENT, np.zeros(3), np.eye(3)), plate=serve.disc_leaf(s, *serve.PLATE), pick=serve.pick_far, tongs=serve.arm_far, **({"drink": grip.cone(*clip["size"])} if "size" in clip else {}))
    told = sure.sure(worn, clip); wrong = [w for w in sure.wrong(told) if not w.endswith(" touch") and w != "pick gap"]  # the stick stands in what is on it
    wrong += [f"{name} without the thumb ({g.told['far']['Thumb']} mm)" for _, name, g, *_ in clip.get("grips", []) if name != "tongs" and "Thumb" not in g.told["who"]]  # what the thumb of the tongs is on is told below
    over = [1000 * serve.over_rim(b, g, clip["size"]) for _, name, g, *_ in clip.get("grips", []) if name == "drink"]; told.update({"thumb over the rim": round(over[0], 1)} if over else {}); wrong += [f"thumb {over[0]:.0f} over the rim"] if over and over[0] > 0 else []
    for name, few in TOUCH.items():
        if name in told and told[name]["touch"] < few:
            wrong.append(f"{name} held by {told[name]['touch']}")
    wrong += [f"{s} pull {v}" for s, v in told["pull"].items() if v > PULL]; told["wing"] = clip.get("wing", 0); wrong += [f"elbow {told['wing']} out"] if told["wing"] > 12 and "aims" not in clip else []; n = len(clip["times"])
    t_, own_, hips_ = clear.laid_out(b, clip); P, _ = clear.walk(b, own_, hips_); knee = 0.0  # one leans from the hips and the back, not into the knees
    for side in ("Left", "Right"):
        a, k, f = (P[side + x] if isinstance(P, dict) else P[:, b.of[side + x]] for x in ("UpLeg", "Leg", "Foot")); u, v = k - a, f - k; bend = np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))); knee = max(knee, *(float(bend[i:j + 1].max() - bend[0]) for i, j in sure.stands(clip, side, n)))  # a leg that steps bends as it likes
    told["legs"] = {"knee": round(knee, 1), "pelvis": round(1000 * float(np.array(hips_)[0, 1] - np.array(hips_)[:, 1].min()), 1)}; wrong += [f"{k} {v}" for (k, v), most in zip(told["legs"].items(), (15, 30)) if v > most]
    if "plate" in clip["props"]:
        up = np.degrees(np.arccos(np.clip(Rotation.from_quat(np.array(clip["props"]["plate"]["track"], float)[:, 3:]).as_matrix()[:, 1, 1], -1, 1))); told["tilted"] = {"on the way": round(float(up.max()), 1)}; wrong += [f"plate tilted {up.max():.1f}"] if up.max() > 8 else []
    if "drink" in clip["props"]:  # upright on the way, straight where it stands
        up = np.degrees(np.arccos(np.clip(Rotation.from_quat(np.array(clip["props"]["drink"]["track"], float)[:, 3:]).as_matrix()[:, 1, 1], -1, 1))); told["tilted"] = {"on the way": round(float(up.max()), 1), "standing": round(float(up[-1]), 1)}; wrong += [f"tilted {k} {v}" for k, v in told["tilted"].items() if v > (12 if k == "on the way" else 1.5)]
    if "jaw" in clip["props"]:  # the arm of the tongs that the thumb moves, and what it goes into
        p, F = clip["at"]["Right"]; q = np.array(clip["props"]["jaw"]["track"], float); R = Rotation.from_quat(q[:, 3:]).as_matrix(); thumb = s.of("Thumb"); far = [serve.arm_far((s.posed(clip["shape"]["Right"][i]) - F[i].T @ (q[i, :3] - p[i])) @ (F[i].T @ R[i])) for i in range(n)]
        told["jaw"] = {"poke": round(-1000 * min(float(d.min()) for d in far), 2), "thumb off": round(1000 * max(float(d[thumb].min()) for d in far), 2)}; wrong += [f"jaw {k} {v}" for k, v in told["jaw"].items() if v > 2]
        t, own, hips = clear.laid_out(b, clip); solid = clear.around(things.fine(clip, clear.SOLID), n, t); points = np.unique(np.concatenate([np.array(x["points"]) for x in things.fine({"props": {"jaw": clip["props"]["jaw"]}}, ("jaw",), .02)["props"]["jaw"]["pieces"]]).round(4), axis=0); sunk = 0.0
        for what in ("tongs", "jaw"):
            r = np.array(clip["props"][what]["track"], float); T = Rotation.from_quat(r[:, 3:]).as_matrix()
            for i in range(n):
                for _, pts, sh in solid:
                    sunk = max(sunk, 1000 * float(sh.deep(pts[i], points @ T[i].T + r[i, :3])[0].max(initial=0)))
        told["jaw"]["sunk"] = round(sunk, 2); wrong += [f"tongs in things {sunk:.1f}"] if sunk > 2 else []
        loaf = np.array(clip["props"]["bread"]["track"], float); shape = np.concatenate([np.array(x["points"]) for x in clip["props"]["bread"]["pieces"]]); told["bread"] = {}
        for word, i in (("in the tray", 0), ("in the bag", n - 1)):  # how far above what it lies on (below nought: sunk in it), told straight down
            at = shape @ Rotation.from_quat(loaf[i, 3:]).as_matrix().T + loaf[i, :3]; under = [float((at[near, 1] - y).min()) for x in clip["props"]["table"]["pieces"] for p_ in [np.array(x["points"]) + clip["props"]["table"]["track"][0][:3]] if len(p_) == 8 for lo, hi, y in [(p_.min(0), p_.max(0), p_[:, 1].max())] for near in [(at[:, 0] > lo[0]) & (at[:, 0] < hi[0]) & (at[:, 2] > lo[2]) & (at[:, 2] < hi[2])] if near.sum() > len(at) / 2]
            told["bread"][word] = round(1000 * min(under), 2); wrong += [f"bread {word} {told['bread'][word]}"] if abs(told["bread"][word]) > 3 else []
    if "laid" in clip:
        side, a, z = clip["laid"]; i, j = int(round(a * 30)), int(round(z * 30)); s = grip.skin(b, side); p, F = clip["at"][side]; low = [float((s.posed(clip["shape"][side][k]) @ F[k].T + p[k])[:, 1].min()) - shop.TOP for k in range(i, j + 1)]
        slip = float(np.linalg.norm(p[i:j + 1] - p[i], axis=1).max()); told["laid"] = {"over the counter": [round(1000 * min(low), 2), round(1000 * max(low), 2)], "slip": round(1000 * slip, 2)}; wrong += ["hand off the counter"] if max(low) > .003 else []; wrong += [f"hand slips {1000 * slip:.1f}"] if slip > .001 else []
    return told, wrong


def all_moves():
    import toon_house
    import toon_outing
    import toon_serve
    import toon_street
    import toon_talk
    import toon_walk
    return {**toon_serve.SERVE, **toon_street.STREET, **toon_house.HOUSE, **toon_talk.TALK, **toon_outing.OUTING, **toon_walk.WALK}


def walked(b, clip):
    """`toon_walk.looked`, and what of it is not good: an arm deeper than the loose cloth gives way, a leg in the other, one too short for its foot, a jerk, a seat not met."""
    import toon_walk as walk
    told = walk.looked(b, clip); seat = told.get("seat", {}); bag = told.get("told", {}).get("bag in legs", 0)
    wrong = [f"{s} arm {v} mm in" for s, v in told.get("arms", {}).items() if v > 1000 * walk.LIES] + [f"legs {told['legs']} mm in each other"] * bool(told.get("legs", 0) > 1.5) + [f"leg {told['over']} mm short"] * bool(told["over"] > 2) + [f"{n} pull {v}" for n, v in told["pull"].items() if "Foot" not in n and v > PULL] + [f"bag {bag} in the legs"] * bool(bag > 1)
    wrong += [f"seat {v}" for v in seat.get("on it", ()) if abs(v + 1000 * walk.PRESSED) > 3] + [f"in the seat {-v}" for v in [seat.get("off it") or 0] if v < -1]; return told, wrong


def checked(worn, name, clip):
    """A movement looked at in the way of its kind: (what was measured, what is not good)."""
    import toon_walk
    return walked(worn.body, clip) if name in toon_walk.WALK else looked(worn, clip)


def carries(name):
    """What is written of a movement. (`turned` is a turn of the person in `toon_walk` alone, elsewhere a measure.)"""
    import toon_walk
    return toon_walk.KEPT if name in toon_walk.WALK else tuple(dict.fromkeys((*shop.KEPT, "face", "feet", "size", "angle", "laid", "aims")))


def faced(b, clip):
    """The movement with the face of somebody at ease, and over it whatever it tells itself (`toon_faces.given`)."""
    import toon_faces
    return toon_faces.given(b, clip)


def main(argv, moves=None):
    import time

    import toon_clear as clear
    moves = moves or all_moves(); out, glb, *names = argv; worn = clear.Worn.read(glb); b = worn.body; b.worn = worn; clips = {}; who = Path(glb).stem.split("-")[0]; shop.at_rest(b)
    for n in names or moves:
        start = time.time(); c = moves[n](b); told, wrong = checked(worn, n, c); c = faced(b, c); clips[n] = {k: c[k] for k in carries(n) if k in c}; clips[n]["told"], clips[n]["wrong"] = told, wrong
        print(who, n, f"{time.time() - start:.0f}s", json.dumps({**told, **{k: c[k] for k in ("missed", "low", "leans", "way") if k in c}}, default=lambda o: o.tolist()), [(g[1], g[2].told) for g in c.get("grips", [])], "\n   " + who, n, "WRONG: " + "; ".join(wrong) if wrong else "good", flush=True)
        Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=lambda o: o.tolist()))


if __name__ == "__main__":
    main(sys.argv[1:])
