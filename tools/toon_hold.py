"""
Puts a thing into a hand of ANY movement (a captured one, too): the fingers close on it until their own skin touches it, the wrist is kept from bending farther than a wrist goes, and the thing goes with the hand.

    from toon_moves import Body; from toon_hold import hold, told
    body = Body.read("somebody.glb")
    clip = hold(body, clip, "glass", "Right", 1.2, 4.0)     # seconds; `clip` = {"times", "turns": {bone: [[x, y, z, w]]}, "hips": [[x, y, z]]}, any frame rate
    told(body, clip)                                        # fingers that touch, deepest poke (mm), wrist (degrees), for each thing held

or  python tools/toon_hold.py BODY.glb CLIPS.json NAME THING SIDE START END OUT.json

THING: one of `THINGS` (a phone has no grip yet). What comes out has the same words as what went in, and `props` (small meshes, a track with one place a frame, by whom it is held) as our other movements.
The arm stays as it was captured: only the hand itself and its fingers are changed, and only from `lead` before `start` to `after` after `end`.
A thing for two hands is held by the one named: the other hand is not brought to it.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toon_grip as grip  # noqa: E402
import toon_things as things  # noqa: E402
from toon_moves import COCONUT, Body, gripped, ready, straw_of  # noqa: E402

BAR = lambda r: [things.tube(r, .30, color="#b98d5a")]  # noqa: E731
THINGS = {  # the grip, how far a place is from it (a flat thing: its size), its mesh
    "card": ("card", grip.CARD, things.card), "note": ("pinch", grip.NOTE, things.note), "wad": ("wad", grip.WAD, things.wad), "glass": ("glass", grip.cone(*grip.GLASS), lambda: things.glass(grip.GLASS)),
    "handle": ("handle", grip.bar(.0075), lambda: BAR(.0075)), "lever": ("lever", grip.bar(.010), lambda: BAR(.010)), "coconut": ("nut", grip.ball(COCONUT), lambda: things.coconut(COCONUT, straw_of(COCONUT)))}

NOT_GOOD = ("lever",)  # the thumb or a finger goes 2.2 mm into the bar on some hands; the limit is 2


def walked(body, clip):
    """Every bone's place and turn over time, from what is written in a movement."""
    P, W = {}, {}; t = len(clip["times"])
    for i, (n, j) in enumerate(zip(body.names, body.parent)):
        own = Rotation.from_quat(clip["turns"][n]).as_matrix() if n in clip["turns"] else np.tile(body.turn[i], (t, 1, 1))
        W[n] = own if j < 0 else W[body.names[j]] @ own; P[n] = np.array(clip["hips"], float) if j < 0 else P[body.names[j]] + np.einsum("tij,j->ti", W[body.names[j]], body.local[i])
    return P, W


def written(own):
    """Turns as the numbers of a clip, never jumping from one sign to the other."""
    q = Rotation.from_matrix(own).as_quat(); f = np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0); return np.round(q * np.concatenate([[1.0], np.cumprod(f)])[:, None], 5).tolist()


def between(a, b, u):
    """From turns `a` to turns `b`, by the share `u` (one a frame)."""
    return Rotation.from_rotvec(Rotation.from_matrix(b @ np.swapaxes(a, 1, 2)).as_rotvec() * u[:, None]).as_matrix() @ a


def hold(body, clip, thing, side, start, end, lead=.35, after=.35, limit=True):
    """The movement with `thing` in that hand from `start` to `end`: the hand opens to its measure on the way, closes on it, and lets it go."""
    what, _, mesh = THINGS[thing]; g = gripped(body, what, side); t = np.array(clip["times"], float); P, W = walked(body, clip); ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    on = ease((t - start + lead) / (.5 * lead)) * ease((end + after - t) / (.5 * after)); shut = ease((t - start + .5 * lead) / (.5 * lead)) * ease((end + .5 * after - t) / (.5 * after)); root = side + "Hand"; i = body.of[root]; H = body.hand[side]
    turn = W[root] @ body.world[i].T; fore = grip.unit(P[root] - P[side + "ForeArm"])
    if limit:  # no wrist bent farther than looks right, while it holds
        turn = between(turn, grip.eased(turn @ H, fore) @ H.T, on)
    out = {**clip, "turns": dict(clip["turns"])}; up = W[body.names[body.parent[i]]]; hand = turn @ body.world[i]; out["turns"][root] = written(np.swapaxes(up, 1, 2) @ hand)
    v = ready(g, .4)[None] * (1 - shut[:, None]) + g.shape[None] * shut[:, None]; now = {root: hand}
    for n, r in sorted(grip.digits(body, side, v).items()):
        above = body.names[body.parent[body.of[n]]]; old = np.swapaxes(W[above], 1, 2) @ W[n]; now[n] = turn @ r @ body.world[body.of[n]]; new = between(old, np.swapaxes(now[above], 1, 2) @ now[n], on); now[n] = now[above] @ new; out["turns"][n] = written(new)
    F = turn @ H; place, lies = P[root] + F @ g.at, F @ g.turn; a, z = (int(abs(t - x).argmin()) for x in (start, end)); track = np.array(things.rows(place, lies), float); track[:a], track[z:] = track[a], track[z]  # before and after it lies where it is taken and left
    name = thing if thing not in out.get("props", {}) else thing + "2"; out["props"] = {**out.get("props", {}), name: {"pieces": mesh(), "track": track.tolist(), "held": [[start, end, side.lower()]]}}; out["holds"] = [*out.get("holds", []), [name, thing, side, start, end]]; return out


def told(body, clip, many=9):
    """How well the things put in by `hold` are held, looked at in the movement as it is written: the skin of the hand goes with its bones and is measured against the thing where its track has it. The worst of `many` moments."""
    P, W = walked(body, clip); t = np.array(clip["times"], float); rows = []
    for name, thing, side, start, end in clip.get("holds", []):
        s = grip.skin(body, side); H = body.hand[side]; root = side + "Hand"; far = THINGS[thing][1]; touch, poke, who = 9, 0.0, []
        bend = np.degrees(grip.bend_of(W[root] @ body.world[body.of[root]].T @ H, grip.unit(P[root] - P[side + "ForeArm"])))[(t >= start) & (t <= end)]
        for x in np.linspace(start, end, many):
            i = int(abs(t - x).argmin()); F = W[root][i] @ body.world[body.of[root]].T @ H; q = np.array(clip["props"][name]["track"][i]); p = np.zeros_like(s.points)
            for k, b in enumerate(s.bones):
                T = W[b][i] @ body.world[body.of[b]].T; p += s.weights[:, k:k + 1] * ((s.points @ H.T + body.at(root) - body.at(b)) @ T.T + P[b][i])
            at, lies = F.T @ (q[:3] - P[root][i]), F.T @ Rotation.from_quat(q[3:]).as_matrix(); d = (grip.leaf(s, far, at, lies) if isinstance(far, tuple) else grip.placed(far, at, lies))((p - P[root][i]) @ F)
            on = [f for f in (*grip.FINGERS, "Thumb") if d[s.of(f)].min() < grip.TOUCH]; poke = max(poke, float(-d.min()) * 1000); touch, who = min((touch, who), (len(on), on), key=lambda r: r[0])
        rows.append({"thing": name, "hand": side, "touch": touch, "who": who, "poke_mm": round(poke, 2), "wrist_up_down": round(float(abs(bend[:, 0]).max())), "wrist_aside": round(float(abs(bend[:, 1]).max()))})
    return rows


def main(argv):
    glb, clips, name, thing, side, start, end, out = argv; body = Body.read(glb); data = json.loads(Path(clips).read_text()); clip = hold(body, data["clips"][name], thing, side, float(start), float(end))
    Path(out).write_text(json.dumps({**data, "clips": {**data["clips"], name: clip}})); print(json.dumps(told(body, clip)))


if __name__ == "__main__":
    main(sys.argv[1:])
