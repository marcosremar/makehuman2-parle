"""
Who stands, stands: the knees nearly straight, the hips over the feet. The recordings stand with their knees bent by 15 to 30 degrees all the time; on somebody slim that is hardly seen, with a belly or a big seat it is a crouch.

    from toon_stand import repaired
    clip, told = repaired(worn, clip, name)     # worn = toon_clear.Worn; the very same clip when nobody in it stands so

or  python tools/toon_stand.py BODY.glb CLIPS.json OUT.json [NAME ...]

Only the part of the bend that is always there is taken out: the hips rise until the straighter knee has its `KNEE` degrees at rest and come forward over the feet. How the bend changes stays as it was, only near the straight leg it
is held (`held`), so that no knee snaps. The feet stay where they stand, to the hair; trunk, head and arms ride on the pelvis with all their turns, so that nobody leans or arches their back more than before.

It is done where both feet stand still and the trunk is upright, and goes over softly to what is before and after (a step, a walk, a stoop, a squat). Left alone are: who walks or sits, who stands well, who bends the knees much
and lively (a dance), and who has a hand on a thigh or on something that stands still, for that would lose it.

Hips that go so far to the side that the body is past the middle of the foot there come back over the feet (`BESIDES`): with both soles on the floor that is a fall, and no weight on one leg.

Feet that look outwards like those of a duck are brought in by a part, with the knees, about the ankles.

told: "knees" [was, is] degrees of the straighter knee at rest, "up", "ahead" and "aside" (at most) mm the hips went, "in" {side: degrees a foot was brought in}, "for" the share of the time. Or {"left": why}.

License information: data/licenses/makehuman_license.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter1d
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import toon_clear as clear  # noqa: E402
import toon_seat as seat  # noqa: E402
import toon_smooth  # noqa: E402
from toon_moves import unit  # noqa: E402

RATE, SIDES = clear.RATE, clear.SIDES
UP = np.array([0.0, 1.0, 0.0])
# What a knee is bent (degrees) by who stands at ease; more, one after the other, when the leg would tremble so. No knee gets straighter than `LEAST`, and near that it goes slower and slower, begun so many degrees before.
KNEE, LEAST, SOON = (7.0, 9.0, 12.0, 16.0), 5.0, 2.0
# Who has a knee that is bent by no more than this over `KNEE` stands well. Who bends both by more than `CROUCH` at rest, or by so much more and less most of the time, means it.
WELL, CROUCH, LIVELY = 3.0, 45.0, 32.0
# So bent (degrees) a knee begins to be that of who goes down, and then nothing is taken out any more; the same for a trunk that bends over.
SQUATS, STOOPS = (40.0, 85.0), (22.0, 42.0)
# How far the hips are before the ankles, in lengths of the leg (there they are over the middle of the feet), and the farthest they are brought.
OVER, FARTHEST = 0.038, 0.06
# So far to the side of the middle between the ankles the hips go as they like, and there it ends (in halves of the way between the ankles); less than `HARDLY` (m) of it is not worth a change.
BESIDES, HARDLY = (0.5, 0.75), 0.006
# A foot that goes no faster than this (m/s) and carries so much of what it can stands still. So long (s) both do it at least; feet that are shifted for no longer than that and go no farther and no higher (m) are a part of standing.
STILL, CARRIES, LONG, STEP, NEAR, RISE = 0.12, 0.5, 0.8, 2.0, 0.25, 0.10
# Over so long (s) it goes from one to the other.
SOFT = 0.8
# From here on (degrees) feet look outwards like a duck's, and this part of what is over it stays.
DUCK, STAYS = 25.0, 0.4
# A hand lies on a thigh so near to its middle (in lengths of the thigh), from here on down it. It holds on to something when it stays within so much (m) for a second while the chest goes by more than that.
THICK, DOWN, HOLDS, SWAYS = 0.36, 0.35, 0.012, 0.04


def degrees(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def eased(u):
    return seat.eased(np.asarray(u, float))


def going(v, first, last):
    """1 up to `first`, nothing from `last` on."""
    return 1 - eased((v - first) / (last - first))


class Pose:
    """The places and turns of a movement and what is asked of them, picture by picture."""

    def __init__(self, worn, own, hips):
        self.worn, self.body, self.own = worn, worn.body, own; body = self.body; self.P, self.W = clear.walk(body, own, hips); self.long = {s: (body.long(s + "UpLeg", s + "Leg"), body.long(s + "Leg", s + "Foot")) for s in SIDES}
        self.knee = {s: degrees(unit(self.at(s + "Leg") - self.at(s + "UpLeg")), unit(self.at(s + "Foot") - self.at(s + "Leg"))) for s in SIDES}; self.ahead = seat.ahead(self.W, body)
        rest = unit(body.at("Neck") - body.at("Hips")); trunk = unit(self.at("Neck") - self.at("Hips")); self.stoops = degrees(trunk, rest[2] * self.ahead + rest[1] * UP)

    def at(self, bone):
        return self.P[:, self.body.of[bone]]

    def since(self, bone):
        k = self.body.of[bone]; return self.W[:, k] @ self.body.world[k].T


def stands(pose, loop=False):
    """In which pictures somebody stands on both feet, or shifts them a little before, after or between."""
    ends = seat.feet(pose.worn, pose.P, pose.W); high = np.array([[e[:, 1] for e in ends[s]] for s in SIDES]); carries = seat.carried(ends, high.min((0, 1))); m = len(pose.P); on = pose.stoops < STOOPS[1]
    for k, s in enumerate(SIDES):
        on &= np.any([(carries[k, j] > CARRIES) & (np.linalg.norm(seat.speed(e)[:, [0, 2]], axis=1) < STILL) for j, e in enumerate(ends[s])], axis=0)
    twice = np.concatenate([on[:-1], on]) if loop and not on.all() else on; n = len(twice); out = np.zeros(n, bool)  # (what goes round is looked at twice, so that a step over its end is one)
    for a, z in seat.runs(twice, min(LONG * RATE, m)):
        out[a:z + 1] = True
    places = [ends[s][1] for s in SIDES] + [seat.middle(pose.P, pose.body.of)]
    for a, z in seat.runs(~out) if out.any() else ():
        i = np.arange(max(a - 1, 0), min(z + 2, n)) % (m - 1 if n > m else m)
        if z - a < STEP * RATE and all(np.linalg.norm(np.ptp(p[i][:, [0, 2]], axis=0)) < NEAR for p in places) and max(np.ptp(p[i][:, 1]) for p in places[:2]) < RISE and pose.stoops[i].max() < STOOPS[1]:
            out[a:z + 1] = True
    if n > m:
        out = out[:m - 1] | out[m - 1:-1]; out = np.append(out, out[0])
    return out


def share(on, loop):
    """How much of it is done in each picture: all where they stand, and at the ends of that softly nothing."""
    if on.all():
        return np.ones(len(on))
    n = int(SOFT * RATE / 2); wide = np.concatenate([on[:-1], on, on[1:]]) if loop else np.pad(on, len(on), mode="edge"); wide = binary_erosion(np.pad(wide, n, mode="edge"), np.ones(2 * n + 1, bool))[n:-n]
    first = len(on) - (1 if loop else 0); return gaussian_filter1d(wide.astype(float), SOFT * RATE / 6, mode="nearest")[first:first + len(on)]


def holds_on(pose, on):
    """Why a movement is better left alone: a hand that lies on a thigh, or on something that stands still. None when neither does."""
    of, second = pose.body.of, RATE
    for s in SIDES:
        if s + "Hand" not in of:
            continue
        hand = pose.at(s + "Hand"); palm = (hand + pose.at(s + "HandMiddle1")) / 2 if s + "HandMiddle1" in of else hand
        for t in SIDES:
            hip, knee = pose.at(t + "UpLeg"), pose.at(t + "Leg"); long_ = pose.long[t][0]; along = unit(knee - hip); down = ((palm - hip) * along).sum(1) / long_; off = palm - hip - (down * long_)[:, None] * along
            lies = on & (down > DOWN) & (down < 1.1) & (np.linalg.norm(off, axis=1) < THICK * long_) & ((off * pose.ahead).sum(1) > .75 * np.linalg.norm(off, axis=1))
            if seat.runs(lies, RATE // 3):
                return "a hand on a thigh"
        chest = pose.at("Spine2")
        for a in range(0, len(on) - second, second // 3):
            if on[a:a + second].all() and np.linalg.norm(np.ptp(palm[a:a + second], axis=0)) < HOLDS and np.linalg.norm(np.ptp(chest[a:a + second], axis=0)) > SWAYS:
                return "a hand on something"
    return None


def held(bend, rest, knee):
    """The bend of a knee that is `rest` degrees at rest with that made `knee`: what it changes stays, but it comes no nearer to the straight leg than `LEAST`, and to that slower and slower."""
    begins = SOON * np.log(np.expm1((knee - LEAST) / SOON)); return LEAST + SOON * np.logaddexp(0, (bend - rest + begins) / SOON)


def reach(long_, bend):
    """How far an ankle is from its hip in a leg bent so (degrees)."""
    a, b = long_; return np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(bend)))


def back_over(pose):
    """How far (m) the hips have to go to their left in each picture to be over the feet again."""
    left = np.cross(UP, pose.ahead); a, b = pose.at("LeftFoot"), pose.at("RightFoot"); half = float(np.median(np.abs(((a - b) * left).sum(1)))) / 2; off = ((seat.middle(pose.P, pose.body.of) - (a + b) / 2) * left).sum(1)
    first, most = (max(share_ * half, .02 + .01 * k) for k, share_ in enumerate(BESIDES)); far = np.abs(off); return np.sign(off) * np.where(far > first, first + (most - first) * np.tanh((far - first) / (most - first)) - far, 0)


def raised(pose, much, rest, knee, ahead, aside=0.0):
    """Where the hips go (pictures, 3): `ahead` metres forward and `aside` to their left, and up until the leg that is stretched first is bent as it shall be. `much`: how much of it in each picture, `rest`: {side: how a knee is bent at rest}."""
    by = ahead * pose.ahead + np.reshape(aside, (-1, 1)) * np.cross(UP, pose.ahead); ups = []; down = going(np.minimum(*pose.knee.values()), *SQUATS)
    for s in SIDES:
        bend = pose.knee[s]; new = np.minimum(bend, bend + (held(bend, rest[s], knee) - bend) * down) if rest[s] > knee else bend
        hip = pose.at(s + "UpLeg") + by; far = pose.at(s + "Foot") - hip; ups.append(np.sqrt(np.maximum(reach(pose.long[s], new) ** 2 - (far[:, [0, 2]] ** 2).sum(1), 1e-6)) + far[:, 1])
    soft = .001; up = -soft * np.logaddexp(-ups[0] / soft, -ups[1] / soft); return much[:, None] * (by + up[:, None] * UP)


def legged(pose, by, inward):
    """The own turns of all bones and the places of the hips, once these went so far (`by`): the ankles stay, the knees keep their plane, the soles their lie. `inward`: {side: degrees foot and knee are turned in}."""
    body, of, own = pose.body, pose.body.of, pose.own.copy(); T = lambda m: np.swapaxes(m, 1, 2)
    for s in SIDES:
        hip, knee, ankle = (pose.at(s + n) for n in ("UpLeg", "Leg", "Foot")); up, low, foot = (of[s + n] for n in ("UpLeg", "Leg", "Foot")); a, b = pose.long[s]; goal = ankle - by; far = np.clip(np.linalg.norm(goal - hip, axis=1), abs(a - b) + 1e-4, (a + b) * .9998)
        bend = np.arccos(np.clip((far * far - a * a - b * b) / (2 * a * b), -1, 1)); axis = np.cross(knee - hip, ankle - knee); size = np.linalg.norm(axis, axis=1, keepdims=True) / (a * b); axis = np.where(size > .02, axis / np.maximum(size * a * b, 1e-9), pose.since(s + "UpLeg") @ [1.0, 0, 0])
        shin = Rotation.from_rotvec(axis * (bend - np.radians(pose.knee[s]))[:, None]).as_matrix(); leg = clear.least(unit(knee + np.einsum("tij,tj->ti", shin, ankle - knee) - hip), unit(goal - hip)); turn = np.radians(-inward[s] if s == "Left" else inward[s])
        leg = Rotation.from_rotvec(-turn[:, None] * unit(goal - hip)).as_matrix() @ leg; thigh, shank, sole = leg @ pose.W[:, up], leg @ shin @ pose.W[:, low], Rotation.from_rotvec(turn[:, None] * UP).as_matrix() @ pose.W[:, foot]
        own[:, up], own[:, low], own[:, foot] = T(pose.W[:, body.parent[up]]) @ thigh, T(thigh) @ shank, T(shank) @ sole
    return own, pose.P[:, 0] + by


def shaken(body, own, loop):
    """How far the worst picture of a joint of the legs is over what `toon_smooth` lets through (1: just as much as that)."""
    return max(float(toon_smooth.faults(toon_smooth.signed(Rotation.from_matrix(own[:, body.of[s + n]]).as_quat()), loop)[0].max()) for s in SIDES for n in ("UpLeg", "Leg", "Foot"))


def outwards(pose, on):
    """{side: how far (degrees) a foot looks outwards from where the hips look, while they stand}."""
    out = {}
    for s, sign in zip(SIDES, (1, -1)):
        v = pose.since(s + "Foot") @ [0, 0, 1.0]; out[s] = sign * float(np.median(np.degrees(np.arctan2(np.cross(pose.ahead, v)[:, 1], (pose.ahead * v).sum(1)))[on]))
    return out


def repaired(worn, clip, name=""):
    """The movement of who stands with the knees nearly straight and the hips over the feet, and what was done. The very same clip when there was nothing to do."""
    body = worn.body
    if "speed" in clip or len(clip["times"]) < 2:  # (who walks: `toon_steps` has told it)
        return clip, {}
    t, own, hips = clear.laid_out(body, clip); pose = Pose(worn, own, hips); ends = np.concatenate([own[[0, -1]].reshape(2, -1), 9 * hips[[0, -1]]], axis=1); loop = bool(abs(ends[0] - ends[1]).max() < .05); on = stands(pose, loop)
    if len(t) < 5 or not on.any() or seat.sits(worn, pose.P, pose.W).any():
        return clip, {}
    rest = {s: float(np.median(bend[on])) for s, bend in pose.knee.items()}; lively = max(float(np.ptp(np.percentile(bend[on], (10, 90)))) for bend in pose.knee.values())
    beside = back_over(pose); beside = beside if np.abs(beside[on]).max() > HARDLY else 0 * beside; well = min(rest.values()) <= KNEE[0] + WELL
    if well and not beside.any():
        return clip, {}
    why = "they crouch" if min(rest.values()) > CROUCH else "the knees are lively" if lively > LIVELY else "things around" if any(k in clear.SOLID for k in clip.get("props", {})) else holds_on(pose, on)
    if why:
        return clip, {"left": why}
    much = share(on, loop) * going(pose.stoops, *STOOPS); of = body.of
    long_ = np.mean([sum(v) for v in pose.long.values()]); feet = (pose.at("LeftFoot") + pose.at("RightFoot")) / 2; ahead = float(np.clip(OVER * long_ - np.median(((seat.middle(pose.P, of) - feet) * pose.ahead).sum(1)[on]), 0, 0 if well else FARTHEST))
    inward = {s: (1 - STAYS) * max(v - DUCK, 0) for s, v in outwards(pose, on).items()}; turned = {s: v * (much if on.sum() < len(on) else np.ones(len(on))) for s, v in inward.items()}; most, best = max(shaken(body, own, loop), 1.0), None
    for knee in [min(rest.values())] if well else [k for k in KNEE if k < min(rest.values())]:
        by = raised(pose, much, rest, knee, ahead * going(np.minimum(*pose.knee.values()), *SQUATS)[:, None], beside); new, place = legged(pose, by, turned); over = shaken(body, new, loop)
        if best is None or over < .98 * best[0]:
            best = over, new, place, by
        if over <= most:
            break
    from toon_windows import written
    _, new, place, by = best; now = Pose(worn, new, place); names = {n for n in clip["turns"] if n in of} | {s + n for s in SIDES for n in ("UpLeg", "Leg", "Foot")}
    told = {"knees": [round(min(rest.values()), 1), round(min(float(np.median(bend[on])) for bend in now.knee.values()), 1)], "up": round(1000 * float(np.median(by[on, 1]))), "ahead": round(1000 * ahead), "for": round(float(much.mean()), 2)}
    if beside.any():
        told["aside"] = round(1000 * float(np.abs(beside * much).max()))
    if max(inward.values()) >= 1:
        told["in"] = {s: round(v, 1) for s, v in inward.items()}
    return {**clip, "times": np.round(t, 4).tolist(), "hips": np.round(place, 5).tolist(), "turns": {**clip["turns"], **{n: written(new[:, of[n]]) for n in names}}}, told


def main(argv):
    glb, clips, out, *names = argv; src = json.loads(Path(clips).read_text(encoding="utf-8"))["clips"]; worn = clear.Worn.read(glb); done = {}
    for name in names or src:
        done[name], told = repaired(worn, src[name], name); print(f"  {name:22s}{json.dumps(told) if told else 'as it was'}", flush=True)
    Path(out).write_text(json.dumps({"clips": done}, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
