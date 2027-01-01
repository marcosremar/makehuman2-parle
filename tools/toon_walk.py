"""
Whole-body movements: to stand, walk, step, turn, sit down and stand up. Nothing recorded: the curves of the joints are those that books of gait give for everybody (knee, pitch of the foot, list, turn and sway
of the pelvis, counter-swing of the arms), and feet and pelvis are worked out on each body, so that a sole that carries stays where it is and rolls over heel and ball, and no leg goes into the other.

    python tools/toon_walk.py OUT.json BODY.glb [NAME ...]          all of them, or those named: made, checked, written

A foot is a list of `Stand`s, places where it carries, in the axes of the floor; between two of them it swings. Of a movement that goes round on the spot the floor runs back under it at `speed` ([x, y, z] in
m/s, the clip says it, as in `toon_steps`), so the game moves the person on by just that. A step or a turn says where it ends: `went` (metres to the left and ahead) and `turned` (radians to the left). Axes as in `toon_moves`: y up, z ahead, left at +x.
"""
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import toon_clear as clear  # noqa: E402
import toon_faces as faces  # noqa: E402
import toon_grip as grip  # noqa: E402
import toon_shop as shop  # noqa: E402
import toon_things as things  # noqa: E402
from toon_moves import FPS, FRONT, SHAPES, SIDES, UP, about, frame, solve, track, unit  # noqa: E402

FINE = 8  # the feet are worked out so many times finer than the pictures
ASIDE = np.array([1.0, 0, 0])
OTHER = {"Left": "Right", "Right": "Left"}
rad = np.radians


def soft(x):
    x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)


def turn_of(yaw, tip, roll):
    """Turned to the left, then tipped to the front, then leant (positive: the left side up)."""
    return about(UP, yaw) @ about(ASIDE, tip) @ about(FRONT, roll)


# ---- feet
@dataclass
class Stand:
    """A foot carrying: from `a` to `z` (seconds), moved by `at` (left, ahead) and turned by `yaw` from where the body has it. Radians of the foot against the floor, toes up positive: `land` as it comes down,
    `off` as it leaves; it lies flat from `flat` seconds after `a` on, and the heel leaves the floor `heel` seconds before `z`."""
    a: float
    z: float
    at: tuple = (0.0, 0.0)
    yaw: float = 0.0
    land: float = 0.0
    off: float = 0.0
    flat: float = .1
    heel: float = .2


class Foot:
    """The sole of a person as it rolls: of the whole foot with the toes up, of the toes alone with the heel up."""

    def __init__(self, b, side):
        self.A, self.B = b.at(side + "Foot"), b.at(side + "ToeBase"); d = self.B - self.A; self.d = unit(d * [1, 0, 1]); self.across = np.cross(UP, self.d)
        whole = b.points[np.isin(b.strong, (side + "Foot", side + "ToeBase"))]; toes = whole[(whole - self.B) @ self.d > -.004]; self.foot, self.toes = self.rolling(whole - self.A), self.rolling(toes - self.B); rear = whole[(whole - self.B) @ self.d <= .004]
        self.rear, self.fore = (np.stack([q @ self.d, q[:, 1]], 1)[ConvexHull(np.stack([q @ self.d, q[:, 1]], 1)).vertices] for q in (rear - self.A, toes - self.B)); self.A, self.B = b.stand(side + "Foot"), b.stand(side + "ToeBase")

    def rolling(self, p):
        """How far the joint goes (ahead, up) while what is under it rolls without slipping: for angles from -1.2 to 1.2."""
        q = np.stack([p @ self.d, p[:, 1]], 1); q = q[ConvexHull(q).vertices]; a = np.linspace(0, 1.2, 241); out = []
        turn = lambda x: np.array([[np.cos(x), -np.sin(x)], [np.sin(x), np.cos(x)]])
        for s in (-1, 1):
            at = [np.zeros(2)]
            for x, y in zip(s * a[:-1], s * a[1:]):
                R, S = turn(x), turn(y); c = q[(q @ R.T)[:, 1].argmin()]; at.append(at[-1] + R @ c - S @ c)
            out.append(np.array(at))
        return np.concatenate([out[0][:0:-1], out[1]])

    def rolled(self, curve, x):
        g = np.linspace(-1.2, 1.2, 481); return np.stack([np.interp(x, g, curve[:, k]) for k in (0, 1)], -1)

    def pitched(self, x):
        return about(self.across, -np.asarray(x))

    def lowest(self, pitch, toes):
        """How far the lowest place of the sole is from the ankle, up."""
        down = lambda q, x: (np.sin(x)[:, None] * q[:, 0] + np.cos(x)[:, None] * q[:, 1]).min(1); d = self.B - self.A; ball = np.sin(pitch) * (d @ self.d) + np.cos(pitch) * d[1]; return np.minimum(down(self.rear, pitch), ball + down(self.fore, toes))

    def lying(self, pitch):
        """Ankle, against where it is with the foot flat, and pitch of the toes, for a foot that carries."""
        toes = np.where(pitch > 0, pitch, -.12 * np.log1p(np.exp((-pitch - .62) / .12))); toes = np.where(pitch > 0, pitch, toes + .12 * np.log1p(np.exp(-.62 / .12))); up = self.rolled(self.foot, pitch); on = self.rolled(self.toes, toes)
        ball = np.einsum("tij,j->ti", self.pitched(pitch), self.A - self.B) - (self.A - self.B); heel = up[:, :1] * self.d + up[:, 1:] * UP; ball = ball + on[:, :1] * self.d + on[:, 1:] * UP
        return np.where((pitch > 0)[:, None], heel, ball), toes


def stepping(foot, stands, t, lift=.02, carry=None):
    """Ankle, turn of the foot and of the toes over `t` for a list of stands. `lift`: how high the lowest place of the sole goes over the floor in the middle of a swing."""
    h = t[1] - t[0]; keys = []
    for i, s in enumerate(stands):
        keys += [(s.a, s.land), (s.a + s.flat, 0.0), (s.z - s.heel, 0.0), (s.z, s.off)]
        if i + 1 < len(stands):
            n = stands[i + 1]; w = n.a - s.z; keys += [(s.z + .12 * w, 1.06 * s.off), (s.z + .84 * w, n.land)] if s.off or n.land else []
    k = {}
    for x, v in keys:
        k.setdefault(round(x, 5), v)
    x = np.array(sorted(k)); long = np.arange(min(t[0], x[0]) - .4, max(t[-1], x[-1]) + .4, h); long = long + t[0] - long[np.abs(long - t[0]).argmin()]
    pitch = gaussian_filter1d(PchipInterpolator(x, [k[v] for v in x])(np.clip(long, x[0], x[-1])), .016 / h, mode="nearest"); lay, toes = foot.lying(pitch); n = len(long); A = np.zeros((n, 3)); yaw = np.zeros(n); toe = toes.copy()
    where = []
    for s in stands:
        R = about(UP, np.array([s.yaw]))[0]; where.append(foot.B + [s.at[0], 0, s.at[1]] + (lay + foot.A - foot.B) @ R.T)
    A[:] = where[0]; yaw[:] = stands[0].yaw
    for i, (s, e) in enumerate(zip(stands, stands[1:])):
        A[long >= s.z], yaw[long >= s.z] = where[i + 1][long >= s.z], e.yaw; i0, i1 = np.searchsorted(long, s.z - 1e-9), np.searchsorted(long, e.a - 1e-9); w = long[i1] - long[i0]; j = np.arange(i0, i1 + 1); u = (long[j] - long[i0]) / w; e_ = soft(u)
        ends = []
        for p, m in ((where[i], i0), (where[i + 1], i1)):
            g = 3; ends.append((p[m], (p[m + g] - p[m - g]) / (2 * g * h) * w, (p[m + g] - 2 * p[m] + p[m - g]) / (g * h) ** 2 * w * w))
        (p0, v0, a0), (p1, v1, a1) = ends; U = u[:, None]; c3, c4, c5 = (10 * (p1 - p0) - 6 * v0 - 4 * v1 - 1.5 * a0 + .5 * a1, -15 * (p1 - p0) + 8 * v0 + 7 * v1 + 1.5 * a0 - a1, 6 * (p1 - p0) - 3 * (v0 + v1) - .5 * (a0 - a1))
        way = p0 + U * (v0 + U * (.5 * a0 + U * (c3 + U * (c4 + U * c5)))); yaw[j] = s.yaw + (e.yaw - s.yaw) * e_; own = soft(u / .6) * (1 - soft((u - .55) / .45) * (e.land < 0)); toe[j] = toes[j] * (1 - own) + pitch[j] * own
        if carry is not None:  # how the swing goes besides: two bumps, up and ahead
            for row, bump in zip(carry, (u ** 3 * (1 - u) ** 3 * 64, u ** 3 * (1 - u) ** 5 * 335)):
                way[:, 1] += row[0] * bump; way[:, [0, 2]] += row[1] * bump[:, None] * (foot.d @ about(UP, np.array([s.yaw]))[0].T)[[0, 2]]
        low = way[:, 1] + foot.lowest(pitch[j], toe[j]); short = lift * np.minimum(1, np.sin(np.pi * u) * 1.6) ** 2 - low; bump = (4 * u * (1 - u)) ** 2; mid = (u > .10) & (u < .92); way[:, 1] += max(0.0, float((short[mid] / bump[mid]).max())) * bump; A[j] = way
    i = np.abs(long[:, None] - t[None]).argmin(0) if len(t) < 40 else np.round((t - long[0]) / h).astype(int); turn = about(UP, yaw[i]); return A[i], turn @ foot.pitched(pitch[i]), turn @ foot.pitched(toe[i]), yaw[i], pitch[i]


# ---- the body
@dataclass
class Pose:
    """What the body does, picture by picture. `hips`: where the pelvis is, away from where the body has it; `pelvis`, `chest`, `head`: (turned left, tipped to the front, leant with the left side up);
    `feet`: {side: (ankle, turn of the foot, of the toes, yaw)}; `arms`: {side: dict(swing=, out=, bend=, spin=, wrist=, lift=, fore=)} radians added to the hanging arm (ahead, out, elbow, forearm, hand, shoulder up and ahead),
    or dict(place=, turn=, pole=, on=) for a hand that goes to a place."""
    t: np.ndarray
    hips: np.ndarray
    pelvis: np.ndarray
    chest: np.ndarray
    head: np.ndarray
    feet: dict
    arms: dict
    shape: dict = None


def hanging(b):
    """How the arms hang in every movement of ours, seen from the chest: turns of upper arm, forearm and hand, and the axis of the elbow."""
    if not hasattr(b, "hung_walk"):
        c = solve(b, 1.0, {}, sway=0.0); W = c["world"]; chest = W["Spine2"][0] @ b.world[b.of["Spine2"]].T; b.hung_walk = {}
        for s in SIDES:
            r = {n: chest.T @ W[s + n][0] @ b.world[b.of[s + n]].T for n in ("Shoulder", "Arm", "ForeArm", "Hand")}; u, f = r["Arm"] @ (b.at(s + "ForeArm") - b.at(s + "Arm")), r["ForeArm"] @ (b.at(s + "Hand") - b.at(s + "ForeArm")); b.hung_walk[s] = (r, unit(np.cross(u, f)), unit(f))
        b.hung_walk["hips"] = c["places"]["Hips"][0] - b.at("Hips")
    return b.hung_walk


def legs(b, P, W, s, ankle, yaw):
    """The knee of a leg between hip and ankle, both given."""
    a, e, w = (b.of[s + x] for x in ("UpLeg", "Leg", "Foot")); up, low = b.long(s + "UpLeg", s + "Leg"), b.long(s + "Leg", s + "Foot"); S = P[:, a]; d = ankle - S; far = np.linalg.norm(d, axis=1); short = far - (up + low); far = np.minimum(far, .9995 * (up + low)); d = unit(d)
    R = about(UP, yaw); pole = np.einsum("tij,j->ti", R, np.array([.12 * SIDES[s], 0, 1.0])); pole = unit(pole - (pole * d).sum(1, keepdims=True) * d); c = np.clip((up ** 2 + far ** 2 - low ** 2) / (2 * up * far), -1, 1); K = S + d * (up * c)[:, None] + pole * (up * np.sqrt(1 - c ** 2))[:, None]; x = np.einsum("tij,j->ti", R, ASIDE)
    for i, new, old in ((a, K - S, b.at(s + "Leg") - b.at(s + "UpLeg")), (e, ankle - K, b.at(s + "Foot") - b.at(s + "Leg"))):
        W[:, i] = frame(new, x) @ frame(old, ASIDE).T @ b.world[i]
    P[:, e], P[:, w] = K, ankle; return np.pi - np.arccos(np.clip((up ** 2 + low ** 2 - far ** 2) / (2 * up * low), -1, 1)), short


def laid(b, p):
    """The turns of every bone for a `Pose`, as a movement."""
    n, of, hung = len(p.t), b.of, hanging(b); W = np.repeat(b.world[None], n, 0).copy(); P = np.zeros((n, len(b.names), 3)); done = ["Hips"]; put = lambda name: P.__setitem__((slice(None), of[name]), P[:, b.parent[of[name]]] + W[:, b.parent[of[name]]] @ b.local[of[name]])
    full = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy(); P[:, of["Hips"]] = b.at("Hips") + hung["hips"] + p.hips; pelvis = turn_of(*p.pelvis.T); W[:, of["Hips"]] = pelvis @ b.world[of["Hips"]]
    for name, k in (("Spine", .25), ("Spine1", .6), ("Spine2", 1.0)):
        W[:, of[name]] = turn_of(*(p.pelvis * (1 - k) + p.chest * k).T) @ b.world[of[name]]; put(name); done.append(name)
    chest, head = turn_of(*p.chest.T), turn_of(*p.head.T); W[:, of["Neck"]] = Rotation.from_rotvec(.5 * Rotation.from_matrix(chest).as_rotvec() + .5 * Rotation.from_matrix(head).as_rotvec()).as_matrix() @ b.world[of["Neck"]]; W[:, of["Head"]] = head @ b.world[of["Head"]]; put("Neck"); put("Head"); done += ["Neck", "Head"]; shapes, knees, short = {}, {}, {}
    for s, k in SIDES.items():
        x = p.arms.get(s, {}); r, hinge, fore = hung[s]; get = lambda w: full(x.get(w, 0.0)); lift = get("lift")
        swing = about(ASIDE, -get("swing")) @ about(FRONT, k * get("out")); elbow = Rotation.from_rotvec(hinge * get("bend")[:, None]).as_matrix(); spin = Rotation.from_rotvec(fore * (k * get("spin"))[:, None]).as_matrix()
        W[:, of[s + "Shoulder"]] = chest @ about(FRONT, k * lift) @ about(UP, -k * (.10 * get("swing") + get("fore"))) @ r["Shoulder"] @ b.world[of[s + "Shoulder"]]; arm = chest @ swing; low = arm @ elbow @ spin; W[:, of[s + "Arm"]] = arm @ r["Arm"] @ b.world[of[s + "Arm"]]; W[:, of[s + "ForeArm"]] = low @ r["ForeArm"] @ b.world[of[s + "ForeArm"]]
        turn = low @ Rotation.from_rotvec(hinge * get("wrist")[:, None]).as_matrix() @ r["Hand"]; [put(s + w) for w in ("Shoulder", "Arm", "ForeArm", "Hand")]
        if "place" in x:  # the wrist goes from where it hangs to a place, the elbow towards `pole`
            on = np.asarray(x["on"], float)[:, None]; S = P[:, of[s + "Arm"]]; hung_at, elbow_at = P[:, of[s + "Hand"]].copy(), P[:, of[s + "ForeArm"]]; goal = hung_at * (1 - on) + x["place"] * on + 4 * on * (1 - on) * np.asarray(x.get("bow", (0, 0, 0)), float) * [k, 1, 1]
            up, lo = b.arm[s]; d = goal - S; far = np.linalg.norm(d, axis=1); far = np.minimum(far, .995 * (up + lo)); d = unit(d); goal = S + d * far[:, None]; flat = lambda v: unit(v - (v * d).sum(1, keepdims=True) * d); q = unit(flat(elbow_at - S) * (1 - on) + flat(np.broadcast_to(np.asarray(x["pole"], float) * [k, 1, 1], d.shape)) * on)
            c = np.clip((up ** 2 + far ** 2 - lo ** 2) / (2 * up * far), -1, 1); E = S + d * (up * c)[:, None] + flat(q) * (up * np.sqrt(1 - c ** 2))[:, None]; u, f = unit(E - S), unit(goal - E); h = unit(np.cross(u, f)); u0, f0 = unit(b.at(s + "ForeArm") - b.at(s + "Arm")), unit(b.at(s + "Hand") - b.at(s + "ForeArm")); h0 = unit(np.cross(u0, f0))
            want = np.asarray(x["turn"], float) @ b.hand[s].T; want = np.broadcast_to(want, (n, 3, 3)); go = Rotation.from_matrix(np.swapaxes(turn, 1, 2) @ want).as_rotvec(); turn = turn @ Rotation.from_rotvec(go * on).as_matrix(); bent = frame(f, h) @ frame(f0, h0).T
            q = Rotation.from_matrix(np.swapaxes(bent, 1, 2) @ turn).as_quat(); twist = 2 * np.arctan2(q[:, :3] @ f0, q[:, 3]); twist = np.unwrap((twist + np.pi) % (2 * np.pi) - np.pi); W[:, of[s + "Arm"]] = frame(u, h) @ frame(u0, h0).T @ b.world[of[s + "Arm"]]; W[:, of[s + "ForeArm"]] = bent @ about(f0, .6 * twist) @ b.world[of[s + "ForeArm"]]; put(s + "ForeArm"); put(s + "Hand")
        W[:, of[s + "Hand"]] = turn @ b.world[of[s + "Hand"]]; v = (p.shape or {}).get(s, "loose"); v = np.atleast_2d(grip.flat(SHAPES[v])) if isinstance(v, str) else np.atleast_2d(v); v = np.repeat(v, n, 0) if len(v) == 1 else v; shapes[s] = v
        for name, q in grip.digits(b, s, v).items():
            W[:, of[name]] = turn @ q @ b.world[of[name]]; done.append(name)
        ankle, foot, toes, yaw = p.feet[s][:4]; put(s + "UpLeg"); knees[s], short[s] = legs(b, P, W, s, ankle, .7 * yaw + .3 * p.pelvis[:, 0]); W[:, of[s + "Foot"]] = foot @ b.world[of[s + "Foot"]]; W[:, of[s + "ToeBase"]] = toes @ b.world[of[s + "ToeBase"]]; done += [s + x for x in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")]
    turns, done = {}, set(done)
    for i, name in enumerate(b.names):
        j = b.parent[i]
        if name not in done:
            W[:, i] = W[:, j] @ b.turn[i]; continue
        q = Rotation.from_matrix(W[:, i] if j < 0 else np.swapaxes(W[:, j], 1, 2) @ W[:, i]).as_quat(); q *= np.concatenate([[1.0], np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))])[:, None]; turns[name] = np.round(q, 5).tolist()
    P, W = clear.walk(b, np.stack([Rotation.from_quat(turns[x]).as_matrix() if x in turns else np.repeat(b.turn[None, i], n, 0) for i, x in enumerate(b.names)], 1), P[:, of["Hips"]])
    return {"times": np.round(p.t - p.t[0], 4).tolist(), "turns": turns, "hips": np.round(P[:, of["Hips"]], 5).tolist(), "all": (P, W), "knees": knees, "short": short, "shape": shapes}


def deep_arms(b, clip, loop=False, step=1):
    """How deep (metres) each arm is in what is worn, the skin and the furniture, picture by picture."""
    n = len(clip["times"]); at = list(range(0, n, step)); P, W = clip["all"]; th = clear.around(things.fine(clip, clear.SOLID), n, np.array(clip["times"])); out, kept = {}, {}
    for s in SIDES:
        found = clear.looked(b.worn, P, W, s, at, th, kept, thin=2); out[s] = np.interp(np.arange(n), at, [max((float(x[2].max()) for x in found.get(i, [])), default=0.0) for i in at])
    return out


def freed(b, clip, loop=False, stays=None):
    """What is left of an arm in anything is led out by `toon_clear`; the rest of the movement stays, and a hand that lies on something too (`stays`: {side: share, picture by picture})."""
    if loop or max(d.max() for d in deep_arms(b, clip).values()) < .001:
        return clip
    new, told = clear.clear(b.worn, {k: clip[k] for k in ("times", "turns", "hips", "props") if k in clip}, False); t = np.array(clip["times"]); on = soft(np.minimum(t, t[-1] - t) / .4); turns = {}
    for n, q in clip["turns"].items():  # it begins and ends as it did
        go = on * (1 - soft(2 * stays[n[:4] if n[:4] == "Left" else "Right"])) if stays and n.startswith(("Left", "Right")) else on; two = Rotation.from_quat(np.stack([q, new["turns"][n]], 1).reshape(-1, 4)); turns[n] = (two[::2] * Rotation.from_rotvec((two[::2].inv() * two[1::2]).as_rotvec() * go[:, None])).as_quat().round(5).tolist()
    out = {**clip, "turns": turns}; out["all"] = clear.walk(b, *clear.laid_out(b, out)[1:]); out["freed"] = {k: told[k] for k in ("moved", "wrist", "jerk_added") if k in told}; return out


def easy(n, on=1.0, most=.30):
    """The hand of an arm that has nothing to do: `on` nought as in every movement of ours, one with the fingers closer together and more bent."""
    on = most * np.broadcast_to(np.asarray(on, float), (n,))[:, None]; return grip.flat(SHAPES["loose"]) * (1 - on) + grip.flat(SHAPES["relaxed"]) * on


LIES = .0035  # metres: so far the loose cloth at the side gives way under an arm that hangs


def aloof(b, p, loop, sides=("Left", "Right"), room=.004, rest=False):
    """The arms go out from the body, where they would be in it, as little as frees them and smoothly. `rest`: slowly, and back to where they hang by themselves; there the sleeve may press the cloth in."""
    if getattr(b, "worn", None) is None:
        return p
    n = len(p.t); steps = np.arange(0, .56, .07); found = {s: [] for s in sides}; ends = "wrap" if loop else "nearest"; press = LIES if rest else 0
    for x in steps:
        q = replace(p, arms={s: {**p.arms.get(s, {}), "out": np.asarray(p.arms.get(s, {}).get("out", 0.0)) + (x if s in sides else 0)} for s in SIDES}); d = deep_arms(b, laid(b, q), step=2); [found[s].append(d[s]) for s in sides]
    arms = {s: dict(p.arms.get(s, {})) for s in SIDES}
    for s in sides:
        d = np.array(found[s]); ok = d < press + .0004; need = np.where(ok.any(0), steps[np.where(ok.any(0), ok.argmax(0), 0)], steps[d.argmin(0)]); need = np.where(need > 0, need + room / b.reach, 0); need = need[:-1] if loop else need
        need = gaussian_filter1d(maximum_filter1d(need, 25 if rest else 7, mode=ends), 7 if rest else 3, mode=ends); need = .5 * need + .5 * need.max() if loop and not rest else need; need = np.append(need, need[0]) if loop else need; arms[s]["out"] = np.asarray(arms[s].get("out", 0.0)) + need
    for _ in range(4):  # every picture is looked at, and what is still in goes out a little more
        d = deep_arms(b, laid(b, replace(p, arms=arms))); d = {s: np.maximum(0, v - press) for s, v in d.items()}; left = [s for s in sides if d[s].max() > .0008]
        if not left:
            break
        for s in left:
            x = maximum_filter1d((d[s][:-1] if loop else d[s]) * 2.2 / b.reach + .01 * ((d[s][:-1] if loop else d[s]) > .0004), 25 if rest else 9, mode=ends); x = gaussian_filter1d(x, 7 if rest else 3, mode=ends); arms[s]["out"] = arms[s]["out"] + (np.append(x, x[0]) if loop else x)
    return replace(p, arms=arms)


# ---- walking. The textbook at a natural pace, over one cycle from the heel strike: degrees of the knee.
KNEE = ((0, 4), (.04, 10), (.08, 16), (.12, 20), (.16, 21), (.2, 19), (.25, 16), (.3, 12), (.35, 9), (.4, 8), (.45, 9), (.5, 14), (.55, 24), (.6, 39), (.65, 53), (.7, 61), (.74, 63), (.8, 56), (.85, 42), (.9, 23), (.95, 8), (1, 4))


@dataclass
class Gait:
    pace: float = 1.2       # m/s for legs of 0.88 m, with others at the same Froude number
    long: float = 1.38      # a cycle, in lengths of the leg
    stance: float = .62     # share of the cycle a foot carries
    land: float = .30       # radians, toes up as the heel strikes
    off: float = -1.0       # heel up as the toes leave
    flat: float = .10       # shares of the cycle: the foot lies flat, ...
    heel: float = .24       # ... and the heel comes up so long before the toes leave
    sway: float = .020      # metres to the leg that carries
    roll: float = .075      # list of the pelvis
    yaw: float = .085       # turn of the pelvis
    counter: float = .13    # turn of the chest against it
    lean: float = .03       # of the trunk to the front
    swing: tuple = (-.02, .38)   # of the arms: middle and half the way, radians
    bend: tuple = (.10, .16)    # of the elbows: middle and half
    lift: float = .018
    hand: float = .33       # how far the hands are closed, from loose to half a fist
    wrist: float = 0.0      # radians the hands are held up in the line of the forearms, or they would droop from a bent elbow
    wide: float = 0.0       # the feet farther apart than the legs ask for


def harmonics(c, x):
    """[a1, b1, a2, b2...] of twice, four times... a cycle: both legs do the same, half a cycle apart."""
    return sum(c[2 * k] * np.cos(4 * np.pi * (k + 1) * x) + c[2 * k + 1] * np.sin(4 * np.pi * (k + 1) * x) for k in range(len(c) // 2))


def feet_of(b, g, T, stride, half, start, carry, t):
    """Both feet over a cycle, the floor running back."""
    out = {}
    for s, k in SIDES.items():
        f = b.soles[s]; late = 0 if k > 0 else .5; at = lambda i: (k * half - f.A[0], start - f.A[2] + b.at("LeftUpLeg")[2] + stride * (i + late)); stands = [Stand((i + late) * T, (i + late + g.stance) * T, at(i), 0.0, g.land, g.off, g.flat * T, g.heel * T) for i in (-2, -1, 0, 1)]
        A, F, O, yaw, pitch = stepping(f, stands, t, g.lift, carry); out[s] = (A - np.array([0, 0, 1.0]) * (stride * t / T)[:, None], F, O, yaw, pitch)
    return out


def gait(b, g):
    """The walk of a body for a `Gait`: (Pose, speed, told)."""
    b.soles = getattr(b, "soles", None) or {s: Foot(b, s) for s in SIDES}; leg = b.at("LeftUpLeg")[1]; speed = g.pace * np.sqrt(leg / .88); n = 2 * int(round(g.long * leg / speed * FPS / 2)); T = n / FPS; stride = speed * T; hung = hanging(b)["hips"]
    t = np.arange(n * FINE + 1) / FPS / FINE; x = t / T; w = 2 * np.pi * x; pelvis = np.stack([-g.yaw * np.cos(w - .15), np.full(len(t), .4 * g.lean) + .012 * np.cos(2 * w), g.roll * np.sin(w + .25) * .8 + g.roll * .2 * np.sin(3 * w + .3)], 1); knee = PchipInterpolator(*np.array(KNEE).T)(x); hip = b.at("LeftUpLeg") - b.at("Hips"); up, low = b.long("LeftUpLeg", "LeftLeg"), b.long("LeftLeg", "LeftFoot")
    R = turn_of(*pelvis.T); side = g.sway * np.sin(w - .30); half = getattr(b, "stride_half", abs(b.at("LeftUpLeg")[0]) * .9) + g.wide

    def parts(v):
        go = np.stack([side, v[0] + harmonics(v[1:5], x), harmonics(v[5:7], x)], 1); return go, feet_of(b, g, T, stride, half, v[7], v[8:12].reshape(2, 2), t)

    def bends(v):
        go, feet = parts(v); far = np.linalg.norm(b.at("Hips") + hung + go + R @ hip - feet["Left"][0], axis=1); full = up + low; over = np.maximum(0, far - .9985 * full) / full; far = np.minimum(far, .9999 * full); return np.degrees(np.pi - np.arccos(np.clip((up ** 2 + low ** 2 - far ** 2) / (2 * up * low), -1, 1))), over

    def cost(v):
        now, over = bends(v); return np.concatenate([(now - knee)[::FINE] / 6 * np.where(x[::FINE] < .97, 1, .6), 400 * over[::FINE], 25 * v[1:5] * [1, 1, 3, 3], 250 * v[5:7], [6 * (v[0] + .02)], v[8:12] * [30, 60, 30, 120]])
    v = least_squares(cost, np.array([-.03, -.015, 0, 0, 0, 0, 0, .27 * stride, 0, 0, 0, 0]), diff_step=1e-3, max_nfev=40).x; go, feet = parts(v); now, over = bends(v); i = slice(None, None, FINE); t, w = t[i], w[i]; feet = {s: tuple(q[i] for q in f) for s, f in feet.items()}; arms = {}
    for s, k in SIDES.items():
        q = w + (0 if k > 0 else np.pi); arms[s] = dict(swing=g.swing[0] - g.swing[1] * np.cos(q - .20), bend=g.bend[0] - g.bend[1] * np.cos(q - .45), wrist=g.wrist + .07 * np.sin(q - .3), out=np.full(len(t), .0))
    chest = np.stack([g.counter * np.cos(w - .25), g.lean + .020 * np.cos(2 * w - .6), -.030 * np.sin(w - .1)], 1); head = np.stack([.22 * g.counter * np.cos(w - .55), .01 + .3 * max(0, g.lean - .03) + .020 * np.cos(2 * w - .9), .4 * -.030 * np.sin(w - .5)], 1)
    hands = {s: easy(len(t), .96 + .04 * np.cos(w + (0 if k > 0 else np.pi) - .7), g.hand) for s, k in SIDES.items()}; return Pose(t, go[i], pelvis[i], chest, head, feet, arms, hands), speed, {"knee": now[i], "over": float(over.max()), "fit": v, "stride": stride, "half": half}


def crossing(b, clip, step=2):
    """How deep (metres) one leg with its trousers is in the other, picture by picture."""
    w = b.worn; P, W = clip["all"]; out = []
    if not hasattr(b, "leg_sets"):
        b.leg_sets = {}
        for s in SIDES:
            i = np.flatnonzero(np.isin(w.strong, [s + "UpLeg", s + "Leg", s + "Foot", s + "ToeBase"]) & (w.points[:, 1] < b.at(s + "UpLeg")[1] - .16)); b.leg_sets[s] = i
    for i in range(0, len(P), step):
        got = 0.0; q = {s: w.posed(P, W, i, b.leg_sets[s]) for s in SIDES}
        l, r = q["Left"], q["Right"]; far, at = cKDTree(l).query(r, distance_upper_bound=.12); ok = np.isfinite(far)
        if ok.any():
            T = np.einsum("vij,vj->vi", (W[i] @ np.swapaxes(b.world, 1, 2))[[b.of[n] for n in w.strong[b.leg_sets["Left"]][at[ok]]]], w.normals[b.leg_sets["Left"]][at[ok]]); gap = l[at[ok]] - r[ok]; a = (gap * T).sum(1); a = np.where(a > .6 * far[ok], a, 0); got = float(np.sort(a)[-12:].mean())
        out.append(got)
    return np.array(out)


def apart(b, g):
    """How far apart the feet go: as near as the legs with what is worn on them pass each other."""
    if getattr(b, "worn", None) is None:
        return
    for half in np.arange(getattr(b, "stride_half", .055), b.at("LeftFoot")[0], .0125):
        b.stride_half = float(half); p, _, _ = gait(b, g); d = crossing(b, laid(b, p), 1)
        if d.max() < .0015:
            break


KEPT = ("times", "turns", "hips", "props", "speed", "went", "turned", "loop", "step", "face")


def walk(b, g=Gait()):
    """One cycle on the spot, from the strike of the left heel."""
    apart(b, g); p, speed, told = gait(b, g); p = aloof(b, p, True); clip = laid(b, p); clip.update(speed=[0, 0, round(speed, 4)], loop=True, told=told); return clip


def hurry(b):
    """In a hurry: longer and quicker steps, the trunk a little ahead, the elbows bent and swinging, the hands half closed."""
    return walk(b, Gait(pace=1.88, long=1.82, stance=.56, land=.34, off=-1.10, flat=.11, heel=.215, sway=.013, roll=.07, yaw=.15, counter=.19, lean=.34, swing=(.05, .43), bend=(1.04, .24), lift=.022, hand=.75, wrist=.24))


BAG = (.085, .30, .28)  # a shopping bag: across, high, long; its handles end so far over it:
LOOP = .17
HANDLE = .0095  # half as thick
PALM = .25  # the palm at the thigh looks so far back too: the back of the hand and the thumb are seen from the front
RESTS = (0, .04, .08, .12)  # radians the bag may lean out on the thigh, rather than the arm going out with it


def bag(hand=.036):
    """A cloth bag full of shopping, hanging from its handles: these are in the hand at the middle of its axes, along z. `hand`: half as wide as it is there; the handles come down clear of it."""
    w, h, d = BAG; cloth, trim = "#d9c7a0", "#a3542f"; top = -LOOP; ring = lambda y, x, z: [[sx * x, y, sz * z] for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; v = ring(top - h, .43 * w, .42 * d) + ring(top - .8 * h, .52 * w, .5 * d) + ring(top - .4 * h, .5 * w, .5 * d) + ring(top, .38 * w, .47 * d); f = [(0, 1, 2), (0, 2, 3)]
    for r in range(3):
        f += [t for j in range(4) for a, b_ in [(4 * r + j, 4 * r + (j + 1) % 4)] for t in ((a, a + 4, b_ + 4), (a, b_ + 4, b_))]
    loop = lambda x: things.pipe([[x, top - .05, -.085], [x, top, -.082], [x * .35, -.055, -hand - .030], [0, -.014, -hand - .015], [0, 0, -hand], [0, 0, 0], [0, 0, hand], [0, -.014, hand + .015], [x * .35, -.055, hand + .030], [x, top, .082], [x, top - .05, .085]], HANDLE, trim)
    return [things.piece(v, f, cloth), loop(.4 * w), loop(-.4 * w), things.box((.104, .008, .27), (0, top - .012, 0), "#6d5a3a"), things.ball(.040, (0, top + .010, .07), "#c33f2c"), things.ball(.038, (.008, top + .006, -.015), "#d98b2b"), things.pipe([[-.01, top - .06, -.10], [-.008, top + .05, -.115], [0, top + .13, -.135]], .022, "#c98d4b", 12)]


def in_legs(b, clip, centre, size, step=2, turn=None):
    """How deep (metres) legs and trunk are in a box, upright or with its `turn`, picture by picture."""
    w = b.worn; P, W = clip["all"]; out = []; rows_ = np.flatnonzero(~np.isin(w.strong, [n for n in b.names if any(x in n for x in ("Arm", "Hand", "Elbow", "Wrist", "Head", "Neck"))]) & (w.points[:, 1] < b.high))[::2]
    for i in range(0, len(P), step):
        q = w.posed(P, W, i, rows_) - centre[i]; q = np.array(size) / 2 - np.abs(q if turn is None else q @ turn[i]); out.append(max(0.0, float(q.min(1).max())))
    return np.array(out)


def walk_carry(b):
    """Walking home with the shopping: the arm with the bag hangs long and hardly swings, the trunk leans a little to the other side, the free arm swings and stands off for balance."""
    g_ = replace(Gait(), pace=1.02, long=1.22, swing=(-.02, .34)); apart(b, g_); p, speed, told = gait(b, g_); g = grip.handle(b, "Right", HANDLE, 1.12); T = p.t[-1]; w = 2 * np.pi * p.t / T; p.chest[:, 2] = .6 * p.chest[:, 2] - .27; p.chest[:, 0] *= .6; p.pelvis[:, 2] -= .012; p.head[:, 2] = .3 * p.head[:, 2] - .020; p.hips[:, 0] += .026; p.arms["Left"]["out"] = np.full(len(p.t), .07); n = len(p.t); s_ = grip.skin(b, "Right"); wide = float(np.percentile(np.abs(((s_.posed(g.shape) - g.at) @ g.turn)[np.any([s_.of(f + "1") | s_.of(f + "2") for f in grip.FINGERS], 0), 2]), 97))
    sway = .055 * np.sin(w - .5) + .02 * np.sin(2 * w); aside = .012 * np.sin(2 * w + .6); hold = replace(p, shape={**p.shape, "Right": g.shape}, arms={**p.arms, "Right": dict(lift=-.24 + .022 * np.cos(2 * w + .8))}); S = laid(b, hold)["all"][0][:, b.of["RightArm"]]; long = .985 * b.reach
    lean = .9 * np.interp((p.t - .08) % T, p.t, sway); clear_of = False
    for out in np.arange(.0, .34, .012):
        x = aside - out; place = S + np.stack([x, -np.sqrt(long ** 2 - x ** 2 - (long * np.sin(sway)) ** 2), .01 + long * np.sin(sway)], 1); F = frame([-.85 * out / long, -1, .04], [1, 0, -PALM]); q = replace(hold, arms={**hold.arms, "Right": {**hold.arms["Right"], "place": place, "turn": F, "pole": (.35, -.1, -1.0), "on": np.ones(n)}}); clip = laid(b, q); P, W = clip["all"]
        if deep_arms(b, clip, step=2)["Right"].max() > LIES:
            continue
        H = W[:, b.of["RightHand"]] @ (b.world[b.of["RightHand"]].T @ b.hand["Right"]); at = P[:, b.of["RightHand"]] + H @ g.at
        for rest in RESTS:
            hang = about(UP, np.full(n, np.arctan(PALM))) @ about(FRONT, np.full(n, -rest)) @ about(ASIDE, -lean); mid = at + hang @ np.array([0, -LOOP - BAG[1] / 2, 0]); deep = in_legs(b, clip, mid, (BAG[0] + .012, BAG[1], BAG[2]), turn=hang)
            clear_of = deep.max() < .0015
            if clear_of:
                break
        if clear_of:
            break
    q = aloof(b, q, True, ("Left",)); clip = laid(b, q); clip["props"] = {"bag": {"pieces": bag(wide), "track": things.rows(at, hang), "held": [[0, float(p.t[-1]), "right"]]}}; clip.update(speed=[0, 0, round(speed, 4)], loop=True, told={**told, "out": float(out), "rest": rest, "bag in legs": round(1000 * float(deep.max()), 1), "bag over the floor": round(float((mid[:, 1] - BAG[1] / 2).min()), 3)}, grips=[("Right", "bag", g, 0, T)]); return clip


COOLER = (.24, .25, .36)  # the box of a seller on the beach: across, high, long
STRAP = .045  # its strap is held by a clasp in the middle of each end, so far from the edge at the body


def cooler():
    w, h, d = COOLER; return [things.box((w, h - .045, d), (0, -h / 2 - .0225, 0), "#f1f4f3"), things.box((w + .016, .045, d + .016), (0, -.0225, 0), "#e8572f"), things.box((w * .5, .010, .05), (0, .004, -.13), "#f6c445"), things.box((.004, .11, .24), (w / 2 + .001, -.135, 0), "#2f7fb5"), *[things.box((.052, .034, .012), (STRAP - w / 2, -.028, z * (d / 2 + .013)), "#2b3a4a") for z in (-1, 1)], *[things.box((.036, .010, .020), (STRAP - w / 2, -.022, z * (d / 2 + .014)), "#c9ccd0") for z in (-1, 1)]]


def strap(b, clip, ends, side="Right"):
    """The strap of the box, laid over the trunk and into its hollows by half: from its front end up over the other shoulder and down to its back end, picture by picture (frames, 36, 3)."""
    w = b.worn; P, W = clip["all"]; body = np.flatnonzero(np.isin(w.strong, ("Hips", "Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder", side + "Arm")) & np.isin(w.part, ("skin", "top", "bottom")) & (w.points[:, 1] > b.at("Hips")[1] - .12)); out = []; k = SIDES[side]; over = np.array([k * .58 * abs(b.at(side + "Arm")[0]), 0, 0]); out = []
    for i in range(len(P)):
        a, z = ends[0][i], ends[1][i]; T = W[i, b.of["Spine2"]] @ b.world[b.of["Spine2"]].T; top = P[i, b.of["Spine2"]] + T @ (b.at(side + "Arm") * [.58, 1, 1] + [0, .05, 0] - b.at("Spine2")); u = unit(z - a); v = unit((top - a) - ((top - a) @ u) * u); n = np.cross(u, v); q = w.posed(P, W, i, body); q = q[np.abs((q - a) @ n) < .022]; f = np.stack([(q - a) @ u, (q - a) @ v], 1)
        f = f[f[:, 1] > .0]; f = np.concatenate([[[0, 0], [np.linalg.norm(z - a), 0]], f]); h = ConvexHull(f).vertices; j = int(np.flatnonzero(h == 0)[0]); h = np.roll(h, -j); way = f[h]; e = int(np.flatnonzero(h == 1)[0]) if (h == 1).any() else len(h) - 1; way = way[:e + 1] if way[:e + 1, 1].max() > way[e:, 1].max() else np.concatenate([way[e:], way[:1]])[::-1]
        c = way.mean(0); d = unit(way - c); way = way + d * np.array([0] + [.007] * (len(way) - 2) + [0])[:, None]; far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]); x = np.linspace(0, far[-1], 36); way = np.stack([np.interp(x, far, way[:, m]) for m in (0, 1)], 1)
        o = way - c; long = np.linalg.norm(o, axis=1); own = f[2:] - c; size = np.linalg.norm(own, axis=1); near = ((o / long[:, None]) @ (own / np.maximum(size, 1e-6)[:, None]).T) > .990; body_at = np.where(near, size, 0).max(1); ease = np.clip(np.minimum(np.arange(36), np.arange(36)[::-1]) / 5, 0, 1); hollow = np.where(near.any(1), np.clip(long - body_at - .009, 0, .05), 0); way = c + o * (1 - ease * .6 * gaussian_filter1d(hollow, 1.5, mode="nearest") / long)[:, None]; out.append(a + way[:, :1] * u + way[:, 1:] * v)
    out = np.array(out); out = gaussian_filter1d(np.concatenate([out[-6:-1], out, out[1:6]]), 1.2, axis=0)[5:-5]; tie = np.clip(1 - np.arange(36) / 8, 0, 1)[None, :, None]; return out + tie * (ends[0] - out[:, 0])[:, None] + tie[:, ::-1] * (ends[1] - out[:, -1])[:, None]  # it stays tied to the box


def walk_beach(b):
    """A seller on the sand: the box hangs at the left hip from a strap over the right shoulder, one hand lies on its lid; heavier steps, the look goes over the people."""
    g = replace(Gait(), pace=.95, long=1.20, stance=.64, off=-.85, land=.24, sway=.024, roll=.065, lean=.045, swing=(0, .32), lift=.026); apart(b, g); p, speed, told = gait(b, g); T = p.t[-1]; w = 2 * np.pi * p.t / T; n = len(p.t); p.chest[:, 2] += .24; p.hips[:, 0] -= .014; p.chest[:, 0] *= .55; p.head[:, 2] = .3 * p.head[:, 2] + .015; W_, H_, D_ = COOLER; bare = laid(b, p); P, W = bare["all"]; R = W[:, b.of["Hips"]] @ b.world[b.of["Hips"]].T
    high = b.at("LeftArm")[1] - .74 * b.reach; shake = about(FRONT, .080 * np.sin(w - .8)) @ about(ASIDE, .075 * np.sin(w - .3) + .035 * np.sin(2 * w + .1)); mean = P[:, b.of["Hips"]].mean(0); go = .85 * (P[:, b.of["Hips"]] - mean)
    for x in np.arange(b.side(high - H_, high) - .02, .60, .01):
        lid = np.stack([np.full(n, x + W_ / 2), np.full(n, high), np.full(n, mean[2] + .03)], 1) + np.stack([1.1 * np.interp((p.t - .05) % T, p.t, go[:, 0]), 1.0 * np.interp((p.t - .06) % T, p.t, go[:, 1]), .5 * go[:, 2]], 1); mid = lid + shake @ np.array([0, -H_ / 2, 0])
        if in_legs(b, bare, mid, (W_ + .012, H_, D_ + .02), turn=shake).max() < .002:
            break
    plane = Flat(); best = None; load = {"Right": {**p.arms["Right"], "lift": -.055 + .02 * np.cos(2 * w + .8)}}
    for turn_in in (-.35, .0, .35):  # the whole palm lies on the lid
        at, F, _ = let_down(b, "Left", plane, (0, 0), unit(np.array([-turn_in, 0, 1.0]))); v, _ = spread_on(b, "Left", plane, at, F)
        for ahead in (-.02, .04, .10):
            for aside in (-.03, .02):
                for pole in ((.75, -.5, -.6), (.45, -.6, -.8)):
                    place = lid + np.einsum("tij,j->ti", shake, at + [aside, 0, ahead]); q = replace(p, arms={**p.arms, **load, "Left": dict(place=place, turn=shake @ F, pole=pole, on=np.ones(n), lift=.03)}, shape={**p.shape, "Left": v}); clip = laid(b, q); clip["props"] = {"counter": {"pieces": cooler(), "track": things.rows(lid, shake)}}; deep = float(deep_arms(b, clip, step=6)["Left"].max()); miss = float(np.linalg.norm(clip["all"][0][:, b.of["LeftHand"]] - place, axis=1).max())
                    H, E = (clip["all"][0][:, b.of["Left" + x]] for x in ("Hand", "ForeArm")); bend = float(np.degrees(np.linalg.norm(grip.bend_of(shake @ F, unit(H - E)), axis=1)).max()); c = 3000 * max(0, deep - .0012) + 900 * max(0, miss - .002) + (max(0, bend - 25) / 6) ** 2 + 6 * abs(ahead - .04) + abs(turn_in); best = min(best or (1e9,), (c, deep, miss, bend / 1000, q), key=lambda r: r[0])
    q = aloof(b, best[4], True, ("Right",)); clip = laid(b, q); ends = [lid + np.einsum("tij,j->ti", shake, np.array([STRAP - W_ / 2, -.024, z * (D_ / 2 + .016)])) for z in (1, -1)]; clip["props"] = {"box": {"pieces": cooler(), "track": things.rows(lid, shake)}, "strap": {"cords": [np.round(strap(b, clip, ends), 4).tolist()], "radius": .009, "color": "#2b3a4a"}}
    clip.update(speed=[0, 0, round(speed, 4)], loop=True, told={**told, "hand": [round(1000 * v, 1) for v in best[1:4]]}); return clip


# ---- standing, steps and turns: both feet begin and end as in every movement of ours
def level(b, go, pelvis, feet, dip=0.0, tall=None):
    """How high the pelvis is: as high as the legs carry it at the length they have in standing, never higher than there. `tall`: {side: metres a leg is straighter than that}."""
    hung = hanging(b)["hips"]; R = turn_of(*pelvis.T); high = [np.zeros(len(go)) + (0 if tall is None else .004)]
    for s in SIDES:
        rest = float(np.linalg.norm(b.at(s + "UpLeg") + hung - b.stand(s + "Foot"))) + (tall[s] if tall else 0.0); top = b.at("Hips") + hung + np.einsum("tij,j->ti", R, b.at(s + "UpLeg") - b.at("Hips")) + go * [1, 0, 1]; d = feet[s][0] - top; high.append(d[:, 1] + np.sqrt(np.maximum(rest ** 2 - d[:, 0] ** 2 - d[:, 2] ** 2, .3 * rest ** 2)))
    h = np.array(high); k = .003; low = -k * np.log(np.exp(-(h - h.min(0)) / k).sum(0)) + h.min(0) + k * np.log(3) * np.exp(-np.ptp(h, axis=0) / .006); return gaussian_filter1d(np.minimum(low, high[0]), 1.5, mode="nearest") + dip


def stood(b, t):
    """Both feet where they stand."""
    b.soles = getattr(b, "soles", None) or {s: Foot(b, s) for s in SIDES}; fine = np.arange((len(t) - 1) * FINE + 1) / FPS / FINE; return {s: tuple(q[::FINE] for q in stepping(b.soles[s], [Stand(-1, t[-1] + 1)], fine)) for s in SIDES}


def waves(t, seed, n, loop=False):
    """Slow and small, never twice the same: (frames, n), nought at both ends."""
    r = np.random.default_rng(seed); L = t[-1]; out = np.stack([.7 * np.sin(2 * np.pi * max(1, round(L * r.uniform(.12, .2))) * t / L + p) + .3 * np.sin(2 * np.pi * max(1, round(L * r.uniform(.3, .45))) * t / L + q) for p, q in r.uniform(0, 6.28, (n, 2))], 1)
    return out - out[0] if loop else out * np.clip(np.minimum(t, L - t) / .5, 0, 1)[:, None] ** 2


def breath(t, every=4.4):
    return np.sin(2 * np.pi * max(1, round(t[-1] / every)) * t / t[-1])


def stand(b):
    """Waiting: the weight goes over to one leg, rests there, and later to the other; hip and shoulders lean against each other, the eyes go somewhere now and then, the chest breathes."""
    t = np.arange(9 * FPS + 1) / FPS; one = lambda *k: track(k, t, .22)[:, 0]; w = one((0, 0), (.2, 0), (1.3, 1), (3.0, .9), (4.0, .96), (5.7, -1), (6.9, -.9), (7.6, -.95), (8.8, 0), (9, 0)); late = np.interp(t - .18, t, w); air = breath(t); q = waves(t, 4, 6, True); size = 1.15 * b.at("LeftUpLeg")[1] / .85
    pelvis = np.stack([.05 * w + .006 * q[:, 0], .010 * np.abs(w), .135 * w], 1); chest = np.stack([-.05 * late + .008 * q[:, 1], .012 * air + .006 * q[:, 2] - .006 * np.abs(w), -.055 * late], 1)
    yaw = one((0, 0), (1.5, 0), (2.1, .30), (3.3, .27), (3.9, .02), (5.9, -.02), (6.5, -.24), (7.4, -.22), (8.1, 0), (9, 0)); down = one((0, 0), (1.6, 0), (2.2, .04), (3.2, .02), (4.4, .06), (5.2, 0), (6.5, .03), (8.0, 0), (9, 0)); head = np.stack([yaw + .012 * q[:, 3], down + .01 * q[:, 4], .035 * late + .01 * q[:, 5]], 1); chest[:, 0] += .16 * np.interp(t - .15, t, yaw)
    go = np.stack([.056 * size * w, 0 * t, .006 * np.abs(w) + .003 * q[:, 1]], 1); feet = stood(b, t); go[:, 1] = level(b, go, pelvis, feet, tall={s: .0065 * np.maximum(0, k * w) for s, k in SIDES.items()}); arms = {s: dict(swing=.03 * q[:, i] - .03 * np.interp(t - .25, t, w) * k, bend=.05 * np.maximum(0, -k * late) + .02 * q[:, i + 2], lift=.010 * (air + 0), wrist=.03 * q[:, i + 1], out=-k * .8 * chest[:, 2]) for i, (s, k) in enumerate(SIDES.items())}; at_ease = easy(len(t), soft(np.minimum(t, t[-1] - t) / .9), .08)
    clip = laid(b, aloof(b, Pose(t, go, pelvis, chest, head, feet, arms, {s: at_ease for s in SIDES}), True, rest=True)); clip["loop"] = True; return clip


def moved(b, length, stands, weight, face, ahead=.0, lean=.03, dip=.008, early=.10, along=.55, bow=.03, lift=.012, over=.33, tall=.007, side=.10):
    """A few steps: `stands` of both feet; `weight` [(second, from -1, the right foot, to 1, the left)]; `face` [(second, radians)]: where the eyes go, before the chest and the pelvis; the chest goes `along` with them, the head bows by `bow`. `over`: how far the hips go over the foot that carries (half is all the way), `tall`: how much (metres) a leg is straighter than in standing, `side`: how much the chest leans to where they go."""
    b.soles = getattr(b, "soles", None) or {s: Foot(b, s) for s in SIDES}; n = int(round(length * FPS)); t = np.arange(n + 1) / FPS; fine = np.arange(n * FINE + 1) / FPS / FINE; feet = {s: tuple(q[::FINE] for q in stepping(b.soles[s], stands[s], fine, lift)) for s in SIDES}; w = track(weight, t, .07)[:, 0]
    spot, yaw = {}, {}
    for s in SIDES:  # where each foot is going, a little before it is there
        k = [(max(0, x.a - early - .06 if i else 0), x) for i, x in enumerate(stands[s])]; ends = [(0, k[0][1])]
        for (_, p), (_, q) in zip(k, k[1:]):
            ends += [(p.z - early, p), (q.a + early, q)]
        ends.append((length, k[-1][1])); f = b.soles[s]; r = [(at, about(UP, np.array([x.yaw]))[0] @ (f.A - f.B) + f.B + [x.at[0], 0, x.at[1]]) for at, x in ends]; r = [p for i, p in enumerate(r) if i == 0 or p[0] > r[i - 1][0]]; spot[s] = track(r, t, .06); yaw[s] = track([(at, x.yaw) for at, x in ends], t, .06)[:, 0]
    L, R = spot["Left"], spot["Right"]; mid = (L + R) / 2; turned = (yaw["Left"] + yaw["Right"]) / 2; back = np.array([0, 0, 1.0]) * float((b.soles["Left"].A[2] + b.soles["Right"].A[2]) / 2); go = mid - np.einsum("tij,j->ti", about(UP, turned), back) - (mid[0] - back) * 0 + over * w[:, None] * (L - R); go[:, 1] = 0
    speed = np.gradient(gaussian_filter1d(go, 2, axis=0, mode="nearest"), t, axis=0); look = track(face, t, .08)[:, 0]; chest_yaw = along * np.interp(t - .10, t, look) + (1 - along) * turned; slow = np.interp(t - .12, t, chest_yaw); local = np.einsum("tji,tj->ti", about(UP, turned), speed)
    up = np.abs(w); pelvis = np.stack([turned, .2 * lean * np.minimum(up, 1), .070 * w], 1); rush = np.clip(local, -1, 1); chest = np.stack([chest_yaw, lean * np.minimum(up, 1) + ahead * rush[:, 2], -.050 * np.interp(t - .08, t, w) - side * rush[:, 0]], 1); bump = np.sin(np.pi * np.clip(t / length, 0, 1)) ** 2
    head = np.stack([look, bow * bump, .3 * chest[:, 2]], 1); go[:, 1] = level(b, go, pelvis, feet, -dip * bump, tall={s: tall * bump for s in SIDES}); spin = np.gradient(slow, t); arms = {}; rest = soft(np.minimum(t / .1, (length - t) / .22))
    for i, (s, k) in enumerate(SIDES.items()):
        lag = gaussian_filter1d(np.interp(t - .06, t, -.38 * np.maximum(local[:, 2], 0) - .13 * np.minimum(local[:, 2], 0) - .085 * k * spin - .10 * k * w + .22 * k * local[:, 0]), 3, mode="nearest") * rest; arms[s] = dict(swing=lag, bend=.16 * bump + .4 * np.maximum(lag, 0), wrist=.4 * np.gradient(lag, t) * .1, out=rest * (.26 * np.maximum(0, -k * np.interp(t - .13, t, local[:, 0])) + .07 * np.abs(np.interp(t - .10, t, local[:, 0]))) - .8 * k * chest[:, 2])
    p = Pose(t, go, pelvis, chest, head, feet, arms, {s: easy(len(t), soft(np.minimum(t, length - t) / .5)) for s in SIDES}); clip = laid(b, aloof(b, p, False, rest=True)); clip["pose"] = p; return clip


def on_floor(b, side, yaw, about_=(0.0, 0.0)):
    """How far the ball of a foot goes when the whole stand is turned about the middle and set down `about_` away: for `Stand.at`."""
    f = b.soles[side]; q = about(UP, np.array([yaw]))[0] @ f.B + [about_[0], 0, about_[1]] - f.B; return float(q[0]), float(q[2])


def step_aside(b, side="Left"):
    """One step to a side: the weight goes to the other leg, the near foot opens, the far one closes up."""
    k, o = SIDES[side], OTHER[side]; far = .15 * b.at("LeftUpLeg")[1] / .85; end = (k * far, 0.0); L = 1.7
    stands = {side: [Stand(-1, .36, off=-.14, heel=.12), Stand(.72, L + 1, end, land=-.06, flat=.10)], o: [Stand(-1, .76, off=-.70, heel=.32), Stand(1.13, L + 1, end, land=-.16, flat=.14)]}  # the heel leaves before the toes, so the knee bends and the leg comes along by itself
    c = moved(b, L, stands, [(0, 0), (.06, 0), (.36, -.66 * k), (.56, -.30 * k), (.90, 1.0 * k), (1.06, .90 * k), (1.46, 0), (L, 0)], [(0, 0), (.08, 0), (.34, .22 * k), (.8, .20 * k), (1.35, 0), (L, 0)], dip=.002, lift=.014, over=.42, tall=.0085, side=.12); c["went"] = [round(v, 4) for v in end]; return c


def step_back(b):
    """One step back: a look over the shoulder, the toes reach behind, the heel comes down under the weight, the other foot follows."""
    far = .27 * b.at("LeftUpLeg")[1] / .85; end = (0.0, -far); L = 1.8
    stands = {"Right": [Stand(-1, .38, off=-.22, heel=.16), Stand(.80, L + 1, end, land=-.30, flat=.18)], "Left": [Stand(-1, 1.0, off=.04, heel=.10), Stand(1.40, L + 1, end, land=-.08, flat=.12)]}
    c = moved(b, L, stands, [(0, 0), (.04, 0), (.36, .85), (.66, .50), (1.06, -.90), (1.26, -.75), (1.62, 0), (L, 0)], [(0, 0), (.06, 0), (.42, -.85), (.80, -.78), (1.30, 0), (L, 0)], ahead=-.05, lean=.10, along=.34, bow=.10); c["went"] = [round(v, 4) for v in end]; return c


def sole(b, side, at, yaw):
    """The shoe of a side from above, moved by `at` (`Stand.at`) and turned by `yaw`."""
    own = b.points[np.isin(b.strong, (side + "Foot", side + "ToeBase"))] - b.at(side + "ToeBase"); return (own @ about(UP, np.array([yaw]))[0].T + b.soles[side].B)[:, [0, 2]] + at


def turn(b, side="Left", room=.036, opens=.66):
    """A quarter turn: the eyes, the near foot opens, the far one comes round before it, the near one closes up. In the middle the near foot stands as near the middle of the stand as leaves `room` (metres) between the shoes, and the legs out of each other."""
    k, o = SIDES[side], OTHER[side]; q = np.pi / 2 * k; L = 2.1; b.soles = getattr(b, "soles", None) or {s: Foot(b, s) for s in SIDES}; mid = on_floor(b, side, opens * q); own = b.soles[side].B; there = cKDTree(sole(b, o, on_floor(b, o, q), q)); best = None
    for far in np.arange(-.05, .7, .1):
        near = tuple(v + far * (v + x) for v, x in zip(mid, (own[0], own[2] - b.soles[side].A[2])))
        if there.query(sole(b, side, near, opens * q))[0].min() < room:
            continue
        stands = {side: [Stand(-1, .38, off=-.20, heel=.14), Stand(.74, 1.38, near, opens * q, .08, -.34, .08, .20), Stand(1.72, L + 1, on_floor(b, side, q), q, -.08, 0, .08)], o: [Stand(-1, .82, off=-.34, heel=.22), Stand(1.28, L + 1, on_floor(b, o, q), q, .10, 0, .10)]}
        c = moved(b, L, stands, [(0, 0), (.08, 0), (.42, -.70 * k), (.60, -.45 * k), (.96, .72 * k), (1.16, .40 * k), (1.48, -.70 * k), (1.66, -.55 * k), (1.96, 0), (L, 0)], [(0, 0), (.10, 0), (.62, .72 * q), (1.15, 1.06 * q), (1.6, q), (L, q)], lift=.011); deep = float(crossing(b, c).max()) if getattr(b, "worn", None) is not None else 0.0
        if best is None or deep < best[0] - .0005:
            best = (deep, c)
        if deep < .0015:
            break
    c = best[1]; c["went"], c["turned"] = [0.0, 0.0], round(q, 5); return c


# ---- a chair
SEAT = .45  # metres: how high it is
CHAIR = (.46, .37)  # how wide and how deep
PLANK = .045  # how thick the seat is
PERCH = .14  # how far the front edge is ahead of the hips, at most
PRESSED = .012  # how far the buttocks press into the seat: loose cloth and flesh give way, and the thighs with them at the edge
AHEAD = .12  # of how far the trunk leans ahead off the chair, the share the pelvis tips along: with half of it the thighs were bent up so far that they cut through the hem of a shirt
TIPPED = -.14  # the pelvis of who sits rolls back on the buttocks: tipped ahead they would hang in the air behind the thighs


def chair(front):
    """A kitchen chair with its front edge at `front`: the seat, the back, four legs."""
    w, d = CHAIR; wood, dark = "#b98a56", "#8a6238"; leg = lambda x, z: things.box((.035, SEAT - PLANK, .035), (x * (w / 2 - .02), -(SEAT + PLANK) / 2, z), dark)
    return {"pieces": [things.box((w, PLANK, d), (0, -PLANK / 2, -d / 2), wood), *[leg(x, z) for x in (-1, 1) for z in (-.02, .02 - d)], *[things.box((.035, .42, .03), (x * (w / 2 - .02), .21, -d + .015), dark) for x in (-1, 1)], things.box((w - .02, .15, .02), (0, .33, -d + .015), wood)], "track": things.rows([[0, SEAT, front]], np.eye(3))}


BEHIND = .035  # metres behind the joints of the hips the buttocks begin


def under(b, clip, front, buttocks=False):
    """How far (metres) the lowest place of buttocks and thighs over the seat is above it, picture by picture. `buttocks`: only of what is behind the joints of the hips, which is what one sits on."""
    w = b.worn
    if not hasattr(b, "bottom"):
        b.bottom = np.flatnonzero(np.isin(w.strong, ("Hips", "LeftUpLeg", "RightUpLeg")) & np.isin(w.part, ("skin", "bottom")))
    P, W = clip["all"]; out = []
    for i in range(len(P)):
        q = w.posed(P, W, i, b.bottom); far = min(front, float(P[i, [b.of[s + "UpLeg"] for s in SIDES], 2].mean()) - BEHIND) if buttocks else front; on = q[(q[:, 2] < far) & (q[:, 2] > front - CHAIR[1]) & (abs(q[:, 0]) < CHAIR[0] / 2)]; out.append(np.sort(on[:, 1])[:6].mean() - SEAT if len(on) > 6 else 1.0)
    return np.array(out)


def sat(b, tip):
    """How a body sits with the pelvis tipped so far: where the pelvis is (as `Pose.hips`), where the front edge of the chair comes, how far it tips. Who has short legs sits on the front half, so that the soles reach the floor and the edge does not cut into the thighs."""
    t = np.arange(2) / FPS; feet = stood(b, t); hung = hanging(b)["hips"]; hip, knee, foot = b.at("LeftUpLeg"), b.at("LeftLeg"), b.stand("LeftFoot"); up, low = b.long("LeftUpLeg", "LeftLeg"), b.long("LeftLeg", "LeftFoot"); go = np.array([0, SEAT + .09 - hip[1], -.35]); front = 0.0
    for _ in range(7):
        aside = .55 * (foot[0] - hip[0]); y = foot[1] + np.sqrt(low ** 2 - .055 ** 2 - (foot[0] - hip[0] - aside) ** 2); z = foot[2] + .055; h = b.at("Hips") + hung + go + turn_of(0, tip, 0) @ (hip - b.at("Hips")); go[2] += z - np.sqrt(max(up ** 2 - (y - h[1]) ** 2 - aside ** 2, .01)) - h[2]
        clip = laid(b, Pose(t, np.repeat(go[None], 2, 0), np.array([[0, tip, 0]] * 2), np.array([[0, .02, 0]] * 2), np.zeros((2, 3)), feet, {})); P, W = clip["all"]; w = b.worn; i = np.flatnonzero(np.isin(w.strong, ("LeftLeg", "RightLeg")) & (w.part != "top")); q = w.posed(P, W, 0, i); calf = q[(q[:, 1] < SEAT - .02) & (q[:, 1] > SEAT - .16)]
        front = min(float(calf[:, 2].min()) - .015, float(P[0, b.of["LeftUpLeg"], 2]) + PERCH); go[1] -= under(b, clip, front, True)[0] + PRESSED
    return go, front, tip


LEANS = (.05, .09, .13, .18)
FORE = .20  # radians the shoulders come ahead for the hands to lie on the thighs


OVER, LEVEL = .03, .45  # cloth of a top so far (metres) over the thigh at the most, and that looks up so much, is lap

POINTS, STEEP = .28, 600  # fingers that go down more steeply lean against the belly: what the rest costs
NEAR, HOVERS = .035, 1500  # a palm farther than that over the thigh itself is on the belly and hovers there: what each metre more costs


class Lap:
    """What a hand of who sits lies on: the thigh with what is worn on it, the hem of a top too, as a surface in the axes of the floor."""

    def __init__(self, b, clip, side):
        from scipy.spatial import cKDTree
        w = b.worn; P, W = clip["all"]; rows_ = np.flatnonzero(np.isin(w.strong, (side + "UpLeg", side + "Leg")) & np.isin(w.part, ("skin", "bottom", "top"))); q = w.posed(P, W, 0, rows_); T = W[0] @ np.swapaxes(b.world, 1, 2); n = np.einsum("vij,vj->vi", T[[b.of[x] for x in w.strong[rows_]]], w.normals[rows_]); a, e = P[0, b.of[side + "UpLeg"]], P[0, b.of[side + "Leg"]]
        more = np.flatnonzero((w.part == "top") & ~np.isin(w.strong, (side + "UpLeg", side + "Leg", *w.chain["Left"], *w.chain["Right"]))); q_, n_ = w.posed(P, W, 0, more), np.einsum("vij,vj->vi", T[[b.of[x] for x in w.strong[more]]], w.normals[more]); own = np.isin(w.part[rows_], ("skin", "bottom")) & (n[:, 1] > .2)
        d = unit(e - a); by, i = cKDTree(q[own][:, [0, 2]]).query(q_[:, [0, 2]]); high = q_[:, 1] - q[own][i, 1]; lies = (by < .015) & (high > -.005) & (high < OVER) & (n_[:, 1] > LEVEL)  # a hem that hangs on the hips lies on the thigh as well; the steep front of a belly does not
        self.thigh = cKDTree(q[own][:, [0, 2]]), q[own][:, 1]; rows_, q, n = np.concatenate([rows_, more[lies]]), np.concatenate([q, q_[lies]]), np.concatenate([n, n_[lies]]); away = q - a - np.clip((q - a) @ d, 0, None)[:, None] * d; keep = ((away * n).sum(1) > .3 * np.linalg.norm(away, axis=1)) & (n[:, 1] > -.3) & ((q - a) @ d > -.02); top = keep & (w.part[rows_] == "top")
        if top.any():  # the hem of a top lies over the thigh: what is under it is not touched
            by, i = cKDTree(q[top][:, [0, 2]]).query(q[:, [0, 2]]); keep &= (w.part[rows_] == "top") | (by > .012) | (q[:, 1] > q[top][i, 1] + .004)
        self.q, self.n, self.a, self.e = q[keep], unit(n[keep]), a, e; self.tree = cKDTree(self.q)
        rows_ = np.flatnonzero(np.isin(w.strong, ("Hips", "Spine", "Spine1")) & ((w.part == "top") | (w.strong == "Hips") & (w.part == "bottom"))); self.belly = w.posed(P, W, 0, rows_), np.einsum("vij,vj->vi", T[[b.of[x] for x in w.strong[rows_]]], w.normals[rows_]); self.over = cKDTree(self.belly[0])

    def far(self, p):
        """How far places are from it, below nought inside."""
        d, i = self.tree.query(p, k=3); near = self.q[i]; w = 1 / (d + .002); w = w / w.sum(-1, keepdims=True); return (((p[..., None, :] - near) * self.n[i]).sum(-1) * w).sum(-1)

    def up(self, p):
        """How high a place is over the thigh itself, whatever is worn on it."""
        _, i = self.thigh[0].query(p[[0, 2]], k=4); return float(p[1] - self.thigh[1][i].max())

    def under(self, p):
        """How deep the deepest of some places is in the belly over it."""
        d, i = self.over.query(p); return max(0.0, float(np.where(d < .05, ((self.belly[0][i] - p) * self.belly[1][i]).sum(-1), 0).max()))

    def above(self, x, z, wide=.022):
        """The surface over a place of the floor: how high, and where it looks there."""
        i = np.linalg.norm(self.q[:, [0, 2]] - [x, z], axis=1) < wide; i = i & (self.n[:, 1] > .2)
        if i.sum() < 4:
            return None
        return float(np.percentile(self.q[i, 1], 85)), unit(self.n[i].mean(0))


class Flat:
    """A flat thing at the height nought, for a hand to lie on."""

    def far(self, p):
        return p[..., 1]

    def above(self, x, z, wide=0):
        return 0.0, UP

    def under(self, p):
        return 0.0


BENDS = [(a, c) for a in np.arange(-.35, .95, .10) for c in np.arange(.05, 1.0, .12)]  # of a finger that lies on something: at its root, and at the middle joint


def let_down(b, side, lap, spot, f):
    """An open hand let down on a lap: its middle over `spot` (left, ahead), the fingers along `f`: (wrist, axes of the hand, how far the palm is off it on the average)."""
    s = grip.skin(b, side); found = lap.above(*spot, .035)
    if found is None:
        return None
    high, n = found; flat_ = np.hypot(n[0], n[2]); n = n if n[1] > .5 else np.array([n[0] / flat_ * .866, .5, n[2] / flat_ * .866])
    if not hasattr(s, "lies"):  # the skin of a hand lies rolled round its bones, in the right one otherwise than in the left: `level` turns it so that the knuckles lie flat
        p = s.posed(grip.flat(SHAPES["push"])); d = p[s.of("Index1")].mean(0) - p[s.of("Pinky1")].mean(0); s.level = about(ASIDE, np.array([np.arctan2(d[1], abs(d[2])) * np.sign(d[2])]))[0]
        s.lies = s.posed(grip.flat(SHAPES["push"]))[(s.of("") & (s.points[:, 0] > .35 * b.knuckle)) | s.of("Index1") | s.of("Middle1") | s.of("Ring1") | s.of("Pinky1")]
        p = s.posed(grip.flat(SHAPES["push"])); s.pads = [p[s.of(x + "1")] for x in ("Index", "Pinky", "Middle")] + [p[s.of("") & (s.points[:, 0] > .15 * b.knuckle) & (s.points[:, 0] < .5 * b.knuckle)]]; s.ball = [(p[s.of("")], .0020), (p[s.of("Thumb1") | s.of("Thumb2")], .0036)]
    F = frame(f - (f @ n) * n, -n) @ s.level; at = np.array([spot[0], high + .05, spot[1]]) - F[:, 0] * .75 * b.knuckle; went = np.zeros(2)
    for k in range(14):  # down till the palm lies on it, and rolled till it does so under the first finger as under the last, tipped till it does so at the heel
        own = s.lies @ F.T; d = np.sort(lap.far(own + at)); at = at - n * (d[:max(4, len(d) // 25)].mean() + .0004) * .85
        if 1 < k < 11:
            q = [x @ F.T + at for x in s.pads]; off = [float(np.sort(lap.far(x))[:4].mean()) for x in q]; mid = at + F[:, 0] * .75 * b.knuckle
            for j, (one, other, most) in enumerate(((0, 1, .7), (2, 3, .35))):
                d = q[one].mean(0) - q[other].mean(0); long = np.linalg.norm(d); go = np.clip(went[j] + .6 * np.arctan2(off[one] - off[other], long), -most, most) - went[j]; went[j] += go; R = Rotation.from_rotvec(unit(np.cross(d, -n)) * go).as_matrix(); F = R @ F; at = mid + R @ (at - mid)
    at = at + n * max(0.0, *(-float(lap.far(x @ F.T + at).min()) - most for x, most in s.ball))  # the heel and the ball of the thumb press the cloth in, no more
    return at, F, float(np.percentile(lap.far(s.lies @ F.T + at), 40))


def spread_on(b, side, lap, at, F):
    """The shape of a hand let down there, every finger down on the cloth by itself, and how far each and the thumb stay off it."""
    s = grip.skin(b, side); v = grip.flat(SHAPES["push"]); v[17] = .75; costs, gaps = [], []
    if not hasattr(s, "bent"):
        s.bent = []
        for a, c in BENDS:
            u = v.copy(); u[:12] = np.tile([a, c, .45 * c], 4); s.bent.append(s.posed(u))
        s.bent = np.array(s.bent)
    for g, name in enumerate(grip.FINGERS):
        cost = np.array([1.5 * (a - .12 - .03 * g) ** 2 + 1.5 * (c - .22 - .03 * g) ** 2 for a, c in BENDS]); last = []
        for j, k in ((1, .3), (2, .8), (3, 1.2)):
            x = lap.far(s.bent[:, s.of(name + str(j))][:, ::2] @ F.T + at).min(1); cost = cost + (np.maximum(0, x) / .004) ** 2 * k + (np.minimum(0, x + .0010) / .0008) ** 2; last.append(x)
        costs.append(cost); gaps.append(np.maximum(0, np.maximum(last[1], last[2])))
    way = np.array(BENDS); like = 5 * ((way[:, None] - way[None]) ** 2).sum(2); told, back = costs[0], []  # the four together: none stands up or curls away by itself
    for cost in costs[1:]:
        step = told[:, None] + like; back.append(step.argmin(0)); told = step.min(0) + cost
    pick = [int(told.argmin())]
    for b_ in back[::-1]:
        pick.insert(0, int(b_[pick[0]]))
    off = [g[i] for g, i in zip(gaps, pick)]; v[:12] = np.concatenate([(*BENDS[i], .45 * BENDS[i][1]) for i in pick])
    best = None; end = s.of("Thumb2") | s.of("Thumb3")
    for wide in (.55, .30, .10):
        for out in (-.25, -.05, .15, .35, .6, .9):
            for along in (.45, .7, .95):
                for c in (.05, .25, .5, .8):
                    u = v.copy(); u[12:17] = wide, along, out, .05, c; p = s.posed(u)[end][::2] @ F.T + at; d = lap.far(p).min(); cost = min(3, max(0, d) / .004) ** 2 + (min(0, d + .001) / .0008) ** 2 + min(2.5, lap.under(p) / .004) ** 2 + 2 * (along - .8) ** 2 + (c - .2) ** 2 + 8 * (out - .2) ** 2 + 2 * (wide - .3) ** 2
                    if best is None or cost < best[0]:
                        best = cost, u[12:17], max(0, d)
    v[12:17] = best[1]; return v, np.array([*off, best[2]])


def lean_of(b):
    """How far the trunk leans ahead in sitting, for the hands to reach the thighs past the belly: found with where they lie."""
    if not hasattr(b, "laps"):
        t = np.arange(2) / FPS; w = b.worn; found = []
        for lean in LEANS:  # who has a belly or short arms leans ahead a little to reach them, from the hips
            go, front, tip = sits = sat(b, TIPPED)
            q = Pose(t, np.repeat(go[None], 2, 0), np.array([[0, tip, 0]] * 2), np.array([[.03, lean - .02, .01], [-.03, lean + .02, -.01]]), np.zeros((2, 3)), stood(b, t), {s: dict(fore=FORE) for s in SIDES}); bare = laid(b, q); P, W = bare["all"]; two = {}
            for s, k in SIDES.items():
                lap = Lap(b, bare, s); d = unit((lap.e - lap.a) * [1, 0, 1]); out = np.array([d[2], 0, -d[0]]) * k; S = P[0, b.of[s + "Arm"]]; best = []

                def tried(at, F, shape, high):
                    pole = (np.cos(high), np.sin(high), -.6); c = laid(b, replace(q, arms={s: dict(fore=FORE, place=np.repeat(at[None], 2, 0), turn=F, pole=pole, on=np.ones(2))}, shape={s: shape})); A, B = c["all"]; hit = clear.looked(w, A, B, s, [0], (), {}, thin=3).values(); deep = max([float(r[2].max()) for x in hit for r in x], default=0.0); H, E = (A[0, b.of[s + n]] for n in ("Hand", "ForeArm")); bend = float(np.degrees(np.linalg.norm(grip.bend_of(F[None], unit(H - E)[None])[0]))); return 2000 * max(0, deep - .0010) + 9000 * min(.004, max(0, deep - .0027)) + 9000 * max(0, deep - .020) + (max(0, bend - 30) / 8) ** 2 + .8 * (high + .7), deep, bend, pole
                for share, aside, turn_in in [(x, y, z) for x in (.42, .50, .58, .66, .74, .82, .90) for y in (-.01, .015, .04, .065, .09, .115, .14, .165) for z in (-.25, .1, .5, 1.0)]:
                    m = lap.a + (lap.e - lap.a) * share + out * aside; f = unit(d - out * turn_in)
                    if np.linalg.norm(m - .75 * b.knuckle * f + [0, .13, 0] - S) > b.reach:
                        continue
                    h = let_down(b, s, lap, m[[0, 2]], f)
                    if h is None or np.linalg.norm(h[0] - S) > .985 * b.reach:
                        continue
                    own = 12 * max(0, .85 + h[1][1, 1]) + STEEP * max(0, -h[1][1, 0] - POINTS) + HOVERS * max(0, lap.up(h[0] + .75 * b.knuckle * h[1][:, 0]) - NEAR) + 300 * max(0, h[2]) + 6 * abs(share - .62) + 18 * abs(aside - .01) + 1.5 * abs(turn_in - .20); got, high = min((tried(h[0], h[1], "push", x), x) for x in (-.7, 0.0, .5)); best.append((own + got[0], own, high, (share, aside, turn_in), h))
                full = []
                for _, own, high, where, h in sorted(best, key=lambda x: x[0])[:3]:
                    for up in (0, .002, .004, .007, .010):  # no deeper in the cloth than need be
                        up = h[0] + [0, up, 0]; v, off = spread_on(b, s, lap, up, h[1]); got = tried(up, h[1], v, high); full.append((own + got[0] + 300 * float(off.mean()) + 150 * float(off.max()), up, h[1], v, *got[1:], where, off))
                        if got[1] < .0014:
                            break
                if not full:
                    break
                best = min(full, key=lambda x: x[0]); T = W[0, b.of[s + "UpLeg"]]; two[s] = T.T @ (best[1] - P[0, b.of[s + "UpLeg"]]), T.T @ best[2], best
            if len(two) == 2:
                found.append((sum(two[s][2][0] for s in SIDES) + 45 * lean, lean, two, sits))
        _, b.sit_lean, b.laps, b.sits = min(found, key=lambda x: x[0]); b.all_two = [x[2] for x in found]; b.lap_found = [(round(x[0], 2), x[1]) for x in found]
    return b.sit_lean


def seated(b):
    """How a body sits with its hands on its thighs: `sat`, for the lean of the trunk that brings them there."""
    lean_of(b); return b.sits


def on_thighs(b, p, clip, on, bow):
    """The hands on the thighs, wherever these are: the palm on top of them, every finger down on the cloth, as far along and with the elbows as far out as the belly asks for. `on`: {side: share, picture by picture}."""
    lean_of(b)
    P, W = clip["all"]; arms = dict(p.arms); shape = dict(p.shape or {})
    for s in SIDES:
        T = W[:, b.of[s + "UpLeg"]]; at, F, told = b.laps[s]; o = np.asarray(on[s], float); arms[s] = {**p.arms.get(s, {}), "place": P[:, b.of[s + "UpLeg"]] + T @ at + arms[s].get("off", 0), "turn": T @ F @ about(F.T @ ASIDE, np.broadcast_to(arms[s].get("droop", 0.0), o.shape)), "pole": told[6], "on": o, "fore": FORE * o, "bow": (bow[s], .02, .03)}; q = np.interp(o, (.35, 1), (0, 1))[:, None]; shape[s] = grip.flat(SHAPES["loose"]) * (1 - q) + told[3] * q
    return replace(p, arms=arms, shape=shape)


def winged(b, p):
    """The elbows of hands that lie on something go out from the trunk, picture by picture, as far as they have to: who leans ahead has the belly between the arms."""
    ways = {s: [unit(np.asarray(p.arms[s]["pole"], float)), *(unit(np.array(v)) for v in ((1, -.1, -.45), (1, .3, -.25), (1, .7, 0)))] for s in SIDES}; deep = {s: [] for s in SIDES}
    for i in range(4):
        d = deep_arms(b, laid(b, replace(p, arms={s: {**p.arms[s], "pole": ways[s][i]} for s in SIDES})), step=2); [deep[s].append(np.maximum(0, d[s] - .002) + .003 * i) for s in SIDES]
    arms = {}
    for s in SIDES:
        share = np.eye(4)[np.argmin(deep[s], 0)]; arms[s] = {**p.arms[s], "pole": unit(gaussian_filter1d(share, 4, axis=0, mode="nearest") @ np.array(ways[s]))}
    return replace(p, arms=arms)


def settled(b, p, front, sit, on):
    """The pelvis meets the seat and stays on it: `sit` (0 to 1) says when it is on it. Then the hands."""
    lie = np.clip(sit * 2, 0, 1)
    for _ in range(3):
        clip = laid(b, p); gap, met = under(b, clip, front), under(b, clip, front, True); go = p.hips.copy(); go[:, 1] = go[:, 1] - sit * np.minimum(met + PRESSED, gap + PLANK - .004) * (met < .5) + (1 - sit) * np.maximum(0, .003 - PLANK * lie - gap); p = replace(p, hips=go)
    c, best = laid(b, p), {s: (9.0, .05) for s in SIDES}
    for x in (.03, .07, .11, .16) if min(o.min() for o in on.values()) < 1 else (.05,):  # round what is worn on the hips, no farther than need be
        d = deep_arms(b, laid(b, on_thighs(b, p, c, on, dict.fromkeys(SIDES, x))), step=2); best = {s: min(best[s], (max(.004, round(float(d[s].max()), 3)) + .09 * x, x)) for s in SIDES}
    p = on_thighs(b, p, c, on, {s: x for s, (_, x) in best.items()}); p = winged(b, p); clip = laid(b, p); clip["props"] = {"seat": chair(front)}; clip["sit"] = sit; clip["front"] = front; return freed(b, clip, bool(sit.min() > .99), on)


def sitting(b):
    """Sitting and waiting: the back breathes, the weight goes over from one side to the other, the eyes wander to somebody and later to a hand, which lifts and lies down again; the hands lie on the thighs."""
    t = np.arange(8 * FPS + 1) / FPS; go, front, tip = seated(b); air = breath(t, 4.0); q = waves(t, 12, 6, True); one = lambda *k: track(k, t, .2)[:, 0]; n = len(t); o = np.ones(n)
    yaw = one((0, 0), (1.0, 0), (1.7, .42), (3.1, .37), (3.9, .02), (4.4, -.02), (4.9, -.20), (6.0, -.17), (6.7, 0), (8, 0)); down = one((0, 0), (4.3, 0), (4.9, .20), (5.9, .17), (6.6, 0), (8, 0)); over = one((0, 0), (.6, 0), (1.8, 1), (3.4, .9), (4.9, -.9), (6.4, -.8), (7.7, 0), (8, 0)); late = np.interp(t - .2, t, over); up = soft((t - 4.75) / .45) * (1 - soft((t - 5.2) / .6))
    pelvis = np.stack([.03 * over, tip + .02 * np.abs(over) + .010 * q[:, 0], .034 * over], 1); chest = np.stack([.30 * np.interp(t - .15, t, yaw) + .006 * q[:, 2], lean_of(b) - .030 * air + .012 * q[:, 0] - .05 * late + .08 * np.interp(t - .15, t, down), -.045 * late], 1); head = np.stack([yaw + .01 * q[:, 3], .03 + .010 * q[:, 4] + down, .025 * late + .012 * q[:, 5]], 1)
    arms = {s: dict(lift=.016 * air) for s in SIDES}; arms["Right"].update(off=up[:, None] * [-.012, .040, .018], droop=.22 * np.interp(t + .05, t, up)); p = Pose(t, np.repeat(go[None], n, 0) + np.stack([.020 * over, 0 * t, 0 * t], 1), pelvis, chest, head, stood(b, t), arms); clip = settled(b, p, front, o, {s: o for s in SIDES}); clip["loop"] = True; return clip


def bow(b):
    """How far who sits down or stands up leans ahead: as far as anybody, or till the belly comes to lie on the hands."""
    return .92 - .22 * soft((b.belly() + .02) / .08)


def chair_path(b, t, back, down, lean, tip, look, sit, on, arms):
    """Between standing and sitting: `back`, `down`: how far (0 to 1) the pelvis is behind and below; `lean` of the trunk; `tip` of the pelvis."""
    go, front, _ = seated(b); feet = stood(b, t); pelvis = np.stack([.04 * look, tip, 0 * t], 1); hips = np.stack([0 * t, 0 * t, go[2] * back], 1); top = level(b, hips, pelvis, feet); hips[:, 1] = np.minimum(go[1] * down, top); chest = np.stack([.22 * look, lean, 0 * t], 1); head = np.stack([look, .30 * lean + .10 * np.abs(look), 0 * t], 1)
    return settled(b, Pose(t, hips, pelvis, chest, head, feet, arms), front, sit, on)


def sit_down(b):
    """A look at the chair, the trunk leans ahead while the hips go back and down, the seat is met softly, only then the back comes up and the hands find the thighs."""
    t = np.arange(int(2.6 * FPS) + 1) / FPS; _, _, tip = seated(b); most = bow(b); one = lambda *k: track(k, t, .06)[:, 0]; L = one((0, 0), (.18, .01), (.95, most), (1.30, most), (1.62, .67 * most), (2.15, lean_of(b) + .03), (2.45, lean_of(b)), (2.6, lean_of(b))); s = one((0, 0), (1.26, 0), (1.50, 1), (2.6, 1))
    return chair_path(b, t, soft((t - .12) / 1.25), soft((t - .22) / 1.26), L, L * AHEAD * (1 - s) + (tip + .28 * np.maximum(0, L - lean_of(b) - .05)) * s, one((0, 0), (.06, 0), (.38, .42), (.62, .40), (1.05, .04), (1.4, 0), (2.6, 0)), s, {x: soft((t - .72 - .05 * i) / .95) for i, x in enumerate(SIDES)}, {x: dict(swing=.35 * np.sin(np.pi * np.clip((t - .25) / 1.6, 0, 1)) ** 2, bend=.25 * np.sin(np.pi * np.clip((t - .25) / 1.6, 0, 1)) ** 2) for x in SIDES})


def stand_up(b):
    """The trunk goes ahead till the weight is over the feet, then the legs push, the hands help on the thighs, the back comes up last."""
    t = np.arange(int(2.3 * FPS) + 1) / FPS; _, _, tip = seated(b); most = bow(b); one = lambda *k: track(k, t, .06)[:, 0]; L = one((0, lean_of(b)), (.10, lean_of(b)), (.74, most), (.98, .96 * most), (1.45, .36 * most), (1.85, .02), (2.1, 0), (2.3, 0)); s = one((0, 1), (.64, 1), (.88, 0), (2.3, 0)); up = 1 - soft((t - .68) / 1.16)
    return chair_path(b, t, 1 - soft((t - .56) / 1.18), up, L, (tip + .28 * np.maximum(0, L - lean_of(b))) * s + L * AHEAD * (1 - s), 0 * t, s, {x: 1 - soft((t - 1.02 - .04 * i) / .74) for i, x in enumerate(SIDES)}, {x: dict(swing=.10 * np.sin(np.pi * np.clip((t - 1.0) / 1.2, 0, 1)) ** 2) for x in SIDES})


def balance(b, clip):
    """How far (metres) the middle of all masses is ahead of the ankles, picture by picture; the shares of the parts are those of the books."""
    P = clip["all"][0]; at = lambda n: P[:, b.of[n]]; z = .081 * at("Head") + .497 * (.5 * at("Hips") + .5 * at("Neck") + np.array([0, 0, 1.0]) * 0)
    for s in SIDES:
        z = z + .028 * (.56 * at(s + "Arm") + .44 * at(s + "ForeArm")) + .022 * (.6 * at(s + "ForeArm") + .4 * at(s + "Hand")) + .1 * (.57 * at(s + "UpLeg") + .43 * at(s + "Leg")) + .0465 * (.57 * at(s + "Leg") + .43 * at(s + "Foot")) + .0145 * (at(s + "Foot") + at(s + "ToeBase")) / 2
    return (z - (at("LeftFoot") + at("RightFoot")) / 2)[:, 2]


WALK = {"parleStand": stand, "parleWalk": walk, "parleHurry": hurry, "parleWalkCarry": walk_carry, "parleWalkBeach": walk_beach, "parleStepLeft": step_aside, "parleStepRight": lambda b: step_aside(b, "Right"), "parleStepBack": step_back, "parleTurnLeft": turn, "parleTurnRight": lambda b: turn(b, "Right"),
        "parleSitDown": sit_down, "parleSit": sitting, "parleStandUp": stand_up}


def main(argv):
    out, glb, *names = argv; worn = clear.Worn.read(glb); b = worn.body; b.worn = worn; shop.at_rest(b); clips = {}
    for n in names or WALK:
        c = WALK[n](b); told = looked(b, c); c = faces.given(b, c); clips[n] = {k: c[k] for k in KEPT if k in c}; print(Path(glb).stem, n, json.dumps(told), flush=True); Path(out).write_text(json.dumps({"clips": clips}, separators=(",", ":"), default=float))


def looked(b, c):
    """What is measured of a movement: arms in the body, a leg in the other, a leg too short for its foot (mm), the straightest and the most bent knee (degrees) and the hardest pull at hands and feet (m/s2)."""
    P = c["all"][0]; pull = lambda n: round(float(np.linalg.norm(np.diff(P[:, b.of[n]], 2, axis=0), axis=1).max()) * FPS ** 2, 1); out = {"seconds": c["times"][-1], "over": round(1000 * max(float(v.max()) for v in c["short"].values()), 1), "knee": [round(float(np.degrees(f([f(v) for v in c["knees"].values()])))) for f in (min, max)], "pull": {n: pull(n) for n in ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head", "Hips")}}
    if getattr(b, "worn", None) is not None:
        out["arms"] = {s: round(1000 * float(d.max()), 1) for s, d in deep_arms(b, c).items()}; out["legs"] = round(1000 * float(crossing(b, c, 1).max()), 1)
    if "told" in c:
        out["told"] = {k: v for k, v in c["told"].items() if k in ("out", "bag in legs", "bag over the floor", "hand", "half")}
    if "sit" in c:
        gap = 1000 * under(b, c, c["front"]); on = c["sit"] > .99; off = c["sit"] < .01; m = 1000 * balance(b, c); out["seat"] = {"on it": [round(float(f(gap[on])), 1) for f in (np.min, np.max)], "off it": round(float(gap[off].min()), 1) if off.any() else None, "weight ahead of the ankles as it is met or left": round(float(m[np.flatnonzero(off)[[0, -1]][np.argmax([on[-1], on[0]]) * -1 + 1]]) if off.any() else 0)}
        out["laps"] = {s: [*x[2][7], round(1000 * x[2][4], 1), round(x[2][5]), *(1000 * x[2][8]).round(1).tolist()] for s, x in b.laps.items()}
    return {**out, **{k: c[k] for k in ("speed", "went", "turned", "freed") if k in c}}


if __name__ == "__main__":
    main(sys.argv[1:])
