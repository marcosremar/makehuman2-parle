"""What makes a gesture look alive, for any movement of `toon_talk`: fingers that come one after the other, an arm that is never quite still, a face whose two sides and whose parts each have their own time, lids that
blink as lids do, eyes that stay on the other and leave them in jumps, and nobody who does a thing twice the same way.

    rng = someone(b, 203)                       chance that is always the same for this person, this movement and this `b.take` (0, 1, 2...: another time they do it)
    v = chained(keys, t, .055)                  a hand over time, finger by finger
    c["face"] = lively(c, face, said="talk")    the face of a movement, out of what it is told to show

Numbers, and where they are from (people measured; nothing recorded was taken over):
  blinks     17 a minute at rest, 26 in talk (Bentivoglio et al. 1997, Movement Disorders 12:1028); 76 ms to shut, 58 ms shut, 438 ms to open all the way, most of it done in 165 (Kwon et al. 2013, J R Soc Interface 10:20130227)
  smiles     0.59 s from nothing to all of it, and a little more on one side (Schmidt et al. 2006, J Nonverbal Behav 30:37; 2009, 33:35)
  hands      two ways of bending, all fingers together and the knuckles against the other joints, tell 80 % of all shapes of a hand (Santello et al. 1998, J Neurosci 18:10105): what fingers do by themselves is small
  collar     6 degrees up over the rise of an arm (Ludewig et al. 2009, J Bone Joint Surg 91:378)
How late one finger is after the other, and how long the eyes stay, are our own choice, by eye.

License information: data/licenses/makehuman_license.txt
"""
import zlib

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

FPS = 30
SIDES = ("Left", "Right")
ORDER = (.72, .48, .22, .0, .34)  # index, middle, ring, little finger, thumb: when each sets out, in shares of the chain; the end joints come after the knuckle
JOINTS = (.0, .18, .35)
SHUT, CLOSED, OPENS, ALL = .076, .058, .165, .273  # seconds of a blink
GAZE = np.radians([28, 22])  # how far the shapes of the gaze take an eye: aside, up and down (`toon_start.LOOK`)
TIMES = {"brow": -.07, "eyeWide": -.05, "eyeSquint": .03, "cheek": .06, "mouthSmile": .0, "mouthFrown": .04, "mouthPress": .02}  # how much later than it is told each part of the face comes: brows first, the cheek goes after the smile that lifts it
STAYS = {"mouthSmile": .60, "cheekSquint": .38, "browInnerUp": .30, "browOuterUp": .22, "mouthFrown": .30}  # how long (seconds) each is on its way out, at the least
RATE = {"talk": 26, "listen": 18, None: 19}  # blinks a minute
ON_THEM = {"talk": .62, "listen": .78, None: .76}  # how much of the time the eyes are on the other


def someone(b, seed, more=0):
    """Chance that belongs to this person in this movement this time."""
    return np.random.default_rng(zlib.crc32(f"{seed} {round(1e4 * b.reach)} {round(1e4 * b.high)} {getattr(b, 'take', 0)} {more}".encode()))


def slow(rng, t, pace=.45, many=1, round_=False, parts=((.6, 1.0), (.3, 1.83), (.15, 3.1))):
    """What wanders without ever coming back to the same: (T, many), about 1 at its largest, a few times as slow as a second. `round_`: it ends as it began."""
    long = t[-1]; out = np.zeros((len(t), many))
    for share, quick in parts:
        f = pace * quick * rng.uniform(.8, 1.25, many); f = np.maximum(1, np.round(f * long)) / long if round_ else f; out += share * np.sin(2 * np.pi * f * t[:, None] + rng.uniform(0, 2 * np.pi, many))
    return out


def waver(rng, t, v):
    """A look that is held is never held alike: it gets a little less and more again."""
    return v * (1 - .16 * np.clip(slow(rng, t, .55, 1)[:, 0] + .3, 0, 1))


def delays(rng, chain):
    """How late each of the numbers of a hand is (seconds)."""
    each = np.array(ORDER) * chain * rng.uniform(.9, 1.15, 5); each = each - each.min(); out = np.zeros(27); part = .6 * chain
    for g in range(4):
        out[3 * g:3 * g + 3] = each[g] + part * np.array(JOINTS)
    out[12:15] = each[4]; out[15:17] = each[4] + part * np.array(JOINTS[1:]); out[17] = each[1]; out[18:22] = out[22:26] = each[:4]; out[26] = each[4]; return out


def chained(v, t, late, round_=False):
    """A hand over time (T, 27) with every number of it so much later."""
    out = np.empty_like(v); long = t[-1]
    for j in range(v.shape[1]):
        at = (t - late[j]) % long if round_ else np.clip(t - late[j], 0, None); out[:, j] = np.interp(at, t, v[:, j])
    return out


def restless(rng, t, much, round_=False):
    """What the fingers of a hand that holds nothing do by themselves: a little all together, less each alone (T, 27)."""
    calm = ((.75, 1.0), (.25, 1.7)); all_, own = slow(rng, t, .30, 1, round_, calm), slow(rng, t, .36, 5, round_, calm); out = np.zeros((len(t), 27))  # (slow: what trembles more is not seen, and each key of it is paid for in the file)
    for g in range(4):
        out[:, 3 * g:3 * g + 3] = (.055 * all_ + .042 * own[:, g:g + 1]) * [1, 1.1, .6]
    out[:, 14:15] = .05 * own[:, 4:5]; out[:, 15:17] = .05 * own[:, 4:5] + .03 * all_; return out * np.asarray(much)[:, None]


def other_time(rng, t, much=.045):
    """Where in the movement one is at each moment: a little ahead, a little behind, but there at both ends."""
    u = t / t[-1]; go = sum(rng.uniform(-1, 1) / k * np.sin(np.pi * k * u) * np.sin(np.pi * u) for k in (1, 2, 3)); go = go * much * min(1, t[-1] / 3) / .8; go = go * min(1, .25 / max(1e-9, np.abs(np.gradient(go, t)).max())); return t + go


def at_times(c, t, when):
    """The movement `c` with what was at `when` now at `t`."""
    i = np.clip(np.searchsorted(t, when, "right") - 1, 0, len(t) - 2); u = np.clip((when - t[i]) / (t[i + 1] - t[i]), 0, 1); w = lambda v: u.reshape(-1, *[1] * (v.ndim - 1))
    mix = lambda v: (lambda v: v[i] * (1 - w(v)) + v[i + 1] * w(v))(np.asarray(v, float))

    def turned(m):
        a, b = Rotation.from_matrix(m[i]), Rotation.from_matrix(m[i + 1]); return (a * Rotation.from_rotvec((a.inv() * b).as_rotvec() * u[:, None])).as_matrix()

    def quat(q):
        q = mix(q); return np.round(q / np.linalg.norm(q, axis=1, keepdims=True), 5).tolist()
    return {**c, "turns": {n: quat(q) for n, q in c["turns"].items()}, "hips": np.round(mix(c["hips"]), 5).tolist(), "places": {n: mix(p) for n, p in c["places"].items()}, "world": {n: turned(m) for n, m in c["world"].items()}, **{k: {s: mix(v) for s, v in c[k].items()} for k in ("short", "wrist", "shape") if k in c}}


# ---- the face
def blink(t, at, far=1.0, slow_=1.0):
    """How far a lid is shut by a blink that begins at `at`."""
    u = (t - at) / slow_; ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); down = ease(u / SHUT); x = u - SHUT - CLOSED; return far * down * (1 - .88 * ease(x / OPENS) - .12 * ease(x / (OPENS + ALL)))


def blinks(rng, end, rate, wanted=(), edge=.35):
    """When somebody blinks: never by the clock, and gladly when the eyes go elsewhere."""
    out, at, mean = [], edge + rng.uniform(.1, .9) * min(1.2, .25 * end), 60 / rate; wanted = sorted(wanted)
    while at < end - .75:
        near = [x for x in wanted if abs(x - at) < .45]; at = near[0] if near else at
        if not out or at - out[-1] > .45:
            out.append(at)
        at = out[-1] + max(.7, mean * rng.lognormal(-.12, .5))
        if rng.random() < .10 and out[-1] + .45 < end - .75 and end > 5:
            out.append(out[-1] + .42)  # twice, one after the other
    return out[:int(np.ceil(1.3 * end * rate / 60))]


def jumped(t, keys):
    """The place the eyes are at, by jumps that take the time a jump of an eye takes (some 2 ms for a degree, and 20)."""
    out = np.tile(np.asarray(keys[0][1], float), (len(t), 1))
    for (_, a), (at, b) in zip(keys, keys[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float); long = .025 + .0022 * np.degrees(np.linalg.norm(b - a)); x = np.clip((t - at) / long, 0, 1); x = x * x * (3 - 2 * x); out = np.where(t[:, None] >= at, a + (b - a) * x[:, None], out)
    return out


def looks(rng, end, said, aside=(), edge=.25):
    """Where the eyes are, seen from the other (radians aside to the left, up): mostly on them, now on this eye and now on that one or the mouth, and away for a moment; `aside`: [(from, to, place)] where they are told to be elsewhere."""
    keys, at, on = [(0.0, (0.0, 0.0))], edge + rng.uniform(.1, .5), True; way = rng.choice([-1, 1]); deg = np.radians
    while at < end - .55:
        away = on and rng.random() > ON_THEM[said] and at > .9
        if away:
            way = -way if rng.random() < .6 else way; keys.append((at, (way * deg(rng.uniform(7, 14)), deg(rng.choice([-1, -1, .6]) * rng.uniform(4, 9))))); at += rng.uniform(.45, 1.0) * (1.25 if said == "talk" else .8); on = False
        else:
            keys.append((at, (deg(rng.uniform(-2.4, 2.4)), deg(rng.uniform(-2.6, 1.4))))); at += rng.lognormal(-.25, .45) + .25; on = True
    for a, z, place in aside:
        keys = [k for k in keys if k[0] < a - .1 or k[0] > z + .15]; here = [(a, place)]; x = a + rng.uniform(.5, .9)
        while x < z - .35:
            here.append((x, (place[0] + deg(rng.uniform(-3, 3)), place[1] + deg(rng.uniform(-2, 2))))); x += rng.uniform(.5, 1.1)
        keys = sorted(keys + here + [(z, (0.0, 0.0))], key=lambda k: k[0])
    return [k for k in keys if k[0] < end - .3] + [(end - .28, (0.0, 0.0))]


def gaze(c, b, keys):
    """The shapes of the gaze for eyes that are at `keys` (`looks`) whatever the head does: seen from the head they turn against it."""
    t = np.asarray(c["times"], float); R = c["world"]["Head"] @ b.world[b.of["Head"]].T; up = b.mouth + [0, .068, -.02]; eyes = c["places"]["Head"] + np.einsum("tij,j->ti", R, up - b.at("Head")); them = np.array([0, up[1], 1.6]); p = jumped(t, keys); d = them - eyes
    yaw, rise = np.arctan2(d[:, 0], d[:, 2]) + p[:, 0], np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])) + p[:, 1]; way = np.stack([np.sin(yaw) * np.cos(rise), np.sin(rise), np.cos(yaw) * np.cos(rise)], 1); own = np.einsum("tji,tj->ti", R, way)
    x, y = np.arctan2(own[:, 0], own[:, 2]) / GAZE[0], np.arcsin(np.clip(own[:, 1], -1, 1)) / GAZE[1]; x, y = .92 * np.tanh(x / .92), .85 * np.tanh(y / .85)  # an eye does not go to its very end
    edge = np.clip(np.minimum(t, t[-1] - t) / .12, 0, 1); x, y = x * edge, y * edge; on = lambda v: np.maximum(v, 0)
    return {"eyeLookOutLeft": on(x), "eyeLookInRight": on(x), "eyeLookInLeft": on(-x), "eyeLookOutRight": on(-x), **{f"eyeLookUp{s}": on(y) for s in SIDES}, **{f"eyeLookDown{s}": on(-y) for s in SIDES}}, [k[0] for k, a in zip(keys[1:], keys) if np.hypot(*(np.subtract(k[1], a[1]))) > np.radians(5)]


def spoken(t, face, speaks):
    """The face while it says something: `speaks` [(second, `core.toon.speech.Speech`)]. The mouth does what is said, a little more than in a talk close by, some of the smile stays, and brows go up at what is said loudest."""
    face = dict(face); n = len(t); mouth = {}; busy = np.zeros(n); beat = np.zeros(n)
    for start, speech in speaks:
        for i in np.flatnonzero((t >= start) & (t < start + speech.length)):
            for k, v in speech.at(t[i] - start).items():
                if not k.startswith("eye"):
                    mouth.setdefault(k, np.zeros(n))[i] = v * (.75 if k == "viseme_PP" else 1.25)
        busy = np.maximum(busy, np.clip(np.minimum(t - start, start + speech.length - t) / .15, 0, 1))
        for k, at in enumerate(loud(speech)):
            x = t - start - at + .08; beat = np.maximum(beat, (1.0 if k == 0 else .45) * np.exp(-.5 * (x / np.where(x < 0, .10, .30)) ** 2))
    for s in SIDES:  # the lids tighten a little while one means what one says, and give way where the brows fly up
        face["eyeSquint" + s] = np.maximum(face.get("eyeSquint" + s, np.zeros(n)), .30 * busy * (1 - beat)); face["cheekSquint" + s] = np.maximum(face.get("cheekSquint" + s, np.zeros(n)), .35 * busy)
    shut = mouth.get("viseme_PP", np.zeros(n))
    for k in list(face):
        if k.startswith("mouthSmile"):
            face[k] = face[k] * (1 - busy * (.35 + .5 * shut))
        elif k.startswith(("jaw", "mouth")):
            face[k] = face[k] * (1 - busy)
    for k in ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"):
        face[k] = np.maximum(face.get(k, np.zeros(n)), .95 * beat)
    for k, v in mouth.items():
        face[k] = np.maximum(face.get(k, np.zeros(n)), np.clip(v, 0, 1))
    return face


def loud(speech):
    """When in a sentence the loudest vowels are: the one that is most of all first."""
    from core.toon.speech import OPEN_LOUD, VOWELS
    those = sorted((m for m in speech.mouths if m.sound in VOWELS and m.strength >= OPEN_LOUD), key=lambda m: m.start - m.end); return [(m.start + m.end) / 2 for m in those[:3]]


def lively(c, b, face, seed, said=None, aside=(), speaks=()):
    """The face of a movement as a face does it. `face`: {shape: weights over time}, both sides alike, as `toon_outing.felt` gives them; `said`: "talk" or "listen"; `aside`: where the eyes are told to be (`looks`)."""
    t = np.asarray(c["times"], float); end, n = t[-1], len(t); rng = someone(b, seed, "face"); edge = np.clip(np.minimum(t, end - t) / .15, 0, 1); face = {k: np.asarray(v, float) for k, v in face.items()}; face = spoken(t, face, speaks) if speaks else face; zero = np.zeros(n); get = lambda k: face.get(k, zero)
    strong = 1 if zlib.crc32(f"{round(1e4 * b.reach)}{round(1e4 * b.high)}".encode()) % 2 else -1  # the side of the face that does more: always the same one of a person
    # what a face does not do alone: a smile lifts the cheek and the lower lid, high brows open the eye, low ones narrow it
    for s in SIDES:
        smile = get("mouthSmile" + s); face["mouthSmile" + s] = smile; face["cheekSquint" + s] = np.maximum(get("cheekSquint" + s), .95 * smile ** 1.2); high = np.maximum(get("browOuterUp" + s), .8 * get("browInnerUp"))
        face["eyeSquint" + s] = np.maximum(get("eyeSquint" + s), np.minimum(.52, .58 * smile ** 1.4 + .22 * get("browDown" + s))); face["eyeWide" + s] = np.maximum(get("eyeWide" + s), np.clip(.75 * high - .5 * smile - .6 * get("browDown" + s), 0, 1)); face["browOuterUp" + s] = np.maximum(get("browOuterUp" + s), .35 * get("browInnerUp"))
    # small things that come and go by themselves
    for name, much, pace in (("browOuterUp", .10, .5), ("browDown", .07, .35), ("mouthRollLower", .10, .30), ("mouthSmile", .07, .25), ("browInnerUp", .08, .45)):
        line = much * np.maximum(0, slow(rng, t, pace, 1)[:, 0] - .25)
        for k in ([name] if name in ("browInnerUp", "mouthRollLower") else [name + s for s in SIDES]):
            face[k] = get(k) + line * (1 - get(k))
    out = {}; leave = np.clip((end - .12 - t) / .55, 0, 1); leave = leave * leave * (3 - 2 * leave)
    for k, v in face.items():
        stay = next((x for w, x in STAYS.items() if k.startswith(w)), 0)  # what came goes slowly, each part in its own time
        if stay:
            v = v.copy()
            for i in range(1, n):
                v[i] = max(v[i], v[i - 1] * np.exp(-1 / FPS / stay))
            v = waver(rng, t, gaussian_filter1d(v, 1.5)) * leave
        side = {"t": 1, "": 0}.get(k[-1:] if k.endswith("Left") else "", 0) - (1 if k.endswith("Right") else 0); base = k.removesuffix("Left").removesuffix("Right"); wait = next((x for w, x in TIMES.items() if base.startswith(w)), 0.0) * (1 if base != "eyeBlink" else 0)
        if side and not base.startswith("eye"):  # the stronger side goes farther, and sets out first
            r = np.random.default_rng(zlib.crc32(f"{base} {round(1e4 * b.high)} {getattr(b, 'take', 0)}".encode())); v = v * (1 if side == strong else 1 - r.uniform(.12, .20)); wait += 0 if side == strong else r.uniform(.02, .05)
        elif side and base != "eyeBlink":
            v = v * (1 if side == strong else .92)
        out[k] = np.interp(t - wait, t, v)
    keys = looks(rng, end, said, aside); eyes, far = gaze(c, b, keys); shut = zero.copy(); sleepy = np.maximum(get("eyeBlinkLeft"), get("eyeBlinkRight")); held = maximum_filter1d(((sleepy > .35) | (face["eyeWideLeft"] > .5)).astype(float), 11); held = np.maximum(held, maximum_filter1d((sleepy > .8).astype(float), 55))  # nobody blinks while the eyes are shut already, or wide with surprise
    open_ = [x for x in np.arange(.4, end - .8, .1) if held[int(x * FPS)] == 0]; when = []
    for at in blinks(rng, end, RATE[said], far):  # one that has to wait comes as soon as it can
        free = [x for x in [at, *open_] if at <= x < at + .9 and held[min(n - 1, int(x * FPS))] == 0 and (not when or x - when[-1] > .4)]; when += free[:1]
    if not when and open_ and sleepy.max() < .5:  # nobody goes three seconds and more without: then as soon as the eyes are free
        when = [open_[int(.7 * len(open_))]]
    for at in when:
        at = round(at * FPS) / FPS; shut = np.maximum(shut, blink(t, at, 1.0, rng.uniform(.95, 1.10)))
    for s in SIDES:
        lid = np.maximum(shut, get("eyeBlink" + s)); lid = np.maximum(lid, .13 * get("mouthSmile" + s) ** 1.5); lid = np.maximum(lid, .32 * eyes["eyeLookDown" + s] ** 1.1); out["eyeBlink" + s] = lid
        for k in ("eyeWide", "eyeSquint"):
            out[k + s] = out[k + s] * (1 - lid)  # a lid that is shut is neither wide nor narrowed
        out["eyeWide" + s] = np.maximum(out["eyeWide" + s], .25 * eyes["eyeLookUp" + s] * (1 - lid)); out["cheekSquint" + s] = np.maximum(out["cheekSquint" + s], .12 * shut); out["browOuterUp" + s] = out["browOuterUp" + s] * (1 - .10 * shut)
    out.update(eyes); return {k: (np.clip(v, 0, 1) * edge).round(3).tolist() for k, v in sorted(out.items()) if np.max(v) > .004 or k.startswith(("eyeLook", "eyeBlink"))}
