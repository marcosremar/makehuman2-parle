"""
    License information: data/licenses/makehuman_license.txt

    The figure of somebody of our own, made of the plain woman or man of `toon_start` before the head is styled: the body from the neck down. Numpy alone.

    Three things one after the other, all of them told in words and round numbers chosen by eye (`FIGURES`), nobody's measures:
    1. MakeHuman's own targets (hips, waist, bust, wrists...), by shares.
    2. `built`: how long and how broad each part is, by the bones: legs longer, hands and feet smaller. What is drawn round a joint goes with it, so the skeleton read off the points stays right.
    3. `drawn`: arms and legs as an illustrator draws them. A limb is a line from joint to joint with a girth at each height; muscles, tendons and the knots at knee and elbow go but for a part
       (`KEEPS`), and the girth goes along a smooth curve (`leg`, `arm`: radius in shares of the length of the limb).

    Points are those of the base mesh with its helpers, in metres, y up, the face to +z, the character's left to +x.
"""
from types import SimpleNamespace

import numpy as np

SKIN = 13380
SIDES = ("Left", "Right")

BOTH = lambda name, much: {f"armslegs/l-{name}": much, f"armslegs/r-{name}": much}
# On everybody: under thin cloth nothing stands out of a chest.
PLAIN = {"female": {"breast/nipple-point-decr": 1.0, "breast/nipple-size-decr": 1.0}, "male": {"torso/torso-muscle-pectoral-decr": 0.6, "breast/nipple-point-decr": 1.0, "breast/nipple-size-decr": 0.5}}
MEASURE = lambda **some: {f"measure/measure-{name.replace('_', '-')}": much for name, much in some.items()}

# How much of the small forms of a limb stays (kneecap, elbow, the cord behind a heel).
KEEPS = 0.12
# The form of a bare leg over the girths a figure is told with: a full thigh, in at the knee, the calf high, not a third of the way down, and under it a long slim shin (how far down the limb; times).
LEG_FORM = ((0.10, 1.00), (0.45, 1.00), (0.70, 0.995), (0.88, 0.97), (1.00, 0.98), (1.10, 0.97), (1.30, 1.10), (1.50, 1.00), (1.74, 0.87), (1.90, 0.89), (2.10, 0.97))
# A leg is deeper than it is broad, most at the middle of the thigh and down the shin, and the least at the knee (how far down; the share it is deeper, and as much less broad).
LEG_OVAL = ((0.10, 0.09), (0.50, 0.075), (0.80, 0.045), (1.00, 0.015), (1.20, 0.025), (1.42, 0.085), (1.70, 0.11), (1.86, 0.09), (2.10, 0.00))
# And round it, on the outside, in front, behind (how far down; degrees from in front, outwards; how far along, how far round; how high, a share of the girth): the cap of the knee and the hollows beside it, the
# muscles over it, the two heads of the calf, the outer one higher, and behind the knee the soft flesh between thigh and calf (without it a bent leg had a hole there). Soft swellings and no lines.
LEG_ROUNDS = ((1.00, 0, 0.075, 40, 0.170), (1.02, 70, 0.11, 32, -0.080), (1.03, -70, 0.11, 32, -0.085), (1.14, 0, 0.06, 44, -0.045), (0.80, -55, 0.15, 44, 0.055), (0.70, 60, 0.22, 48, 0.035),
              (1.31, 100, 0.27, 62, 0.085), (1.38, -112, 0.25, 58, 0.060), (1.34, 180, 0.28, 50, 0.040), (1.03, 180, 0.15, 62, 0.20))
# By sex: `targets`; `long`, how much longer each part is; `size`, how much larger hands, feet; `leg`, `arm`: (how far down the limb, 1 is the knee or elbow and 2 the ankle or wrist; the radius).
FIGURES = {
    "female": dict(targets={}, long={}, size={}, leg=(), arm=()),
    "male": dict(targets={}, long={}, size={}, leg=(), arm=()),
    # Short, slim shoulders and waist, broad hips and strong thighs, and from there one long line down to a slim ankle; hands and feet small.
    "larissa": dict(
        seat=0.06, hips=0.14, nipped=0.255, slim=0.90, sink=0.20,
        side=dict(front=((0.0, 0.024), (0.18, 0.020), (0.38, 0.008), (0.56, 0.012), (0.67, 0.026), (0.76, 0.036), (0.86, 0.078), (0.93, 0.066), (1.02, 0.010)), back=((0.0, 0.004), (0.18, 0.018), (0.36, 0.0), (0.55, 0.008), (0.72, 0.004), (0.90, 0.0)), thigh=((0.0, 0.018), (0.15, 0.031), (0.55, 0.031), (0.85, 0.018)), round=0.050),
        targets={**MEASURE(waist_circ_decr=0.45, bust_circ_decr=0.75, shoulder_dist_decr=0.75, neck_circ_decr=0.7), "neck/neck-trans-backward": 0.3, "hip/hip-scale-horiz-decr": 0.35, "hip/hip-scale-depth-decr": 0.2, "buttocks/buttocks-volume-decr": 0.4},
        scale=1.10, slope=0.20,
        long=dict(thigh=1.03, shin=1.05, trunk=0.95, neck=0.84, shoulder=0.58, upperarm=0.885, forearm=0.895), size=dict(body=0.84, hand=0.90, foot=0.95),
        leg=((0.1, 0.115), (0.35, 0.106), (0.7, 0.079), (1.0, 0.0545), (1.3, 0.0505), (1.65, 0.0345), (1.88, 0.0295), (2.1, 0.0315)),
        arm=((0.2, 0.105), (0.5, 0.099), (0.95, 0.079), (1.25, 0.084), (1.6, 0.064), (1.9, 0.046), (2.1, 0.0385))),
    # Upright and lean, broad sloping shoulders on a long trunk.
    "rafael": dict(
        seat=0.28, hips=0.10, nipped=0.07, upright=0.85,
        side=dict(front=((0.0, 0.032), (0.18, 0.055), (0.36, 0.050), (0.55, 0.048), (0.72, 0.012), (0.95, 0.0)), back=((-0.02, 0.0), (0.16, 0.006), (0.36, 0.030), (0.55, 0.026), (0.72, 0.012), (0.88, 0.0))),
        targets={**MEASURE(shoulder_dist_incr=0.55, waist_circ_decr=0.2, neck_circ_decr=0.4), "hip/hip-scale-horiz-decr": 0.6, "hip/hip-scale-depth-decr": 0.6, "buttocks/buttocks-volume-decr": 0.8}, scale=1.13, slope=0.24,
        long=dict(thigh=0.955, shin=1.07, trunk=1.065, neck=0.88, shoulder=0.84), size=dict(body=0.84, hand=0.92, foot=0.94),
        leg=((0.1, 0.0961), (0.4, 0.0810), (0.7, 0.0702), (1.0, 0.0491), (1.3, 0.0497), (1.65, 0.0343), (1.88, 0.0307), (2.1, 0.0328)),
        arm=((0.2, 0.107), (0.5, 0.090), (0.95, 0.076), (1.25, 0.078), (1.6, 0.057), (1.9, 0.040), (2.1, 0.039))),
    # Narrow shoulders, slim arms, hips broader than those.
    "gabriela": dict(
        seat=0.06, hips=0.11, nipped=0.255, slim=0.92, sink=0.18,
        side=dict(front=((0.0, 0.024), (0.18, 0.020), (0.38, 0.008), (0.56, 0.012), (0.67, 0.026), (0.76, 0.036), (0.86, 0.078), (0.93, 0.066), (1.02, 0.010)), back=((0.0, 0.004), (0.18, 0.018), (0.36, 0.0), (0.55, 0.008), (0.72, 0.004), (0.90, 0.0)), thigh=((0.0, 0.018), (0.15, 0.031), (0.55, 0.031), (0.85, 0.018)), round=0.050),
        targets={**MEASURE(waist_circ_decr=0.5, bust_circ_decr=1.3, shoulder_dist_decr=0.75, neck_circ_decr=0.7), "neck/neck-trans-backward": 0.3, "hip/hip-scale-horiz-decr": 0.35, "hip/hip-scale-depth-decr": 0.25, "buttocks/buttocks-volume-decr": 0.45},
        scale=1.13, slope=0.20, long=dict(thigh=1.05, shin=1.08, trunk=0.96, neck=0.74, shoulder=0.60, upperarm=0.89, forearm=0.90), size=dict(body=0.84, hand=0.86, foot=0.94),
        leg=((0.1, 0.1115), (0.35, 0.0945), (0.7, 0.074), (1.0, 0.0515), (1.3, 0.0475), (1.65, 0.033), (1.88, 0.0285), (2.1, 0.0305)),
        arm=((0.2, 0.0985), (0.5, 0.092), (0.95, 0.0745), (1.25, 0.080), (1.6, 0.0615), (1.9, 0.045), (2.1, 0.0375))),
    # A great round belly on narrow hips, narrow sloping shoulders, a short thick neck, thick arms, sturdy calves on small feet.
    "tiao": dict(
        stout=True, yoke=1.0, hips=0.24, belly=(0.21, 0.415, 0.500, 0.50),
        side=dict(front=((0.0, 0.050), (0.12, 0.030), (0.36, 0.010), (0.55, 0.075), (0.70, 0.088), (0.95, 0.0)), back=((-0.02, 0.055), (0.16, 0.062), (0.36, 0.0), (0.55, -0.016), (0.72, -0.012), (0.88, 0.0))),
        targets={**MEASURE(waist_circ_incr=1.2, underbust_circ_incr=0.2, hips_circ_decr=0.2, shoulder_dist_decr=0.4, neck_circ_incr=0.6), "stomach/stomach-pregnant-incr": 0.2, "torso/torso-scale-depth-incr": 0.3, "torso/torso-scale-horiz-decr": 0.7},
        scale=1.16, slope=0.12, long=dict(thigh=0.88, shin=0.88, trunk=0.97, neck=0.80, shoulder=0.74, upperarm=0.92, forearm=0.90), size=dict(body=0.84, hand=0.80, foot=0.90),
        leg=((0.1, 0.138), (0.4, 0.133), (0.7, 0.112), (1.0, 0.077), (1.3, 0.081), (1.65, 0.053), (1.88, 0.046), (2.1, 0.046)),
        arm=((0.2, 0.146), (0.5, 0.128), (0.95, 0.108), (1.25, 0.106), (1.6, 0.082), (1.9, 0.060), (2.1, 0.056))),
}


# What the whole family has beside that, by sex, whoever it is: times on how long a part is and on its size. The knee sits low and the elbow too, over a short forearm; the hips are narrow from joint to joint,
# the shoulders broad; the hands of a cartoon. And how they hold themselves (`set_back`).
HELD = {"female": (0.060, 0.030, 0.033, 0.0, -0.045), "male": (0.080, 0.080, 0.085, 0.045, 0.022)}
SHARES = {"female": dict(long=dict(shoulder=1.235, pelvis=0.955, upperarm=0.90, forearm=0.93, thigh=1.04, shin=0.975), size=dict(hand=1.10, foot=0.91)),
          "male": dict(long=dict(shoulder=1.08, pelvis=0.845, upperarm=1.10, forearm=0.92, thigh=1.09, shin=0.927), size=dict(hand=1.19))}


def told(sex, name=None):
    """What is said of somebody's figure: that of their sex, and over it their own, with the SHARES of the family on it."""
    plain, own = FIGURES[sex], FIGURES.get(name) or {}
    out = {**plain, **own}
    for word in ("targets", "long", "size"):
        out[word] = {**plain[word], **own.get(word, {})}
    if own and name != sex:
        out.setdefault("set_back", HELD[sex])
        for word, times in SHARES[sex].items():
            out[word] = {**out[word], **{part: out[word].get(part, 1.0) * much for part, much in times.items()}}
    return out


def scale_of(name, height=None):
    """By how much the whole person, head and all, is made larger at the very end (`toon_start.made`): until they are as tall as their `stature` says, if one knows how tall they came out (`height`)."""
    own = FIGURES.get(name) or {}
    return own["stature"] / height if height and own.get("stature") else own.get("scale", 1.0)


def smooth(low, high, value):
    share = np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)
    return share * share * (3 - 2 * share)


# ---- 2. how long and how broad

def built(points, how):
    """The points with every bone as long, and what hangs on it as large, as told."""
    import toon_start as start

    made = start.rig()
    head, tail = ({name: start.joint(points, name + end) for name in made.names} for end in ("", "!"))
    part = lambda name: next((word for word, begins in (("thigh", "upperleg"), ("shin", "lowerleg"), ("foot", ("foot", "toe")), ("upperarm", "upperarm"), ("forearm", "lowerarm"),
                                                        ("hand", ("wrist", "finger", "metacarpal")), ("shoulder", ("clavicle", "shoulder")), ("pelvis", "pelvis"), ("trunk", "spine"), ("neck", "neck")) if name.startswith(begins)), None)
    long, size = how["long"], how["size"]
    turn, at, end = {}, {}, {}
    for name in made.names:
        above = made.bones[name]["parent"]
        word = part(name)
        # `body` is the size of all that is no head: smaller than 1 it leaves the head a little too large, as in a cartoon.
        even = size.get(word, 1.0) * (size.get("body", 1.0) if word and word != "pelvis" else 1.0)
        way = tail[name] - head[name]
        axis = way / max(np.linalg.norm(way), 1e-9)
        times = long.get(word, 1.0)
        turn[name] = even * (np.eye(3) + (times - 1) * np.outer(axis, axis))
        if word == "shoulder":
            # Sloping shoulders: the end of the collar bone comes down by that share of its length.
            turn[name] = turn[name] - np.outer((0, how.get("slope", 0.0), 0), axis)
        # A bone begins where the one above it takes the place it began at.
        at[name] = head[name] if above is None else at[above] + turn[above] @ (head[name] - head[above])
    out = np.zeros_like(points)
    for number, name in enumerate(made.names):
        share = made.share[:, number:number + 1]
        some = share[:, 0] > 0
        out[some] += share[some] * (at[name] + (points[some] - head[name]) @ turn[name].T)
    # The little helpers a joint is the middle of go as a block with the bone that begins there.
    # (The middle of a limb is told by the helpers of both its ends at once: moved with it they left the knee and the elbow half way behind, off the skin round them.)
    blocks = {frozenset(np.asarray(some).tolist()) for some in made.joints.values()}
    of_two = lambda some: any(other < some for other in blocks)
    for name in made.names:
        for word, place in (("tail", at[name] + turn[name] @ (tail[name] - head[name])), ("head", at[name])):
            some = np.array(made.joints[made.bones[name][word]])
            if of_two(frozenset(some.tolist())):
                continue
            some = some[some >= SKIN]
            out[some] = points[some] - points[some].mean(axis=0) + place if len(some) else out[some]
    out[:, 1] -= out[:SKIN, 1].min()
    return out


# ---- 3. the limbs drawn

def line_of(joints, side, names):
    return np.array([joints[side + name] for name in names])


def along(points, line):
    """Of each point: how far down the limb (0 its beginning, 1 the joint in the middle, 2 its end; beyond these too), the nearest place on the axis, which bends softly at the middle joint."""
    (a, b, c) = line
    first, second = b - a, c - b
    # A curve through the three joints, straight but for the last fifth before and after the middle one.
    ts = np.linspace(-0.4, 2.4, 281)
    curve = np.where(ts[:, None] < 1, a + ts[:, None] * first, b + (ts[:, None] - 1) * second)
    kernel = np.hanning(43)
    kernel /= kernel.sum()
    padded = np.concatenate([curve[:1] + (np.arange(-21, 0)[:, None]) * (curve[1] - curve[0]), curve, curve[-1:] + np.arange(1, 22)[:, None] * (curve[-1] - curve[-2])])
    curve = np.stack([np.convolve(padded[:, axis], kernel, "valid") for axis in range(3)], axis=1)
    tangent = np.gradient(curve, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    t = np.empty(len(points))
    for some in np.array_split(np.arange(len(points)), len(points) // 2000 + 1):
        t[some] = ts[((points[some, None] - curve[None]) ** 2).sum(axis=2).argmin(axis=1)]
    for _ in range(3):
        place, way = (np.stack([np.interp(t, ts, some[:, axis]) for axis in range(3)], axis=1) for some in (curve, tangent))
        step = np.stack([np.interp(t, ts, np.linalg.norm(np.gradient(curve, ts, axis=0), axis=1))])[0]
        t = np.clip(t + ((points - place) * way).sum(axis=1) / step, -0.4, 2.4)
    place, way = (np.stack([np.interp(t, ts, some[:, axis]) for axis in range(3)], axis=1) for some in (curve, tangent))
    return t, place, way / np.linalg.norm(way, axis=1, keepdims=True)


def basis(t, angle, knots, waves=2):
    """Smooth functions of the height (hats that overlap softly) times waves round the limb."""
    gap = knots[1] - knots[0]
    far = np.abs(t[:, None] - knots) / gap
    hats = np.where(far < 1, 2 / 3 - far ** 2 + far ** 3 / 2, np.where(far < 2, (2 - far) ** 3 / 6, 0))
    rounds = np.stack([np.ones_like(angle)] + [wave(number * angle) for number in range(1, waves + 1) for wave in (np.cos, np.sin)], axis=1)
    return (hats[:, :, None] * rounds[:, None]).reshape(len(t), -1), hats


def leg_form(t, angle, much=1.0):
    """By how much a leg is wider than told at some places (how far down it, radians from in front, outwards): LEG_FORM, LEG_OVAL and LEG_ROUNDS, or `much` (0..1) of them."""
    out = curve_through(*np.array(LEG_FORM).T, t) + curve_through(*np.array(LEG_OVAL).T, t) * np.cos(2 * angle)
    for down, turn, long, wide, high in LEG_ROUNDS:
        away = ((t - down) / long) ** 2 + (((np.degrees(angle) - turn + 180) % 360 - 180) / wide) ** 2
        out = out + high * np.exp(-0.9 * away)
    return 1 + much * (out - 1)


def limb(points, line, share, table, ends, ahead, keeps=KEEPS, waves=2, bowed=1.0, form=None):
    """The steps (n x 3) that draw one limb. `form(t, angle)`: how much wider than its table it is, place by place. `share`: how much of each point belongs to it; `ends`: the heights between which it is wholly drawn and those where that has faded out."""
    t, place, way = along(points, line)
    fades = smooth(ends[0], ends[1], t) * (1 - smooth(ends[2], ends[3], t)) * smooth(0.5, 0.95, share)
    some = (share > 0.5) & (t > ends[0] - 0.1) & (t < ends[3] + 0.1)
    off = points - place
    off -= (off * way).sum(axis=1, keepdims=True) * way
    far = np.linalg.norm(off, axis=1)
    front = ahead - (way @ ahead)[:, None] * way
    front /= np.linalg.norm(front, axis=1, keepdims=True)
    side = np.cross(way, front)
    angle = np.arctan2((off * side).sum(axis=1), (off * front).sum(axis=1))
    knots = np.arange(ends[0] - 0.4, ends[3] + 0.45, 0.17)
    wide, hats = basis(t[some], angle[some], knots, waves)
    # A little stiffness keeps a place with few points quiet.
    count = 1 + 2 * waves
    bend = np.kron(np.diff(np.eye(len(knots)), 2, axis=0), np.eye(count)) * 1.5
    found = np.linalg.lstsq(np.concatenate([wide, bend, 1e-3 * np.eye(wide.shape[1])]), np.concatenate([far[some], np.zeros(len(bend) + wide.shape[1])]), rcond=None)[0]
    # How much of its bow to the side a limb keeps: a shin goes straight from the knee to the ankle, or the legs look bent.
    found[2::count] *= bowed
    fit = wide @ found
    middle = hats @ found.reshape(len(knots), count)[:, 0]
    length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    new = np.zeros(len(points))
    wanted = middle
    if len(table):
        rows = np.array(table, float)
        from_curve = curve_through(rows[:, 0], rows[:, 1] * length, t[some])
        wanted = from_curve
    # The girth as told; the form round it (a calf goes back, a thigh ahead) grows and shrinks with it.
    new[some] = (fit + keeps * (far[some] - fit)) * wanted / np.maximum(middle, 1e-6) * (1.0 if form is None else form(t[some], angle[some]))
    grow = np.where(some, new / np.maximum(far, 1e-9) - 1, 0) * fades
    return off * grow[:, None], SimpleRows(t[some], middle / length)


class SimpleRows:
    """The girth a limb came with: for whoever wants to look at it."""

    def __init__(self, t, radius):
        self.t, self.radius = t, radius

    def at(self, places):
        order = np.argsort(self.t)
        return np.interp(places, self.t[order], self.radius[order])


def curve_through(xs, ys, x):
    """A smooth curve through a few places that never swings over them (Fritsch and Carlson)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    gap, rise = np.diff(xs), np.diff(ys) / np.diff(xs)
    slope = np.empty(len(xs))
    slope[0], slope[-1] = rise[0], rise[-1]
    same = rise[1:] * rise[:-1] > 0
    slope[1:-1] = np.where(same, 2 * rise[1:] * rise[:-1] / np.where(same, rise[1:] + rise[:-1], 1), 0)
    n = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(gap) - 1)
    u = np.clip((x - xs[n]) / gap[n], 0, 1)
    return ys[n] * (1 + 2 * u) * (1 - u) ** 2 + ys[n + 1] * u * u * (3 - 2 * u) + gap[n] * (slope[n] * u * (1 - u) ** 2 - slope[n + 1] * u * u * (1 - u))


def with_belly(points, joints, weights, ball):
    """A belly as a ball in the trunk: `ball` tells how high its middle lies between hips and neck, and how wide, how deep and how high it is (halves), all in shares of the way from the hips to the
    neck. What is not as far out as the ball goes there; the back stays. Folds under breast and belly are evened out first."""
    import toon_heads
    import toon_start as start

    hip, neck = joints["LeftUpLeg"][1], joints["Neck"][1]
    long, (up, wide, deep, high) = neck - hip, ball
    trunk = np.clip(weights[:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2")]].sum(axis=1) + 0.5 * weights[:, [start.NUMBER[side + "UpLeg"] for side in SIDES]].sum(axis=1), 0, 1)
    middle = np.array([0, hip + up * long, joints["Spine1"][2]])
    front = lambda some: smooth(-0.10 * long, 0.10 * long, some[:SKIN, 2] - middle[2])
    level = lambda some: (some[:SKIN, 1] - hip) / long
    zone = lambda some: trunk * front(some) * smooth(-0.15, 0.05, level(some)) * (1 - smooth(0.86, 1.0, level(some)))
    out = toon_heads.eased(points, zone(points), 80, 0.45)
    off = out[:SKIN] - middle
    flat, angle = np.hypot(off[:, 0], off[:, 2]), np.arctan2(off[:, 0], off[:, 2])
    round_ = np.sqrt(np.clip(1 - (off[:, 1] / (high * long)) ** 2, 0, 1))
    reach = round_ * long / np.sqrt((np.sin(angle) / wide) ** 2 + (np.cos(angle) / deep) ** 2)
    soft = 0.10 * long
    near = np.maximum(soft - np.abs(flat - reach), 0) / soft
    far = np.maximum(flat, reach) + near * near * soft / 4
    out[:SKIN] += (off * (1, 0, 1)) * (trunk * smooth(-0.03 * long, 0.14 * long, off[:, 2]) * (far / np.maximum(flat, 1e-6) - 1))[:, None]
    return toon_heads.eased(out, zone(out), 14, 0.5)


def flat_front(points, joints, weights, much):
    """The front of the trunk brought to one line from the hips to the chest by that share: no chest that juts out over a hollow."""
    import toon_start as start

    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    trunk = weights[:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2")]].sum(axis=1)
    skin = points[:SKIN]
    level, front = (skin[:, 1] - hip) / long, skin[:, 2] - joints["Spine1"][2]
    steps = np.linspace(0.0, 0.85, 18)
    far = np.array([skin[(trunk > 0.6) & (np.abs(level - step) < 0.04) & (np.abs(skin[:, 0]) < 0.12), 2].max() for step in steps])
    some = (steps > 0.05) & (steps < 0.76)
    line = np.polyval(np.polyfit(steps[some], far[some], 1), steps)
    shift = np.interp(level, steps, line - far) * smooth(-0.02, 0.12, level) * (1 - smooth(0.72, 0.92, level))
    out = points.copy()
    out[:SKIN, 2] += much * shift * trunk * smooth(-0.02, 0.07, front)
    return out


# The chest of a man as drawn: two flat plates whose lower edge is only hinted and a faint line between them; on who has no belly a hint of the muscles under it (metres on a trunk half a metre long).
PLATE, MIDDLE_LINE, UNDER_PLATE = 0.0105, 0.0060, 0.0036


def flat_chest(points, joints, weights, lean):
    """The front of a man's trunk from the ribs to the collar bones on one even round: the breasts of the base, whose shade made them a woman's, go. `lean` (0..1): how much of the drawn form lies on it."""
    import toon_heads
    import toon_start as start

    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    trunk = weights[:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2")]].sum(axis=1)
    # First all of the breast, out to under the arm, evened with what is round it: its outer end would stay as a horn.
    level = (points[:SKIN, 1] - hip) / long
    points = toon_heads.eased(points, np.clip(1.3 * trunk, 0, 1) * smooth(-0.05, 0.0, points[:SKIN, 2] - joints["Spine2"][2]) * smooth(0.40, 0.50, level) * (1 - smooth(0.80, 0.90, level)), 60, 0.5)
    skin = points[:SKIN]
    half = np.abs(skin[(trunk > 0.8) & (np.abs((skin[:, 1] - hip) / long - 0.58) < 0.05), 0]).max()
    level, aside = (skin[:, 1] - hip) / long, skin[:, 0] / half
    ahead = smooth(-0.01, 0.05, skin[:, 2] - joints["Spine2"][2])
    # Across it is one flat bow from side to side, as far ahead as the middle of the breast bone is: the breasts tell nothing of it.
    some = (trunk > 0.6) & (ahead > 0.5) & (level > 0.30) & (level < 0.95) & (np.abs(aside) < 0.10)
    line, back = np.polyval(np.polyfit(level[some], skin[some, 2], 3), np.clip(level, 0.30, 0.95)), joints["Spine2"][2]
    wanted = back + (line - back) * np.clip(1 - np.abs(aside) ** 2.6, 0.02, 1) ** 0.5
    zone = trunk * ahead * smooth(0.34, 0.50, level) * (1 - smooth(0.82, 0.94, level)) * (1 - smooth(0.80, 0.98, np.abs(aside)))
    x = np.abs(aside)
    # Each plate: full from the middle to the armpit, softly over at its lower edge, which goes up to the outside.
    edge = 0.615 + 0.07 * smooth(0.35, 0.85, x)
    plate = smooth(edge - 0.025, edge + 0.035, level) * (1 - smooth(0.76, 0.90, level)) * smooth(0.02, 0.16, x)
    form = PLATE * plate - MIDDLE_LINE * np.exp(-(x / 0.07) ** 2) * smooth(0.25, 0.45, level) * (1 - smooth(0.80, 0.88, level))
    form += UNDER_PLATE * np.exp(-((x - 0.20) / 0.13) ** 2) * np.cos(2 * np.pi * (level - 0.545) / 0.125) * smooth(0.22, 0.32, level) * (1 - smooth(0.56, 0.62, level))
    out = points.copy()
    out[:SKIN, 2] += zone * 0.92 * (wanted - skin[:, 2])
    out[:SKIN, 2] += lean * long / 0.5 * form * trunk * ahead * (1 - smooth(0.80, 0.95, x))
    return out


LEG_ENDS, ARM_ENDS = (0.10, 0.45, 1.86, 2.02), (0.22, 0.50, 1.88, 2.02)


def drawn(points, joints, weights, how, tell=None):
    """The skin with arms and legs drawn anew. `weights` (points x bones, by `toon_start.NUMBER`)."""
    import toon_start as start

    out, names = points.copy(), start.NAMES
    skin = np.arange(len(points)) < SKIN
    # A thick leg is round already: it has less of the form, or its calves are clubs.
    much = float(np.interp(np.interp(1.0, *np.array(how["leg"]).T), (0.060, 0.085), (1.0, 0.45))) if len(how["leg"]) else 1.0
    for word, bones, line, ends, ahead in (("leg", ("UpLeg", "Leg", "Foot"), ("UpLeg", "Leg", "Foot"), LEG_ENDS, (0, 0, 1)),
                                           ("arm", ("Arm", "ForeArm", "Hand", "ElbowHelper", "WristHelper", "ShoulderHelper"), ("Arm", "ForeArm", "Hand"), ARM_ENDS, (0, 0, 1))):
        for side in SIDES:
            mine = [number for number, name in enumerate(names) if name in [side + bone for bone in bones] or word == "arm" and name.startswith(side + "Hand")]
            share = np.where(skin, weights[:, mine].sum(axis=1), 0)
            step, was = limb(points, line_of(joints, side, line), share, how[word], ends, np.array(ahead, float), bowed=0.35 if word == "leg" else 1.0,
                              form=(lambda t, angle, way=1 if side == "Left" else -1: leg_form(t, -way * angle, much)) if word == "leg" and len(how[word]) else None)
            out += step
            if tell is not None and side == "Left":
                tell[word] = was
    return out


def shaped(points, sex, name=None, tell=None):
    """The points of the base mesh with that figure."""
    import toon_heads
    import toon_start as start

    how = told(sex, name)
    out = points + sum((much * start.target(word) / 10 for word, much in {**PLAIN[sex], **how["targets"]}.items()), np.zeros_like(points))
    out = built(out, how)
    joints = start.joints_of(out)
    out = drawn(out, joints, start.weights_of(out, joints), how, tell)
    # Where a thick arm bends its rounds meet each other: evened out, or a face stands out of the elbow.
    reach = 0.9 * np.linalg.norm(joints["LeftArm"] - joints["LeftForeArm"]) * 0.5
    if how.get("seat"):
        # A flatter seat: what lies behind the joints of the hips is drawn in by that share, most at the middle of it.
        hip, off = joints["LeftUpLeg"], out[:SKIN, 2] - joints["LeftUpLeg"][2]
        long = joints["Neck"][1] - hip[1]
        hands = start.weights_of(out, joints)[:SKIN][:, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1)
        out[:SKIN, 2] -= off * how["seat"] * smooth(0.0, -0.05, off) * np.exp(-((out[:SKIN, 1] - hip[1]) / (0.42 * long)) ** 2) * (1 - np.clip(hands * 2, 0, 1))
    if how.get("hips"):
        # Narrow hips: drawn in from the sides by that share, the most at the joints.
        hip, long = joints["LeftUpLeg"], joints["Neck"][1] - joints["LeftUpLeg"][1]
        hands = start.weights_of(out, joints)[:SKIN][:, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1)
        out[:SKIN, 0] *= 1 - how["hips"] * np.exp(-((out[:SKIN, 1] - hip[1] - 0.02) / (0.30 * long)) ** 2) * smooth(0.05, 0.11, np.abs(out[:SKIN, 0])) * (1 - np.clip(hands * 2, 0, 1))
    if how.get("nipped"):
        # A slim waist: the sides drawn in by that share, a third of the way from the hips to the neck, less the depth.
        hip, long = joints["LeftUpLeg"], joints["Neck"][1] - joints["LeftUpLeg"][1]
        trunk = start.weights_of(out, joints)[:SKIN][:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2")]].sum(axis=1)
        much = how["nipped"] * np.exp(-((out[:SKIN, 1] - hip[1] - 0.325 * long) / (0.17 * long)) ** 2) * smooth(0.3, 0.8, trunk)
        out[:SKIN, 0] *= 1 - much
        out[:SKIN, 2] -= 0.25 * much * (out[:SKIN, 2] - joints["Spine1"][2])
    if how.get("upright"):
        out = flat_front(out, joints, start.weights_of(out, joints)[:SKIN], how["upright"])
    if sex == "male" and name in FIGURES and name != sex:
        out = flat_chest(out, joints, start.weights_of(out, joints)[:SKIN], how.get("plates", 0.0 if how.get("belly") else 1.0))
    if how.get("belly"):
        out = with_belly(out, joints, start.weights_of(out, joints)[:SKIN], how["belly"])
    near = np.min([np.linalg.norm(out[:SKIN] - joints[side + "ForeArm"], axis=1) for side in SIDES], axis=0)
    out = toon_heads.eased(out, smooth(reach, 0.45 * reach, near), 12, 0.45)
    if how.get("set_back"):
        out = set_back(out, joints, start.weights_of(out, joints), how["set_back"])
    if sex == "female" and name in FIGURES and name != sex:
        # From the waist to the hips she is a little broader than what is told above makes her (a twentieth, measured on all of them against their examples, 2026-12-26).
        trunk = start.weights_of(out, joints)[:SKIN][:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg")]].sum(axis=1)
        level = (out[:SKIN, 1] - joints["LeftUpLeg"][1]) / (joints["Neck"][1] - joints["LeftUpLeg"][1])
        out[:SKIN, 0] *= 1 + 0.055 * np.exp(-((level - 0.18) / 0.16) ** 2) * smooth(0.3, 0.8, trunk)
    out = side_line(out, joints, start.weights_of(out, joints)[:SKIN], how["side"]) if how.get("side") else out
    if name in FIGURES and name != sex:
        out = calmed(out, joints, start.weights_of(out, joints))
    return palms_in(out) if name in FIGURES and name != sex else out


def roll_of(joints, side):
    """How far the hand is turned about itself (radians): 0 if the palm looks straight down once the arm is held straight out, more the farther the side of the thumb lies up."""
    import toon_start as start

    hand = joints[side + "Hand"]
    across = start.shortest(joints[side + "HandMiddle1"] - hand, np.array([1.0 if side == "Left" else -1.0, 0, 0])) @ (joints[side + "HandIndex1"] - joints[side + "HandPinky1"])
    return np.arctan2(across[1], across[2])


def palms_in(points, goal=np.radians(5)):
    """The hands turned to `goal` (`roll_of`), the forearm with them, the more the nearer to the wrist: MakeHuman's lie by 20 to 25 degrees with the thumb up, and in every movement of the game the palms looked ahead
    and not at the thighs."""
    import toon_start as start

    out, arms = points.copy(), np.ones(len(points))
    # (Of the skin only what hangs on an arm: a round belly lies as near to that line.)
    arms[:SKIN] = np.clip(2 * start.weights_of(points, start.joints_of(points))[:SKIN][:, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1) - 1, 0, 1)
    for side, way in (("Left", 1), ("Right", -1)):
        for _ in range(3):
            joints = start.joints_of(out)
            elbow, wrist = joints[side + "ForeArm"], joints[side + "Hand"]
            axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
            off = out - elbow
            down, long = off @ axis, np.linalg.norm(wrist - elbow)
            # What is of this arm: past the elbow, within a hand's length of its line, and on its side.
            mine = smooth(0.15, 1.0, down / long) * (np.linalg.norm(off - down[:, None] * axis, axis=1) < 0.8 * long) * (down < 2.2 * long) * (way * out[:, 0] > 0) * arms
            turn = way * (roll_of(joints, side) - goal) * mine
            across = np.cross(axis, off)
            out = elbow + off * np.cos(turn)[:, None] + across * np.sin(turn)[:, None] + axis * (down * (1 - np.cos(turn)))[:, None]
    return out


def side_line(points, joints, weights, side):
    """The line of the trunk from the side: `side` tells for its front and for its back how much farther out they lie (shares of the way from the hips to the neck), by how high that is (0 the joints of the hips, 1 the
    neck). Between front and back it goes over evenly; the arms stay, and a leg goes along only at its root. `thigh`, where it
    is told: how much farther back the whole leg lies round its bone, by how high that is between knee (0) and hip (1)."""
    import toon_start as start

    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    trunk = weights[:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2")]].sum(axis=1) + weights[:, [start.NUMBER[one + "UpLeg"] for one in SIDES]].sum(axis=1)
    level, ahead = (points[:SKIN, 1] - hip) / long, smooth(-0.075, 0.075, points[:SKIN, 2] - joints["Spine1"][2])
    far = {word: curve_through(*np.array(((-0.35, 0.0), *knots, (1.10, 0.0))).T, np.clip(level, -0.35, 1.10)) for word, knots in side.items() if word in ("front", "back")}
    out = points.copy()
    out[:SKIN, 2] += long * np.clip(trunk, 0, 1) * (far["front"] * ahead - far["back"] * (1 - ahead))
    if side.get("thigh"):
        knee = joints["LeftLeg"][1]
        high = np.clip((points[:SKIN, 1] - knee) / (hip - knee), -0.40, 1.15)
        legs = weights[:, [start.NUMBER[one + part] for one in SIDES for part in ("UpLeg", "Leg")]].sum(axis=1)
        out[:SKIN, 2] -= long * np.clip(legs, 0, 1) * curve_through(*np.array(((-0.40, 0.0), *side["thigh"], (1.15, 0.0))).T, high)
    if side.get("round"):
        out[:SKIN, 2] = rounded_off(out[:SKIN], np.clip(weights[:, [start.NUMBER[bone] for bone in ("Spine", "Spine1", "Spine2")]].sum(axis=1), 0, 1), hip, long, joints["Spine2"][2], side["round"])
    return out


# How deep the small of a back may lie in from the line that touches seat and blades (shares of the way from the hips to the neck), and how much of what is over that stays. On eight people measured dressed, the
# men had 0.06 to 0.09 and stood well; the women 0.115 to 0.145, and every judge called them swaybacked.
CALM, OVER_CALM = 0.080, 0.15
# Of what the small of the back goes back the front goes along by this share; and by this share of it the hips come ahead to meet it, instead of all being done at the waist.
FRONT_ALONG, HIPS_AHEAD = 0.45, 0.30


def hollow_of(points, joints, weights):
    """The hollow of a back seen from the side: levels (0 the joints of the hips, 1 the neck), how far it lies in there from the line that touches seat and blades (shares of the way from the hips to the neck)."""
    import toon_start as start

    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    arms = weights[:SKIN, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1)
    skin = points[:SKIN][(arms < 0.3) & (np.abs(points[:SKIN, 0]) < 0.3 * long)]
    levels, high = np.linspace(-0.20, 0.95, 47), (skin[:, 1] - hip) / long
    back = np.array([skin[np.abs(high - level) < 0.03, 2].min() for level in levels]) / long
    seat, blades = (np.flatnonzero(some)[back[some].argmin()] for some in ((levels < 0.30), (levels > 0.50) & (levels < 0.90)))
    line = np.interp(levels, levels[[seat, blades]], back[[seat, blades]])
    return levels, np.where((levels > levels[seat]) & (levels < levels[blades]), np.maximum(back - line, 0), 0)


def calmed(points, joints, weights):
    """A calmer back: whose small of the back lies in deeper than `CALM` stands swaybacked, the seat out behind and the chest thrust ahead. The levels of the trunk slide over each other, back to front, until only
    `OVER_CALM` of what was too much is left: the waist back, the hips a little ahead, down to the knees less and less. What anybody has round bust, waist and hips stays; who stands well is left as they are."""
    import toon_start as start

    levels, hollow = hollow_of(points, joints, weights)
    if hollow.max() <= CALM:
        return points
    goal = CALM + OVER_CALM * (hollow.max() - CALM)
    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    knee, level = (joints["LeftLeg"][1] - hip) / long, (points[:, 1] - hip) / long
    trunk = np.clip(weights[:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2", "LeftUpLeg", "RightUpLeg")]].sum(axis=1), 0, 1)
    legs = np.clip(trunk + weights[:, [start.NUMBER[side + "Leg"] for side in SIDES]].sum(axis=1), 0, 1)
    front = smooth(-0.02, 0.10, points[:, 2] - joints["Spine1"][2])
    # (Not the sides under the armpits: there the skin of the trunk went a centimetre back beside that of the arm, which stays, and came out of the shirt as soon as she lifted the arm.)
    trunk = trunk * (1 - smooth(0.45, 0.85, np.abs(points[:, 0]) / abs(joints["LeftArm"][0])) * smooth(0.38, 0.55, level))
    # (Evened over the height, or the slide would begin with an edge over the seat; that takes something off its top, so it is done until it is reached.)
    even = np.exp(-0.5 * ((levels[:, None] - levels) / 0.05) ** 2)
    even /= even.sum(axis=1, keepdims=True)
    out = points.copy()
    for _ in range(4):
        much = hollow.max() - goal
        if much < 0.002:
            break
        back = (1 - HIPS_AHEAD) * np.interp(level, levels, even @ hollow) * much / hollow.max()
        ahead = HIPS_AHEAD * much * smooth(knee, 0.0, level) * (1 - smooth(0.05, 0.45, level))
        out[:, 2] += long * (ahead * legs - back * trunk * (1 - (1 - FRONT_ALONG) * front))
        levels, hollow = hollow_of(out, joints, weights)
    return out


# How far (shares of the way from the hips to the neck) the blades of a man stand behind the root of his nape, and what is left of more than that.
BLADES, OVER_BLADES = 0.055, 0.25


def blades_of(points, joints, weights):
    """How far the back at the blades lies behind the root of the nape, as a share of the way from the hips to the neck."""
    import toon_start as start

    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    arms = weights[:SKIN, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1)
    skin = points[:SKIN][(arms < 0.3) & (np.abs(points[:SKIN, 0]) < 0.3 * long)]
    back = [skin[np.abs((skin[:, 1] - hip) / long - level) < 0.03, 2].min() for level in np.linspace(0.65, 1.0, 15)]
    return (back[-1] - min(back)) / long


def flat_behind(points, sex, name):
    """A flatter upper back: the blades of our men stood out behind the nape by a twelfth of the trunk, and in a shirt that is a hump. Drawn in where they are, until only `OVER_BLADES` of what was more than `BLADES`
    is left, most at the blades and nothing at the small of the back, at the nape and on the shoulders; the front stays, and so does whoever has less. The last of all, for the nape is as the head and `hollowed` leave it."""
    import toon_start as start

    if sex != "male" or name == sex:
        return points
    joints = start.joints_of(points)
    weights = start.weights_of(points, joints)

    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    level = (points[:, 1] - hip) / long
    trunk = np.clip(weights[:, [start.NUMBER[bone] for bone in ("Hips", "Spine", "Spine1", "Spine2", "Neck")]].sum(axis=1), 0, 1)
    where = smooth(0.40, 0.72, level) * (1 - smooth(0.78, 0.95, level)) * trunk * (1 - smooth(0.60, 1.0, np.abs(points[:, 0]) / abs(joints["LeftArm"][0]))) * (1 - smooth(-0.06, 0.06, points[:, 2] - joints["Spine2"][2]))
    out, goal = points.copy(), BLADES + OVER_BLADES * max(blades_of(points, joints, weights) - BLADES, 0)
    for _ in range(4):
        much = blades_of(out, joints, weights) - goal
        if much < 0.001:
            break
        out[:, 2] += long * much * where
    return out


# What an arm has beside its girth: (how far down from the elbow in shares of the forearm; degrees from straight behind, to the side of the thumb; how far along, how far round; how high, a share of the girth there):
# the point of the elbow and the hollow on either side of it, and the muscle under the elbow on the side of the thumb and, lower, on that of the belly of the arm. Soft swellings, as on a leg (LEG_ROUNDS).
ARM_ROUNDS = ((-0.01, 0, 0.115, 36, 0.34), (0.04, 72, 0.11, 30, -0.11), (0.04, -72, 0.11, 30, -0.085), (0.18, 105, 0.17, 48, 0.06), (0.27, -125, 0.20, 52, 0.045))
# Towards the wrist a forearm grows flat as the hand is: how far down, by how much less deep (through the palm) it is.
ARM_FLAT = ((0.35, 0.0), (0.62, 0.10), (0.88, 0.20), (1.02, 0.10), (1.10, 0.0))


def arms_formed(points, sex, name):
    """Arms with an elbow and a forearm in them. Drawn by their girth alone they were hoses: bent, there was nothing where the elbow is, and a forearm that points at somebody was a round stump."""
    import toon_start as start

    if sex not in NECK_LONG or name == sex:
        return points
    joints, out = start.joints_of(points), points.copy()
    weights = start.weights_of(points, joints)
    for side in SIDES:
        root, elbow, hand = (joints[side + word] for word in ("Arm", "ForeArm", "Hand"))
        long, unit = np.linalg.norm(hand - elbow), lambda way: way / np.linalg.norm(way)
        upper, lower = unit(elbow - root), unit(hand - elbow)
        share = smooth(0.5, 0.95, np.where(np.arange(len(points)) < SKIN, weights[:, [start.NUMBER[side + bone] for bone in ("Arm", "ForeArm", "Hand", "ElbowHelper", "WristHelper")]].sum(axis=1), 0))
        away = points - elbow
        # Over the bend the two lines go over into each other.
        down = np.where(away @ unit(upper + lower) > 0, np.maximum(away @ lower, 0), np.minimum(away @ upper, 0))
        off = away - down[:, None] * np.where(down > 0, 1, 0)[:, None] * lower - down[:, None] * np.where(down < 0, 1, 0)[:, None] * upper
        down = down / long
        behind = unit(upper - lower)
        thumb = joints[side + "HandIndex1"] - joints[side + "HandPinky1"]
        aside = unit(np.cross(lower, behind))
        aside = aside * (1 if aside @ thumb > 0 else -1)
        angle = np.degrees(np.arctan2(off @ aside, off @ behind))
        form = np.zeros(len(points))
        for where, turn, along, round_, high in ARM_ROUNDS:
            form += high * np.exp(-0.9 * (((down - where) / along) ** 2 + (((angle - turn + 180) % 360 - 180) / round_) ** 2))
        through = unit(np.cross(thumb - (thumb @ lower) * lower, lower))
        flat = np.interp(down, *np.array(ARM_FLAT).T)
        out += share[:, None] * (form[:, None] * off - (flat * (off @ through))[:, None] * through)
    return out


def rounded_off(skin, chest, hip, long, middle, wide):
    """How far ahead each point of the skin lies once the breasts are round forms and no cones: over the whole front it is what lies within `wide` (a share of the way from the hips to the neck) of it on the
    average, by place and not by the net, which is so dense at the tip that no evening from point to point ever moved it."""
    level = (skin[:, 1] - hip) / long
    zone = np.clip(1.5 * chest, 0, 1) * smooth(0.0, 0.05, skin[:, 2] - middle) * smooth(0.46, 0.60, level) * (1 - smooth(0.90, 1.0, level))
    some = np.flatnonzero((chest > 0.3) & (skin[:, 2] > middle) & (level > 0.25) & (level < 1.1))
    # One place for each centimetre, or the dense tip would count for all round it.
    cells, where = np.unique(np.round(skin[some, :2] / 0.01).astype(int), axis=0, return_inverse=True)
    many = np.bincount(where.ravel())
    place = np.stack([np.bincount(where.ravel(), skin[some, axis]) / many for axis in range(3)], axis=1)
    out, mine = skin[:, 2].copy(), np.flatnonzero(zone > 0)
    off = ((skin[mine, None, :2] - place[None, :, :2]) ** 2).sum(axis=2)
    share = np.exp(-0.5 * off / (wide * long) ** 2)
    # (A plane through them and not their mean alone: at the sides, where the chest goes back, the mean lies too far in.)
    mean = lambda values: (share * values).sum(axis=1) / share.sum(axis=1)
    x, y = (skin[mine, None, axis] - place[None, :, axis] for axis in (0, 1))
    ones, z = np.ones_like(share), np.broadcast_to(place[None, :, 2], share.shape)
    normal = np.stack([np.stack([mean(a * b) for b in (ones, x, y)], axis=1) for a in (ones, x, y)], axis=1) + 1e-9 * np.eye(3)
    even = np.linalg.solve(normal, np.stack([mean(a * z) for a in (ones, x, y)], axis=1)[:, :, None])[:, 0, 0]
    out[mine] += zone[mine] * (even - out[mine])
    return out


def set_back(points, joints, weights, much):
    """The head over the middle of the trunk: MakeHuman's is held ahead of the shoulders, over a chest that is flat behind, as who reads from a screen holds it. `much`: how far back go head and neck, the back at the blades
    and the shoulders with the arms on them, in shares of the way from the hips to the neck. The breast stays where it is, the front over it goes along more and more up to the throat, and the small of the back stays too: so
    the chest is deeper by that, and the shoulders hang back. The last two: how much thicker the root of the neck is behind and over the breast (a man's neck stands in a thick yoke, and seen
    from the side ours went straight into a thin one; what lies over a woman's breast falls in towards the throat)."""
    head, blades, arms, nape, throat = much
    hip, long = joints["LeftUpLeg"][1], joints["Neck"][1] - joints["LeftUpLeg"][1]
    level, front = (points[:, 1] - hip) / long, smooth(-0.065, 0.065, points[:, 2] - joints["Spine2"][2])
    behind = blades * smooth(0.34, 0.74, level)
    behind += (head - behind) * smooth(0.84, 1.06, level)
    trunk = behind + (head * smooth(0.62, 1.04, level) - behind) * front
    root = 1 - smooth(0.45, 1.0, np.abs(points[:, 0]) / abs(joints["LeftArm"][0]))
    trunk += root * (nape * np.exp(-((level - 0.89) / 0.13) ** 2) * (1 - front) - throat * np.exp(-((level - 0.86) / 0.08) ** 2) * front)
    # An arm goes as one piece with the ball of its shoulder.
    import toon_start as start
    share = np.clip(1.6 * weights[:, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1), 0, 1)
    for side in SIDES:
        share = np.maximum(share, smooth(0.075, 0.035, np.linalg.norm(points - joints[side + "Arm"], axis=1)))
    out = points.copy()
    out[:, 2] -= long * (trunk + (arms - trunk) * share)
    return out


def neck_evened(points, name, rounds=24):
    """The skin from under the jaw to the collar bones evened out, after the head is on: a neck made short lay in a fold under the ear. The line of the jaw, from the chin to the ear, stays."""
    import toon_heads
    import toon_start as start

    at = toon_heads.marks_of(start.to_blender(points))
    known = toon_heads.shape.known(at)
    local = (start.to_blender(points)[:SKIN] - at.middle) / at.unit
    aside, back, up = np.abs(local[:, 0]), local[:, 1], local[:, 2]
    foot, corner = known.foot, known.jaw
    # How far a place is under the line of the jaw (eye distances); behind the ear the line goes level on.
    under = np.interp(back, (foot[1], corner[1]), (foot[2], corner[2])) - up
    # An underside that hangs in a curve (`toon_relief`) is jaw and no neck.
    sex, laid = next(((sex, one[0]) for (sex, who), one in toon_heads.LAID.items() if who == name), (None, None))
    if laid:
        import toon_relief
        under = under - 1.15 * toon_relief.hang(laid.field.told, back - foot[1])
        # And a face laid on an egg goes down to the egg's own foot, before the ear: it was evened away as if it were neck, a third of the jaw's breadth.
        if laid.field.told["egg"]:
            egg = {**toon_relief.EGG, **laid.field.told["egg"]}
            low = toon_relief.foot_of(local, egg, laid.foot - egg["lower"]) - up
            under = under + (np.minimum(under, low) - under) * (1 - smooth(0.80, 1.15, back))
    # An ear is head, however low its lobe hangs: large ones that sat low were drawn into the neck and torn.
    ear = toon_heads.shape.of_ear(SimpleNamespace(local=local, x=aside, known=known))
    under = under - ear * np.maximum(under, 0)
    base = (start.joint(points, "neck01")[1] - at.middle[2]) / at.unit
    share = smooth(0.06, 0.30, under) * smooth(base - 0.75, base - 0.15, up) * (1 - smooth(1.25, 1.6, aside))
    # (A neck laid on its tube has its form: only the seams are evened, or the corner under the chin fills up.)
    tube = toon_heads.told(sex, name)[0].get("neck_tube") if laid else None
    out = toon_heads.eased(points, share, tube.get("even", 5) if tube else rounds, 0.3)
    if not tube and not FIGURES[name].get("stout"):
        out = toon_heads.eased(slim_up(out, at, under, base, FIGURES[name].get("slim", 1.03)), share, 8, 0.3)
    out = sunk(out, at, under, base, FIGURES[name]["sink"], foot) if FIGURES[name].get("sink") else out
    if FIGURES[name].get("yoke") or sex:
        out = yoked(out, at, FIGURES[name].get("yoke", 0.0), foot, under, ear)
    if FIGURES[name].get("stout"):
        # A broad jaw goes over into a thick neck behind its corner: there it stood over it like a shelf, and where the two met the skin lay in a thorn under the ear.
        near = smooth(-0.32, -0.06, under) * (1 - smooth(0.55, 0.95, under)) * smooth(corner[1] - 0.55, corner[1] - 0.10, back) * (1 - smooth(corner[1] + 0.75, corner[1] + 1.15, back))
        out = toon_heads.eased(out, near * smooth(0.30, 0.55, aside) * (1 - ear), 40, 0.5)
    out = shouldered(out) if sex == "female" else out
    return hollowed(raised(out, under, FIGURES[name].get("neck", NECK_LONG[sex]))) if sex in NECK_LONG else out


# How long a neck is, from the foot of the chin to the pit of the throat, in heights of the head (chin to crown): (at the least, at the most). Between the two it is as it came out; `neck` of a figure says it
# otherwise (`toon_words.neck_of`). Women's came out at 0.17 to 0.26 and chin and collar met, but 0.28 for every one of them was a pole under the round heads of the stout and the short, and two slim young men
# had 0.43 and 0.45 (Marcos, 2026-12-31: "there has to be a limit too"). The stout men had 0.11.
NECK_LONG = {"female": (0.235, 0.265), "male": (0.16, 0.35)}
# Where the throat ends and the chest begins: there the front has come so far ahead of the hollow of the throat (heights of the head).
PIT_AHEAD = 0.05


def throat_of(points, at, foot):
    """How high the hollow of the throat and the pit under it are, and how high the head is (eye distances; `foot`: the foot of the chin, aside, back, up)."""
    import toon_start as start

    on = np.zeros(SKIN, bool)
    on[np.unique(start.triangles_of("body")[0])] = True
    up, high = (points[:SKIN, 1] - at.middle[2]) / at.unit, (points[:SKIN, 1].max() - at.middle[2]) / at.unit - foot[2]
    line = on & (np.abs(points[:SKIN, 0] - at.middle[0]) < 0.02 * high * at.unit) & (up < foot[2] - 0.05 * high) & (up > foot[2] - 0.8 * high) & (points[:SKIN, 2] > start.joints_of(points)["Neck"][2])
    line = np.flatnonzero(line)[np.argsort(-up[line])]
    ahead = points[line, 2] / at.unit
    hollow = int(np.argmin(ahead))
    return up[line[hollow]], float(np.interp(ahead[hollow] + PIT_AHEAD * high, ahead[hollow:], up[line[hollow:]])), high


def raised(points, under, long):
    """The neck made no shorter and no longer than `long` (least, most: NECK_LONG): the head goes up or down as one rigid body, with all that is over the line of the jaw, and only the bare column between the jaw and
    the pit of the throat is drawn out or pushed together.
    Chest and shoulders stay to the last point, so what is worn on them lies as it did. `under` as in `slim_up`."""
    import toon_heads
    import toon_start as start

    # (Where the head stands now, not where it stood before it was let down.)
    at = toon_heads.marks_of(start.to_blender(points))
    foot = toon_heads.shape.known(at).foot
    _, pit, high = throat_of(points, at, foot)
    had = foot[2] - pit
    lift = float(np.clip(had, long[0] * high, long[1] * high)) - had
    if lift == 0:
        return points
    low, head = start.joint(points, "neck01"), start.joint(points, "head")
    up, aside = (points[:SKIN, 1] - at.middle[2]) / at.unit, np.abs(points[:SKIN, 0] - at.middle[0]) / at.unit
    # (Beside the neck, where it goes over into the shoulder, it begins higher: else the shoulder is drawn up into a tent, and a collar climbs the neck with it.)
    begins = pit + 0.5 * (foot[2] - pit) * smooth(0.42, 0.85, aside)
    share = np.empty(len(points))
    share[:SKIN] = np.maximum(smooth(0, 1, (up - begins) / (foot[2] + 0.05 * high - begins)), 1 - smooth(0.0, 0.10, under))
    share[:SKIN] *= np.linalg.norm(points[:SKIN, [0, 2]] - low[[0, 2]], axis=1) < 3.0 * at.unit
    # The helpers as in `sunk`.
    share[SKIN:] = np.clip((points[SKIN:, 1] - low[1]) / (head[1] - low[1]), 0, 1)
    for first, last in (start.TONGUE, start.LOWER, start.UPPER, *start.GLOBES.values()):
        share[first:last] = 1
    out = points.copy()
    out[:, 1] += lift * at.unit * share
    return out


# The nape under the skull: (how high over the foot of the chin; so far at the least it lies ahead of where the skull is the farthest back), both in heights of the head. Lean men came out with nearly that, all the women with
# more. The nape of a heavy man was laid straight from the skull into the back, and seen from the side the one had no end and the other no beginning: a post, and a cone as soon as he looked down.
HOLLOW = ((0.56, 0.0), (0.46, 0.024), (0.36, 0.066), (0.26, 0.112), (0.16, 0.150), (0.06, 0.170), (-0.04, 0.170), (-0.14, 0.148), (-0.24, 0.098), (-0.34, 0.030), (-0.40, 0.0))
# Who lacks less than the first of these (the same measure) is left alone, and who lacks the second gets all of it.
LACKS = (0.035, 0.060)


def nape_of(points, at, foot, high):
    """How far the middle line of the nape lies ahead of the back of the skull (heights of the head), and how high over the foot of the chin: (levels, depths). From the skull down to between the shoulders."""
    import toon_start as start

    on = np.zeros(SKIN, bool)
    on[np.unique(start.triangles_of("body")[0])] = True
    unit = high * at.unit
    up, back = (points[:SKIN, 1] - at.middle[2] - foot[2] * at.unit) / unit, -points[:SKIN, 2] / unit
    line = np.flatnonzero(on & (np.abs(points[:SKIN, 0] - at.middle[0]) < 0.04 * unit) & (points[:SKIN, 2] < start.joints_of(points)["Neck"][2]))
    levels = np.arange(-0.60, 0.92, 0.04)
    far = np.array([back[line[np.abs(up[line] - level) < 0.035]].max(initial=-np.inf) for level in levels])
    held = np.isfinite(far)
    far = np.interp(levels, levels[held], far[held])
    return levels, far[levels > 0.3].max() - far


def hollowed(points):
    """The skull as a ball on a neck, seen from the side: where the nape is not as far in under it as HOLLOW says, it is drawn in, the more the nearer to the middle. The throat, the sides of the neck and everything from the
    root of the neck down stay, and so does how long the neck is."""
    import toon_heads
    import toon_start as start

    at = toon_heads.marks_of(start.to_blender(points))
    foot = toon_heads.shape.known(at).foot
    high = throat_of(points, at, foot)[2]
    levels, had = nape_of(points, at, foot, high)
    goal = np.interp(levels, *np.array(HOLLOW[::-1]).T, left=0, right=0)
    lacks = np.where(goal > 0, np.maximum(goal - had, 0), 0)
    much = smooth(*LACKS, lacks[np.abs(levels) < 0.18].max())
    if much == 0:
        return points
    lacks = np.convolve(np.pad(lacks, 2, mode="edge"), (0.1, 0.25, 0.3, 0.25, 0.1), mode="valid")
    unit, axis = high * at.unit, start.joints_of(points)["Neck"][2]
    up = (points[:SKIN, 1] - at.middle[2] - foot[2] * at.unit) / unit
    behind, aside = (axis - points[:SKIN, 2]) / unit, np.abs(points[:SKIN, 0] - at.middle[0]) / unit
    share, drawn = smooth(0.0, 0.26, behind) * (1 - smooth(0.12, 0.40, aside)), np.interp(up, levels, lacks)
    out = points.copy()
    out[:SKIN, 2] += unit * much * drawn * share
    # What is drawn in is evened out a little: the rings of the net lay in small steps.
    return toon_heads.eased(out, much * share * smooth(0.0, 0.03, drawn), 6, 0.4)


def yoked(points, at, much, foot, under, ear):
    """The head of a heavy or a strong one sits deep between thick shoulders, by `much` (0..1): the shoulders with the arms on them go up, the muscle beside the neck the most, the pit of the throat only a
    little, and the nape runs from the back of the skull nearly straight down into the back. All in eye distances from the foot of the chin (`foot`: aside, back, up)."""
    import toon_start as start

    joints = start.joints_of(points)
    local = np.stack([np.abs(points[:, 0] - at.middle[0]), -(points[:, 2]), points[:, 1] - at.middle[2]], axis=1) / at.unit
    aside, back, up = local[:, 0], local[:, 1], local[:, 2] - foot[2]
    arm = (joints["LeftArm"][1] - at.middle[2]) / at.unit - foot[2]
    arm_wide = abs(joints["LeftArm"][0] - at.middle[0]) / at.unit
    weights = start.weights_of(points, joints)
    on_arm = np.clip(1.6 * weights[:, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1), 0, 1)
    head = weights[:, [number for number, bone in enumerate(start.NAMES) if bone.startswith("Head")]].sum(axis=1)
    lift = 0.22 + 0.36 * smooth(0.25, 0.95, aside)
    # No farther than thick shoulders stand under a chin: whose neck is short already has them there, and a woman's lie nearer to it and are narrow.
    woman = arm_wide < 1.4
    goal = (-1.26 + 0.25 * much) if woman else (-1.65 + 0.60 * much)
    # (Nor do they go up at all: hers fall from the neck, be she stout or slim.)
    lifted = 0.0 if woman else float(np.clip(goal - arm, 0, 0.58 * much))
    # Up from the breast, all of it at the shoulders; under the jaw the neck stays, and the arms go up as they are.
    girdle = smooth(arm - 1.5, arm + 0.35, up)
    free = np.ones(len(points))
    free[:SKIN] = smooth(-0.05, 0.40, under) * (1 - ear)
    free[:SKIN] = np.maximum(free[:SKIN], smooth(0.95, 1.25, aside[:SKIN]) * (up[:SKIN] < 0))
    free *= 1 - np.clip(head, 0, 1)
    out = points.copy()
    out[:, 1] += lifted / 0.58 * at.unit * lift * np.maximum(girdle * free, on_arm)
    if not woman:
        # And the muscle from the neck to the shoulder on every man: the line falls steeply beside the neck and then softly, and is no yardstick laid over two corners.
        # (Less of it on thick shoulders, which are up there already.)
        # (Measured in the pose of the game that line lay 2 cm too high from the neck to the middle of the shoulder on all of them, 2026-12-26: hence the second part.)
        out[:, 1] += at.unit * (0.17 * (1 - min(1.0, 1.6 * much)) * np.exp(-((aside - 1.02) / 0.34) ** 2) - 0.26 * np.exp(-((aside - 1.22) / 0.42) ** 2)) * girdle * free
    else:
        # Hers fall at once, from a neck that widens softly at its root, and between there and the arm they lie lower than a line from one to the other: level they were a yardstick laid over two corners.
        out[:, 1] += at.unit * (0.13 * (1 + 1.5 * much) * np.exp(-((aside - 0.60 - 0.4 * much) / 0.20) ** 2) - (0.14 + 0.22 * much) * np.exp(-((aside - 1.18 - 0.25 * much) / (0.34 + 0.12 * much)) ** 2)) * girdle * free
    # The nape: from where the skull is the farthest back over the neck to the back between the shoulders, a line that goes in by little.
    skin, axis = np.arange(len(points)) < SKIN, -joints["Neck"][2] / at.unit
    line = skin & (aside < 0.12) & (back > axis)
    levels = np.arange(-1.4, 1.9, 0.1)
    far = np.array([back[line & (np.abs(up - level) < 0.09)].max() if (line & (np.abs(up - level) < 0.09)).any() else np.nan for level in levels])
    far = np.interp(levels, levels[np.isfinite(far)], far[np.isfinite(far)])
    ends = [int(np.argmin(np.abs(levels - level))) for level in (-1.1, 1.5)]
    straight = np.interp(levels, levels[ends], far[ends]) - 0.05
    more = np.interp(up, levels, np.maximum(straight - far, 0), left=0, right=0)
    out[:SKIN, 2] -= (much * at.unit * more * smooth(axis + 0.05, axis + 0.45, back) * (1 - smooth(0.55, 1.15, aside)) * (1 - on_arm))[:SKIN] * (1 - ear)
    if woman:
        # Her neck is a slim tube, and between broad shoulders it looked borrowed: thicker, the more the lower.
        centre = np.array([at.middle[0], joints["Neck"][2]])
        thick = 0.30 * much * smooth(0.05, 0.45, under) * (1 - smooth(0.70, 1.15, aside[:SKIN])) * smooth(arm, arm + 0.6, up[:SKIN]) * (1 - ear)
        out[:SKIN, 0] += thick * (out[:SKIN, 0] - centre[0])
        out[:SKIN, 2] += 0.6 * thick * (out[:SKIN, 2] - centre[1])
    near = smooth(arm - 0.6, arm + 0.2, up[:SKIN]) * (1 - np.clip(head[:SKIN], 0, 1)) * (1 - ear)
    import toon_heads
    return toon_heads.eased(out, near, 8, 0.5)


# The line of a woman's shoulders from the front: how far it falls at the most from beside the neck on, by how far aside (both in shares of the way from the middle to the joint of the arm): softly along the collar bone, and
# only over the round of the arm steeply. And the most an arm goes up for it, in the same shares. (Men stay as they are: theirs falls from a thick neck, and a stout man's shoulder lost its room with the arm overhead.)
SHOULDER_LINE, SHOULDER_UP = ((0.5, 0.00), (1.0, 0.16), (1.2, 0.24)), 0.44


def line_over(points, joints, weights, shares):
    """How high the skin is from the front over the shoulder, at these shares of the way aside to the joint of the arm (the mean of both sides; head and neck left out)."""
    import toon_start as start

    wide, on = abs(joints["LeftArm"][0]), np.zeros(len(points), bool)
    on[np.unique(start.triangles_of("body")[0])] = True
    on &= (weights[:, [number for number, bone in enumerate(start.NAMES) if bone.startswith("Head")]].sum(axis=1) < 0.02) & (np.abs(points[:, 2] - joints["LeftArm"][2]) < wide)
    out = []
    for share in shares:
        here = [on & (np.abs(way * points[:, 0] - share * wide) < 0.06 * wide) for way in (1, -1)]
        out.append(np.mean([points[some, 1].max() for some in here if some.any()]))
    return np.array(out)


def shouldered(points):
    """No woman's shoulders fall from the neck to the sleeve in one steep line: where the line is lower over the arm than SHOULDER_LINE allows, the arm goes up as one piece with the ball of its shoulder, and the
    collar bone and what lies over it by less and less to the neck, which stays, as does the breast. Somebody stout with narrow shoulders had them falling by 42 degrees, without a point where the shoulder ends."""
    import toon_heads
    import toon_start as start

    joints = start.joints_of(points)
    weights, wide = start.weights_of(points, joints), abs(joints["LeftArm"][0])
    shares, falls = np.array(SHOULDER_LINE).T
    line, begins = line_over(points, joints, weights, shares), shares[0]
    low = (line[0] - falls * wide - line)[1:].mean()
    most = SHOULDER_UP * wide
    up = most * np.tanh(max(low, 0) / most)
    if up < 0.001:
        return points
    on_arm = np.clip(1.6 * weights[:, [number for number, bone in enumerate(start.NAMES) if any(word in bone for word in ("Arm", "Hand", "Wrist", "Elbow"))]].sum(axis=1), 0, 1)
    head = np.clip(weights[:, [number for number, bone in enumerate(start.NAMES) if bone.startswith("Head")]].sum(axis=1), 0, 1)
    aside, level = np.abs(points[:, 0]) / wide, (points[:, 1] - joints["LeftArm"][1]) / wide
    girdle = smooth(begins - 0.02, 1.0, aside) * smooth(-1.5, -0.2, level) * (1 - head)
    out = points.copy()
    out[:, 1] += up * np.maximum(girdle, on_arm * smooth(begins - 0.02, 1.0, aside))
    # (The joint goes with the arm that hangs on it: the helpers it is the middle of reach in over the collar bone.)
    made = start.rig()
    for side in SIDES:
        bone = made.bones[start.FROM[side + "Arm"]]
        helpers = np.array([number for number in made.joints[bone["head"]] if number >= SKIN], int)
        out[helpers] = points[helpers] + (0, up, 0)
    near = smooth(-0.9, -0.1, level) * (1 - smooth(1.9, 2.5, aside)) * smooth(begins, begins + 0.3, aside) * (1 - head)
    return toon_heads.eased(out, near[:SKIN], 12, 0.5)


def sunk(points, at, under, base, much, foot):
    """The head let down on its neck by that share of the neck, as one rigid body: head, jaw and ears, and the neck down to the round of the throat, go down alike. What is under that is pushed together
    softly, and the root of the neck goes down with it, between the shoulders, which stay where they are: so they are as level as they were broad, and the neck keeps most of its length. `under` and
    `base` as in `slim_up`, `foot` the foot of the chin (aside, back, up; eye distances)."""
    import toon_start as start

    low, high = start.joint(points, "neck01"), start.joint(points, "head")
    up, aside = (points[:, 1] - at.middle[2]) / at.unit, np.abs(points[:SKIN, 0] - at.middle[0]) / at.unit
    # The throat: how high the underside of the jaw is where it is highest, between the foot of the chin and the front of the neck, a hand's breadth up from the chin at most. (By the line of the jaw alone
    # the jaw came down there and the neck beside it did not: a fold went up into the head. The lowest place of each slice, for over it lies the lining of the mouth.)
    back = (start.to_blender(points)[:SKIN, 1] - at.middle[1]) / at.unit
    axis = (start.to_blender((low + high)[None] / 2)[0, 1] - at.middle[1]) / at.unit
    front = (aside < 0.12) & (back > foot[1] + 0.25) & (back < axis) & (up[:SKIN] < foot[2] + 0.18)
    slices = np.floor((back - foot[1]) / 0.12).astype(int)
    throat = max(max((up[:SKIN][front & (slices == number)].min() for number in np.unique(slices[front])), default=foot[2]), base + 0.25)
    down = much * (high[1] - low[1]) / at.unit
    # (Never pushed together by more than half: pushed by all its length the neck lay in a fold that ran round it as a line.)
    root = np.minimum(base, throat - 2.6 * down) + (base - np.minimum(base, throat - 2.6 * down)) * smooth(0.50, 1.05, aside)
    share = np.empty(len(points))
    share[:SKIN] = np.maximum(smooth(0, 1, (up[:SKIN] - root) / (throat - root)), 1 - smooth(0.0, 0.10, under))
    share[:SKIN] *= np.linalg.norm(points[:SKIN, [0, 2]] - low[[0, 2]], axis=1) < 3.0 * at.unit
    # The helpers of joints, eyes and teeth go by their height.
    share[SKIN:] = np.clip((points[SKIN:, 1] - low[1]) / (high[1] - low[1]), 0, 1)
    # Teeth, tongue and eyes are head, however low they lie: the rows stayed behind, and the upper one was hidden behind its lip.
    for first, last in (start.TONGUE, start.LOWER, start.UPPER, *start.GLOBES.values()):
        share[first:last] = 1
    out = points.copy()
    out[:, 1] -= much * (high[1] - low[1]) * share
    return out


def slim_up(points, at, under, base, girth):
    """The neck as slim up to the jaw as it is at its narrowest, so that the edge of the jaw stands over it: MakeHuman's widens into the jaw like a cone. `under`: how far each point is under the line of
    the jaw, `base` how high the root of the neck is (eye distances); `girth`, how thick it becomes against its narrowest place now."""
    import toon_start as start

    low, high = start.joint(points, "neck01"), start.joint(points, "head")
    skin = points[:SKIN]
    up = (skin[:, 1] - at.middle[2]) / at.unit
    line = low + ((skin[:, 1] - low[1]) / (high[1] - low[1]))[:, None] * (high - low)
    off = (skin - line) * (1, 0, 1)
    far, angle = np.linalg.norm(off, axis=1), np.arctan2(np.abs(off[:, 0]), off[:, 2])
    neck = (under > 0.10) & (up > base - 0.05) & (far < 1.1 * at.unit)
    if neck.sum() < 60:
        return points
    # Its form at the narrowest: by the angle, the fifth of the points that lie nearest to the axis.
    turns = np.linspace(0, np.pi, 13)
    found = np.array([np.quantile(far[neck & (np.abs(angle - turn) < 0.35)], 0.2) if (neck & (np.abs(angle - turn) < 0.35)).any() else np.nan for turn in turns])
    known = np.isfinite(found)
    slim = np.interp(angle, turns[known], np.convolve(np.pad(np.interp(turns, turns[known], found[known]), 1, "edge"), (0.25, 0.5, 0.25), "valid"))
    much = smooth(0.08, 0.26, under) * smooth(base - 0.25, base + 0.10, up) * (far < 1.3 * at.unit)
    wanted = np.minimum(far, slim * girth)
    out = points.copy()
    out[:SKIN] += off * (much * (wanted / np.maximum(far, 1e-9) - 1))[:, None]
    return out
