"""What the hands of a borrowed movement hold, and hands that lie flat: the recording says neither, its fingers stand as they stood in the air (numpy; the shapes of the fingers come from `toon_grip`).

    from toon_held import hands_of, drinking, phoning, cup_in, phone_in
    body = hands_of(joints, points, strong)
    told = drinking(their, side, lips, step)              # their, our: `toon_reach.Posed`
    turns = cup_in(their, our, side, *told, body, step)   # {bone: n x 3 x 3}: arm, hand and fingers

Nothing goes by the name of a movement. What is held is told by what it is done with:

    a cup          one hand goes to the lips, with the palm to them or its side; the head goes back while it is there; and before or after it the hand does not drop, it waits before the body with the thumb up.
                   Who coughs, thinks or blows a kiss does not do all of the three.
    a telephone    both hands stay before the body for a while, with the palms to each other and the thumbs up, nearer to each other than a hand is long, and the face is bent over them.

What is held is put where the recording has the hands, and the hands round it, not the other way about. So a cup stands upright as long as nobody drinks and tips at the lips alone, with its rim on them; and a telephone has one
hand on either side of it, the fingers under it and the thumbs over it. The arms follow by their two bones: of all the elbows that reach, and all the ways round a cup, the one that spares wrist and forearm most, with the elbow
low and out of the body (`arms_to`).

License information: data/licenses/makehuman_license.txt
"""
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

import toon_grip as grip

SIDES = {"Left": 1.0, "Right": -1.0}
UP, AHEAD = np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))
FINGERS = grip.FINGERS + ("Thumb",)

# ---- a cup
# The head goes back by so much (degrees, against how it is while the hand waits): (not at all, wholly).
BACK = (6.0, 14.0)
# The hand waits: so high (shares of the way from the shoulders, 0, to the hips, -1), its forearm so far from hanging (the height of its way), the thumb so far up: (not at all, wholly); and so long (seconds).
WAITS, LEVEL, THUMB, LONG = (-0.95, -0.75), (-0.75, -0.55), (0.45, 0.75), 0.4
TIPS = 28.0, 0.9, 78.0          # how far the cup tips at the lips: so many degrees, so much of every degree the head is back, and never more than the last
# How the fingers go round it (radians, from the forefinger to the small one, and as much more or less as the hand asks); how far the hand slants to it; and how far (metres) the flesh of a palm gives way under it.
ROUND_A_CUP, SLANT, FLESH = ((0.42, 0.62, 0.36), (0.50, 0.68, 0.40), (0.56, 0.70, 0.42), (0.60, 0.70, 0.42)), 0.30, 0.004
ROOM = 0.022                    # metres between the cup and the body it waits before
LOW = 0.70                      # it waits no lower than this under the shoulder (in lengths of the upper arm: about where the elbow is); of what the recording goes lower, `STILL` is left
ON_LIPS = 0.004                 # the rim touches the lips from so far before them
# ---- a telephone
FACE_DOWN = (-6.0, -16.0)       # degrees: how far the face is bent over it, on the mean of the time it is held: (not at all, wholly)
HELD = 1.0                      # seconds: hands that meet for less than this do something else
TOGETHER = 0.6                  # and they are together for so much of the time that one of them is lifted
LEANS = 0.80                    # how far its screen is turned from the sky to the eyes (0 to 1)
BEFORE = 0.13                   # its middle is so far before the body (metres)
HIGH = -0.27                    # and so high (in the shares of `WAITS`), wherever another body had it: the elbows hang and the forearms go up to it
STILL = 0.3                     # so much of the way it goes up and down is left to it
# ---- a hand that lies flat
HEM = 0.03           # metres: a hem that is no farther than this over the thigh lies on it
FLAT = ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0.45, 0.85, 0.16), (0.0, 0.05), 1.0)    # fingers beside each other, the thumb along them (`toon_grip.flat`)
BENDS = (0.55, 0.50, 0.30)      # so far they bend to lie on something (radians)
UNDER = 0.045                   # metres round the line of the hand in which it is looked how the body slopes
# On a thigh of who sits: how level it is (how much of its way goes up or down), how far (metres) the middle of the hand is from its bone, how much the palm looks at it; how slow a hand is (metres a second) that stays there, and
# how long (seconds). Over the thigh of the other side it has to be so near as to lie on it (`ACROSS`), and a hand the other one is at (nearer than `CLEAR`) does something with it. It lies so far to the side of the middle of the thigh at most (degrees), and no farther to the knee than this share of it.
LEVEL_THIGH, ABOVE, LOOKS_AT, SLOW, STAYS, ASIDE, TO_KNEE = 0.55, 0.32, 0.45, 0.16, 0.8, 12.0, 0.88
FROM_HIP, FINGERS_IN = 0.50, 18.0   # no nearer to the groin (shares of the thigh), and its fingers no farther off the line of the thigh (degrees), does a hand lie there
ACROSS, CLEAR = 0.19, 0.17
# ---- an arm
SWINGS = np.radians(np.arange(-30, 121, 10))     # where the elbow may be: from straight under the line between shoulder and wrist (0) outwards
ROUND = np.radians(np.arange(-80, 81, 10))       # how far a hand may go round a cup from where the recording has it
EASY = {"down": 42.0, "up": 42.0, "thumb": 16.0, "little": 28.0}     # degrees, as `toon_reach.WRIST` begins
SPUN = 62.0                     # and a hand is turned on its forearm so far to either side of the thumb being up
OUTWARDS = 18.0                 # degrees: an elbow that hangs is so far aside
CALM = 0.16                     # seconds over which the choice is evened


def unit(way):
    way = np.asarray(way, float)
    return way / np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-12)


def rising(value, nothing, whole):
    share = np.clip((np.asarray(value, float) - nothing) / (whole - nothing), 0, 1)
    return share * share * (3 - 2 * share)


def even(rows, seconds, step, round_=False):
    """Numbers along the time (the first axis) made soft."""
    rows = np.asarray(rows, float)
    wide = seconds / max(step, 1e-6)
    reach = min(int(np.ceil(3 * wide)), len(rows) - 1)
    if reach < 1:
        return rows
    share = np.exp(-0.5 * (np.arange(-reach, reach + 1) / wide) ** 2)
    share /= share.sum()
    long = np.concatenate([rows[-reach - 1:-1], rows, rows[1:reach + 1]] if round_ else [np.repeat(rows[:1], reach, axis=0), rows, np.repeat(rows[-1:], reach, axis=0)])
    return sum(weight * long[number:number + len(rows)] for number, weight in enumerate(share))


def rows_of(first, second):
    """Square axes from two ways (n x 3 each), as columns: the first, what is left of the second, their cross."""
    first = unit(first)
    second = unit(second - (second * first).sum(-1, keepdims=True) * first)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def soft(value, wide):
    """What is over nought, beginning evenly."""
    return 0.5 * (value + np.sqrt(value ** 2 + wide ** 2))


def about(axis, angle):
    """Turns by `angle` (n) round `axis` (n x 3)."""
    axis, angle = np.broadcast_arrays(np.asarray(axis, float), np.asarray(angle, float)[..., None])
    return grip.Rotation.from_rotvec((axis * angle).reshape(-1, 3)).as_matrix().reshape(axis.shape + (3,))


def between(one, other, share):
    """Turns so far on the way from one to the other."""
    way = grip.Rotation.from_matrix(np.swapaxes(one, 1, 2) @ other).as_rotvec()
    return one @ grip.Rotation.from_rotvec(way * np.asarray(share)[:, None]).as_matrix()


def led(first, second, line, much):
    """From one way a bone stands (n turns) to another by `much`: the bone (`line`, at rest) goes the straight way over, and what it is turned round itself is told apart and followed through the time. (As one turn the shorter way
    round can be another one from one picture to the next, and the arm jumps.)"""
    was, now = first @ line, second @ line
    axis = np.cross(was, now)
    size = np.linalg.norm(axis, axis=1)
    axis, angle = axis / np.maximum(size, 1e-9)[:, None], np.arctan2(size, (was * now).sum(axis=1))
    left = grip.Rotation.from_matrix(second @ np.swapaxes(about(axis, angle) @ first, 1, 2)).as_rotvec()
    spun = np.unwrap((left * now).sum(axis=1))
    spun = spun - 2 * np.pi * np.round((spun * much).sum() / max(much.sum(), 1e-9) / (2 * np.pi))
    way = np.einsum("tij,tj->ti", about(axis, angle * much), was)
    return about(way, spun * much) @ about(axis, angle * much) @ first


def stretches(on, round_=False):
    """The pictures of each while in which something is so, in their order; in a movement that goes round what is so at its end goes on at its beginning."""
    ends = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(on).astype(int), [0]])))
    rows = [np.arange(first, last) for first, last in ends.reshape(-1, 2)]
    if round_ and len(rows) > 1 and on[0] and on[-1]:
        rows = [np.concatenate([rows[-1], rows[0]]), *rows[1:-1]]
    return rows


# ---- the hands of a body

def hands_of(joints, points=None, strong=None):
    """A body as `toon_grip` wants it, as far as it is known: the axes of the hands and, with `points` and the bone each hangs on, their skin. Its fingers have no skin when nothing is known of them."""
    body = SimpleNamespace(rest=joints, at=lambda name: joints[name], hand={}, knuckle=float(np.linalg.norm(joints["RightHandMiddle1"] - joints["RightHand"])))
    for side, way in SIDES.items():
        wrist = joints[side + "Hand"]
        palm = -way * np.cross(joints[side + "HandIndex1"] - wrist, joints[side + "HandPinky1"] - wrist)
        body.hand[side] = rows_of((joints[side + "HandMiddle1"] - wrist)[None], palm[None])[0]
    body.whole = all(f"{side}Hand{finger}{number}" in joints for side in SIDES for finger in FINGERS for number in (1, 2, 3))
    if points is not None and body.whole:
        names = [f"{side}Hand{more}" for side in SIDES for more in ("", *(f"{finger}{number}" for finger in FINGERS for number in (1, 2, 3, 4)))]
        here = np.isin(strong, names)
        body.points, body.strong = np.asarray(points, float)[here], np.asarray(strong, object)[here]
        body.part, body.normals = np.full(here.sum(), "skin", object), np.zeros((here.sum(), 3))
        body.sharers = names
        body.shared = np.array([names.index(name) for name in body.strong], int)[:, None]
        body.shares = np.ones((here.sum(), 1))
        body.whole = all(np.isin([f"{side}Hand{finger}3" for finger in FINGERS], body.strong).all() for side in SIDES)
    else:
        body.whole = False
    body.grips, body.trunk = {}, None
    if points is not None:
        trunk = np.asarray(points, float)[np.isin(strong, ("Spine", "Spine1", "Spine2", "Neck", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm"))]
        body.trunk = trunk[trunk[:, 2] > np.median(trunk[:, 2])]
    return body


def gripped(body, side, what):
    """The grip of a hand on a cup or on a telephone that two hands hold (`toon_grip.Grip`), worked out once on a body."""
    if (side, what) not in body.grips:
        body.grips[side, what] = {"cup": cup, "phone": phone}[what](body, side)
    return body.grips[side, what]


def cup(body, side):
    """A cup in the crook of a hand that is round it: palm, both ends of the fingers and the thumb. The flesh of the palm gives way (`FLESH`). A cup that only lay on the skin stood on the ball of the thumb, an inch before the palm, and the
    fingers of a chubby hand reached it with their tips alone: they were straight, spread and one of them stood over nothing."""
    if body.whole:
        skin, sign, size = grip.skin(body, side), -SIDES[side], grip.GLASS
        turn = grip.axes(y=[np.sin(SLANT), 0, sign * np.cos(SLANT)], z=[1.0, 0, 0])
        rows = [[skin.of(finger + number) for number in "123"] for finger in grip.FINGERS]
        palm, bare = skin.of(""), grip.flat(((0, 0, 0),) * 4 + ((0.45, 0.45, 0.9), (0.1, 0.2), 0.8))

        def held(x):
            shape = bare.copy()
            shape[:12] = (np.array(ROUND_A_CUP) * np.asarray(x[2:])[:, None]).ravel()
            at = np.array([x[0] * body.knuckle, x[1] * 0.05, 0])
            return shape, at, grip.placed(grip.cone(*size), at, turn)

        def cost(x):
            shape, _, far = held(x)
            away = far(skin.posed(shape))
            total = (max(0, -1.5 * FLESH - away[palm].min()) / 0.002) ** 2 + (max(0, away[palm].min() + 0.5 * FLESH) / 0.003) ** 2
            for finger in rows:
                for number, piece in enumerate(finger):
                    near = away[piece].min()
                    total += (min(0, near + (0.0004 if number else FLESH)) / 0.0015) ** 2 + (max(0, near - 0.001) / (0.005 if number else 0.012)) ** 2
            # (Fingers that do the same are bent alike.)
            return total + 15 * ((x[2:] - np.mean(x[2:])) ** 2).sum() + ((x[2:] - 1) ** 2).sum()
        best = min((minimize(cost, [along, 1.05] + [much] * 4, method="Nelder-Mead", options=dict(maxiter=500, xatol=2e-3, fatol=1e-2)) for along in (0.8, 1.0) for much in (0.75, 1.0)), key=lambda one: one.fun)
        shape, at, far = held(best.x)
        thumb = at + grip.unit([-0.25, 1, 0]) * (size[0] + size[1]) / 2 + [0, 0, 0.016 * sign]
        shape = grip.oppose(skin, shape, far, thumb, (0.45, 0.35, 0.85, 0.1, 0.3), keep=0.02)
        return grip.Grip(shape, at, turn, far, grip.judged(skin, shape, far))
    # (Of a hand without fingers: before the root of them, as thick as the palm away.)
    sign = -SIDES[side]
    turn = grip.axes(y=[0, 0, sign], z=[1.0, 0, 0])
    return grip.Grip(None, np.array([0.8 * body.knuckle, grip.GLASS[0] + 0.014, 0]), turn)


# How a hand lies at a telephone, in the axes of the thing (x to the left of who looks at it, y out of the screen, z up along it), for the right hand: along the fingers, out of the palm; and how far up from
# its lower end the hand has it.
FINGERS_GO, PALM_LOOKS = (0.58, -0.12, 0.80), (0.42, 0.90, 0.0)
LOWER = 0.30
UNDER_A_PHONE = ((0.10, 0.14, 0.10), (0.12, 0.18, 0.12), (0.14, 0.22, 0.14), (0.16, 0.24, 0.16))


def phone(body, side, size=grip.PHONE):
    """Half of a telephone held by two hands: its edge lies in the crook of the fingers, they are bent under it, and the thumb is over the screen."""
    sign = SIDES[side]
    mirror = np.array([-sign, 1, 1])
    hand = rows_of(np.array([FINGERS_GO]) * mirror, np.array([PALM_LOOKS]) * mirror)[0]
    turn = hand.T                                      # the thing seen from the hand
    wide, thick, tall = size
    edge = np.array([sign * wide / 2, -thick / 2, (LOWER - 0.5) * tall])
    at = np.array([1.05 * body.knuckle, 0.016, 0]) - turn @ edge
    if not body.whole:
        return grip.Grip(None, at, turn)
    skin = grip.skin(body, side)
    shape = grip.flat(((0, 0, 0),) * 4 + ((0.5, 0.45, 0.9), (0.1, 0.2), 0.9))
    # (It lies on the fingers as much as on the palm: seated on the palm alone it was in the fingers, and they had to bend back to be under it.)
    shape[:12] = np.ravel(UNDER_A_PHONE)
    at = grip.seat(skin, shape, grip.slab(size), turn, at, turn[:, 1], ~skin.of("Thumb"), deep=0.003, reach=0.04)
    far = grip.leaf(skin, size, at, turn)               # (the thumb above it, the fingers below)
    shape = grip.close(skin, shape, far, start=0.10, most=(0.95, 1.1, 0.7), pace=(1.0, 1.1, 0.7))
    over = at + turn @ np.array([sign * wide * 0.27, thick / 2, -0.06 * tall])
    shape = grip.oppose(skin, shape, far, over, (0.25, 0.55, 1.1, 0.1, 0.5), keep=0.008)
    return grip.Grip(shape, at, turn, far, grip.judged(skin, shape, far))


# ---- what a movement holds

def pitch(posed):
    """How far a face looks up (degrees)."""
    return np.degrees(np.arcsin(np.clip(posed.since["Head"][:, 1, 2], -1, 1)))


def waiting(their, side):
    """How much a hand is held before the body, thumb up, and how high it is."""
    fore = unit(their.at[side + "Hand"] - their.at[side + "ForeArm"])
    high = ((their.grip(side) - their.at["Spine2"])[:, 1] + their.rest["Spine2"][1] - their.of.shoulder[1]) / their.of.tall
    across = np.einsum("tij,j->ti", their.since[side + "Hand"], unit(their.rest[side + "HandIndex1"] - their.rest[side + "HandPinky1"]))
    lifted = rising(high, *WAITS) * rising(fore[:, 1], *LEVEL)
    return lifted, rising(across[:, 1], *THUMB)


def drinking(their, side, lips, step, round_=False):
    """When this hand has a cup in it: None, or (how much it holds it, how much it is at the lips), picture by picture. `lips`: how much the hand meets the mouth (`toon_reach.at_mouth`)."""
    lifted, thumb = waiting(their, side)
    held, face = np.zeros(len(lips)), pitch(their)
    for rows in stretches(lifted > 0.5, round_):
        there, waits = lips[rows] > 0.6, (lips[rows] < 0.1) & (thumb[rows] > 0.5)
        if not there.any() or waits.sum() * step < LONG:
            continue
        if rising(face[rows][there].max() - np.median(face[rows][waits]), *BACK) > 0.5:
            held[rows] = lifted[rows]
    return (held, lips * held) if held.any() else None


def phoning(their, both, step, round_=False):
    """When two hands hold a telephone: None, or how much. `both`: how much two palms hold one thing (`toon_reach.of_two`)."""
    held, face = np.zeros(len(both)), pitch(their)
    up = np.minimum(*(waiting(their, side)[1] for side in SIDES))
    # (Who types lets go for a moment, or looks up: that ends nothing.)
    on = even(both * up, 0.25, step, round_) > 0.3
    for rows in stretches(on, round_):
        if len(rows) * step > HELD and rising(np.median(face[rows]), *FACE_DOWN) > 0.5:
            held[rows] = 1
    # (Two hands that bring a cup are together for a moment only, and then one goes to the mouth alone.)
    lifted = np.maximum(*(waiting(their, side)[0] for side in SIDES)) > 0.5
    if held.sum() < TOGETHER * lifted.sum():
        return None
    return np.clip(even(held, 0.12, step, round_), 0, 1) if held.any() else None


# ---- where it is held

def before(our, across, high, gap):
    """Places so far before the front of the body: `across` in halves of the way between the shoulders, `high` in shares of the way to the hips."""
    of = our.of
    place = of.shoulder + np.column_stack([across * of.aside, high * of.tall, of.surface(across, high) + gap])
    return our.at["Spine2"] + np.einsum("tij,tj->ti", our.since["Spine2"], place - our.rest["Spine2"])


def seen_from_chest(one, points):
    there = np.einsum("tji,tj->ti", one.since["Spine2"], points - one.at["Spine2"]) + one.rest["Spine2"] - one.of.shoulder
    across, high = there[:, 0] / one.of.aside, there[:, 1] / one.of.tall
    return across, high, there[:, 2] - one.of.surface(across, high)


def cup_in(their, our, side, held, lips, body, step, round_=False):
    """The turns of arm, hand and fingers with a cup in the hand."""
    low, high, tall = grip.GLASS
    hold = gripped(body, side, "cup")
    size = our.of.hand / their.of.hand
    across, up, gap = seen_from_chest(their, their.between(side))
    # It waits where the recording has it, but clear of the body, and not so near that the wrist has to fold.
    waits = before(our, across, np.minimum(up, 0.05), np.maximum(gap * size, high + ROOM))
    # Nor so low: a cup stands upright in a hand whose forearm is about level, and farther down the wrist would have to give.
    elbow = our.at[side + "Arm"][:, 1] - LOW * np.linalg.norm(our.rest[side + "ForeArm"] - our.rest[side + "Arm"])
    waits[:, 1] += (1 - STILL) * soft(elbow - waits[:, 1], 0.02)
    face = our.since["Head"]
    mouth = our.at["Head"] + np.einsum("tij,j->ti", face, our.of.mouth - our.rest["Head"])
    ahead = face[:, :, 2]
    level = unit(ahead * (1, 0, 1))
    tip = np.radians(np.minimum(TIPS[0] + TIPS[1] * np.maximum(pitch(our), 0), TIPS[2]))
    share = even(lips / np.maximum(held, 1e-6) * (held > 0), 0.06, step, round_)
    angle = tip * share ** 2
    axis = np.cos(angle)[:, None] * UP - np.sin(angle)[:, None] * level
    near = -np.cos(angle)[:, None] * level - np.sin(angle)[:, None] * UP
    drinks = mouth + ON_LIPS * ahead - axis * tall / 2 - near * high
    place = waits + share[:, None] * (drinks - waits)
    # The hand round it: the way of the fingers as near to that of the recording as the cup allows.
    sees = hold.turn[:, 1]
    first = our.since[side + "Hand"] @ body.hand[side]
    ways = first @ sees
    straight = grip.Rotation.from_rotvec(_axis(ways, axis)).as_matrix() @ first
    return arms_to(our, side, body, lambda turn: about(axis, turn) @ straight, ROUND, place, hold, held, step, round_, clear=True)


def _axis(one, other):
    """The least turns between ways, as rotation vectors."""
    cross, dot = np.cross(one, other), (one * other).sum(axis=1)
    size = np.linalg.norm(cross, axis=1)
    return cross * (np.arctan2(size, dot) / np.maximum(size, 1e-9))[:, None]


def phone_in(their, our, held, body, step, round_=False):
    """The same of both arms, with a telephone between the hands."""
    middle = (their.grip("Left") + their.grip("Right")) / 2
    across, up, gap = seen_from_chest(their, middle)
    # (The hands of who types move, the thing between them hardly.)
    slow = lambda rows: even(rows, 0.35, step, round_)
    place = before(our, slow(0.5 * across), HIGH + STILL * slow(up - np.median(up[held > 0.5])), np.full(len(up), BEFORE))
    eyes = our.at["Head"] + np.einsum("tij,j->ti", our.since["Head"], our.of.mouth + (0, 0.06, 0) - our.rest["Head"])
    chest = unit(our.since["Spine2"][:, :, 2] * (1, 0, 1))
    screen = unit((1 - LEANS) * UP + LEANS * slow(unit(eyes - place)))
    along = chest - (chest * screen).sum(axis=1, keepdims=True) * screen
    thing = np.roll(rows_of(screen, along), 1, axis=2)
    out = {}
    for side in SIDES:
        hold = gripped(body, side, "phone")
        hand = thing @ hold.turn.T
        out |= arms_to(our, side, body, lambda turn, hand=hand: hand, np.zeros(1), place, hold, held, step, round_)
    return out


def sheet(points, place, out):
    """How far (n) places are above the uppermost of `points` that lie under them, seen along `out`; far above where nothing is."""
    aside = np.linalg.svd(out[None])[2][1:].T
    flat, high = points @ aside, points @ out
    near = np.linalg.norm(flat - place @ aside, axis=1) < 0.16
    tree, high = grip.cKDTree(flat[near]), high[near]

    def far(places):
        gap, row = tree.query(places @ aside, k=6, distance_upper_bound=0.014)
        there = np.where(np.isfinite(gap), high[np.minimum(row, len(high) - 1)], -np.inf).max(axis=1)
        return np.where(np.isfinite(there), places @ out - there, 0.03)
    return far


def flat_on(their, our, side, much, across, high, room, body, step, round_=False):
    """The turns of arm, hand and fingers with the palm on the front of the body: at the places `across` and `high` (as `toon_reach` tells them), `much` (0 to 1). The palm lies along the slope there and the fingers bend till they
    lie on it too. `room`: how far the middle of the hand is off the body when nothing is known of its skin (metres)."""
    of, chest = our.of, our.since["Spine2"]
    place, out = of.shoulder + np.column_stack([across * of.aside, high * of.tall, of.surface(across, high)]), of.outwards(across, high)
    middle = int(np.argmax(even(much, 0.15, step, round_)))
    rests, shape = place[middle], None
    gap = np.full(len(much), room)
    first = our.since[side + "Hand"] @ body.hand[side]
    laid = None if body.trunk is None else lying(body, side, body.trunk, rests - 0.05 * out[middle], out[middle], chest[middle].T @ first[middle])
    if laid:
        # (The slope under the whole hand, and the same for the time the hand lies there.)
        spot, way, _, shape = laid
        gap = np.full(len(much), (spot - place[middle]) @ out[middle])
        out = np.broadcast_to(way, out.shape)
    way = np.einsum("tij,tj->ti", chest, out)
    first = flat_hand(first, way)
    place = our.at["Spine2"] + np.einsum("tij,tj->ti", chest, place + out * gap[:, None] - our.rest["Spine2"])
    hold = grip.Grip(shape, np.array([0.9 * body.knuckle, 0, 0]), np.eye(3))
    return arms_to(our, side, body, lambda turn: about(way, turn) @ first, ROUND, place, hold, much, step, round_)


def on_thighs(worn, clip):
    """The hands of who sits lie on the thighs: (clip, told), the very same clip when none does.

    A hand that stays over a level thigh with the palm to it rests there; it was put there on another body, with other thighs under it, so it hovers or stands on the edge of its fingers. It is laid on the thigh as this one has it: the
    palm along the slope, the fingers bent till they lie on it as well, a little aside at most, and there it stays as long as the recording has it stay."""
    import toon_clear
    import toon_reach

    whole, times = worn.body, np.asarray(clip["times"], float)
    many = len(times)
    if many < 4 or times[-1] - times[0] < STAYS:
        return clip, {}
    _, own, hips = toon_clear.laid_out(whole, clip, (many - 1) / times[-1])
    places, world = toon_clear.walk(whole, own, hips)
    turned = np.einsum("tbij,bkj->tbik", world, whole.world)
    joints = {name: whole.at(name) for name in whole.names}
    if "Head" in joints:
        joints.setdefault("HeadTop_End", joints["Head"] + 0.2 * UP)
    if any(name not in joints for name in toon_reach.NEEDED) or not (np.abs(unit(np.stack([places[:, whole.of[s + "Leg"]] - places[:, whole.of[s + "UpLeg"]] for s in SIDES]))[:, :, 1]) < LEVEL_THIGH).any():
        return clip, {}
    step = (times[-1] - times[0]) / (many - 1)
    marks = marks_of(worn)
    body = marks["hands"]
    our = toon_reach.Posed(SimpleNamespace(rest=joints, since={name: turned[:, row] for row, name in enumerate(whole.names)}), marks)
    loop = bool(np.linalg.norm((places[0] - places[0, 0]) - (places[-1] - places[-1, 0]), axis=1).max() < 0.02)
    apart = np.linalg.norm(our.grip("Left") - our.grip("Right"), axis=1)
    new, told = {}, {}
    for side in SIDES:
        middle, looks = our.grip(side), our.looks(side)
        best = None
        for leg in sorted(SIDES, key=lambda one: one != side):          # (its own one, unless it is longer over the other)
            first = our.at[leg + "UpLeg"]
            bone = our.at[leg + "Leg"] - first
            long = np.linalg.norm(bone, axis=1)
            share = ((middle - first) * bone).sum(axis=1) / long ** 2
            away = middle - first - share[:, None] * bone
            far = np.linalg.norm(away, axis=1)
            seen = np.einsum("tji,tj->ti", our.since[leg + "UpLeg"], middle - first)
            pace = np.linalg.norm(np.gradient(even(seen, 0.15, step, loop), step, axis=0), axis=1)
            there = (np.abs(bone[:, 1]) / long < LEVEL_THIGH) & (share > 0.1) & (share < 1.1) & (far < (ABOVE if leg == side else ACROSS)) & (apart > CLEAR) & (away[:, 1] > 0.35 * far) & ((looks * away).sum(axis=1) < -LOOKS_AT * far) & (looks[:, 1] < -LOOKS_AT) & (pace < SLOW)
            there = even(there.astype(float), 0.15, step, loop) > 0.5
            if best is None or there.sum() > best[0].sum():
                best = there, leg, seen, bone, share, away
        there, leg, seen, bone, share, away = best
        for rows in stretches(there, loop):
            if len(rows) * step < STAYS:
                continue
            # Where on the thigh: told once for the whole while, in the axes of the thigh.
            now = rows[len(rows) // 2]
            thigh = our.since[leg + "UpLeg"]
            line = unit(thigh[now].T @ bone[now])
            top = unit(thigh[now].T @ UP - (thigh[now].T @ UP @ line) * line)
            out = unit(np.median(np.einsum("tji,tj->ti", thigh, away)[rows], axis=0))
            wide = np.arctan2(np.cross(top, out) @ line, top @ out)
            out = about(line, np.clip(wide, -np.radians(ASIDE), np.radians(ASIDE))) @ top
            spot = line * np.clip(np.median(share[rows]), FROM_HIP, TO_KNEE) * np.linalg.norm(bone[now])
            points = (worn.posed(places, world, now, np.flatnonzero(cloth_of(worn, leg))) - places[now, whole.of[leg + "UpLeg"]]) @ thigh[now]
            points = np.concatenate([points, hem_on(points, (worn.posed(places, world, now, np.flatnonzero(hem_of(worn))) - places[now, whole.of[leg + "UpLeg"]]) @ thigh[now], out)])
            hand = np.einsum("tji,tjk->tik", thigh, our.since[side + "Hand"] @ body.hand[side])[now]
            # The fingers point along the thigh, a little in at most: on other thighs they looked at the groin.
            ahead = hand[:, 0] - (hand[:, 0] @ out) * out
            aside = np.arctan2(np.cross(line, ahead) @ out, ahead @ line)
            hand = about(out, np.clip(aside, -np.radians(FINGERS_IN), np.radians(FINGERS_IN)) - aside) @ hand
            laid = lying(body, side, points, spot, out, hand)
            if laid is None:
                continue
            place, way, hand, shape = laid
            held = np.zeros(many)
            held[rows] = 1
            held = np.clip(even(held, 0.10, step, loop), 0, 1)
            ways = np.einsum("tij,j->ti", thigh, way)
            hold = grip.Grip(shape, np.array([0.9 * body.knuckle, 0, 0]), np.eye(3))
            found = arms_to(our, side, body, lambda turn: about(ways, turn) @ (thigh @ hand), ROUND[np.abs(ROUND) < 0.3], our.at[leg + "UpLeg"] + np.einsum("tij,j->ti", thigh, place), hold, held, step, loop)
            our.since = {**our.since, **found}
            new |= found
            told.setdefault(side.lower(), []).append([round(float(times[rows[0]]), 2), round(float(times[rows[-1]]), 2)])
    return (written(whole, clip, world, new), told) if new else (clip, told)


def marks_of(worn):
    """What `toon_reach` knows of a body, worked out once."""
    import toon_reach

    whole = worn.body
    if worn.__dict__.get("_marks") is None:
        joints = {name: whole.at(name) for name in whole.names}
        joints.setdefault("HeadTop_End", joints["Head"] + 0.2 * UP)        # (how tall the head is does not matter here)
        cloth = np.isin(whole.part, ("skin", "top", "bottom"))
        worn._marks = toon_reach.measured(joints, whole.points[cloth], whole.strong[cloth], whole.points[whole.part == "mouth"])
    return worn._marks


def holding(worn, world):
    """How much each hand has a cup in it, or with the other one a telephone (0 to 1, picture by picture), told from its fingers alone, for whoever comes after: {side: n}. `world`: the turns of all bones (n x bones x 3 x 3)."""
    whole, many = worn.body, len(world)
    out_ = {what: {side: np.zeros(many) for side in SIDES} for what in ("cup", "phone")}
    if not all(f"{side}Hand{finger}{number}" in whole.of for side in SIDES for finger in FINGERS for number in (1, 2, 3)):
        return out_["cup"]
    since = lambda bone: world[:, whole.of[bone]] @ whole.world[whole.of[bone]].T
    for side in SIDES:
        hand = np.swapaxes(since(side + "Hand"), 1, 2)
        bones = [f"{side}Hand{end}" for end in ("Index1", "Index3", "Middle2", "Pinky2", "Thumb2")]
        turns = np.stack([hand @ since(bone) for bone in bones])
        # (Whoever holds a cup holds it for a while with quiet fingers; to work out how takes seconds, so nobody else is asked.)
        size = lambda one, other: np.degrees(np.arccos(np.clip((np.einsum("btij,btij->bt", one, other) - 1) / 2, -1, 1)))
        quiet = size(turns[:, 1:], turns[:, :-1]).max(axis=0) < 0.2
        if many < 20 or quiet.sum() < 10 or size(turns, np.broadcast_to(np.eye(3), turns.shape)).max(axis=0)[:-1][quiet].max() < 20:
            continue
        for what in out_:
            shape = gripped(marks_of(worn)["hands"], side, what).shape
            if shape is None:
                continue
            wanted = grip.digits(marks_of(worn)["hands"], side, shape)
            off = size(turns, np.broadcast_to(np.stack([wanted[bone][0] for bone in bones])[:, None], turns.shape)).max(axis=0)
            out_[what][side] = 1 - rising(off, 8.0, 20.0)
    typed = np.minimum(*out_["phone"].values())
    return {side: np.maximum(cup_, typed) for side, cup_ in out_["cup"].items()}


def cloth_of(worn, leg):
    """Which points are a thigh, with what is worn on it."""
    return np.isin(worn.strong, (leg + "UpLeg", leg + "Leg")) & np.isin(worn.part, ("skin", "top", "bottom", "worn"))


def hem_of(worn):
    """What of a top may come to lie on a lap: it goes with the trunk, not with the thigh."""
    return np.isin(worn.strong, ("Hips", "Spine", "Spine1")) & (worn.part == "top")


def hem_on(points, hem, out):
    """The points of a hem that lie on a thigh (`points`), seen along `out`: a hand lies on the shirt there, not under it. The belly over them does not count."""
    if not len(hem) or not len(points):
        return hem[:0]
    far, near = grip.cKDTree(points - (points @ out)[:, None] * out).query(hem - (hem @ out)[:, None] * out, k=min(6, len(points)))
    far, near = far.reshape(len(hem), -1), near.reshape(len(hem), -1)
    over = hem @ out - (points @ out)[near].max(axis=1)
    return hem[(far[:, 0] < 0.02) & (over > -0.005) & (over < HEM)]


def lying(body, side, points, spot, out, hand):
    """A hand laid flat on `points`, over `spot` (near them) as seen along `out`, its fingers as nearly as `hand` has them: (where the middle of the palm is, the way out of what it lies on, the axes of the hand, the shape of its
    fingers), or None where there is nothing."""
    aside = points - spot
    aside = aside - (aside @ out)[:, None] * out
    fingers = unit(hand[:, 0] - (hand[:, 0] @ out) * out) * body.knuckle
    along = np.clip(aside @ fingers / body.knuckle ** 2, -0.7, 1.1)
    near = points[(np.linalg.norm(aside - along[:, None] * fingers, axis=1) < UNDER) & ((points - spot) @ out > 0)]
    if len(near) < 9:
        return None
    # The slope of what is under it: of the uppermost points, for a trouser leg has skin in it.
    across = np.cross(out, unit(fingers))
    told = np.column_stack([near @ unit(fingers), near @ across, np.ones(len(near))])
    high = near @ out
    for _ in range(4):
        plane = np.linalg.lstsq(told, high, rcond=None)[0]
        above = high - told @ plane > -0.004
        if above.all() or above.sum() < 9:
            break
        told, high = told[above], high[above]
    way = unit(out - plane[0] * unit(fingers) - plane[1] * across)
    hand = flat_hand(hand[None], way[None])[0]
    if not body.whole:
        return spot + (max(high) - spot @ out + 0.02) * out, way, hand, None
    skin = grip.skin(body, side)
    under = sheet(points, spot, way)
    shape = beside(skin, grip.flat(FLAT))
    root = spot - hand[:, 0] * 0.9 * body.knuckle
    far = lambda places: under(places @ hand.T + root)
    palm = skin.of("") | np.any([skin.of(finger + "1") for finger in grip.FINGERS], axis=0)
    off = 0.0015 - far(skin.posed(shape))[palm].min()
    root = root + off * way
    return spot + off * way, way, hand, grip.close(skin, shape, far, start=-0.12, most=BENDS, pace=(1.0, 0.9, 0.55))


def written(body, clip, world, since):
    """The clip with some bones turned otherwise (`since`: {bone: n x 3 x 3, how far from the rest}); what hangs on them keeps its own turns."""
    now = {name: turns @ body.world[body.of[name]] for name, turns in since.items()}
    turns = dict(clip["turns"])
    for name in now:
        above = body.parent[body.of[name]]
        over = now.get(body.names[above], world[:, above])
        keys = grip.Rotation.from_matrix(np.swapaxes(over, 1, 2) @ now[name]).as_quat()
        keys = keys * np.cumprod(np.concatenate([[1.0], np.where((keys[1:] * keys[:-1]).sum(axis=1) < 0, -1.0, 1.0)]))[:, None]
        turns[name] = np.round(keys, 6).tolist()
    return {**clip, "turns": turns}


def beside(skin, shape):
    """The fingers of a flat hand turned aside till each touches the one before it, from the middle one on: straight fingers that only go the same way have gaps between them."""
    shape = shape.copy()
    for finger, near, way in (("Index", "Middle", -1), ("Ring", "Middle", 1), ("Pinky", "Ring", 1)):
        place = 22 + grip.FINGERS.index(finger)
        for turn in np.arange(0, 0.17, 0.01):
            shape[place] = way * turn + (shape[22 + grip.FINGERS.index(near)] if finger == "Pinky" else 0)
            points = skin.posed(shape)
            if grip.cKDTree(points[skin.of(near + "3") | skin.of(near + "2")]).query(points[skin.of(finger + "3") | skin.of(finger + "2")])[0].min() < 0.0025:
                break
    return shape


def flat_hand(hand, way):
    """The axes of a hand laid with its palm against `way`, its fingers as they went."""
    return rows_of(np.cross(np.cross(-way, hand[:, :, 0]), -way), -way)


# ---- the arm

def hinge_of(rest, side):
    """The axis an elbow bends about, as the body rests: across both bones; of an arm that is straight there, so that the hand comes forward."""
    upper, fore = unit(rest[side + "ForeArm"] - rest[side + "Arm"]), unit(rest[side + "Hand"] - rest[side + "ForeArm"])
    axis = np.cross(upper, fore)
    return unit(axis if np.linalg.norm(axis) > 0.03 else np.cross(upper, AHEAD))


def arms_to(our, side, body, hands, turns, place, hold, held, step, round_=False, clear=False):
    """Arm, hand and fingers for a thing at `place` (n x 3) in the grip `hold`. `hands(turn)` gives the axes of the hand for each of `turns`; the elbow is looked for among `SWINGS`; `held`: how much of it counts; `clear`: the thing is off the body, and the upper arm keeps off the breast too."""
    rest, sign, many = our.rest, SIDES[side], len(place)
    shoulder = our.at[side + "Arm"]
    upper, lower = (np.linalg.norm(rest[side + b] - rest[side + a]) for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand")))
    chest = our.since["Spine2"]
    aside, down = sign * chest[:, :, 0], -UP
    tables, elbows, wrists = np.empty((len(turns), len(SWINGS), many)), {}, {}

    def reach(turn, swing):
        """Wrist and elbow, for one way round the thing and one place of the elbow."""
        hand = hands(turn)
        wrist = place - hand @ hold.at
        way = wrist - shoulder
        far = np.linalg.norm(way, axis=1)
        way, most = way / far[:, None], 0.985 * (upper + lower)
        size = np.clip(far, abs(upper - lower) * 1.05, most)
        low = down - (way @ down)[:, None] * way
        low = unit(low)
        out = np.cross(way, low)
        out = out * np.sign((out * aside).sum(axis=1, keepdims=True))
        swing = np.asarray(swing) * np.ones(many)
        along = (upper ** 2 + size ** 2 - lower ** 2) / (2 * size)
        elbow = shoulder + along[:, None] * way + np.sqrt(np.maximum(upper ** 2 - along ** 2, 0))[:, None] * (np.cos(swing)[:, None] * low + np.sin(swing)[:, None] * out)
        return hand, shoulder + size[:, None] * way, elbow, far - size

    def bends(hand, wrist, elbow):
        """How the hand is bent (degrees towards the palm, towards the thumb) and turned on the forearm."""
        fore = unit(wrist - elbow)
        ahead, palm, thumb = np.einsum("tji,tj->ti", hand, fore).T
        thumb = -sign * thumb
        flat = np.hypot(palm, thumb)
        far = np.degrees(np.arctan2(flat, ahead)) / np.maximum(flat, 1e-9)
        back_ = shoulder - elbow
        back_ = unit(back_ - (back_ * fore).sum(axis=1, keepdims=True) * fore)
        up = -sign * hand[:, :, 2]
        up = up - (up * fore).sum(axis=1, keepdims=True) * fore
        spun = np.degrees(np.arctan2((np.cross(back_, up) * fore).sum(axis=1), (back_ * up).sum(axis=1)))
        return -palm * far, -thumb * far, spun     # (a hand whose forearm comes from the side of the palm is bent to its back)

    for one, turn in enumerate(turns):
        for two, swing in enumerate(SWINGS):
            hand, wrist, elbow, missing = reach(turn, swing)
            palm, thumb, spun = bends(hand, wrist, elbow)
            over = np.maximum(palm - EASY["down"], 0) + np.maximum(-palm - EASY["up"], 0) + np.maximum(thumb - EASY["thumb"], 0) + np.maximum(-thumb - EASY["little"], 0)
            cost = 0.35 * (palm ** 2 + 2 * thumb ** 2) / 10 + over ** 2 + np.maximum(np.abs(spun) - SPUN, 0) ** 2 + 0.02 * spun ** 2
            cost += (np.degrees(swing) - OUTWARDS) ** 2 / 16 + np.degrees(turn) ** 2 / 60 + (1500 * missing) ** 2 / 10
            for share, room in (((-0.35, 0.05),) if clear else ()) + ((0.0, 0.045), (0.5, 0.04), (0.85, 0.03)):      # (below nought: on the upper arm)
                a, h, gap = seen_from_chest(our, elbow + share * (wrist - elbow if share > 0 else elbow - shoulder))
                cost += (1000 * np.maximum(room - gap, 0) * (1 - rising(np.abs(a), 1.15, 1.7)) * (1 - rising(h, 0.0, 0.2))) ** 2 / 25
            tables[one, two] = cost
    cost = np.moveaxis(even(np.moveaxis(np.minimum(tables, 4e4), 2, 0), CALM, step, round_), 0, 2).reshape(-1, many)
    share = np.exp(-(cost - cost.min(axis=0)) / 25.0)
    share /= share.sum(axis=0)
    turn = (share * np.repeat(turns, len(SWINGS))[:, None]).sum(axis=0)
    swing = (share * np.tile(SWINGS, len(turns))[:, None]).sum(axis=0)
    turn, swing = even(turn, CALM / 2, step, round_), even(swing, CALM / 2, step, round_)
    hand, wrist, elbow, _ = reach(turn, swing)
    _, _, spun = bends(hand, wrist, elbow)
    # Both bones with the elbow bending as elbows do; the forearm takes half of what the hand is turned on it.
    bone, fore = unit(elbow - shoulder), unit(wrist - elbow)
    hinge, was = unit(np.cross(bone, fore)), hinge_of(rest, side)
    stands = lambda way, name, below: rows_of(way, hinge) @ rows_of((rest[side + below] - rest[side + name])[None], was[None])[0].T
    new = {side + "Arm": stands(bone, "Arm", "ForeArm")}
    plain = stands(fore, "ForeArm", "Hand")
    to = hand @ body.hand[side].T
    seen = np.swapaxes(plain, 1, 2) @ to
    line = unit(rest[side + "Hand"] - rest[side + "ForeArm"])
    turned = grip.Rotation.from_matrix(seen).as_quat()
    twist = 2 * np.arctan2(turned[:, :3] @ line, turned[:, 3])
    twist = np.unwrap((twist + np.pi) % (2 * np.pi) - np.pi)
    new[side + "ForeArm"] = plain @ about(line, twist / 2)
    new[side + "Hand"] = to
    out = {bone_: led(our.since[bone_], turns_, unit(rest[end] - rest[bone_]), held) for (bone_, turns_), end in zip(new.items(), (side + "ForeArm", side + "Hand", side + "HandMiddle1"))}
    return out | fingers_to(our, side, body, out[side + "Hand"], hold.shape, held)


def fingers_to(our, side, body, hand, shape, held):
    """The fingers in a `shape` of `toon_grip`, as much as it is `held`; without one they go with the hand."""
    names = [bone for bone in our.since if bone.startswith(side + "Hand") and bone != side + "Hand"]
    was = np.swapaxes(our.since[side + "Hand"], 1, 2)
    out = {bone: hand @ was @ our.since[bone] for bone in names}
    if shape is not None:
        for bone, turn in grip.digits(body, side, shape).items():
            if bone in out:
                out[bone] = between(out[bone], hand @ turn[0], held)
                if bone.endswith("3") and bone[:-1] + "4" in out:
                    out[bone[:-1] + "4"] = out[bone]
    return out
