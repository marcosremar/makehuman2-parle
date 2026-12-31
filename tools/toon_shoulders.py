"""
    License information: data/licenses/makehuman_license.txt

    How the skin follows the bones at the shoulder, the armpit, the chest and the upper back of who comes from `toon_start`.

    MakeHuman's rig has a bone between the collarbone and the arm (`shoulder01`) that turns by itself, and the game's skeleton has none. Its skin went to the collarbone, and no clip turns that
    one by much: the whole round of the shoulder stayed behind on the trunk, and an arm that was raised came out of it as a tube, with a fold round its root and the neck as wide as the shoulders over it.

    Two bones that are blended pull the skin between them together, and which shares hide that best nobody can tell by eye for every figure, so they are found (`hung`):

    1. A first guess: MakeHuman's own shares, the arm with a little of the bone between, evened over the skin, the chest before the arms left to the trunk (`calm_chest`), and the middle of every turn on
       the helper of the shoulder, which turns half as far as the arm.
    2. The body is posed in FAN: arms down, straight out, ahead, across, behind and overhead, turned in and out.
    3. In each pose the bent skin is evened out, and what lay on it at rest (muscles, folds) is laid on again as it lay against the surface there: where the guess pulled the skin together or
       folded it, this does not, but it is no longer something bones alone can do. Evened out, a bent shoulder is a smaller one, so what came nearer to the joint than it was is put back out (`filled`).
    4. Each point then gets the shares of trunk, collarbone, helper and arm that come nearest to that in all poses at once (`nearest`).
    5. A file holds four bones a point. What has to go for that goes by degrees over the skin (`settled`, `on_four`), never from one point to the next.

    The poses are told here by rule, in degrees; no clip is read. Numpy alone.
"""
import numpy as np

SIDES = (("Left", 1), ("Right", -1))
# How the arm stands in the poses the shares are found for: (how high over level, how far ahead of straight aside, how far turned about itself to the front, how much the pose counts). As the clips
# have them: more than half of the time an arm hangs, and it is turned in the more the lower it hangs.
FAN = ((-78, 0, 20, 2), (-74, 15, 25, 3), (-70, 30, 40, 3), (-66, 45, 15, 2), (-66, -45, 20, 2), (-55, 65, 30, 1), (-55, -10, 0, 1), (-35, 5, 10, 1), (-32, 60, 5, 1), (-28, 100, 5, 1), (-30, 125, 20, 1), (-30, -35, 20, 1),
       (-10, 0, -25, 1), (-5, -10, 10, 1), (-8, 40, -20, 1), (-8, 75, 10, 1), (5, -10, -60, 1), (8, 30, -30, 1), (10, 65, 0, 1), (30, 15, -40, 1), (32, 60, -10, 1), (50, 20, -30, 1), (70, 15, -20, 1))
# How high the collarbone goes with an arm so high, and how far ahead with an arm so far ahead (degrees from where it lies at rest).
LIFT, AHEAD = ((-90, -11), (-40, -8), (0, 0), (30, 8), (90, 20)), ((-60, -8), (0, 0), (60, 4), (130, 25))
BETWEEN = 0.15          # how much of the skin of the bone between goes with the arm in the first guess
# How far things are evened out over the skin, as shares of the way from the middle to the joint of the arm: the first guess, the bent skin before what lay on it is laid on again, and what was found.
EVENED, MUSH, SOFTENED = 0.16, 0.13, 0.05
# The shoulder over its joint: where the collarbone ends there is a shallow dip beside the round of the muscle, seen best with the arm straight out, and with the arm down the same place stands up a little:
# so far (a share of the way from the middle to the joint) the skin there is asked to rise with an arm that hangs, and to go in with one that is straight out.
ROUND = 0.05
REACH = (1.25, 1.80)    # of the way from the middle to the joint of the arm: so far round that joint new shares are looked for, and from there on none
# How much of what the evened skin lost of its distance to the joint of the arm is put back (more than all of it: the shares found give about half of what they are asked for), and how far round that joint
# (a share of the way from the middle to it). Below the joint less and less of it, down to nothing as far under it as the last says: what is put out of the armpit comes through the seam of a shirt.
FILLED = 1.5, 0.75, 0.80
# Shares over which something is let go little by little, from none of it to all: what so much of a point hangs on a shoulder is too little to be worth a bone; with so much on the arms its lower spine goes to the
# upper one; with so much on neck and head the helper of the shoulder goes to the collarbone.
DUST, ONE_SPINE, NO_HELPER = (0.08, 0.03), (0.02, 0.15), (0.10, 0.40)
KEEP = 1e-3             # metres that a pose may be worse for each whole share a point keeps of the first guess


def eased(share):
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def about(axis, degrees):
    """The turn (3 x 3) about an axis."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    cross, angle = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]), np.radians(degrees)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def shortest(way, to):
    """The turn (3 x 3) that takes one way to another by the shortest path."""
    way, to = way / np.linalg.norm(way), to / np.linalg.norm(to)
    x, y, z = np.cross(way, to)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + cross + cross @ cross / (1 + way @ to)


def half_of(turn):
    """The same turn, half as far."""
    axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    return about(axis, np.degrees(np.arctan2(np.linalg.norm(axis), np.trace(turn) - 1)) / 2) if np.linalg.norm(axis) > 1e-9 else np.eye(3)


def standing(joints, pose, sign):
    """What a pose of FAN does to the collarbone, the helper of the shoulder and the arm of a side: three (turn 3 x 3, step 3), the trunk held still. y up, the face to +z."""
    side = "Left" if sign > 0 else "Right"
    root, arm, elbow = (joints[side + word] for word in ("Shoulder", "Arm", "ForeArm"))
    high, ahead, turned, _ = pose
    way = lambda up, on: np.array([sign * np.cos(np.radians(up)) * np.cos(np.radians(on)), np.sin(np.radians(up)), np.cos(np.radians(up)) * np.sin(np.radians(on))])
    lies = arm - root
    collar = way(np.degrees(np.arcsin(lies[1] / np.linalg.norm(lies))) + np.interp(high, *zip(*LIFT)), np.degrees(np.arctan2(lies[2], sign * lies[0])) + np.interp(ahead, *zip(*AHEAD)))
    first = shortest(lies, collar)
    # (The rest is where the arm counts as not turned about itself, and the way there the shortest.)
    last = shortest(elbow - arm, way(high, ahead)) @ about(elbow - arm, sign * turned)
    middle = first @ half_of(first.T @ last)
    at = first @ (arm - root) + root
    return (first, root - first @ root), (middle, at - middle @ arm), (last, at - last @ arm)


class Net:
    """The skin as a net. To even something out over it is to let it spread like heat for a while (one implicit step): so far in metres, however fine the net is there. (Drawn to the middle of
    those beside it, point by point, the narrow loops of the armpit hardly changed and the wide ones of the chest far too much.) `share` (0..1, one a point): how much it spreads there."""

    def __init__(self, points, triangles, share):
        self.triangles, self.count = triangles, len(points)
        sides = [points[triangles[:, (corner + 2) % 3]] - points[triangles[:, (corner + 1) % 3]] for corner in range(3)]
        twice = np.maximum(np.linalg.norm(np.cross(sides[0], sides[1]), axis=1), 1e-12)
        self.area = np.bincount(triangles.ravel(), np.repeat(twice / 6, 3), self.count) + 1e-12
        # (The cotangent of the corner over against each edge; those below nothing count as next to none.)
        self.one, self.two = (triangles[:, [(corner + step) % 3 for corner in range(3)]].T.ravel() for step in (1, 2))
        self.pull = np.concatenate([np.maximum(-(sides[(corner + 1) % 3] * sides[(corner + 2) % 3]).sum(axis=1) / twice, 0.02) / 2 for corner in range(3)])
        self.pull *= np.minimum(share[self.one], share[self.two])
        self.whole = np.bincount(self.one, self.pull, self.count) + np.bincount(self.two, self.pull, self.count)
        self.beside = np.arange(self.count)
        self.beside[self.one], self.beside[self.two] = self.two, self.one

    def evened(self, values, far):
        """`values` (n x k) spread by about `far` metres (conjugate gradients)."""
        def pressed(x):
            pulled = np.stack([np.bincount(self.one, self.pull * column[self.two], self.count) + np.bincount(self.two, self.pull * column[self.one], self.count) for column in x.T], axis=1)
            return self.area[:, None] * x + far ** 2 * (self.whole[:, None] * x - pulled)

        out = np.array(values, float)
        light = 1 / (self.area + far ** 2 * self.whole)[:, None]
        left = self.area[:, None] * out - pressed(out)
        ahead = light * left
        size = (left * ahead).sum(axis=0)
        aim = 1e-10 * np.maximum((self.area[:, None] * out ** 2).sum(axis=0), 1e-30)
        for _ in range(200):
            if (size <= aim).all():
                break
            push = pressed(ahead)
            step = size / np.maximum((ahead * push).sum(axis=0), 1e-300)
            out, left = out + step * ahead, left - step * push
            new = (left * light * left).sum(axis=0)
            ahead, size = light * left + new / np.maximum(size, 1e-300) * ahead, new
        return out

    def frames(self, points):
        """How the surface lies at each point (n x 3 x 3, as columns)."""
        a, b, c = (points[self.triangles[:, corner]] for corner in range(3))
        across = np.cross(b - a, c - a)
        normal = sum(np.stack([np.bincount(self.triangles[:, corner], across[:, axis], self.count) for axis in range(3)], axis=1) for corner in range(3))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        along = points[self.beside] - points
        along -= (along * normal).sum(axis=1, keepdims=True) * normal
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
        return np.stack([along, normal, np.cross(along, normal)], axis=2)


def nearest(gram, aim):
    """For each point the shares (n x k, none below 0, together 1) that make w·gram·w - 2·aim·w the least: every choice of columns is tried."""
    count, wide = aim.shape
    best, out = np.full(count, np.inf), np.full((count, wide), 1 / wide)
    for chosen in range(1, 2 ** wide):
        some = [column for column in range(wide) if chosen >> column & 1]
        many = len(some)
        left, right = np.zeros((count, many + 1, many + 1)), np.ones((count, many + 1))
        left[:, :many, :many], left[:, many, :many], left[:, :many, many], right[:, :many] = gram[:, some][:, :, some], 1, 1, aim[:, some]
        found = np.linalg.solve(left, right[..., None])[:, :many, 0]
        cost = np.einsum("ni,nij,nj->n", found, left[:, :many, :many], found) - 2 * (found * right[:, :many]).sum(axis=1)
        better = (found >= 0).all(axis=1) & (cost < best)
        best[better] = cost[better]
        out[better] = 0
        out[np.ix_(np.flatnonzero(better), some)] = found[better]
    return out


def calm_chest(points, triangles, weights, bones, joints, times=14):
    """The weights of a bare chest: what lies before the arms, from the breastbone to the fold of the armpit, goes with the trunk and hardly with the shoulder and the arm. (Under a shirt nobody saw it, but on
    who has none on, each arm that hung down drew a deep hollow into the chest over it.)"""
    # (Where the map has a seam the skin has a point twice: both stay the same one, or the seam opens.)
    _, first, one = np.unique(np.round(points, 5), axis=0, return_index=True, return_inverse=True)
    one = one.ravel()
    points, triangles = points[first], one[triangles]
    new, trunk = np.array(weights, float)[first], [number for number, bone in enumerate(bones) if "Spine" in bone]
    keep = np.ones(len(points))
    for side, sign in (("Left", 1), ("Right", -1)):
        arm = np.asarray(joints[f"{side}Arm"])
        # From the breastbone (0) to the joint of the arm (1), over the front only, and not up on the collar bone.
        out, before = sign * points[:, 0] / abs(arm[0]), (arm[1] - 0.015 - points[:, 1]) / 0.035
        least = 0.12 + 0.88 * eased((out - 0.62) / 0.42)
        much = eased(before) * eased((arm[2] + 0.035 - points[:, 2]) / 0.05) * (out > -0.2) * (out < 1.1)
        keep = np.minimum(keep, 1 - much * (1 - least))
    limbs = [number for number, bone in enumerate(bones) if any(word in bone for word in ("Shoulder", "Arm"))]
    freed = (new[:, limbs] * (1 - keep)[:, None]).sum(axis=1)
    new[:, limbs] *= keep[:, None]
    share = new[:, trunk] + 1e-6
    new[:, trunk] += freed[:, None] * share / share.sum(axis=1, keepdims=True)
    # Softly into what is beside it.
    near_ = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0)
    near_ = np.concatenate([near_, near_[:, ::-1]])
    count, soft = np.maximum(np.bincount(near_[:, 0], minlength=len(points)), 1)[:, None], np.zeros(len(points))
    soft[freed > 0.005] = 1
    for _ in range(4):
        soft = np.maximum(soft, 0.8 * np.bincount(near_[:, 0], soft[near_[:, 1]], len(points)) / count[:, 0])
    for _ in range(times):
        total = np.zeros(new.shape)
        np.add.at(total, near_[:, 0], new[near_[:, 1]])
        new += 0.5 * soft[:, None] * (total / count - new)
    new = (new / np.maximum(new.sum(axis=1, keepdims=True), 1e-9))[one]
    return np.where((np.abs(new - weights) > 1e-4).any(axis=1)[:, None], new, weights)


def settled(weights, bones):
    """The weights with fewer bones a point, each let go little by little over the skin. A hundredth of either shoulder down the middle of the back took two of the four places there: from one ring of points to the
    next the neck lost its last eighth and the lower spine all it had, a step in the nape of who turned the head and one across the back of who bent."""
    out, bones = np.array(weights, float), list(bones)
    told = lambda *words: np.array([bone.startswith(words) for bone in bones])
    share = lambda much, ends: eased((much - ends[0]) / (ends[1] - ends[0]))
    trunk, neck = told("Hips", "Spine", "Neck"), told("Neck", "Head")
    for side, _ in SIDES:
        limb, own = told(*(side + word for word in ("Shoulder", "Arm", "ForeArm", "Hand", "Elbow", "Wrist"))), out[:, trunk].sum(axis=1)
        much = out[:, limb].sum(axis=1)
        gone = np.where(own > 0.5, share(much, DUST), 0)
        out[:, trunk] *= 1 + (much * gone / np.maximum(own, 1e-9))[:, None]
        out[:, limb] *= 1 - gone[:, None]
    arms = 1 - out[:, trunk | neck].sum(axis=1)
    moves = [(low, "Spine2", share(arms, ONE_SPINE)) for low in ("Hips", "Spine", "Spine1") if low in bones]
    moves += [(side + "ShoulderHelper", side + "Shoulder", share(out[:, neck].sum(axis=1), NO_HELPER)) for side, _ in SIDES]
    for one, other, much in moves:
        going = much * out[:, bones.index(one)]
        out[:, bones.index(one)] -= going
        out[:, bones.index(other)] += going
    return out


def on_four(weights, most=4):
    """No more bones a point than a file holds: all give up as much as the first that has no place holds. So a bone is at nothing where it is left out, and the skin beside it, that has one bone less, goes the same way."""
    out = np.maximum(weights, 0)
    out = np.maximum(out - np.sort(out, axis=1)[:, -most - 1][:, None], 0)
    return out / out.sum(axis=1, keepdims=True)


def parted(weights, bones, side):
    """What each point has of the trunk, the collarbone, the helper and the arm of a side (n x 4), and on what its share of the trunk and its share of the arm hang themselves (n x bones each)."""
    number = {bone: at for at, bone in enumerate(bones)}
    collar, helper = number[side + "Shoulder"], number[side + "ShoulderHelper"]
    arm = [at for bone, at in number.items() if bone.startswith((side + "Arm", side + "ForeArm", side + "Hand", side + "ElbowHelper", side + "WristHelper"))]
    own, limb = np.array(weights, float), np.zeros(weights.shape)
    own[:, [collar, helper, *arm]] = 0
    limb[:, arm] = weights[:, arm]
    shares = np.stack([own.sum(axis=1), weights[:, collar], weights[:, helper], limb.sum(axis=1)], axis=1)
    own[:, number["Spine2"]] += 1e-9
    limb[:, number[side + "Arm"]] += 1e-9
    return shares, own / own.sum(axis=1, keepdims=True), limb / limb.sum(axis=1, keepdims=True)


def together(shares, own, limb, bones, side):
    """And back: the weights (n x bones)."""
    out = shares[:, :1] * own + shares[:, 3:] * limb
    out[:, bones.index(side + "Shoulder")] += shares[:, 1]
    out[:, bones.index(side + "ShoulderHelper")] += shares[:, 2]
    return out


def guessed(net, weights, bones, between, near, wide):
    """The first guess: how far each point turns with an arm, evened over the skin, and the middle of that turn on the helper all round the shoulder and not only close to its joint."""
    out = np.array(weights, float)
    for (side, _), more, reach in zip(SIDES, between.T, near.T):
        shares, own, limb = parted(out, bones, side)
        turn = net.evened(np.clip(shares[:, 3] + 0.5 * shares[:, 2] + BETWEEN * more, 0, 1)[:, None], EVENED * wide)[:, 0]
        collar = (shares[:, 1] + 1e-9) / (shares[:, 0] + shares[:, 1] + 1e-9)
        still = np.maximum(1 - 2 * turn, 0)
        new = np.stack([still * (1 - collar), still * collar, 1 - np.abs(1 - 2 * turn), np.maximum(2 * turn - 1, 0)], axis=1)
        out = np.where(reach[:, None] > 0, together(new, own, limb, bones, side), out)
    return out


def bent(points, weights, bones, joints, pose):
    """Where the skin goes in a pose of FAN (n x 3), both arms in it."""
    out = np.array(points, float)
    for side, sign in SIDES:
        moves = standing(joints, pose, sign)
        for (turn, step), share in zip(moves, parted(weights, bones, side)[0][:, 1:].T):
            out += share[:, None] * (points @ turn.T + step - points)
    return out


def filled(points, goal, joints, pose, wide):
    """How far the points of a `goal` (n x 3) have to go out again from the joint of the arm to be as far from it as they were at rest. Nothing said so before: the evened skin cut the corner that a bent shoulder
    makes, and with the arms ahead a fifth of what is round the joint was gone, the more the farther they went."""
    out = np.zeros_like(goal)
    for side, sign in SIDES:
        turn, step = standing(joints, pose, sign)[2]
        away = goal - (turn @ joints[side + "Arm"] + step)
        far, was = np.linalg.norm(away, axis=1), np.linalg.norm(points - joints[side + "Arm"], axis=1)
        lost = np.maximum(was / np.maximum(far, 0.3 * was) - 1, 0)
        over = eased(1 + (points[:, 1] - joints[side + "Arm"][1]) / (FILLED[2] * wide))
        out += (FILLED[0] * np.exp(-(was / (FILLED[1] * wide)) ** 4) * over * lost)[:, None] * away
    return out


def hung(points, triangles, joints, weights, bones, between):
    """The `weights` (n x bones) of the skin with new ones round the shoulders. `points` in metres, y up and the face to +z; `joints` by name; `between`: how much of each point hangs on the bone
    between collarbone and arm in MakeHuman's rig (n x 2, left and right)."""
    wide, bones = abs(joints["LeftArm"][0]), list(bones)
    near = np.stack([1 - eased((np.linalg.norm(points - joints[side + "Arm"], axis=1) / wide - REACH[0]) / (REACH[1] - REACH[0])) for side, _ in SIDES], axis=1)
    # Only what is near is looked at, with the ring of faces round it.
    faces = triangles[(near.max(axis=1) > 0)[triangles].any(axis=1)]
    here, faces = np.unique(faces, return_inverse=True)
    out, faces = np.array(weights, float), faces.reshape(-1, 3)
    out[here] = found(points[here], faces, joints, out[here], bones, np.asarray(between, float)[here], near[here], wide)
    return out


def found(points, triangles, joints, weights, bones, between, near, wide):
    """`hung` for the skin round the shoulders alone."""
    net = Net(points, triangles, near.max(axis=1))
    out = guessed(net, weights, bones, between, near, wide)
    turned = lambda rows: np.asarray(rows, float) @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    out = calm_chest(turned(points), triangles, out, bones, {side + "Arm": turned(joints[side + "Arm"]) for side, _ in SIDES})
    # What lies on the evened skin at rest: how far each point is from it, in the axes of the surface there.
    smooth = net.evened(points, MUSH * wide)
    laid = np.einsum("nba,nb->na", net.frames(smooth), points - smooth)
    parts = [parted(out, bones, side) for side, _ in SIDES]
    grams, aims = [np.zeros((len(points), 4, 4)) for _ in SIDES], [np.zeros((len(points), 4)) for _ in SIDES]
    over = [(points - joints[side + "Arm"]) * (sign, 1, 1) / wide for side, sign in SIDES]
    crest = sum(np.exp(-((at[:, 0] + 0.14) / 0.16) ** 2 - (at[:, 2] / 0.35) ** 2) * eased((at[:, 1] - 0.05) / 0.2) for at in over)
    for pose in FAN:
        now = net.evened(bent(points, out, bones, joints, pose), MUSH * wide)
        goal = now + np.einsum("nab,nb->na", net.frames(now), laid) - points
        goal[:, 1] += ROUND * wide * crest * np.interp(pose[0], (-78, -48, 0), (1, 0, -1))
        goal += filled(points, goal + points, joints, pose, wide)
        for at, (side, sign) in enumerate(SIDES):
            # (Near the breastbone the trunk's share of the one side holds a little of the other.)
            columns = [bent(points, parts[at][1], bones, joints, pose) - points, *(points @ turn.T + step - points for turn, step in standing(joints, pose, sign))]
            columns = np.stack(columns, axis=2)
            grams[at] += pose[3] * np.einsum("nxa,nxb->nab", columns, columns)
            aims[at] += pose[3] * np.einsum("nxa,nx->na", columns, goal)
    keep, new = KEEP ** 2 * sum(pose[3] for pose in FAN), out.copy()
    for at, (side, _) in enumerate(SIDES):
        shares, own, limb = parts[at]
        best = nearest(grams[at] + keep * np.eye(4), aims[at] + keep * shares)
        new += near[:, at:at + 1] * (together(best, own, limb, bones, side) - out)
    return on_four(settled(net.evened(settled(np.maximum(new, 0), bones), SOFTENED * wide), bones))
