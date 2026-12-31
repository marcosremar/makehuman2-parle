"""
    License information: data/licenses/makehuman_license.txt

    How the skin follows the bones at the elbow, and at the root of the thumb, of who comes from `toon_start`.

    MakeHuman's shares go over from the upper arm to the forearm on the side of the upper arm alone: a finger's breadth past the joint all is the forearm's. With the arm bent far the last ring of points of the one stood hard on
    the first of the other, a round line in the outside of the elbow and a pit in the crook of it, and a forearm that was turned about itself wrung the skin in that one ring.

    The shares of upper arm, helper (it turns half as far as the forearm) and forearm are found as `toon_shoulders` finds those of the shoulder: a first guess even on both sides of the joint, the arm posed in FAN, the bent skin evened
    out with what lay on it at rest laid on again and what it lost put back, and the shares that come nearest to that in all poses at once. Lengths go by how thick the arm is at the elbow; no person is named.

    At the root of the thumb MakeHuman goes over from the hand to the thumb within one or two points, on the back of the web: a thumb that stands off by 50 degrees tore a dark slit there. Its shares are evened out over the skin (`webbed`).
    Numpy alone.
"""
import numpy as np

import toon_shoulders as shoulders

# The elbow in the poses the shares are found for: (degrees it is bent, degrees the forearm is turned about itself, on the left; how much the pose counts). As the clips have it: an arm that hangs is bent by 20 and turned by -30.
FAN = ((5, 0, 1), (20, -30, 3), (45, -60, 1), (60, 30, 1), (70, -20, 2), (90, -45, 2), (90, 25, 1), (105, -80, 1), (120, -20, 2), (135, -60, 2), (145, -15, 1))
SPREAD = 1.5            # thicknesses of the arm (from its middle to the skin) to either side of the joint in which the first guess goes over from the one bone to the other
REACH = (2.2, 3.4)      # so far from the joint, in the same measure, new shares are looked for, and from there on none
MUSH, SOFTENED = 0.40, 0.20     # how far the bent skin and the shares found are evened out over the skin
FILLED = 1.2            # how much of what the evened skin lost of its distance to the joint is put back
# The root of the thumb, in lengths of the bone behind its first knuckle: so far round that knuckle the shares are evened out, from where on not at all, and how far over the skin.
WEB = 1.0, 1.6, 0.40
KEEP = 1e-3             # metres that a pose may be worse for each whole share a point keeps of the first guess


def unit(way):
    return way / np.linalg.norm(way)


def lying(joints, side):
    """The elbow at rest: its joint, the ways of the upper arm and of the forearm, the axis it bends about, and how far it is bent (degrees)."""
    root, elbow, hand = (joints[side + word] for word in ("Arm", "ForeArm", "Hand"))
    upper, lower = unit(elbow - root), unit(hand - elbow)
    across = np.cross(upper, lower)
    return elbow, upper, lower, unit(across), np.degrees(np.arctan2(np.linalg.norm(across), upper @ lower))


def bending(joints, side, bent, turned):
    """The turns (3 x 3) of the helper and of the forearm about the joint, with the elbow so far bent and the forearm so far turned."""
    _, _, lower, hinge, rest = lying(joints, side)
    whole = shoulders.about(hinge, bent - rest) @ shoulders.about(lower, turned if side == "Left" else -turned)
    return shoulders.half_of(whole), whole


def thick(points, joints, side):
    """From the middle of the arm to its skin, beside the elbow (metres)."""
    elbow, upper, lower, _, _ = lying(joints, side)
    long, away = np.linalg.norm(joints[side + "Arm"] - elbow), points - elbow
    found = []
    for way in (-upper, lower):
        far = away @ way
        beside = np.linalg.norm(away - far[:, None] * way, axis=1)
        found.append(np.median(beside[(far > 0.10 * long) & (far < 0.35 * long) & (beside < 0.5 * long)]))
    return float(np.mean(found))


def hung(points, triangles, joints, weights, bones):
    """The `weights` (n x bones) of the skin with new ones round the elbows. `points` in metres, y up and the face to +z; `joints` by name."""
    out, bones = np.array(weights, float), list(bones)
    for side, _ in shoulders.SIDES:
        wide = thick(points, joints, side)
        own = [at for at, bone in enumerate(bones) if bone.startswith((side + "Arm", side + "ForeArm", side + "Hand", side + "ElbowHelper", side + "WristHelper", side + "ShoulderHelper"))]
        near = 1 - shoulders.eased((np.linalg.norm(points - joints[side + "ForeArm"], axis=1) / wide - REACH[0]) / (REACH[1] - REACH[0]))
        # (An arm that is short lies near the ribs: only what is mostly the arm's.)
        near *= shoulders.eased((out[:, own].sum(axis=1) - 0.5) / 0.4)
        faces = triangles[(near > 0)[triangles].any(axis=1)]
        here, faces = np.unique(faces, return_inverse=True)
        out[here] = found(points[here], faces.reshape(-1, 3), joints, out[here], bones, near[here], wide, side)
    return out


def webbed(points, triangles, joints, weights):
    """The `weights` (n x bones) of the skin evened out round the roots of the thumbs, where the hand goes over into them."""
    out = np.array(weights, float)
    for side, _ in shoulders.SIDES:
        root = joints[side + "HandThumb2"]
        long = np.linalg.norm(joints[side + "HandThumb3"] - root)
        near = 1 - shoulders.eased((np.linalg.norm(points - root, axis=1) / long - WEB[0]) / (WEB[1] - WEB[0]))
        faces = triangles[(near > 0)[triangles].any(axis=1)]
        here, faces = np.unique(faces, return_inverse=True)
        new = shoulders.Net(points[here], faces.reshape(-1, 3), near[here]).evened(out[here], WEB[2] * long)
        out[here] = np.where(near[here, None] > 0, shoulders.on_four(new), out[here])
    return out


def found(points, triangles, joints, weights, bones, near, wide, side):
    """`hung` for the skin round one elbow alone."""
    elbow, upper, lower, _, _ = lying(joints, side)
    net, middle = shoulders.Net(points, triangles, near), bones.index(side + "ElbowHelper")
    below = [at for at, bone in enumerate(bones) if bone.startswith((side + "ForeArm", side + "Hand", side + "WristHelper"))]
    above = [at for at in range(len(bones)) if at != middle and at not in below]

    def alone(some, bone):
        """What the skin hangs on with only those bones, each point whole."""
        out = np.zeros(weights.shape)
        out[:, some] = weights[:, some]
        out[:, bones.index(side + bone)] += 1e-3
        return net.evened(out / out.sum(axis=1, keepdims=True), MUSH * wide)

    parts = alone(above, "Arm"), np.eye(len(bones))[np.full(len(points), middle)], alone(below, "ForeArm")
    away = points - elbow
    turn = shoulders.eased((away @ unit(upper + lower) / (SPREAD * wide) + 1) / 2)
    guess = np.stack([np.maximum(1 - 2 * turn, 0), 1 - np.abs(1 - 2 * turn), np.maximum(2 * turn - 1, 0)], axis=1)
    smooth = net.evened(points, MUSH * wide)
    laid = np.einsum("nba,nb->na", net.frames(smooth), points - smooth)
    gram, aim, was = KEEP ** 2 * sum(pose[2] for pose in FAN) * np.eye(3), KEEP ** 2 * sum(pose[2] for pose in FAN) * guess, np.linalg.norm(away, axis=1)
    gram = np.broadcast_to(gram, (len(points), 3, 3)).copy()
    for bent, turned, much in FAN:
        columns = np.stack([away @ turn_.T - away for turn_ in (np.eye(3), *bending(joints, side, bent, turned))], axis=2)
        now = net.evened(points + np.einsum("nxk,nk->nx", columns, guess), MUSH * wide)
        goal = now + np.einsum("nab,nb->na", net.frames(now), laid) - elbow
        far = np.linalg.norm(goal, axis=1)
        goal += (FILLED * np.exp(-(was / (2 * wide)) ** 4) * np.maximum(was / np.maximum(far, 0.3 * was) - 1, 0))[:, None] * goal
        gram += much * np.einsum("nxa,nxb->nab", columns, columns)
        aim += much * np.einsum("nxa,nx->na", columns, goal - away)
    best = shoulders.nearest(gram, aim)
    new = sum(best[:, at:at + 1] * part for at, part in enumerate(parts))
    new = net.evened(weights + near[:, None] * (new - weights), SOFTENED * wide)
    return np.where(near[:, None] > 0, shoulders.on_four(new), weights)
