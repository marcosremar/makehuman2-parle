"""
    License information: data/licenses/makehuman_license.txt

    How the skin hangs on the bones at the root of the neck. Chest, neck, head, shoulder and upper arm all have a share there, and a file holds four bones for a point: from one point to the next
    the upper arm takes the place of the head. With the arms down, as in nearly every clip, that is a ridge round the neck, up to 6 mm high, that comes out over a collar.

    It is done at the start of the clothes step, when the body is in its shape, so that what is cut from the skin (`toon_clothes`) and lies on it (`toon_worn`) goes as it does. For the people
    who are dressed anew (`scene.who`); the others keep the skin of their file.

    Numpy alone, but for `apply`, which runs inside Blender.
"""
import numpy as np

import toon_shoulders  # (its folder is on the path of whoever has this file from there)

# What hangs on the neck by this share goes with no upper arm.
ON_NECK = 0.40
# Where the skin has lost the head from one point to the next (this much at one end of an edge, nothing at the other), and up to so far from there (metres: all of it, none of it): there, as
# long as the head has less than the first of these shares of what head and neck hold together, it holds nothing; from the second on it holds all it has.
LOST, NEAR = 0.12, (0.03, 0.06)
# `ending`: on our own people no point has more of the head than this beside one that has none.
ENDS = 0.10
OF_HEAD = (0.25, 0.60)
# `by_degrees`, in lengths of the neck (its joint to that of the head): how far things are evened out; from where to where over the joint of the neck; how far to either side; and from where ahead of that joint
# (nothing) to where behind it (all of it).
SOFT, NAPE, ASIDE, BEHIND = 0.35, (-1.2, 2.2), 1.5, (0.1, -0.35)


def eased(share):
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def by_degrees(points, triangles, weights, bones, joints):
    """The `weights` (n x bones) of our own people with neck, head and chest going over into each other softly over the whole of the nape; throat and jaw stay as they are (evened out too, the
    skin beside the throat lay in folds as soon as a head moved). MakeHuman's shares are those of a longer neck: on a short one, and more so with a large head on it, the nape was bent at two places and
    straight between them. `joints` by name; y up, the face to +z."""
    neck, head = np.asarray(joints["Neck"]), np.asarray(joints["Head"])
    long = head[1] - neck[1]
    level = (points[:, 1] - neck[1]) / long
    much = eased((BEHIND[0] - (points[:, 2] - neck[2]) / long) / (BEHIND[0] - BEHIND[1]))
    much *= eased((level - NAPE[0]) / 0.5) * eased((NAPE[1] - level) / 0.6) * eased((ASIDE - np.abs(points[:, 0]) / long) / 0.5)
    here = much > 0
    faces = triangles[here[triangles].any(axis=1)]
    some, faces = np.unique(faces, return_inverse=True)
    out = np.array(weights, float)
    out[some] = toon_shoulders.Net(points[some], faces.reshape(-1, 3), much[some]).evened(out[some], SOFT * long)
    out[here] += much[here, None] * (toon_shoulders.settled(out[here], bones) - out[here])
    out[here] = toon_shoulders.on_four(out[here])
    return out


def ending(triangles, weights, bones):
    """The `weights` with the head's share going out softly: a point beside one that has nothing of the head keeps ENDS of it at the most, the rest is the neck's. Beside the thick necks of two heavy men an eighth of it
    ended from one point to the next, and `torn` took that for the step in the skin of the older files."""
    head, neck = bones.index("Head"), bones.index("Neck")
    sides = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    sides = np.concatenate([sides, sides[:, ::-1]])
    beside = sides[weights[sides[:, 1], head] < 1e-5, 0]
    beside = np.unique(beside[weights[beside, neck] > 0])
    out = np.array(weights, float)
    going = np.maximum(out[beside, head] - ENDS, 0)
    out[beside, head] -= going
    out[beside, neck] += going
    return out


def torn(points, triangles, head):
    """How near each point (0..1) is to a place where the skin has lost the `head` (its share in each point) from one point to the next. The skin of our own people (`toon_shoulders.on_four`) has none: its head goes over
    to the neck by degrees, and where it was taken away all the same the whole bend of a nape came onto three centimetres, and a square ledge stood out behind every skull that was laid back."""
    sides = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    share = np.sort(head[sides], axis=1)
    lost = points[np.unique(sides[(share[:, 0] < 1e-5) & (share[:, 1] > LOST)])]
    if not len(lost):
        return np.zeros(len(points))
    far = np.full(len(points), np.inf)
    some = np.flatnonzero(head > 0)
    for few in np.array_split(some, len(some) // 500 + 1):
        far[few] = np.sqrt(((points[few, None] - lost[None]) ** 2).sum(axis=2).min(axis=1))
    return 1 - eased((far - NEAR[0]) / (NEAR[1] - NEAR[0]))


def rooted(weights, bones, near=1.0):
    """The `weights` (n x bones) of skin without the step at the root of the neck: the arm leaves its share to the shoulder the more a point hangs on the neck, and the head its own to the neck
    where that has the most of the two, as far as there is a step to take away (`near`: `torn`). A rule for each point by itself, so it asks nothing of where the skin comes from or how it is meshed."""
    out, neck, head = weights.copy(), bones.index("Neck"), bones.index("Head")
    both = out[:, neck] + out[:, head]
    gone = near * out[:, head] * (1 - eased((out[:, head] / np.maximum(both, 1e-9) - OF_HEAD[0]) / (OF_HEAD[1] - OF_HEAD[0])))
    out[:, head], out[:, neck] = out[:, head] - gone, out[:, neck] + gone
    for side in ("Left", "Right"):
        arm, shoulder = bones.index(side + "Arm"), bones.index(side + "Shoulder")
        gone = out[:, arm] * eased(out[:, neck] / ON_NECK)
        out[:, arm], out[:, shoulder] = out[:, arm] - gone, out[:, shoulder] + gone
    # Where the shoulder is new to a point that had four bones, the least of the five goes: else the file would drop it, and not tell.
    full = (out > 0).sum(axis=1) > 4
    out[full] = np.where(out[full] < np.sort(out[full], axis=1)[:, -4:-3], 0, out[full])
    out[full] *= weights[full].sum(axis=1, keepdims=True) / out[full].sum(axis=1, keepdims=True)
    return out


def apply(scene):
    """Hangs the skin of the body of `scene` anew at the root of the neck."""
    if getattr(scene, "who", None) is None:
        return
    body = scene.body
    bones = [group.name for group in body.vertex_groups]
    had = np.zeros((len(body.data.vertices), len(bones)))
    for vertex in body.data.vertices:
        for group in vertex.groups:
            had[vertex.index, group.group] = group.weight
    now = rooted(had, bones, torn(scene.points(body), scene.triangles(body)[0], had[:, bones.index("Head")]))
    points, changed = np.nonzero(np.abs(now - had) > 1e-5)
    for point, bone in zip(points.tolist(), changed.tolist()):
        if now[point, bone] > 1e-5:
            body.vertex_groups[bone].add([point], float(now[point, bone]), "REPLACE")
        else:
            body.vertex_groups[bone].remove([point])
    scene.say(f"the root of the neck hung anew: {len(np.unique(points))} points")
