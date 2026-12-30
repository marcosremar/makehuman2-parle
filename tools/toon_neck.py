"""
    License information: data/licenses/makehuman_license.txt

    How the skin hangs on the bones at the root of the neck. Chest, neck, head, shoulder and upper arm all have a share there, and a file holds four bones for a point: from one point to the next
    the upper arm takes the place of the head. With the arms down, as in nearly every clip, that is a ridge round the neck, up to 6 mm high, that comes out over a collar.

    It is done at the start of the clothes step, when the body is in its shape, so that what is cut from the skin (`toon_clothes`) and lies on it (`toon_worn`) goes as it does. For the people
    who are dressed anew (`scene.who`); the others keep the skin of their file.

    Numpy alone, but for `apply`, which runs inside Blender.
"""
import numpy as np

# What hangs on the neck by this share goes with no upper arm.
ON_NECK = 0.40
# As long as the head has less than the first of these shares of what head and neck hold together, it holds nothing; from the second on it holds all it has.
OF_HEAD = (0.25, 0.60)


def eased(share):
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def rooted(weights, bones):
    """The `weights` (n x bones) of skin without the step at the root of the neck: the arm leaves its share to the shoulder the more a point hangs on the neck, and the head its own to the neck
    where that has the most of the two. A rule for each point by itself, so it asks nothing of where the skin comes from or how it is meshed."""
    out, neck, head = weights.copy(), bones.index("Neck"), bones.index("Head")
    both = out[:, neck] + out[:, head]
    gone = out[:, head] * (1 - eased((out[:, head] / np.maximum(both, 1e-9) - OF_HEAD[0]) / (OF_HEAD[1] - OF_HEAD[0])))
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
    now = rooted(had, bones)
    points, changed = np.nonzero(np.abs(now - had) > 1e-5)
    for point, bone in zip(points.tolist(), changed.tolist()):
        if now[point, bone] > 1e-5:
            body.vertex_groups[bone].add([point], float(now[point, bone]), "REPLACE")
        else:
            body.vertex_groups[bone].remove([point])
    scene.say(f"the root of the neck hung anew: {len(np.unique(points))} points")
