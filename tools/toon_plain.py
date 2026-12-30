"""
    License information: data/licenses/makehuman_license.txt

    The plain clothes: a close top with straps and short tights in one dull colour, to judge a figure by. Cut from the skin itself, a little off it and evened out, so they show every line of the body and nobody
    stands undressed in a picture. A step of the pilot in the place of `clothes` (`--steps ...,plain,...`), for pictures only.
"""
import numpy as np

COLOUR, OFF = (74, 86, 108), 0.004


def inside(points, joints):
    """How far (metres) each place is within the plain clothes, less than nothing outside: from the middle of the thigh to over the bust, with straps."""
    x, z = np.abs(points[:, 0]), points[:, 2]
    hip, knee, chest, neck, arm = (joints[name] for name in ("LeftUpLeg", "LeftLeg", "Spine2", "Neck", "LeftArm"))
    low = z - (hip[2] + 0.42 * (knee[2] - hip[2]))
    armhole = arm[2] - 0.045
    middle = 0.62 * arm[0]
    strap = 0.022 - np.abs(x - middle)
    top = np.maximum(armhole - 0.02 - z, np.where(z > armhole - 0.05, strap, -1))
    return np.minimum(low, top)


def clipped(triangles, far):
    """Only what lies where `far` is over nothing: the corners as shares of the points, [(point, other point, share of the other)], and the triangles of them. What the edge goes through is cut."""
    corners, number, out = [], {}, []

    def corner(one, other=None):
        key = (one, one) if other is None else (min(one, other), max(one, other))
        if key not in number:
            number[key] = len(corners)
            corners.append((key[0], key[1], 0.0 if other is None else far[key[0]] / (far[key[0]] - far[key[1]])))
        return number[key]

    for triangle in triangles[(far[triangles] > 0).any(axis=1)].tolist():
        ring = []
        for one, other in zip(triangle, triangle[1:] + triangle[:1]):
            if far[one] > 0:
                ring.append(corner(one))
            if (far[one] > 0) != (far[other] > 0):
                ring.append(corner(one, other))
        out += [(ring[0], ring[at], ring[at + 1]) for at in range(1, len(ring) - 1)]
    return corners, np.array(out)


def apply(scene):
    body = scene.body
    points, joints = scene.points(body), scene.joints()
    arms, head = sum(scene.share(body, side + "Arm") for side in ("Left", "Right")), scene.share(body, "Neck")
    far = np.minimum(inside(points, joints), 0.10 * (0.5 - np.maximum(arms, 1.5 * head)))
    triangles = scene.triangles(body)[0]
    evened = scene.smoothed(body, points, (far > -0.05).astype(float), 12)
    out = evened + OFF * scene.normals(body)
    # One point for each place: the file splits them at the seams of the map, and this needs no map.
    place = scene.places(body)
    first = np.unique(place, return_index=True)[1]
    corners, faces = clipped(first[place][triangles], far)
    one, other, share = (np.array(some) for some in zip(*corners))
    names = [group.name for group in body.vertex_groups]
    weights = np.zeros((len(points), len(names)))
    for vertex in body.data.vertices:
        for group in vertex.groups:
            weights[vertex.index, group.group] = group.weight
    between = lambda some: some[one] * (1 - share)[:, None] + some[other] * share[:, None]
    hang, linear = between(weights), tuple((part / 255) ** 2.2 for part in COLOUR)
    scene.add_mesh("Outfit_Plain", between(out), faces, material=scene.material("Roupa_plain", linear, roughness=0.9),
                   weights={name: hang[:, at] for at, name in enumerate(names) if hang[:, at].any()})
    # What is covered goes in a little: no skin comes through.
    scene.move(body, -0.003 * scene.normals(body) * np.clip(far / 0.01, 0, 1)[:, None])
    scene.say("plain clothes on")
