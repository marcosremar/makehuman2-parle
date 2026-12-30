"""
    License information: data/licenses/makehuman_license.txt

    Pieces bound to the skin. A quick piece (`core/toon/parts`) comes as bare points: which bones take them along, and where they go when the face under them moves,
    is read off the skin next to them.

        bones, weights = bound(points, figure)             # as the skin next to it: a shirt
        bones, weights = with_joint(points, figure, "Head")  # stiff on one joint: a hat, short hair
        held = Held(points, figure)                        # on the skin itself, with what is between: a beard, freckles, an earring
        held.at(points of the skin now)
"""
import numpy as np
from scipy.spatial import cKDTree

NEAR = 6


def skin_of(figure):
    """The skin as its file has it: points, bones and weights."""
    piece = figure.own["skin"][0]
    return np.asarray(piece.points, float), np.asarray(piece.bones), np.asarray(piece.weights, float)


def bound(points, figure):
    """Bones (n x 4) and their shares (n x 4) for points anywhere near the skin: those of the six points of skin next to each, the nearer the more."""
    points = np.asarray(points, float)
    if not len(points):
        return np.zeros((0, 4), np.uint8), np.zeros((0, 4), np.float32)
    if not figure.own["skin"]:
        return with_number(len(points), 0)
    skin, bones, weights = skin_of(figure)
    far, near = cKDTree(skin).query(points, k=min(NEAR, len(skin)))
    far, near = far.reshape(len(points), -1), near.reshape(len(points), -1)
    share = 1 / (far + 0.1 * far.mean(axis=1, keepdims=True) + 1e-6) ** 2
    total = np.zeros((len(points), int(bones.max()) + 1), np.float32)
    for column in range(near.shape[1]):
        for corner in range(4):
            np.add.at(total, (np.arange(len(points)), bones[near[:, column], corner]), share[:, column] * weights[near[:, column], corner])
    return strongest(total)


def strongest(total):
    """The four bones that count most, of a table with one column a bone."""
    width = min(4, total.shape[1])
    found = np.argpartition(-total, width - 1, axis=1)[:, :width]
    shares = np.take_along_axis(total, found, axis=1)
    bones, weights = np.zeros((len(total), 4), np.uint8), np.zeros((len(total), 4), np.float32)
    bones[:, :width], weights[:, :width] = found, shares / np.maximum(shares.sum(axis=1, keepdims=True), 1e-12)
    return bones, weights


def with_number(count, joint):
    bones, weights = np.zeros((count, 4), np.uint8), np.zeros((count, 4), np.float32)
    bones[:, 0], weights[:, 0] = joint, 1
    return bones, weights


def with_joint(points, figure, name):
    """Stiff on the joint of that name."""
    return with_number(len(points), figure.bones.names.index(name))


class Held:
    """Points held by the skin: each by the nearest triangle, with where it stands over it, so it goes where the skin goes, in an expression too."""

    def __init__(self, points, figure):
        piece = figure.own["skin"][0]
        skin, triangles = np.asarray(piece.points, float), np.asarray(piece.triangles)
        points = np.asarray(points, float)
        # The nearest triangle is looked for among those round the nearest few middles.
        near = cKDTree(skin[triangles].mean(axis=1)).query(points, k=min(12, len(triangles)))[1].reshape(len(points), -1)
        best, self.triangles, self.shares = np.full(len(points), np.inf), np.zeros((len(points), 3), int), np.zeros((len(points), 3))
        for column in range(near.shape[1]):
            corners = triangles[near[:, column]]
            shares = in_triangle(points, *(skin[corners[:, corner]] for corner in range(3)))
            far = np.linalg.norm(np.einsum("nc,nca->na", shares, skin[corners]) - points, axis=1)
            closer = far < best
            best[closer], self.triangles[closer], self.shares[closer] = far[closer], corners[closer], shares[closer]
        self.over = np.einsum("nab,nb->na", np.linalg.inv(self.frames(skin)), points - self.under(skin))

    def under(self, skin):
        return np.einsum("nc,nca->na", self.shares, skin[self.triangles])

    def frames(self, skin):
        a, b, c = (skin[self.triangles[:, corner]] for corner in range(3))
        along, up = b - a, np.cross(b - a, c - a)
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
        up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
        flat = (np.abs(up).sum(axis=1) < 0.5) | (np.abs(along).sum(axis=1) < 0.5)
        along[flat], up[flat] = (1, 0, 0), (0, 0, 1)
        return np.stack([along, np.cross(up, along), up], axis=2)

    def at(self, skin):
        """Where the points are when the skin is there (its points, n x 3, as many as in the file)."""
        skin = np.asarray(skin, float)
        return self.under(skin) + np.einsum("nab,nb->na", self.frames(skin), self.over)


def in_triangle(points, a, b, c):
    """The shares of the three corners at the place of each triangle that is nearest to its point (n x 3)."""
    ab, ac, ap = b - a, c - a, points - a
    d1, d2 = (ab * ap).sum(axis=1), (ac * ap).sum(axis=1)
    aa, bb, cross = (ab * ab).sum(axis=1), (ac * ac).sum(axis=1), (ab * ac).sum(axis=1)
    whole = np.maximum(aa * bb - cross * cross, 1e-18)
    v, w = (bb * d1 - cross * d2) / whole, (aa * d2 - cross * d1) / whole
    inside = np.stack([1 - v - w, v, w], axis=1)
    # Outside of it the nearest place lies on one of its three sides.
    out, best = inside.copy(), np.where((inside >= 0).all(axis=1), -1.0, np.inf)
    for first, second, start, way in ((0, 1, a, ab), (0, 2, a, ac), (1, 2, b, c - b)):
        along = np.clip(((points - start) * way).sum(axis=1) / np.maximum((way * way).sum(axis=1), 1e-18), 0, 1)
        far = ((start + along[:, None] * way - points) ** 2).sum(axis=1)
        closer = far < best
        shares = np.zeros((len(points), 3))
        shares[:, first], shares[:, second] = 1 - along, along
        out[closer], best[closer] = shares[closer], far[closer]
    return out
