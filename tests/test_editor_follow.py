"""Pieces bound to the skin (`core/toon/follow.py`): run with `python tests/test_editor_follow.py`."""
import numpy as np

import editor_small
from editor_small import GLB

from core.toon import follow
from core.toon.figure import Figure

FIGURE = Figure.read(GLB, images=False)
SKIN = FIGURE.piece("skin")


def test_as_the_skin_next_to_it():
    points = SKIN.points[::7] + 0.004 * SKIN.normals[::7]
    bones, weights = follow.bound(points, FIGURE)
    assert np.abs(weights.sum(axis=1) - 1).max() < 1e-6
    pose = FIGURE.pose("Walk", 0.125)
    move = lambda points, bones, weights: sum(weights[:, k, None] * (np.einsum("vab,vb->va", pose[bones[:, k]][:, :3, :3], points) + pose[bones[:, k]][:, :3, 3]) for k in range(4))
    far = np.linalg.norm(move(points, bones, weights) - move(SKIN.points[::7], SKIN.bones[::7], SKIN.weights[::7]), axis=1)
    assert np.percentile(far, 95) < 0.012, np.percentile(far, 95)
    assert follow.bound(np.zeros((0, 3)), FIGURE)[0].shape == (0, 4)


def test_stiff_on_one_joint():
    bones, weights = follow.with_joint(np.zeros((5, 3)), FIGURE, "Head")
    assert (bones[:, 0] == FIGURE.bones.names.index("Head")).all() and (weights == [1, 0, 0, 0]).all()


def test_the_four_that_count_most():
    bones, weights = follow.strongest(np.array([[0.1, 0.4, 0.0, 0.3, 0.2, 0.05], [0, 0, 1.0, 0, 0, 0]]))
    assert set(bones[0]) == {0, 1, 3, 4} and abs(weights[0].sum() - 1) < 1e-6 and dict(zip(bones[1], weights[1]))[2] == 1


def test_held_by_the_skin():
    points = SKIN.points[::11] + 0.01 * SKIN.normals[::11]
    held = follow.Held(points, FIGURE)
    assert np.abs(held.at(SKIN.points) - points).max() < 1e-6, "where it was, as long as nothing moves"
    angle = np.radians(40)
    turn = np.array([(np.cos(angle), -np.sin(angle), 0), (np.sin(angle), np.cos(angle), 0), (0, 0, 1)])
    assert np.abs(held.at(SKIN.points @ turn.T + [0.1, 0, 0.2]) - (points @ turn.T + [0.1, 0, 0.2])).max() < 1e-6, "turned and set elsewhere with it"


def test_the_nearest_place_of_a_triangle():
    a, b, c = (np.array([corner], float) for corner in ((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    for point, said in (((0.2, 0.3, 5), (0.5, 0.2, 0.3)), ((-1, -1, 0), (1, 0, 0)), ((0.5, -2, 0), (0.5, 0.5, 0)), ((2, 2, 1), (0, 0.5, 0.5))):
        assert np.abs(follow.in_triangle(np.array([point], float), a, b, c) - said).max() < 1e-9, point


if __name__ == "__main__":
    editor_small.run(globals())
