"""A mesh of cloth with fewer triangles (`tools/toon_lighter.py`): run with `python tests/test_toon_lighter.py` (numpy only; some seconds)."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_lighter  # noqa: E402
from toon_dressed import run_all  # noqa: E402


def cloth(fold=0.02):
    """Two pieces sewn together in the middle, a metre by a half, with one fold winding down the first: (points, faces, uv, weights)."""
    points, faces, uv = [], [], []
    for piece in (0, 1):
        x, y = np.meshgrid(np.linspace(0, 0.5, 26) + 0.5 * piece, np.linspace(0, 0.5, 26))
        number = np.arange(x.size).reshape(x.shape) + len(points) * x.size
        points.append(np.stack([x, y, fold * np.exp(-((x - 0.25 - 0.04 * np.sin(20 * y)) / 0.02) ** 2)], axis=-1).reshape(-1, 3))
        uv.append(np.stack([x + 0.2 * piece, y], axis=-1).reshape(-1, 2) / 1.3)
        faces += np.stack([number[:-1, :-1], number[:-1, 1:], number[1:, 1:], number[1:, :-1]], axis=-1).reshape(-1, 4).tolist()
    points = np.concatenate(points)
    share = points[:, :1]
    return points, faces, np.concatenate(uv), np.concatenate([share, 1 - share], axis=1)


def edges(points, triangles):
    _, same = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    some = same.ravel()[np.array(triangles)]
    pairs = np.sort(np.concatenate([some[:, [0, 1]], some[:, [1, 2]], some[:, [2, 0]]]), axis=1)
    return np.unique(pairs, axis=0, return_counts=True)[1]


def area(points, triangles):
    a, b, c = (points[np.array(triangles)[:, k]] for k in range(3))
    return np.cross(b - a, c - a)[:, 2].sum() / 2


def test_it_is_as_light_as_told_and_whole():
    came = cloth()
    points, triangles, uv, weights = toon_lighter.lighter(*came, 700, longest=0.2)
    assert 600 < len(triangles) <= 700 and len(points) == len(uv) == len(weights)
    assert abs(area(points, triangles) - 0.5) < 1e-9, "seen from above it covers what it covered, and nothing lies double"
    times = edges(points, triangles)
    assert times.max() == 2, "the seam is shut, and no edge has three sides"
    # What stays is what was there: its place, its spot on the map, its weights.
    every = {tuple(row) for row in np.round(np.concatenate([came[0], came[2], came[3]], axis=1), 9).tolist()}
    assert all(tuple(row) in every for row in np.round(np.concatenate([points, uv, weights], axis=1), 9).tolist())


def test_the_triangles_stay_where_the_fold_is():
    points, _, _, _ = toon_lighter.lighter(*cloth(), 700, longest=0.2)
    near, off = (np.abs(points[:, 0] - at) < 0.09 for at in (0.25, 0.75))
    assert near.sum() > 1.5 * off.sum(), (near.sum(), off.sum())
    assert points[:, 2].max() == cloth()[0][:, 2].max()


def test_what_is_not_to_go_stays():
    came = cloth()
    care = np.where(came[0][:, 1] < 0.03, np.inf, 1.0)
    points, triangles, _, _ = toon_lighter.lighter(*came, 900, care, longest=0.2)
    assert len(triangles) <= 900 and (points[:, 1] < 0.03).sum() == np.isinf(care).sum()


def test_no_edge_gets_longer_than_told_and_light_cloth_is_left_alone():
    points, triangles, _, _ = toon_lighter.lighter(*cloth(), 10, longest=0.05)
    ends = points[np.array(triangles)]
    assert np.linalg.norm(ends - np.roll(ends, 1, axis=1), axis=2).max() <= 0.05 + 1e-9
    came = cloth()
    points, triangles, _, _ = toon_lighter.lighter(*came, 10 ** 6)
    assert len(points) == len(came[0]) and len(triangles) == 2 * len(came[1])


if __name__ == "__main__":
    run_all(globals(), "toon_lighter")
