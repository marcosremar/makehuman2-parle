"""A garment with more faces than it was cut with (`tools/toon_finer.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_finer.py` (numpy only; about a minute)."""
import functools
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_finer  # noqa: E402
import toon_tailor  # noqa: E402
from test_toon_drape import COATED, worn  # noqa: E402
from toon_dressed import run_all  # noqa: E402


@functools.lru_cache(maxsize=None)
def meshes(word):
    """The mesh of a garment as it was cut, and parted."""
    hung = worn(True)[1]
    cloth, sheet = hung[word].cloth, toon_clothes.laid_out(hung[word], toon_clothes.inks(COATED[word]), 256)
    how, out = cloth.finer, []
    for parted in (False, True):
        if parted:
            cloth.finer = how
        else:
            del cloth.finer
        points, faces, uv, weights = toon_tailor.mesh_of(cloth, sheet, hung[word].follow)
        out.append((np.asarray(points), toon_tailor.in_triangles(faces), np.asarray(uv), np.asarray(weights)))
    return out


def rims(points, triangles):
    """All open edges (n x 2 x 3), places that lie together taken for one."""
    _, same = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    corners = same.ravel()[triangles]
    edges, first, times = np.unique(np.sort(np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]]), axis=1), axis=0, return_index=True, return_counts=True)
    return points[np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])[first[times == 1]]]


def far_from(places, edges, but_own=False):
    """How far each place lies from the nearest of some edges, its own (that of the same number) left out if asked."""
    way = edges[:, 1] - edges[:, 0]
    share = np.clip(((places[:, None] - edges[None, :, 0]) * way).sum(axis=2) / np.maximum((way ** 2).sum(axis=1), 1e-12), 0, 1)
    far = np.linalg.norm(places[:, None] - edges[None, :, 0] - share[:, :, None] * way, axis=2)
    if but_own:
        np.fill_diagonal(far, np.inf)
    return far.min(axis=1)


def test_it_has_more_faces_but_not_three_times_as_many():
    for word in COATED:
        before, after = (len(mesh[1]) for mesh in meshes(word))
        assert 1.3 * before < after < 3 * before, (word, before, after)


def test_all_of_it_is_there():
    for word in COATED:
        points, triangles, uv, weights = meshes(word)[1]
        assert np.isfinite(points).all() and np.isfinite(uv).all() and np.isfinite(weights).all(), word
        assert triangles.max() < len(points), word


def test_no_seam_opens():
    # A new open edge is no slit where another one lies right on it: there one side has a place more, on the straight thread of the other.
    for word in COATED:
        before, after = (rims(mesh[0], mesh[1]) for mesh in meshes(word))
        middle = after.mean(axis=1)
        new = far_from(middle, before) > 0.004
        gaps = far_from(middle, after, but_own=True)[new]
        assert not len(gaps) or gaps.max() < 0.0005, (word, np.sort(gaps)[-20:])


def test_no_seam_opens_when_the_bones_move():
    # Each bone goes its own way: no more open edges may come of it than of the garment as it was cut (whose buttons, that only lie on it, do go apart from it).
    for word in COATED:
        ways = np.random.default_rng(3).normal(0, 0.02, (meshes(word)[0][3].shape[1], 3))
        before, after = (len(rims(points + weights @ ways, triangles)) - len(rims(points, triangles)) for points, triangles, _, weights in meshes(word))
        assert after <= before, (word, before, after)


def test_a_line_that_is_round_gets_rounder_and_a_corner_stays():
    turn = np.linspace(0, 2 * np.pi, 13)
    ring = np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
    ring[-1] = ring[0]
    grid = np.r_[np.arange(12), 0][:, None]
    middle = np.linalg.norm(toon_finer.between(ring, grid, 0), axis=-1)
    assert (np.abs(1 - middle) < 0.3 * (1 - np.cos(np.pi / 12))).all(), middle
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    assert np.allclose(toon_finer.between(square, np.arange(4)[:, None], 0)[1, 0], (1, 0.5, 0))


if __name__ == "__main__":
    run_all(globals(), "toon_finer")
