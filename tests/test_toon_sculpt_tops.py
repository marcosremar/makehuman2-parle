"""Tees and shirts with folds in their mesh (`tools/toon_sculpt_tops.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_sculpt_tops.py` (numpy only; about a minute)."""
import copy
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_outfits  # noqa: E402
import toon_sculpt_tops as tops  # noqa: E402
import toon_tailor  # noqa: E402
import toon_tops  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402

LEGS = dict(kind="trousers", pattern="plain", colours=dict(cloth=(190, 170, 130)))
KINDS = [("tee", "female"), ("tee", "male"), ("shirt", "male")]


@functools.lru_cache(maxsize=None)
def worn(kind, sex, much=None, stout=0.0):
    """Somebody whole in one of these over trousers: (the person, the top as `cut_and_painted` gives it, its mesh)."""
    look = person(sex, whole=True, stout=stout)
    look.collar, look.name = toon_clothes.collar_of(look) if getattr(toon_clothes.GARMENTS["top"][kind], "sewn", False) else toon_clothes.neckline_of(look), "nobody"
    cut = {**({"long": 0.26} if kind == "shirt" else {}), **({} if much is None else {"modelled": much})}
    toon_outfits.OUTFITS["nobody"] = {"top": dict(kind=kind, pattern="plain", colours=dict(cloth=(60, 120, 200), button=(20, 20, 20)), cut=cut), "bottom": LEGS}
    try:
        made = toon_clothes.cut_and_painted(look, 256)
        top, look.below = made["top"], made["bottom"]
    finally:
        del toon_outfits.OUTFITS["nobody"]
    return look, top, toon_tailor.mesh_of(top.cloth, top.sheet, top.follow)


def corners(faces):
    return sum(len(face) - 2 for face in faces)


def test_without_the_word_nothing_changes():
    for kind, sex in KINDS:
        plain = worn(kind, sex)[1]
        assert not hasattr(plain.cloth, "modelled") and plain.cut.folds, (kind, sex, "it has the folds it always had")
        assert not tops.wears(plain.how) and tops.wears(worn(kind, sex, 1.0)[1].how)
        assert not hasattr(worn(kind, sex, 0.0)[1].cloth, "modelled"), "none of it is none"


def test_the_cloth_only_goes_out_and_by_no_more_than_told():
    """What covers the skin is the cloth as it was cut: the folds lie on that, and go in under it by a hair."""
    for kind, sex in KINDS:
        _, top, (points, _, _, _) = worn(kind, sex, 1.0)
        cloth = top.cloth
        told, flat = cloth.modelled, tops.finer_net(cloth, top.sheet, top.follow)
        out = tops.on_the_trunk(toon_tailor.standing(flat.at, flat.follow, told.look), told)
        assert out.min() >= -tops.INTO[0] and out.max() <= tops.OUT and out.max() > 0.007, (kind, sex, out.min(), out.max())
        assert np.isfinite(points).all()
        cover = SimpleNamespace(points=cloth.at, triangles=cloth.triangles("front", "back", "left", "right"))
        assert np.linalg.norm(toon_tailor.near(points, cover)[2] - points, axis=1).max() < 0.045, (kind, sex)


def test_nothing_moves_at_the_neck_and_at_the_seam_of_a_sleeve():
    """There other pieces are sewn on, that know nothing of the folds: a step was a slit."""
    for kind, sex in KINDS:
        told = worn(kind, sex, 1.0)[1].cloth.modelled
        assert np.abs(tops.on_the_trunk(told.held, told)).max() == 0
        for side, arm in told.arms.items():
            assert np.abs(tops.on_an_arm(arm.held, told, side)[0]).max() == 0


def test_the_mesh_is_whole_and_light_enough():
    for kind, sex in KINDS:
        _, _, (points, faces, uv, weights) = worn(kind, sex, 1.0)
        # (Above 4500 the packer of the game cuts it down itself, and chips the hem.)
        assert 4000 < corners(faces) <= tops.MANY <= 4500, (kind, sex, corners(faces))
        assert len(points) == len(uv) == len(weights) and np.isfinite(uv).all() and np.abs(weights.sum(axis=1) - 1).max() < 1e-4 and ((weights > 0).sum(axis=1) <= 4).all()
        # Where the garment is open its open edges are as long as with the plain net: longer, and there is a slit.
        def rims(points, faces):
            _, same = np.unique(np.round(points, 5), axis=0, return_inverse=True)
            pairs = np.sort(np.array([(a, b) for face in faces for a, b in zip(same.ravel()[face], np.roll(same.ravel()[face], -1))]), axis=1)
            pairs, times = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0, return_counts=True)
            ends = np.zeros((same.max() + 1, 3))
            ends[same.ravel()] = points
            return np.linalg.norm(ends[pairs[times == 1, 0]] - ends[pairs[times == 1, 1]], axis=1).sum()
        plain = worn(kind, sex)[2]
        assert rims(points, faces) < 1.10 * rims(plain[0], plain[1]) + 0.05, (kind, sex, rims(points, faces), rims(plain[0], plain[1]))


def test_the_hem_keeps_its_line():
    """With so few triangles it lies where it lay with all of them."""
    many = tops.MANY
    for kind, sex in KINDS:
        _, top, (points, _, _, _) = worn(kind, sex, 1.0)
        try:
            tops.MANY = 10 ** 6
            whole = toon_tailor.mesh_of(top.cloth, top.sheet, top.follow)
        finally:
            tops.MANY = many
        light = toon_tailor.mesh_of(top.cloth, top.sheet, top.follow)
        net = tops.finer_net(top.cloth, top.sheet, top.follow)
        # (Of the strip inside, that nobody sees, it may be off by a little more.)
        spots = {tuple(spot) for spot in np.round(net.uv["hem"].reshape(-1, 2), 6).tolist()}
        inside = np.array([tuple(spot) in spots for spot in np.round(whole[2], 6).tolist()])
        low = whole[0][:, 2] < top.cloth.modelled.low + 0.02
        cover = SimpleNamespace(points=light[0], triangles=np.array(light[1]))
        off = np.linalg.norm(toon_tailor.near(whole[0], cover)[2] - whole[0], axis=1)
        assert corners(whole[1]) > 2 * corners(light[1]) and (low & inside).any() and (low & ~inside).any()
        assert off[low & ~inside].max() < 0.0005 and off.max() < 0.006, (kind, sex, off[low & ~inside].max(), off.max())
        # What is turned up lies on the cloth by a millimetre: both keep all their points there, or the one comes through the other.
        care = tops.with_care(net)
        for name in ("front", "back"):
            roll = net.pieces[f"{name} hem roll"].grid
            under = net.pieces[name].grid
            under = under[(under >= 0) & (net.at[under, 2] < net.at[roll[roll >= 0], 2].max())]
            assert len(under) and np.isinf(care[under]).all() and np.isinf(care[roll[roll >= 0]]).all(), (kind, sex, name)


def test_no_waistband_comes_through_over_stout_hips():
    """Up the sides the cloth is evened out last of all: pressed on the hips by that it goes off every point of the trousers again, by what they come nearer as one moves. The waistband stood out of it in two specks."""
    for kind in ("tee", "shirt"):
        look, top, _ = worn(kind, "male", 1.0, stout=0.06)
        top, legs = copy.deepcopy(top), look.below
        edge = top.cloth.at[top.cut.front[0], 2].max()
        points = legs.cloth.at[legs.cloth.at[:, 2] > edge + 0.02]

        def over():
            faces = top.cloth.triangles("front", "back")
            triangle, _, place = toon_tailor.near(points, SimpleNamespace(points=top.cloth.at, triangles=faces))
            a, b, c = (top.cloth.at[faces[triangle][:, k]] for k in range(3))
            return ((points - place) * toon_tailor.unit(np.cross(b - a, c - a))).sum(axis=1)

        trunk = np.unique(np.concatenate([top.cut.front.ravel(), top.cut.back.ravel()]))
        trunk = trunk[(trunk >= 0)]
        trunk = trunk[(top.cloth.at[trunk, 2] > edge + 0.03) & (np.abs(top.cloth.at[trunk, 0]) > 0.08)]
        top.cloth.at[trunk, 0] -= 0.012 * np.sign(top.cloth.at[trunk, 0])
        assert len(points) > 50 and over().max() > 0, (kind, len(points), over().max())
        top.cut.straight = 1.0
        toon_tops.over_what_is_worn(top.cloth, top.cut, legs.cloth, look, top.follow, legs.follow)
        assert over().max() < -0.0045, (kind, over().max())


def test_a_square_is_cut_along_the_fold():
    out = np.array([0.0, 0.010, 0.0, 0.009])
    assert tops.split([[0, 1, 2, 3]], out) == [[0, 1, 2], [0, 2, 3]] and tops.split([[1, 2, 3, 0]], out) == [[1, 2, 0], [2, 3, 0]]
    assert tops.split([[0, 1, 2, 3], [0, 1, 2]], 0 * out) == [[0, 1, 2, 3], [0, 1, 2]], "what is flat stays as it is"


def test_everybody_has_their_own_and_no_side_is_like_the_other():
    lines = lambda folds, side: [line for line, *_ in folds if line[:, 0].mean() * side > 0]
    seen = []
    for seed in range(6):
        for belly, bust in ((False, False), (True, False), (False, True)):
            trunk, arms = tops.chosen(seed, 1.0, False, belly, bust)
            left, right = lines(trunk, 1), lines(trunk, -1)
            assert 6 <= len(left) <= 13 and 6 <= len(right) <= 13, (len(left), len(right))
            assert not any(len(a) == len(b) and np.abs(a * (-1, 1) - b).max() < 1.0 for a in left for b in right), "a fold with a mirror to it"
            seen.append(np.concatenate([line.ravel() for line, *_ in trunk]))
    again = np.concatenate([line.ravel() for line, *_ in tops.chosen(0, 1.0, False, False)[0]])
    assert np.array_equal(seen[0], again), "the same person always has the same"
    assert len({some.tobytes() for some in seen}) == len(seen)


def test_no_fold_ends_on_a_bust():
    """One that dies out on it is a point where none is."""
    for way in tops.OVER_A_BUST:
        for line, *_ in way:
            end = line[-1]
            assert end[1] < 1.5 or end[1] > 2.1, end


def test_none_is_drawn_beside_them():
    for kind, sex in KINDS:
        _, top, _ = worn(kind, sex, 1.0)
        assert top.cut.folds == [] and not top.cut.soft, (kind, sex)


if __name__ == "__main__":
    run_all(globals(), "toon_sculpt_tops")
