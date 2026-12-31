"""Skirts and what they are of a dress (`tools/toon_skirts.py`) as they hang on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_skirts.py` (numpy only; about a minute)."""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_legs  # noqa: E402
import toon_outfits  # noqa: E402
import toon_skirts  # noqa: E402
import toon_tailor  # noqa: E402
import toon_words  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402


@functools.lru_cache(maxsize=None)
def worn(belted=False):
    """A woman whole in a dress, as the clothes step hangs it: (the person, {"top", "bottom"}). `belted`: the one for a party."""
    look = person("female", whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    cut = dict(belted=True, band=(0.034, 0.0066, 0.0), wider=0.0) if belted else {}
    toon_outfits.OUTFITS["nobody"] = toon_words.home_dress({"top": dict(kind="dress", pattern="plain", colours=dict(cloth=(200, 40, 90)), cut=cut)})
    return look, toon_clothes.hung_on(look)


def stood(look, part):
    return toon_tailor.standing(part.cloth.at, part.follow, look, toon_legs.INWARD)


def test_a_skirt_hangs_as_it_was_drawn():
    """It is drawn on who stands. Hung by other weights than those it was drawn with, it lay in a fold in the middle of the front."""
    for belted in (False, True):
        look, hung = worn(belted)
        part = hung["bottom"]
        at, cut = stood(look, part), part.cut
        assert np.abs(at[:len(cut.stands)] - cut.stands).max() < 0.001, (belted, np.abs(at[:len(cut.stands)] - cut.stands).max())
        # (Not at the sides, where it goes round into the back.)
        front = at[cut.front][:, 10:-10]
        assert (np.diff(front[..., 0], axis=1) > 0).all() or (np.diff(front[..., 0], axis=1) < 0).all(), (belted, "one side of the front lies over the other")
        assert np.abs(front[:, front.shape[1] // 2, 0]).max() < 0.001, (belted, np.abs(front[:, front.shape[1] // 2, 0]).max())


def test_a_skirt_falls_in_a_few_calm_folds_that_no_two_sides_have_alike():
    """Its folds are in the cloth and not only on the map, over the knee more than at the hip; left and right are not alike, and nowhere is one as deep as a pleat."""
    for belted in (False, True):
        look, hung = worn(belted)
        cut = hung["bottom"].cut
        low, high = cut.folds[cut.front[2]], cut.folds[cut.front[-3]]
        # (That of a dress for a party falls softer and deeper since 2026-12-31: before, it was as stiff as a box.)
        most, least = (0.013, -0.009) if belted else (0.010, -0.004)
        assert 0.005 < low.max() < most and low.min() > least, (belted, low.min(), low.max())
        assert np.abs(high).max() < (0.0015 if belted else 0.001), (belted, "out of the band it comes smooth", np.abs(high).max())
        assert np.abs(low - low[::-1]).max() > 0.004, (belted, "the same on both sides")


def test_the_belt_lies_on_the_waist():
    """A strap on the body and no ring round it: nowhere does its inner side stand a finger's breadth off the skin, and its buckle sits on it in front."""
    look, hung = worn(True)
    part = hung["bottom"]
    cloth, strap = part.cloth, part.cut.strap
    trunk = SimpleNamespace(points=look.skin.points, triangles=look.skin.triangles, normals=look.skin.normals)
    out = np.linalg.norm(cloth.at[strap].reshape(-1, 3) - toon_tailor.near(cloth.at[strap].reshape(-1, 3), trunk)[2], axis=1)
    assert out.max() < 0.024, out.max()
    buckle = np.unique(cloth.triangles("buckle"))
    assert (cloth.at[buckle, 1] < 0).all(), "in front"
    assert np.linalg.norm(cloth.at[buckle].mean(axis=0) - cloth.at[strap].reshape(-1, 3), axis=1).min() < 0.015, "on the strap"


def test_a_sheet_inside_closes_a_skirt_from_the_front_to_the_back():
    """One that who stands never shows: it ends inside the skirt all round, over the hem; and it hangs from both sheets, so that it goes with them on who sits."""
    look, hung = worn(True)
    part = hung["bottom"]
    at, floor, cut = stood(look, part), part.cloth.pieces["floor inside"].grid, part.cut
    hem = at[cut.front[0]][:, 2].max()
    assert 0.010 < at[floor][..., 2].min() - hem < 0.100, "a little over the hem"
    wall = np.concatenate([at[cut.front].reshape(-1, 3), at[cut.back].reshape(-1, 3)])
    near_ = wall[np.abs(wall[:, 2] - at[floor][..., 2].mean()) < 0.05]
    assert (at[floor].reshape(-1, 3)[:, :2].max(axis=0) < near_[:, :2].max(axis=0)).all() and (at[floor].reshape(-1, 3)[:, :2].min(axis=0) > near_[:, :2].min(axis=0)).all(), "inside the skirt"
    gap = min(np.linalg.norm(at[floor[end]] - at[row][:, None], axis=2).min(axis=0).max() for end in (0, -1) for row in cut.front)
    assert gap < 0.015, ("it reaches the cloth", gap)


def test_four_weights_the_same_on_both_sides():
    look, hung = worn()
    part = hung["bottom"]
    assert ((part.follow > 0).sum(axis=1) <= 4).all() and np.allclose(part.follow.sum(axis=1), 1)
    mirror = [look.bones.index(bone.replace("Left", "*").replace("Right", "Left").replace("*", "Right")) for bone in look.bones]
    grid = part.cut.front
    assert np.allclose(part.follow[grid], part.follow[grid[:, ::-1]][:, :, mirror], atol=1e-9)


def test_weights_are_left_out_in_pairs():
    # The hips, a thigh and its twin, a shin and its twin, the back: in the middle five of them count for something.
    mirror = [0, 2, 1, 4, 3, 5]
    told = np.array([[0.20, 0.30, 0.30, 0.08, 0.08, 0.04], [0.00, 0.90, 0.10, 0.00, 0.00, 0.00], [0.05, 0.30, 0.30, 0.15, 0.15, 0.05]])
    out = toon_skirts.in_pairs(told, mirror)
    assert ((out > 0).sum(axis=1) <= 4).all() and np.allclose(out.sum(axis=1), 1)
    assert np.allclose(out[:, 1:5][[0, 2]], out[:, [2, 1, 4, 3]][[0, 2]]) and np.allclose(out[1], told[1])


def test_the_bodice_of_a_party_dress_ends_under_its_belt():
    """One dress: over the belt the bodice shows and under it nothing of it does, on who stands as at rest."""
    look, hung = worn(True)
    top, skirt = hung["top"], hung["bottom"]
    band = np.unique(skirt.cloth.pieces["band"].grid)
    for places, cover in ((top.cloth.at, skirt.cloth.at), (stood(look, top), stood(look, skirt))):
        low, high = cover[band][:, 2].min(), cover[band][:, 2].max()
        levels = np.arange(max(low - 0.02, places[np.unique(top.cut.front)][:, 2].min() + 0.004), high - 0.006, 0.004)
        met = [toon_tailor.filled(toon_tailor.rounds(toon_clothes.SimpleNamespace(points=at, triangles=part.cloth.triangles(*names)), skirt.cut.body.origin, skirt.cut.body.axes, levels))
               for at, part, names in ((places, top, ("front", "back")), (cover, skirt, ("front", "back", "band")))]
        assert len(levels) > 5 and (met[0] < met[1]).all(), (met[0] - met[1]).max()
        assert low - places[np.unique(top.cut.front)][:, 2].min() < 0.06, "a tail of the bodice under the skirt"


def test_a_level_caught_by_the_arm_does_not_widen_the_skirt():
    """Rounds of who has a hand near the hips: one level far wider than those over and under it is no hip."""
    look = person("female", whole=True)
    how = toon_skirts.SKIRTS["skirt"]["female"]
    waist = look.joints["LeftUpLeg"][2] + 0.10
    body = toon_skirts.drawn(look, how, waist)[0]
    met, told = toon_skirts.rounds, {}

    def caught(surface, origin, axes, levels):
        out = met(surface, origin, axes, levels)
        told["row"] = len(levels) - 3
        out[told["row"]] += 0.05
        return out

    toon_skirts.rounds = caught
    try:
        with_it = toon_skirts.drawn(look, how, waist)[0]
    finally:
        toon_skirts.rounds = met
    assert np.abs(with_it.radius - body.radius).max() < 0.012, np.abs(with_it.radius - body.radius).max()


if __name__ == "__main__":
    run_all(globals(), "toon_skirts")
