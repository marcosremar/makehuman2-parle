"""Trousers and shorts with folds in their mesh (`tools/toon_sculpt.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_sculpt.py` (numpy only; about a minute)."""
import functools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_cities  # noqa: E402
import toon_clothes  # noqa: E402
import toon_legs  # noqa: E402
import toon_outfits  # noqa: E402
import toon_sculpt  # noqa: E402
import toon_tailor  # noqa: E402
from toon_dressed import person, run_all, standing_over  # noqa: E402

CLOTH = {"trousers": dict(pattern="plain", colours=dict(cloth=(120, 120, 80))), "suit_trousers": dict(pattern="plain", colours=dict(cloth=(40, 44, 60))),
         "jeans": dict(pattern="denim", colours=dict(cloth=(50, 70, 120), worn=(130, 150, 190), thread=(200, 150, 90)))}
SHORT = {"shorts": dict(pattern="plain", colours=dict(cloth=(200, 96, 62))), "denim_shorts": CLOTH["jeans"]}
MOST = 25000


@functools.lru_cache(maxsize=None)
def worn(kind, sex="male", much=None, name="nobody", **cut):
    """Somebody whole in trousers and shoes and nothing over them, hung but not painted."""
    look = person(sex, whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), name
    garment = dict(kind=kind, cut={**cut, **({} if much is None else {"sculpted": much})}, **{**CLOTH, **SHORT}[kind])
    toon_outfits.OUTFITS[name] = dict(bottom=garment, shoes=dict(kind="sneakers", pattern="plain", colours=dict(cloth=(240, 240, 240), sole=(250, 250, 250), detail=(20, 20, 20))))
    try:
        return look, garment, toon_clothes.hung_on(look)
    finally:
        del toon_outfits.OUTFITS[name]


def all_of_them():
    return [(kind, sex, worn(kind, sex, toon_sculpt.MUCH[kind])) for kind in CLOTH for sex in ("male", "female")]


def folds_of(cloth, name):
    """How far each place of a leg stands out, both legs told as the left one."""
    grid = cloth.pieces[name].grid
    return cloth.sculpted.out[grid[:, ::-1] if name == "right" else grid]


def test_without_the_word_nothing_changes():
    for kind in CLOTH:
        plain, none = worn(kind)[2]["bottom"], worn(kind, much=0.0)[2]["bottom"]
        assert not hasattr(plain.cloth, "sculpted") and plain.cloth.pieces["left"].grid.shape[1] == toon_legs.LEGS[kind]["male"]["around"] + 1
        assert np.array_equal(plain.cloth.at, none.cloth.at, equal_nan=True), kind


def test_what_is_close_has_none():
    how = dict(sculpted=1.0, over=0.045, colours=dict(cloth=(120, 120, 80)))
    assert "sculpted" not in toon_sculpt.asked("trousers", {**how, "wider": -0.75}) and "sculpted" not in toon_sculpt.asked("shorts", how)
    assert toon_sculpt.asked("trousers", how)["over"] < 0.045, "it reaches the shoe"
    assert toon_sculpt.asked("trousers", {**how, "over": 0.056})["over"] == 0.056, "what ends over the ankle stays there"


def test_only_the_cities_that_say_so_have_it():
    cut = lambda who, look: toon_cities.look_of(who, look)["outfit"]["bottom"]["cut"].get("sculpted")
    assert cut("rafael", "paris_livraria") == toon_sculpt.MUCH["trousers"] and cut("rafael", "paris_noite") == toon_sculpt.MUCH["suit_trousers"] and cut("rafael", "lisbon_santos") == toon_sculpt.MUCH["jeans"]
    assert cut("rafael", "barcelona_praia") == toon_sculpt.MUCH["shorts"] and {name for name, city in toon_cities.CITIES.items() if city.get("sculpted")} == {"paris", "barcelona", "lisbon", "newyork", "berlin", "rome"}


def test_no_fold_runs_level_round_the_knee():
    """There it was a ledge, as of one tube that stands on another: each comes down over the shin by a good part of its length, and never goes up again."""
    for way in toon_sculpt.FOLDS["knee"]:
        for line, *_ in way:
            falls = -np.diff([up for _, up in line])
            assert falls.min() > 0.08 and falls.sum() > 0.35, line


def test_the_map_is_nowhere_folded_over_itself():
    # (Over broad thighs some rounds of the finer net lay lower on the map than those under them: dark wedges with teeth, in front under the fork.)
    for kind, sex, hung in [(kind, sex, hung) for kind, sex, (_, _, hung) in all_of_them()] + [(kind, sex, worn(kind, sex, toon_sculpt.MUCH[kind])[2]) for kind in SHORT for sex in ("male", "female")]:
        for name in ("left", "right"):
            uv = hung["bottom"].cloth.pieces[name].uv
            one, two = uv[1:, 1:] - uv[:-1, :-1], uv[1:, :-1] - uv[:-1, 1:]
            area = one[..., 0] * two[..., 1] - one[..., 1] * two[..., 0]
            assert np.diff(uv[..., 1], axis=0).min() > 0, (kind, sex, name, "a thread goes down")
            # (Under the fork, beside the seam where the map is cut, two of them may be as thin as a line.)
            assert (area * np.sign(np.median(area)) <= 0).sum() <= 2, (kind, sex, name)


def test_a_map_that_lies_over_itself_is_drawn_apart():
    grid = np.arange(60).reshape(20, 3)
    up, aside = np.meshgrid(0.01 * np.arange(20), 0.01 * np.arange(3), indexing="ij")
    piece = SimpleNamespace(grid=grid, uv=np.stack([aside, up - 0.03 * np.exp(-((up - 0.10) / 0.01) ** 2)], axis=-1))
    before = piece.uv.copy()
    toon_sculpt.unfolded(SimpleNamespace(at=np.stack([aside, 0 * up, up], axis=-1).reshape(-1, 3), pieces={"left": piece}), "left")
    assert np.diff(before[..., 1], axis=0).min() < 0 < 0.0044 < np.diff(piece.uv[..., 1], axis=0).min()
    assert np.allclose(piece.uv[0], before[0], atol=1e-6) and np.allclose(piece.uv[-4:], before[-4:]) and np.array_equal(piece.uv[..., 0], before[..., 0])


def test_short_ones_have_a_few_low_folds():
    for kind in SHORT:
        for sex in ("male", "female"):
            plain, hung = worn(kind, sex)[2]["bottom"].cloth, worn(kind, sex, toon_sculpt.MUCH[kind])[2]["bottom"].cloth
            assert not hasattr(plain, "sculpted") and len(plain.triangles()) < len(hung.triangles()) < 14000, (kind, sex, len(hung.triangles()))
            assert np.isfinite(hung.at[np.unique(hung.triangles())]).all() and 0.001 < np.abs(hung.sculpted.out).max() < 0.014, (kind, sex, np.abs(hung.sculpted.out).max())


def test_white_trousers_are_not_burnt_out():
    cloth = lambda who, look: toon_cities.look_of(who, look)["outfit"]["bottom"]["colours"]["cloth"]
    assert 195 < min(cloth("rafael", "barcelona_castell")) < max(cloth("rafael", "barcelona_castell")) <= toon_sculpt.PALEST
    assert max(cloth("rafael", "lisbon_azulejo")) == 214, "what is not white stays as it was told"


def test_it_has_more_triangles_but_not_too_many():
    for kind, sex, (_, _, hung) in all_of_them():
        before, after = (len(some["bottom"].cloth.triangles()) for some in (worn(kind, sex)[2], hung))
        assert 2 * before < after <= MOST, (kind, sex, before, after)


def test_the_two_legs_are_not_alike():
    for kind, sex, (_, _, hung) in all_of_them():
        left, right = (folds_of(hung["bottom"].cloth, name)[:-20].ravel() for name in ("left", "right"))
        assert np.corrcoef(left, right)[0, 1] < 0.6, (kind, sex)
        assert min(left.max(), right.max()) > (0.0015 if kind == "suit_trousers" else 0.004), (kind, sex, left.max(), right.max())


def test_what_is_pressed_has_less_than_a_chino():
    size = {kind: np.abs(worn(kind, "male", toon_sculpt.MUCH[kind])[2]["bottom"].cloth.sculpted.out).mean() for kind in CLOTH}
    assert size["suit_trousers"] < 0.5 * size["trousers"], size


def test_no_knob_stands_on_the_outline():
    for kind, sex, (_, _, hung) in all_of_them():
        for name in ("left", "right"):
            assert folds_of(hung["bottom"].cloth, name)[:, toon_sculpt.AROUND // 2].max() < 0.0045, (kind, sex)


def test_the_same_person_gets_the_same_and_another_one_others():
    one = worn("trousers", much=1.0)[2]["bottom"].cloth.at.copy()
    other = worn("trousers", much=1.0, name="somebody")[2]["bottom"].cloth.at
    worn.cache_clear()
    assert np.array_equal(one, worn("trousers", much=1.0)[2]["bottom"].cloth.at, equal_nan=True)
    assert np.nanmax(np.linalg.norm(one - other, axis=1)) > 0.004


def test_no_cloth_is_in_the_skin():
    for kind, sex, (look, _, hung) in all_of_them():
        part, before = hung["bottom"], worn(kind, sex)[2]["bottom"]
        # Only the legs: at the waist the cloth of nobody's shirt ends on the skin.
        deep = []
        for some in (before, part):
            places = some.cloth.at[np.unique(some.cloth.triangles("left", "right"))]
            places = toon_tailor.standing(places, some.follow[np.unique(some.cloth.triangles("left", "right"))], look)
            skin = toon_tailor.standing(look.skin.points, look.skin.weights, look)
            high = standing_over(places[places[:, 2] < 0.80], skin, look.skin.triangles)
            deep.append(-np.nanmin(high))
        assert deep[1] < max(deep[0], 0) + 0.0035, (kind, sex, deep)


def test_the_weights_sum_to_one_and_all_places_are_there():
    for kind, sex, (_, _, hung) in all_of_them():
        part = hung["bottom"]
        sheet = toon_clothes.laid_out(part, toon_clothes.inks(worn(kind, sex, toon_sculpt.MUCH[kind])[1]), 256)
        points, _, uv, weights = toon_tailor.mesh_of(part.cloth, sheet, part.follow)
        assert np.isfinite(points).all() and np.isfinite(uv).all(), (kind, sex)
        assert np.allclose(np.sum(weights, axis=1), 1, atol=1e-5), (kind, sex, np.sum(weights, axis=1).min(), np.sum(weights, axis=1).max())


def test_its_map_can_be_painted():
    for kind in CLOTH:
        _, garment, hung = worn(kind, "male", toon_sculpt.MUCH[kind])
        colours = toon_clothes.inks(garment)
        sheet = toon_clothes.laid_out(hung["bottom"], colours, 512)
        toon_clothes.painted(hung, "bottom", garment, sheet, colours)
        assert np.isfinite(sheet.bump).all() and np.isfinite(sheet.colour).all(), kind


def test_a_fold_has_no_edge_across_the_leg():
    # (Creases that run straight up once changed sides at one height all round the leg, and drew a ragged ring there.)
    u, up = np.meshgrid(np.linspace(0, 1, 400), np.arange(0.05, 1.0, 0.001))
    up = up + 1e-6 * np.random.default_rng(0).normal(size=up.shape)
    for seed in range(4):
        for legs in toon_sculpt.chosen(seed, 1.0, False, True):
            for fold in legs[0] + legs[1]:
                high = toon_sculpt.stands([fold], u, up, np.full(u.shape, 0.42), ((0, 0.05), (1, 0.42), (2, 0.75), (3, 1.08)))[0]
                assert (np.abs(np.diff(high, n=2, axis=1)) > 5e-5).sum(axis=1).max() < 200, (seed, fold)


if __name__ == "__main__":
    run_all(globals(), "toon_sculpt")
