"""Folds that come from the cloth itself (`tools/toon_drape.py`), on the made-up person of `toon_dressed.py`: run with `python tests/test_toon_drape.py` (numpy only; about a minute)."""
import functools
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "tools")]
import toon_clothes  # noqa: E402
import toon_outfits  # noqa: E402
import toon_tailor  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402

COATED = dict(top=dict(kind="trench", pattern="plain", colours=dict(cloth=(204, 176, 134), buckle=(96, 62, 38)), under=dict(kind="blouse", pattern="plain", colours=dict(cloth=(90, 30, 40)))),
              bottom=dict(kind="trousers", pattern="plain", colours=dict(cloth=(120, 120, 80))))


@functools.lru_cache(maxsize=None)
def worn(simulated):
    look = person("female", whole=True)
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = {word: {**one, "cut": {"simulated": 1.0} if simulated else {}} for word, one in COATED.items()}
    return look, toon_clothes.hung_on(look)


def test_only_who_asks_for_it_falls():
    assert not any(hasattr(part.cloth, "fallen") for part in worn(False)[1].values())
    assert all(hasattr(part.cloth, "fallen") for part in worn(True)[1].values())


def test_it_takes_no_face_more_and_no_place_gets_lost():
    for word in ("top", "bottom"):
        before, after = worn(False)[1][word].cloth, worn(True)[1][word].cloth
        assert len(before.triangles()) == len(after.triangles())
        assert np.isfinite(after.at[np.unique(after.triangles())]).all(), word


def test_there_are_folds_and_none_goes_farther_than_it_may():
    for word in ("top", "bottom"):
        look, hung = worn(True)
        net = hung[word].cloth.fallen
        assert np.percentile(np.abs(net.high), 95) > 0.002, word
        assert np.abs(net.high).max() < 0.030, word
        # What the map has to tell is small beside what the mesh does.
        assert np.abs(net.fine).max() < 0.015, word


def test_the_same_person_gets_the_same_folds():
    one = worn(True)[1]["bottom"].cloth.at.copy()
    worn.cache_clear()
    assert np.allclose(one, worn(True)[1]["bottom"].cloth.at, equal_nan=True)


def test_its_map_can_be_painted():
    hung, garment = worn(True)[1], COATED["bottom"]
    sheet = toon_clothes.laid_out(hung["bottom"], toon_clothes.inks(garment), 256)
    toon_clothes.painted(hung, "bottom", garment, sheet, toon_clothes.inks(garment))
    assert np.isfinite(sheet.bump).all() and np.isfinite(sheet.colour).all()


if __name__ == "__main__":
    run_all(globals(), "toon_drape")
