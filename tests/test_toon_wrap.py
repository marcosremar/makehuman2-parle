"""The bodices of the dresses for the evening (`toon_wrap`): pleats that run out, on the front alone and over the belt alone; the hem and the buckle that go with them."""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools"), str(Path(__file__).resolve().parent)]
import toon_cities  # noqa: E402
import toon_clothes  # noqa: E402
import toon_outfits  # noqa: E402
import toon_words  # noqa: E402
import toon_wrap  # noqa: E402
from toon_dressed import person, run_all  # noqa: E402


def maps(name, without=()):
    """The two parts of an evening dress as a woman wears it, and their maps; `without` some words of its cut."""
    look = person("female", whole=True)
    outfit = copy.deepcopy(toon_cities.look_of("ana", name)["outfit"])
    # (As it is cut, without the hanging of the cloth, that takes minutes and has its own tests.)
    outfit["top"].pop("firm", None)
    for word in (*without, "draped", "simulated"):
        outfit["top"]["cut"].pop(word)
    outfit.pop("shoes")
    outfit = toon_words.home_dress(outfit) if not outfit.get("bottom") else outfit
    look.collar, look.name = toon_clothes.neckline_of(look), "nobody"
    toon_outfits.OUTFITS["nobody"] = outfit
    hung, out = toon_clothes.hung_on(look), {}
    for word in ("top", "bottom"):
        colours = toon_clothes.inks(outfit[word])
        sheet = toon_clothes.laid_out(hung[word], colours, 512)
        toon_clothes.painted(hung, word, outfit[word], sheet, colours)
        out[word] = sheet
    return hung, out


def test_pleats_are_uneven_and_run_out():
    turn = np.linspace(0, 90, 900)
    high = toon_wrap.pleats(turn, np.full(900, 0.10), 5)
    tops = np.flatnonzero((high[1:-1] > high[:-2]) & (high[1:-1] > high[2:]) & (high[1:-1] > 0.3))
    assert 6 <= len(tops) <= 14, len(tops)
    assert np.ptp(np.diff(turn[tops])) > 1.5, "none like the next"
    assert np.abs(toon_wrap.pleats(turn, np.full(900, 0.50), 5)).max() == 0 and np.abs(toon_wrap.pleats(turn, np.zeros(900), 5)).max() == 0


def test_only_the_front_of_the_bodice_has_them():
    for name, word in (("rome_noite", "wrapped"), ("newyork_noite", "gathered")):
        hung, with_ = maps(name)
        _, plain = maps(name, (word,))
        top = with_["top"]
        other = np.abs(top.bump - plain["top"].bump)
        front, back = top.part("front").box, top.part("back").box
        assert 0.002 < other[front].max() < 0.012, (name, other[front].max())
        assert other[back].max() < 1e-6, (name, "the back is as it was")
        assert np.abs(with_["bottom"].bump - plain["bottom"].bump).max() < 1e-6, (name, "the skirt too")
        if word == "wrapped":
            band = hung["bottom"].cloth.pieces["band"].grid
            waist = np.median(hung["bottom"].cut.stood[band[band >= 0], 2])
            assert other[front][(top.stood[..., 2].repeat(top.stood.shape[0] and other.shape[0] // top.stood.shape[0], 0).repeat(other.shape[1] // top.stood.shape[1], 1))[front] < waist].max() < 1e-6, "nothing under the belt"


def test_the_hem_has_no_thread_and_the_buckle_is_of_metal():
    _, with_ = maps("newyork_noite")
    _, plain = maps("newyork_noite", ("blind",))
    gold = lambda sheet: int((sheet.colour[sheet.part("front").box][..., 0] > sheet.colour[sheet.part("front").box][..., 1] + 0.1).sum())
    assert gold(with_["bottom"]) == 0 < gold(plain["bottom"]), (gold(with_["bottom"]), gold(plain["bottom"]))
    x, y = with_["bottom"].plain["button"]
    assert with_["bottom"].colour[y, x, 0] > 0.7, with_["bottom"].colour[y, x]


if __name__ == "__main__":
    run_all(globals(), "toon_wrap")
