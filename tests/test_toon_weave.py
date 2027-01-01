"""The cloth a garment is made of (tools/toon_weave.py), on a small map: python tests/test_toon_weave.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import toon_jackets  # noqa: E402
import toon_legs  # noqa: E402
import toon_weave as weave  # noqa: E402

SIDE = 160


def made_of(name, px=0.0011):
    """A piece of one grey cloth and beside it one nobody sees, both on the map: the sheet after `laid_on`."""
    v, u = np.mgrid[0:SIDE, 0:SIDE] * px
    parts = {"front": SimpleNamespace(name="front", u=u, v=v, px=px, box=(slice(0, SIDE), slice(0, SIDE))),
             "band": SimpleNamespace(name="band", u=u, v=v, px=px, box=(slice(0, SIDE), slice(SIDE, 2 * SIDE)))}
    sheet = SimpleNamespace(bump=np.zeros((SIDE, 2 * SIDE), np.float32), colour=np.full((SIDE, 2 * SIDE, 3), 0.5, np.float32), part=parts.__getitem__)
    weave.laid_on(sheet, SimpleNamespace(pieces={"front": 0, "band": 0}, hidden=set(), upon={}), name)
    return sheet


def lean_of(sheet, px=0.0011): return np.hypot(*np.gradient(sheet.bump[:, :SIDE], px))


def test_every_cloth_is_seen_and_none_is_coarse():
    for name, fabric in weave.FABRICS.items():
        sheet = made_of(name)
        if fabric is None:
            assert not sheet.bump.any() and (sheet.colour == 0.5).all(), name
            continue
        lean = lean_of(sheet)
        # (The jersey of a T-shirt is told by its yarn: stitches one sees tore the outline of a white shoulder.)
        assert (fabric.seen > 0.01 and lean.mean() > 0.015 if name == "fine_jersey" else lean.mean() > 0.04) and lean.mean() < 0.35, (name, lean.mean())
        # Two and a half millimetres at the most, or it is no cloth but a carpet; nylon is crumpled, and a quilt padded.
        assert np.ptp(sheet.bump) < dict(quilt=0.012, nylon=0.006).get(name, 0.0025), (name, np.ptp(sheet.bump))
        # It stays the colour that was asked for.
        assert abs(sheet.colour[:, :SIDE].mean() / 0.5 - 1) < 0.06, (name, sheet.colour[:, :SIDE].mean())


def test_a_band_of_ribs_keeps_its_own_form():
    sheet = made_of("knit")
    assert not sheet.bump[:, SIDE:].any() and (sheet.colour[:, SIDE:] == 0.5).all()


def test_no_rib_is_finer_than_the_map_shows():
    # On a map half as fine the lines would beat with its points: they grow broader there, and lean as much.
    for name in ("jersey", "twill", "wool", "suiting"):
        assert abs(np.percentile(lean_of(made_of(name, 0.0025), 0.0025), 98) / weave.FABRICS[name].lean - 1) < 0.05, name


def test_twice_the_same():
    assert (made_of("linen").bump == made_of("linen").bump).all()


def test_who_says_nothing_gets_the_cloth_of_the_kind():
    assert weave.fabric_of("tee", {}) == "jersey" and weave.fabric_of("suit", {}) == "suiting" and weave.fabric_of("coat", {}) == "wool"
    assert weave.fabric_of("shirt", dict(fabric="linen")) == "linen" and weave.fabric_of("dress", dict(satin=0.3)) == "satin"
    try:
        weave.fabric_of("tee", dict(fabric="straw"))
    except KeyError as told:
        assert "jersey" in str(told)
    else:
        raise AssertionError("a cloth nobody knows")


def test_trousers_as_close_as_leggings_are_of_a_knit_that_stretches():
    assert weave.fabric_of("trousers", dict(wider=-0.75)) == "sport" and weave.fabric_of("trousers", dict(wider=-0.2)) == weave.fabric_of("trousers", {}) == "twill"


def test_a_paler_thread_is_seen_on_dark_cloth_and_not_on_a_pale_one():
    for tone, least, most in ((0.13, 0.03, 0.12), (0.92, 0.0, 0.02)):
        sheet = SimpleNamespace(colour=np.full((8, 8, 3), tone, np.float32))
        weave.dyed(sheet, np.stack([np.full((8, 8), 0.10, np.float32), np.zeros((8, 8), np.float32)], axis=-1))
        assert least <= np.abs(sheet.colour - tone).max() <= most, tone


def test_a_suit_is_matt():
    """What makes plastic of a cloth: a stronger colour and a paler one on what faces who looks, and a light down the middle of a limb. Wool is paler where it turns away."""
    dye = weave.DYED["suiting"]
    assert dye.gleam == dye.shine == 0 and dye.bloom > 2 * dye.form
    assert all(about.rough >= 0.94 for word in ("suit", "blazer") for about in toon_jackets.KINDS[word].patterns.values()) and toon_legs.SUIT["plain"].rough >= 0.94


def test_every_name_in_the_table_is_a_cloth():
    assert set(weave.BY_KIND.values()) <= set(weave.FABRICS) and set(weave.DYED) <= set(weave.FABRICS)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
