"""The hair a file came with never stays in silence (`toon_hair`): run with `python tests/test_toon_hair_old.py`."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import toon_hair  # noqa: E402

CAST = """andre artista banhista bia carlos claudia dona-marta dona-rosa fabio guia heitor helena ivone juliana leo lia lucia marcelo mariana paulo peladeiro renata roberto sandra
seu-manoel seu-nelson seu-ze surfista tiao vendedor-mate""".split()


def scene(name, **more):
    said = []
    return SimpleNamespace(name=name, said=said, say=lambda *words: said.append(" ".join(map(str, words))), **more)


def test_all_of_the_cast_have_a_look_of_ours():
    assert len(CAST) == 30 and not [name for name in CAST if toon_hair.missing(name)]
    assert {name for name, style in toon_hair.STYLE_OF.items() if style == "rio"} == set(toon_hair.SAID)
    assert toon_hair.missing("rio-ana-casa") is None
    assert "\n" not in toon_hair.missing("somebody") and toon_hair.missing("somebody", {"sex": "male"}) is None, "a document, whatever it is called"


def test_nobody_goes_on_without_one():
    os.environ.pop("TOON_KEEP_OLD", None)
    try:
        toon_hair.apply(scene("somebody"))
    except SystemExit as stop:
        assert "somebody" in str(stop) and "STYLE_OF" in str(stop)
    else:
        raise AssertionError("it went on")


def test_the_old_hair_is_kept_only_if_somebody_says_so():
    os.environ["TOON_KEEP_OLD"] = "clothes, hair"
    try:
        here = scene("somebody")
        toon_hair.apply(here)
        assert here.kept_old == ("hair",) and "KEPT" in here.said[0]
        os.environ["TOON_KEEP_OLD"] = "clothes"
        assert not toon_hair.kept_old()
    finally:
        os.environ.pop("TOON_KEEP_OLD")


def test_a_plain_look_and_a_word_about_it():
    seen = []
    sys.modules["toon_hair_rio"] = SimpleNamespace(apply=lambda scene: seen.append(scene.who["hair"]))
    try:
        for who, style, colour in (({"sex": "female", "hair": None}, "waves", [78, 50, 35]), ({"sex": "male", "old": True}, "coils", [150, 146, 142]), ({"sex": "male", "hair": {"colour": (9, 8, 7)}}, "coils", [9, 8, 7])):
            here, before = scene("somebody", who=who), dict(who)
            toon_hair.apply(here)
            assert (seen[-1]["style"], seen[-1]["colour"]) == (style, colour) and "plain" in here.said[0] and who == before, seen[-1]
        here = scene("seu-manoel")
        toon_hair.apply(here)
        assert seen[-1]["style"] == "short" and here.who is None and toon_hair.colour_of("seu-manoel")[0] > 0.6 and toon_hair.paint_left("seu-manoel") == "none"
        here = scene("somebody", who={"hair": {"style": "bald"}})
        toon_hair.apply(here)
        assert seen[-1] == {"style": "bald"} and not here.said
        # The skin step of somebody of a document, who is in no table, asks the same.
        who = {"sex": "female", "hair": {"style": "cornrows", "colour": [51, 102, 0]}}
        assert toon_hair.colour_of("rio-ana-somebody", who) == [0.2, 0.4, 0.0] and toon_hair.paint_left("rio-ana-somebody", who) == "none"
        assert toon_hair.colour_of("rio-ana-somebody", {"sex": "female", "hair": None}) == [78 / 255, 50 / 255, 35 / 255]
    finally:
        del sys.modules["toon_hair_rio"]


def test_those_of_the_table_are_known_by_their_entry():
    """Not by how their names begin."""
    before = sys.modules.get("toon_people")
    fair, cloth = {"hair": {"style": "waves", "colour": [255, 0, 51]}}, {"hair": {"style": "turban", "colour": [1, 2, 3]}, "scalp": {"colour": [51, 0, 0]}}
    sys.modules["toon_people"] = SimpleNamespace(person={"parle-ana-casa": fair, "rio-bia-sol": cloth}.get)
    try:
        for name in ("parle-ana-casa", "rio-bia-sol"):
            assert toon_hair.missing(name) is None and toon_hair.paint_left(name) == "none"
        assert toon_hair.colour_of("parle-ana-casa") == [1.0, 0.0, 0.2] and toon_hair.colour_of("rio-bia-sol") == [0.2, 0.0, 0.0]
        assert toon_hair.missing("rio-nobody") and toon_hair.colour_of("lucia")
    finally:
        sys.modules.pop("toon_people")
        if before:
            sys.modules["toon_people"] = before


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
