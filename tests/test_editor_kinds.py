#!/usr/bin/env python3
"""
    Tests for core/toon/kinds.py: ready-made shapes and the rules by which strangers are thrown. Run: python tests/test_editor_kinds.py
"""
import contextlib
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

for word in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(word, "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import test_editor_mix as small  # noqa: E402
from core.toon import kinds, shape  # noqa: E402

MARKS = small.BASE.marks


def test_the_table():
    seen = []
    for name, one in kinds.FAMILIES.items():
        assert name == one.name and one.tab in ("body", "face") and all(len(words) == 2 for words in (one.label, one.short, *(kind.label for kind in one.kinds)))
        assert all(shape.SLIDERS[slider].tab == one.tab and not shape.SLIDERS[slider].side for slider in one.sliders), name
        assert all(sum(kind.often[sex] for kind in one.kinds) > 0 for sex in (0, 1)) and len({kind.name for kind in one.kinds}) == len(one.kinds)
        for kind in one.kinds:
            for slider, value in kind.values.items():
                assert shape.SLIDERS[slider].low <= value <= shape.SLIDERS[slider].high, (name, kind.name, slider)
        seen += one.sliders
    assert max(Counter(seen).values()) == 1, "a slider belongs to one family"
    assert {name for name, one in shape.SLIDERS.items() if not one.side} - set(kinds.OF) == {"arms_open"}
    order = list(kinds.FAMILIES)
    for first, is_, second, then, times in kinds.TOGETHER:
        assert kinds.FAMILIES[first].kind(is_) and kinds.FAMILIES[second].kind(then) and order.index(first) < order.index(second) and times > 0
    for table in (kinds.CHILD, *(values for _, values in kinds.AGES.values())):
        assert all(shape.SLIDERS[slider].low <= value <= shape.SLIDERS[slider].high for slider, value in table.items())


@contextlib.contextmanager
def middling():
    """The made-up person as the middling one, both sexes alike. The table itself is empty till somebody reads it off our two standard heads (`kinds.MIDDLING`); what is made of it is asked here."""
    known = shape.known(MARKS)
    places = {"wing": known.wing, "tip": known.tip, "under": (0.0, known.tip[1] + 0.1, known.under), "corner": known.corner, "jaw": known.jaw, "foot": known.foot}
    kept = {word: getattr(kinds, word) for word in ("MIDDLING", "GIRTH", "HEAD", "HIPS")}
    kinds.MIDDLING = {name: (float(places[spot][way]) - (known.front if spot == "tip" else 0.0),) * 2 for name, (spot, way) in kinds.MIDDLE_AT.items()}
    kinds.GIRTH, kinds.HEAD, kinds.HIPS = (80.0, 80.0), (0.040, 0.040), (0.50, 0.50)
    MARKS._their_own = None
    try:
        yield
    finally:
        MARKS._their_own = None
        for word, value in kept.items():
            setattr(kinds, word, value)


def test_what_somebody_has_already():
    """Who has a broad nose of their own needs less of the slider for the same broad nose."""
    with middling():
        of_their_own()
    assert kinds.MIDDLING or kinds.of_their_own(MARKS) == {}, "without the table nobody is told to have anything of it"


def of_their_own():
    wing = [float(value) for value in shape.known(MARKS).wing]
    place = MARKS.middle + MARKS.unit * np.array(wing)
    broader = float(shape.step(place[None], MARKS, {"nose_wide": 0.5})[0, 0]) / MARKS.unit
    marks = SimpleNamespace(**{word: value for word, value in vars(MARKS).items() if word[0] != "_" and word != "told"}, told={**MARKS.told, "wing": [wing[0] + broader, *wing[1:]]})
    own, broad = kinds.of_their_own(MARKS), kinds.of_their_own(marks)
    assert broader > 0.02 and abs(broad["nose_wide"] - own["nose_wide"] - 0.5) < 0.12, (own["nose_wide"], broad["nose_wide"])
    assert kinds.of_their_own(MARKS) is own and set(own) >= {"nose_wide", "mouth_wide", "jaw_wide", "weight", "legs_long", "head_big"}
    low, high = shape.ends("nose_wide", MARKS)
    assert abs(kinds.values(MARKS, "nose", "broad")["nose_wide"] - np.clip(0.7 - own["nose_wide"], low, high)) < 0.002
    assert kinds.values(MARKS, "nose", "snub")["nose_tip_up"] == kinds.FAMILIES["nose"].kind("snub").values["nose_tip_up"], "nothing can be told of that"


def test_chosen():
    for name, one in kinds.FAMILIES.items():
        for kind in one.kinds:
            after = {path[6:]: value for path, value in kinds.changes(MARKS, name, kind.name).items()}
            assert set(after) == set(one.moved) and kinds.chosen(MARKS, name, {slider: value for slider, value in after.items() if value}) == kind.name, (name, kind.name)
    assert kinds.chosen(MARKS, "nose", {"nose_wide": 0.33, "nose_long": -0.1}) is None


def test_somebody_who_is_told():
    told = kinds.shape_of({"nose": ("broad", 0.5), "build": "stout"}, {"under_chin": 0.6, "nose_wide": 0.1})
    assert abs(told["nose_wide"] - 0.45) < 0.002 and told["weight"] == 0.78 and told["under_chin"] == 0.6
    own = kinds.of_their_own(MARKS)
    assert abs(kinds.shape_of({"nose": ("broad", 0.5)}, None, MARKS)["nose_wide"] - np.clip(0.35 - own.get("nose_wide", 0.0), *shape.ends("nose_wide", MARKS))) < 0.002
    assert kinds.shape_of({"proportion": ("giant", 1.3)})["tall"] == 1.0 and kinds.shape_of({}) == {}


def test_strangers():
    throw = lambda seed, woman=True, age=None: kinds.stranger(np.random.default_rng(seed), woman, age)
    assert throw(3).values == throw(3).values != throw(4).values
    women, men = [throw(seed) for seed in range(400)], [throw(seed, False) for seed in range(400)]
    assert not any(one.kinds["build"] == "barrel" for one in women) and not any(one.kinds["build"] == "curvy" for one in men)
    count = Counter(one.kinds["nose"] for one in men)
    assert count["hooked"] > count["small"] and set(count) == {kind.name for kind in kinds.FAMILIES["nose"].kinds}
    round_ = lambda build: np.mean([one.kinds["face"] == "round" for one in women + men if one.kinds["build"] == build])
    assert round_("stout") > 2 * round_("slim"), "what goes together"
    assert all(set(one.values) >= set(kinds.OF) - {"skull_back", "under_chin"} for one in women[:5]) and throw(1, age="old").values["ears_big"] > throw(1, age="grown").values["ears_big"] - 0.2


def test_what_is_said_is_not_thrown():
    """Who is said to be stout with a broad nose is so every time, and is somebody else every time."""
    said = {"build": ("stout", 1.0), "nose": ("broad", 0.5)}
    several = [kinds.stranger(np.random.default_rng(seed), True, "grown", said, {"mouth_wide": 0.4}) for seed in range(30)]
    assert all(one.kinds["build"] == "stout" and one.kinds["nose"] == "broad" for one in several) and len({one.kinds["eyes"] for one in several}) > 3
    mouth = 0.4 + sum(much * kinds.FAMILIES[name].kind(kind).values.get("mouth_wide", 0.0) for name, (kind, much) in said.items())
    assert all(abs(one.values["mouth_wide"] - mouth) < 1e-9 for one in several)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
