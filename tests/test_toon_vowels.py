"""The mouths of our own heads under the ruler of the videos (`tools/toon_vowels.py`): the points lie where they should on every head, the shapes do what their names say, and a recipe finds a mouth again
that was made of shapes. Eight heads are made for it, a minute on four cores; numpy and scipy, no Blender.   Run: python tests/test_toon_vowels.py [FOLDER with the heads of `toon_vowels.py heads`]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import native_mouth  # noqa: E402
import toon_vowels  # noqa: E402

HEADS = []


def test_the_points_lie_where_they_should():
    for head in HEADS:
        at = lambda name: toon_vowels.points_under(head, {})[head.name == name][0]
        rest = toon_vowels.absolute(head, {})
        assert abs(at("corner_left")[0] + at("corner_right")[0]) < 0.01 and abs(head.eyes[0, 0] + head.eyes[1, 0]) < 0.002, (head.who, "the two sides")
        assert at("top")[1] > at("edge_top")[1] > at("bottom")[1] > at("chin")[1] and 0.3 < rest["wide_in"] <= rest["wide"] < 0.6, (head.who, rest)
        assert 0.03 < rest["upper"] < 0.12 and 0.03 < rest["lower"] < 0.14 and abs(rest["open"]) < 0.01 and 0.6 < rest["jaw"] < 1.1, (head.who, rest)


def test_a_shape_does_what_its_name_says():
    for head in HEADS:
        do = {name: toon_vowels.measure(head, weights) for name, weights in (("rest", {}), ("jaw", {"jawOpen": 0.5}), ("pucker", {"mouthPucker": 1}), ("stretch", {"mouthStretch": 1}), ("smile", {"mouthSmile": 1}),
                                                                             ("oh", {"viseme_O": 1}), ("oo", {"viseme_U": 1}), ("shut", {"jawOpen": 0.5, "mouthClose": 0.5}))}
        assert set(do["rest"]) == set(native_mouth.MEASURES) and abs(do["rest"]["wide"] - 1) < 1e-9 and do["rest"]["open"] == 0, head.who
        assert do["jaw"]["open"] > 0.08 and do["jaw"]["jaw"] > 0.04 and do["shut"]["open"] < 0.35 * do["jaw"]["open"], (head.who, do["jaw"], do["shut"])
        assert do["pucker"]["wide"] < 0.85 and do["pucker"]["forward_up"] > 0.01 and do["pucker"]["open"] < 0.01, (head.who, do["pucker"])
        assert do["stretch"]["wide"] > 1.1 and do["smile"]["wide"] > 1.05 and do["smile"]["corner_up"] > 0.02, (head.who, do["stretch"], do["smile"])
        assert do["oo"]["wide"] < do["oh"]["wide"] < 0.65 and do["oo"]["open"] < do["oh"]["open"], (head.who, do["oh"], do["oo"])


def test_many_heads_at_once_are_the_same_ruler():
    crowd, weights = toon_vowels.Crowd(HEADS), {"mouthFunnel": 0.4, "jawOpen": 0.3}
    many = crowd.read(tuple(weights), tuple(weights.values()))
    for head, row in zip(HEADS, many):
        one = toon_vowels.measure(head, weights)
        assert np.allclose(row, [one[name] for name in toon_vowels.STEP], atol=1e-6), (head.who, row, one)


def test_a_recipe_finds_a_mouth_again():
    crowd = toon_vowels.Crowd(HEADS)
    for made in ({"jawOpen": 0.3, "mouthPucker": 0.6}, {"jawOpen": 0.35, "mouthStretch": 0.4}, {"mouthFunnel": 0.8}):
        mean = crowd.read(tuple(made), tuple(made.values())).mean(axis=0)
        weights, near, far = toon_vowels.recipe(dict(zip(toon_vowels.STEP, mean)), crowd)
        assert 1 <= len(weights) <= toon_vowels.MOST and all(0 < much <= 1 for much in weights.values()), weights
        for name, reach in (("wide", 0.05), ("open", 0.012), ("jaw", 0.02)):
            assert abs(near[name][0] - mean[list(toon_vowels.STEP).index(name)]) < reach, (made, weights, name, near[name], mean)
    # What is not told is free, and a mouth that is closed needs nothing.
    assert toon_vowels.recipe({"open": 0.0, "wide": 1.0}, crowd)[0] == {}


def test_a_vowel_that_moves_has_two_ends():
    crowd = toon_vowels.Crowd(HEADS)
    row = {name: [number, None] for name, number in (("wide", 1.05), ("open", 0.06), ("jaw", 0.04))}
    way = np.linspace(0, 1, native_mouth.STEPS)
    curve = {"open": (0.10 - 0.08 * way).tolist(), "wide": (1.08 - 0.25 * way).tolist(), "jaw": (0.06 - 0.05 * way).tolist()}
    out, near = toon_vowels.recipes({"en": {"aw": {"all": row, "clear": row}, "i": {"all": row, "clear": row}}}, crowd, {"en": {"aw": curve, "i": curve}})
    assert set(out["en"]["aw"]) == {"all", "clear", "begin", "end"} and set(out["en"]["i"]) == {"all", "clear"}, out
    reached = {kind: near["en"]["aw"][kind]["heads"] for kind in ("begin", "end")}
    assert reached["begin"]["open"][0] > reached["end"]["open"][0] + 0.03 and reached["begin"]["wide"][0] > reached["end"]["wide"][0] + 0.08, reached


def test_a_round_vowel_is_round_whatever_the_ruler_found():
    told = toon_vowels.rounded_by_eye({"fr": {"o\u0303": {"clear": {"jawOpen": 0.1}}, "u": {"clear": {"jawOpen": 0.1}, "all": {"jawOpen": 0.1}}, "a": {"clear": {"jawOpen": 0.4}}},
                                       "en": {"oʊ": {"clear": {}, "begin": {"jawOpen": 0.3}, "end": {"jawOpen": 0.2}}}})
    assert told["fr"]["u"]["clear"]["viseme_U"] == 0.6 and told["fr"]["u"]["all"]["viseme_U"] == 0.51 and "jawOpen" not in told["fr"]["u"]["all"]
    assert told["fr"]["a"] == {"clear": {"jawOpen": 0.4}} and told["en"]["oʊ"]["end"]["viseme_U"] > told["en"]["oʊ"]["begin"]["viseme_U"]


def test_the_recipes_are_whole():
    path = ROOT / "data/native_mouth/recipes.json"
    if not path.exists():
        print("skipped test_the_recipes_are_whole: no recipes yet")
        return
    known = set(HEADS[0].steps)
    for language, vowels in json.loads(path.read_text(encoding="utf-8")).items():
        assert language in native_mouth.VOWELS and vowels, language
        for vowel, kinds in vowels.items():
            assert set(kinds) == {"all", "clear"} | (set(kinds) & set(toon_vowels.BEGIN_END) if vowel in toon_vowels.MOVING else set()), (language, vowel)
            for weights in kinds.values():
                assert set(weights) <= known and all(0 < much <= 1 for much in weights.values()), (language, vowel, weights)
                assert toon_vowels.fit_together({next((pair for pair, both in toon_vowels.PAIRS.items() if name in both), name) for name in weights}), (language, vowel, weights)


if __name__ == "__main__":
    HEADS += toon_vowels.heads(folder=sys.argv[1] if len(sys.argv) > 1 else None)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name[5:], flush=True)
