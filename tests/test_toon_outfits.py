"""Who wears what (`tools/toon_outfits.py`): run with `python tests/test_toon_outfits.py` (numpy only; it takes a second).

The outfits are written by hand, and by more than one person: a word with a letter wrong, a colour that is missing or one that nothing asks for
are told here, all of them at once, and not in the middle of an export. `wrong` says what is wrong with an entry; the tests after the first make
sure that it finds each kind of mistake."""
import ast
import copy
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import toon_clothes  # noqa: E402
import toon_outfits  # noqa: E402

WORDS = {"top": {"kind", "pattern", "colours", "shade", "cut"}, "bottom": {"kind", "pattern", "colours", "shade", "cut"}, "shoes": {"kind", "colours", "cut"}}
# Colours that say nothing one without the other.
PAIRS = [("sign", "mark")]


def cast():
    """The people of the cast by their sex, as the pilot has them; read and not loaded: `toon_pilot` needs Blender."""
    found = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse((TOOLS / "toon_pilot.py").read_text(encoding="utf-8")).body
             if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("WOMEN", "MEN")}
    return {**dict.fromkeys(found["WOMEN"], "female"), **dict.fromkeys(found["MEN"], "male")}


CAST = cast()


def triple(value, low, high, whole):
    return isinstance(value, tuple) and len(value) == 3 and all(isinstance(part, int if whole else (int, float)) and low <= part <= high for part in value)


def wrong(name, outfit):
    """What is wrong with an outfit, in words: nothing, if it can be sewn."""
    out = [] if name in CAST else [f"{name}: nobody of the cast has this name"]
    for word, garment in outfit.items():
        at = f"{name}, {word}"
        if word not in WORDS:
            out.append(f"{at}: a garment is one of {sorted(WORDS)}")
            continue
        out += [f"{at}: nothing reads `{other}`" for other in sorted(set(garment) - WORDS[word])]
        kinds = toon_clothes.GARMENTS[word]
        if garment.get("kind") not in kinds:
            out.append(f"{at}: `kind` is {garment.get('kind')!r}, there are {sorted(kinds)}")
            continue
        kind, asked, may = kinds[garment["kind"]], set(kinds[garment["kind"]].colours), {"inside"} if word == "top" else set()
        colours = garment.get("colours", {})
        if word != "shoes":
            if garment.get("pattern") not in kind.patterns:
                out.append(f"{at}: `pattern` is {garment.get('pattern')!r}, on this kind there are {sorted(kind.patterns)}")
                continue
            pattern = kind.patterns[garment["pattern"]]
            asked |= set(pattern.colours)
            may |= set(getattr(pattern, "may", ()))
            asked |= {colour for pair in PAIRS if set(pair) & set(colours) & may for colour in pair}
            if not triple(garment.get("shade", (1.0, 1.0, 1.0)), 0, 1, False):
                out.append(f"{at}: `shade` is three numbers from 0 to 1")
        # What the kind is cut by, for the sex of who wears it: the words `cut` may change. `fall` is one that a table does not need to have.
        how = kind.how if word == "shoes" else kind.how.get(CAST.get(name, "female"))
        if how is None:
            out.append(f"{at}: no measures of this kind for this sex yet, only {sorted(kind.how)}")
        else:
            known = set(how) | ({"fall"} if word == "top" else set())
            out += [f"{at}: `cut` has `{other}`, which is no measure of this kind" for other in sorted(set(garment.get("cut", {})) - known)]
        out += [f"{at}: the colour `{colour}` is missing" for colour in sorted(asked - set(colours))]
        out += [f"{at}: nothing asks for the colour `{colour}`" for colour in sorted(set(colours) - asked - may)]
        out += [f"{at}: the colour `{colour}` is {value}, not three whole numbers from 0 to 255" for colour, value in colours.items() if not triple(value, 0, 255, True)]
    return out


def test_every_outfit_can_be_sewn():
    found = [line for name, outfit in toon_outfits.OUTFITS.items() for line in wrong(name, outfit)]
    assert not found, "\n  " + "\n  ".join(found)
    assert len(CAST) == 31 and toon_outfits.OUTFITS


def test_the_opening_text_has_every_word():
    text = Path(toon_outfits.__file__).read_text(encoding="utf-8").split('"""')[1]  # not `__doc__`: from Python 3.13 on that has lost the spaces before its lines
    for word, kinds in toon_clothes.GARMENTS.items():
        assert f"`{word}`" in text, word
        for name, kind in kinds.items():
            assert f"\n      {name} " in text, f"{word}: the kind {name} is not explained in tools/toon_outfits.py"
            patterns = getattr(kind, "patterns", {})
            for pattern, about in patterns.items():
                assert f"\n        {pattern} " in text, f"{word}: the pattern {pattern} is not explained in tools/toon_outfits.py"
            for colour in {*kind.colours, *(colour for about in patterns.values() for colour in (*about.colours, *getattr(about, "may", ())))}:
                assert f"`{colour}`" in text, f"{word}, {name}: the colour {colour} is not named in tools/toon_outfits.py"


def test_a_mistake_is_told():
    good = toon_outfits.OUTFITS["lucia"]
    assert wrong("lucia", good) == []

    def said(change, name="lucia"):
        outfit = copy.deepcopy(good)
        change(outfit)
        return " | ".join(wrong(name, outfit))

    assert "nobody of the cast" in said(lambda o: None, "lucía")
    assert "a garment is one of" in said(lambda o: o.update(hat=dict(kind="cap")))
    assert "`kind` is 't-shirt', there are [" in said(lambda o: o["top"].update(kind="t-shirt"))
    assert "`pattern` is 'stripe'" in said(lambda o: o["top"].update(pattern="stripe"))
    assert "`pattern` is None" in said(lambda o: o["bottom"].pop("pattern"))
    assert "the colour `stripe` is missing" in said(lambda o: o["top"]["colours"].pop("stripe"))
    assert "nothing asks for the colour `strap`" in said(lambda o: o["shoes"]["colours"].update(strap=(1, 2, 3)))
    assert said(lambda o: o["top"]["colours"].update(inside=(1, 2, 3))) == "", "any top may name the wrong side of its cloth"
    for value in ((0, 0, 256), (0.5, 0.5, 0.5), (1, 2), [1, 2, 3], "red"):
        assert "not three whole numbers" in said(lambda o: o["bottom"]["colours"].update(worn=value)), value
    assert "`shade` is three numbers" in said(lambda o: o["top"].update(shade=(1.0, 1.2, 0.9)))
    assert "nothing reads `color`" in said(lambda o: o["top"].update(color={}))
    assert "`cut` has `falls`" in said(lambda o: o["top"].update(cut=dict(falls=0.6))) and said(lambda o: o["top"].update(cut=dict(fall=0.6))) == ""
    # Colours an outfit may name are asked for by nobody, and told where nothing reads them; a sign without a leaf on it is half a sign.
    plain = {"top": dict(kind="jersey", pattern="plain", colours=dict(cloth=(1, 2, 3), trim=(4, 5, 6)))}
    assert wrong("claudia", plain) == [] and "nothing asks for the colour `trim`" in said(lambda o: o["top"]["colours"].update(trim=(1, 2, 3)))
    signed = {"top": dict(kind="camp_shirt", pattern="plain", colours=dict(cloth=(1, 2, 3), button=(1, 2, 3), under=(1, 2, 3), sign=(1, 2, 3)))}
    assert wrong("guia", signed) == ["guia, top: the colour `mark` is missing"]
    # Two mistakes are told at once. (There are boots by now, so the second is no longer that.)
    assert said(lambda o: (o["top"].update(pattern="dots"), o["shoes"].update(kind="clogs"))).count("|") == 1


def test_a_kind_without_measures_for_the_sex_is_told():
    kinds = toon_clothes.GARMENTS["top"]
    alone = next(((kind, next(iter(about.how))) for kind, about in kinds.items() if len(about.how) == 1), None)
    if alone:
        kind, sex = alone
        name = next(person for person, one in CAST.items() if one != sex)
        assert any("no measures of this kind for this sex yet" in line for line in wrong(name, {"top": dict(kind=kind, pattern=next(iter(kinds[kind].patterns)), colours={})}))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("toon_outfits: all passed")
