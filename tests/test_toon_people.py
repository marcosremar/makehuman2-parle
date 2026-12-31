"""The new people of Rio (`tools/toon_people.py`): run with `python tests/test_toon_people.py` (plain Python; it takes a second).

The table is long, written by hand and read by every step of the chain: a word with a letter wrong is not an error there, it only leaves something out of a
picture. So every word that may stand in it is listed here once, all that is wrong is told at once, and the opening text of the table has to explain every
word. The tests after that are about the people as a cast: three looks each, nobody dressed as somebody else, the old faces shared out evenly."""
import ast
import copy
import json
import sys
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import toon_people  # noqa: E402
import toon_words  # noqa: E402
from toon_people import EYES, LOOKS, PEOPLE, PRINTS, TONES, person  # noqa: E402

HAIR = {
    "top": {"clump", "tall", "cut", "fringe"}, "coils": {"tall", "clump", "cut"}, "afro": {"tall", "clump", "grid"},
    "curls": {"long", "lift", "locks", "apart", "turn", "pitch", "thick", "points", "way", "parting", "crown", "under"},
    "waves": {"long", "lift", "parting"}, "dreads": {"long"}, "cornrows": {"locks", "ends", "beads", "bun"},
    "box_braids": {"long", "thick", "locks", "apart", "way", "under", "rise"}, "puffs": {"at", "size", "clump", "tie"},
    "ponytail": {"long", "tie", "groove", "lines", "line_depth"}, "short": {"way", "lift", "quiff"}, "turban": {"flowers"}, "bald": set(),
}
EVERY_HAIR = {"style", "colour", "tip", "tip_from", "streaks", "streak_colours"}
WORN = {"glasses": {"shape", "colour", "lens", "up"}, "hat": {"shape", "colour", "band"}, "cap": {"colour", "button"}, "hoops": {"size", "colour"}, "studs": {"colour"}}
# For each kind of garment the colours it has besides those of its cloth, and the other words.
TOPS = {"tee": ({"trim", "sleeves"}, {"bands", "front", "back"}), "shirt": ({"collar", "placket", "cuffs", "button"}, {"bands", "pocket", "back"}),
        "suit": ({"button", "tie", "tie_stripe", "square"}, {"under", "pocket"}), "blazer": ({"button"}, {"under", "pocket"}), "blouse": (set(), set()), "dress": (set(), set()), "swim": ({"edge"}, set())}
BOTTOMS = {"shorts": ({"side", "waistband", "hem", "cord"}, set()), "trousers": ({"side", "button"}, {"bands"}), "suit_trousers": (set(), set()),
           "denim_shorts": (set(), set()), "jeans": (set(), set()), "swim": ({"edge"}, set())}
SHOES = {**dict.fromkeys(("slides", "sandals", "flipflops"), {"strap", "shoe", "insole"}), "sneakers": {"shoe", "detail", "sole"}, "heels": {"shoe"}, "dress_shoes": {"shoe"}}
PATTERNS = {"plain": {"cloth"}, "foliage": {"cloth", "leaf", "other", "third"}, "slivers": {"cloth", "leaf", "other", "third"}, "tiedye": {"cloth", "leaf", "other", "third"}, "promenade": {"cloth", "wave"},
            "chintz": {"cloth", "flower", "other", "third", "leaf", "middle"}, "checks": {"cloth", "stripe", "line"}, "dots": {"cloth", "dot"},
            "leopard": {"cloth", "spot", "heart"}, "stripes": {"cloth", "stripe", "other"}, "denim": {"cloth", "worn", "thread"}}
CUT = {"repeat", "seed", "order", "level", "scale", "longer", "hem_at", "under_hips", "cuff"}
DRAWINGS = {"hills": {"sun"}, "sea": set(), "record": {"label"}, "ball": {"second", "third"}, "badge": set(), "arches": {"moon"}, "berimbau": set(), "loaf": set(), "scissors": set(),
            "fish": set(), "lime": set(), "bowl": set(), "heart": set(), "flower": {"middle"}, "paw": set(), "dashes": set(), "cheese": {"sun", "rays"},
            "cross": set()}


def triple(value): return isinstance(value, tuple) and len(value) == 3 and all(type(part) is int and 0 <= part <= 255 for part in value)
def within(at, words, known): return [f"{at}: `{word}` is no word of it, there are {sorted(known)}" for word in sorted(set(words) - set(known))]


def wrong_cloth(at, garment, more):
    """What is wrong with the pattern, the colours and the cut of a garment."""
    if garment.get("pattern") not in PATTERNS:
        return [f"{at}: `pattern` is {garment.get('pattern')!r}, there are {sorted(PATTERNS)}"]
    asked, colours, cut = PATTERNS[garment["pattern"]], garment["colours"], garment.get("cut", {})
    out = within(at, colours, asked | more) + within(f"{at}, cut", cut, CUT)
    out += [f"{at}: the colour `{name}` is missing" for name in sorted(asked - set(colours)) if name != "other" or garment["pattern"] != "stripes"]
    out += [f"{at}: `{name}` is {value}, not three whole numbers from 0 to 255" for name, value in colours.items() if not triple(value)]
    if garment["pattern"] not in ("plain", "denim") and not 0.01 <= cut.get("repeat", 0) <= 0.2:
        out.append(f"{at}: a pattern repeats after 1 to 20 cm, not {cut.get('repeat')} m")
    return out


def wrong_garment(at, word, garment):
    kinds = {"top": TOPS, "bottom": BOTTOMS, "shoes": SHOES}[word]
    if garment.get("kind") not in kinds:
        return [f"{at}: `kind` is {garment.get('kind')!r}, there are {sorted(kinds)}"]
    if word == "shoes":
        colours = garment["colours"]
        return within(at, garment, {"kind", "colours"}) + [f"{at}: the colour `{name}` is missing or no colour" for name in SHOES[garment["kind"]] if not triple(colours.get(name))]
    more, words = kinds[garment["kind"]]
    out = within(at, garment, {"kind", "pattern", "colours", "cut"} | words) + wrong_cloth(at, garment, more)
    out += [f"{at}: there is no print `{garment[where]}`" for where in ("front", "back", "pocket") if garment.get(where, "taxi") not in PRINTS]
    for low, high, cloth in garment.get("bands", ()):
        out += [f"{at}: a band from {low} to {high}"] if not 0 <= low < high <= 1 else []
        out += wrong_cloth(f"{at}, band", cloth, set()) if isinstance(cloth, dict) else [] if triple(cloth) else [f"{at}: a band of the colour {cloth}"]
    return out + (wrong_garment(f"{at}, under", "top", garment["under"]) if "under" in garment else [])


def wrong(name, who):
    """What is wrong with a person, in words."""
    out = within(name, who, {"name", "job", "code", "sex", "old", "build", "base", "tone", "eyes", "brows", "beard", "scalp", "wrinkles", "freckles", "blush", "hair", "worn", "looks"})
    out += [f"{name}: `{word}` is {who.get(word)!r}, there are {sorted(known)}" for word, known in (("tone", TONES), ("eyes", EYES), ("sex", ("female", "male"))) if who.get(word) not in known]
    beard, scalp, colours = who.get("beard"), who.get("scalp"), [who["brows"]["colour"]]
    out += within(f"{name}, brows", who["brows"], {"thick", "arch", "colour", "slit"})
    if beard:
        out += within(f"{name}, beard", beard, {"kind", "strength", "size", "wide", "colour"}) + within(f"{name}, beard", [beard["kind"]], {"full", "stubble", "goatee", "moustache", "thin moustache", "chin tuft"})
        colours.append(beard["colour"])
    if scalp:
        out += within(f"{name}, scalp", scalp, {"line", "fade", "strength", "razor_line", "colour"}) + within(f"{name}, scalp", [scalp["line"]], {"straight", "soft", "receding"})
        colours.append(scalp["colour"])
    for word, at in [("every day", who)] + list(who["looks"].items()):
        hair = at.get("hair")
        if hair:
            out += within(f"{name}, {word}, hair", [hair["style"]], HAIR) or within(f"{name}, {word}, hair", hair, EVERY_HAIR | HAIR[hair["style"]])
            colours += [hair[name] for name in ("colour", "tip") if hair.get(name)] + [colour for pair in hair.get("streak_colours", ()) for colour in pair]
        for thing, about in at.get("worn", {}).items():
            out += within(f"{name}, {word}, worn", [thing], WORN) or within(f"{name}, {word}, {thing}", about, WORN[thing])
            colours += [value for part, value in about.items() if part in ("colour", "lens", "band", "button")]
    out += [f"{name}: {colour} is no colour" for colour in colours if not triple(colour)]
    for look, at in who["looks"].items():
        out += within(f"{name}, {look}", at, {"outfit", "hair", "worn"}) + within(f"{name}, {look}", at["outfit"], {"top", "bottom", "shoes"})
        for word, garment in at["outfit"].items():
            out += wrong_garment(f"{name}, {look}, {word}", word, garment)
    return out


def test_every_word_is_known():
    found = [line for name, who in PEOPLE.items() for line in wrong(name, who)]
    assert not found, "\n  " + "\n  ".join(found)


def test_the_opening_text_has_every_word():
    text = toon_people.__doc__
    words = {word for style, options in HAIR.items() for word in options} | {word for about in WORN.values() for word in about} | set(EVERY_HAIR) - {"style"}
    words |= {word for more, others in (*TOPS.values(), *BOTTOMS.values()) for word in (*more, *others)} | CUT | {"strap", "insole", "shoe", "detail", "sole", "slit", "razor_line"}
    assert not [word for word in sorted(words - {"button", "shape"}) if f"`{word}`" not in text], [word for word in sorted(words) if f"`{word}`" not in text]
    for word in (*HAIR, *TOPS, *BOTTOMS, *SHOES, *PATTERNS):
        assert word in text or word == "blouse", f"{word} is not explained in the opening text"


def test_the_cast():
    assert [who["code"] for who in PEOPLE.values()] == [f"H{n:02d}" for n in range(1, 26)] + [f"M{n:02d}" for n in range(1, 19)]
    assert all((who["sex"] == "male") == (who["code"][0] == "H") and tuple(who["looks"]) == LOOKS for who in PEOPLE.values())
    assert {name for name, who in PEOPLE.items() if who["old"]} == {"rio-manoel", "rio-jorge", "rio-nelson", "rio-marta"}
    assert all(name.isascii() and name.islower() and name.count("-") == 1 for name in PEOPLE)
    # Shoes for everybody, a top except for men on the beach, something on the legs except under a dress.
    for name, who in PEOPLE.items():
        for look, at in who["looks"].items():
            outfit = at["outfit"]
            assert "shoes" in outfit and ("top" in outfit) != (who["sex"] == "male" and look == "praia"), f"{name}-{look}"
            assert ("bottom" in outfit) != (outfit.get("top", {}).get("kind") == "dress"), f"{name}-{look}"


def test_nobody_looks_like_somebody_else():
    outfits = {(name, look): repr(at["outfit"]) for name, who in PEOPLE.items() for look, at in who["looks"].items()}
    assert len(set(outfits.values())) == 3 * len(PEOPLE)
    seen = {name: repr((who["tone"], who["hair"], who.get("beard"))) for name, who in PEOPLE.items()}
    assert len(set(seen.values())) == len(PEOPLE)
    # A print belongs to one person, and none is left over.
    used = [garment.get(where) for who in PEOPLE.values() for at in who["looks"].values() for garment in at["outfit"].values() for where in ("front", "back", "pocket")]
    assert Counter(filter(None, used)) == Counter(dict.fromkeys(PRINTS, 1)), Counter(filter(None, used)) - Counter(PRINTS) or set(PRINTS) - set(used)


def test_the_prints_can_be_drawn():
    for name, about in PRINTS.items():
        assert set(about) - {"ink", "outline", "plate", "share", "drawing"} - DRAWINGS.get(about.get("drawing"), set()) == {"lines", "font", "wide"}, name
        assert about["font"] in ("hand", "narrow", "heavy", "serif", "sign") and 0.02 < about["wide"] < 0.25 and (about["lines"] or "drawing" in about) and ("share" in about) == ("drawing" in about), name
        assert "drawing" not in about or about["drawing"] in DRAWINGS, name
        assert all(isinstance(line[0], str) and triple(line[1]) and 0.3 < (*line, 1.0)[2] <= 1 for line in about["lines"]), name


def test_the_old_faces_are_shared_out():
    """Everybody starts from a face of the old cast of their own sex, and no face goes to more than two."""
    pilot = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse((TOOLS / "toon_pilot.py").read_text(encoding="utf-8")).body
             if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("WOMEN", "MEN")}
    for sex, cast in (("female", pilot["WOMEN"]), ("male", set(pilot["MEN"]) - {"seu-jorge"})):   # Seu Jorge has no file
        taken = Counter(who["base"] for who in PEOPLE.values() if who["sex"] == sex)
        assert set(taken) == set(cast) and max(taken.values()) == 2, (sex, set(cast) ^ set(taken), taken)
    for (_, one), (_, other) in combinations(PEOPLE.items(), 2):
        assert one["base"] != other["base"] or one["tone"] != other["tone"] or one["hair"]["style"] != other["hair"]["style"]


def test_a_look_is_laid_over_the_person():
    ana, casa = person("rio-ana-trabalho"), person("rio-ana-casa")
    assert ana["person"] == "rio-ana" and ana["look"] == "trabalho" and ana["outfit"]["top"]["kind"] == "blazer" and ana["hair"] is casa["hair"] and ana["worn"] == casa["worn"]
    assert ana["beard"] is None and ana["freckles"] == 0 and ana["blush"] == 0.5
    # Under a hat the hair is another one, and Luana leaves the hoops at home.
    assert person("rio-pedro-trabalho")["hair"]["style"] == "bald" and person("rio-pedro-casa")["hair"]["style"] == "coils" and person("rio-pedro-casa")["worn"] == {}
    assert set(person("rio-luana-trabalho")["worn"]) == {"cap"} and set(person("rio-luana-praia")["worn"]) == {"hoops"}
    assert person("lucia") is None and person("seu-ze") is None
    for name in ("rio-ana", "rio-ana-festa", "rio-maria-casa"):
        try:
            person(name)
        except KeyError as told:
            assert name in str(told)
        else:
            raise AssertionError(name)


def test_a_person_of_the_editor_is_read():
    """What the file does not say is as it is of whom they began from; what it says is in the words of the table, with tuples for lists."""
    with tempfile.TemporaryDirectory() as folder:
        def read(words, name="ana-da-praia"):
            path = Path(folder) / f"{name}.json"
            path.write_text(json.dumps(words), encoding="utf-8")
            return person(str(path))

        ana, begun = person("rio-ana-casa"), dict(kind="toon-person", version=1, base="rio-ana-casa")
        same = read(begun)
        assert same["look"] == "ana_da_praia" and {**same, "look": ""} == {**ana, "look": "", "begun": "rio-ana-casa"}, "nothing said: she is the one she began from"
        other = read({**begun, "name": "Ana 2", "hair": dict(style="bald", colour=[1, 2, 3]), "shape": dict(nose_wide=0.4), "worn": {}})
        assert other["hair"] == dict(style="bald", colour=(1, 2, 3)) and other["shape"] == dict(nose_wide=0.4) and other["worn"] == {} and other["name"] == "Ana 2"
        assert other["person"] == "rio-ana" and other["base"] == ana["base"] and other["outfit"] == ana["outfit"], "her measures and her file stay"
        assert read({**begun, "base": "C:/people/rio-ana-casa.glb"})["person"] == "rio-ana", "a file is told by its name"
        lucia = dict(kind="toon-person", base="cast-lucia", sex="female", tone="tan", eyes="brown", brows=dict(colour=[20, 20, 20]), hair=dict(style="bald"))
        assert read(lucia)["base"] == "lucia" and read(lucia)["person"] == "lucia" and read(lucia)["blush"] == 0.5
        for words, said in ((dict(base="rio-ana-casa"), "no person of the editor"), (dict(kind="toon-person"), "nobody"), (dict(kind="toon-person", base="cast-lucia"), "has to say sex")):
            try:
                read(words)
            except KeyError as told:
                assert said in str(told), told
            else:
                raise AssertionError(said)


def test_a_person_as_the_editor_opens_them():
    """What the chain lays beside a finished file is read again as the same person, also by whoever goes on from that file."""
    with tempfile.TemporaryDirectory() as folder:
        def laid(who, name):
            path = Path(folder) / f"{name}.json"
            path.write_text(json.dumps(toon_people.document(who)), encoding="utf-8")
            return str(path)

        plain = lambda who: {word: value for word, value in who.items() if word not in ("look", "begun")}
        for name in (f"{who}-{look}" for who in PEOPLE for look in LOOKS):
            told = toon_people.document(person(name))
            assert told["base"] == name and not {"code", "looks", "person", "look"} & set(told), told
            assert plain(person(laid(person(name), name))) == plain(person(name)), name
        assert "beard" not in toon_people.document(person("rio-ana-casa")), "what is true of whom nothing is said is not written"
        # Somebody's own person, finished and laid down, and one more who begins from that one: by the path of the file, and by its name when it lies beside.
        own = Path(folder) / "ana-2.json"
        own.write_text(json.dumps(dict(kind="toon-person", version=1, base="rio-ana-casa", name="Ana 2", shape=dict(nose_wide=0.4))), encoding="utf-8")
        laid(person(str(own)), "feita")
        third = Path(folder) / "ana-3.json"
        for base in ("feita", (Path(folder) / "feita.glb").as_posix(), str(Path(folder) / "feita.glb")):
            third.write_text(json.dumps(dict(kind="toon-person", version=1, base=base, tone="tan")), encoding="utf-8")
            found = person(str(third))
            assert (found["person"], found["begun"], found["name"], found["tone"], found["shape"]) == ("rio-ana", "rio-ana-casa", "Ana 2", "tan", dict(nose_wide=0.4)), (base, found)
            assert toon_people.document(found)["base"] == "rio-ana-casa"


def test_a_mistake_is_told():
    def said(change):
        who = copy.deepcopy(PEOPLE["rio-ana"])
        change(who)
        return " | ".join(wrong("rio-ana", who))

    assert said(lambda who: None) == ""
    assert "`tone` is 'pale'" in said(lambda who: who.update(tone="pale")) and "`colour` is no word" in said(lambda who: who.update(colour=1))
    assert "`curly` is no word" in said(lambda who: who["hair"].update(style="curly")) and "`fringe` is no word" in said(lambda who: who["hair"].update(fringe=1.0))
    assert "`earrings` is no word" in said(lambda who: who["worn"].update(earrings={}))
    top = lambda who: who["looks"]["casa"]["outfit"]["top"]
    assert "`kind` is 't-shirt'" in said(lambda who: top(who).update(kind="t-shirt")) and "no print `baile`" in said(lambda who: top(who).update(front="baile"))
    assert "the colour `cloth` is missing" in said(lambda who: top(who)["colours"].pop("cloth")) and "not three whole numbers" in said(lambda who: top(who)["colours"].update(cloth=(1, 2, 256)))
    assert "a pattern repeats" in said(lambda who: top(who).update(pattern="dots", colours=dict(cloth=(1, 2, 3), dot=(4, 5, 6)), cut=dict(repeat=3.2)))


def test_the_kind_of_hair_tells_what_nobody_has_told():
    """Who does not stand in `OWN` has the hair of those who do: loose curls, waves without a helmet, white coils; those of the table stay as they are."""
    told = toon_people.by_the_hair
    curls = told("female", 30, dict(style="curls", long=18, colour=(40, 30, 20)))
    assert curls["hair"]["pointed"] and curls["scalp"]["line"] == "capped" and told("male", 30, dict(style="curls", long=8))["hair"]["cap_of"]
    assert told("female", 30, dict(style="waves", long=28))["scalp"]["line"] == "parted" != told("female", 30, dict(style="waves", long=15))["scalp"]["line"]
    assert told("male", 30, dict(style="coils", colour=(190, 190, 186)))["scalp"]["line"] == "silver" and told("male", 30, dict(style="coils", colour=(30, 24, 20)))["scalp"]["line"] == "cut"
    assert told("male", 40, dict(style="bald")) == {} and told("female", 40, dict(style="turban")) == {}
    assert told("male", 19, dict(style="dreads", long=14))["hair"] == dict(meets=True) and not told("male", 19, dict(style="dreads", way="back"))["hair"]
    # Stripes nobody has told the breadth of have one.
    assert toon_people.stripes((toon_people.WHITE, 3), (toon_people.RED, 1))["cut"]["repeat"] > 0


def test_what_is_in_the_body_is_no_slider_too():
    """The body of `parle-tiao` is built from his words. The same words as sliders in the file beside it made him fat twice in the editor and in what it exports."""
    with tempfile.TemporaryDirectory() as folder:
        who, path = person("parle-tiao-casa"), Path(folder) / "parle-tiao-casa.json"
        told = toon_people.document(who)
        assert "shape" not in told and told["form"]
        for shape, left in ((None, None), (who["shape"], None), ({**who["shape"], "belly": 0.9}, {**who["shape"], "belly": 0.9}), ({"belly": 0.1}, {"belly": 0.1})):
            path.write_text(json.dumps({**told, **({"shape": shape} if shape else {})}), encoding="utf-8")
            assert person(str(path)).get("shape") == left, shape


def test_it_is_data_only():
    loaded = [ast.unparse(node) for node in ast.parse((TOOLS / "toon_people.py").read_text(encoding="utf-8")).body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert not loaded, "the table is read by tests, sheets and steps alike: it loads nothing, but for a person of the editor or one told in words what reads them"


def test_the_same_people_told_in_words():
    """`parle-<name>-<look>`: everybody of the table, with nothing in them that was measured or stands for one figure, and no two the same."""
    assert {"rio-" + who for who in toon_people.WORDS} == set(toon_people.PEOPLE)
    shapes = {}
    for who in toon_people.WORDS:
        old, new = toon_people.person(f"rio-{who}-trabalho"), toon_people.person(f"parle-{who}-trabalho")
        assert (new["person"], new["look"], new["base"], new["start"]) == (f"parle-{who}", "trabalho", *2 * (toon_people.START[old["sex"]],)), who
        # What is said of our own figure on purpose (`OWN`: how close the hair lies on this head) is laid over the word of the table; all the rest of it is the table's.
        laid = lambda word: {**old[word], **toon_people.OWN.get(who, {}).get(word, {})} if isinstance(old[word], dict) else old[word]
        assert all(new[word] == laid(word) for word in ("name", "job", "sex", "tone", "eyes")) and not new["old"]
        # What the table says of a garment because of an old figure is gone; what stands there now is the cut of our own (`toon_words.CUTS`, `toon_people.CUTS`).
        for word, garment in new["outfit"].items():
            cut = {**toon_words.cut_of(new["sex"], garment["kind"], toon_people.WORDS[who][1]), **toon_people.CUTS.get(who, {}).get("trabalho", {}).get(word, {})}
            assert all(cut.get(name) == value for name, value in garment.get("cut", {}).items() if name in toon_people.BY_FIGURE), (who, word)
        assert new["outfit"]["top"]["kind"] == old["outfit"]["top"]["kind"], who
        assert "shape" not in old and new["shape"] and new["years"] == toon_people.WORDS[who][0]
        shapes[who] = new["shape"]
    assert len({repr(sorted(shape.items())) for shape in shapes.values()}) == len(shapes)
    assert all("top" in toon_people.person(f"parle-{who}-{look}")["outfit"] for who, (years, _) in toon_people.WORDS.items() if years < 18 for look in LOOKS)
    for wrong in ("parle-ninguem-casa", "parle-ana-carnaval"):
        try:
            toon_people.person(wrong)
        except KeyError as error:
            assert "ana" in error.args[0] and "casa" in error.args[0]
        else:
            raise AssertionError(wrong)


def test_nobody_told_in_words_wears_a_dress_or_a_borrowed_garment():
    """A garment that lacks a colour its kind asks for was quietly taken from an older cast (the shorts of an old woman at home came out half as long as told)."""
    import toon_stand_in
    for who in toon_people.WORDS:
        for look in toon_people.LOOKS:
            said = toon_people.in_words(who, look); kinds = [garment["kind"] for garment in said["outfit"].values()]
            assert "dress" not in kinds and "bottom" in said["outfit"], (who, look, kinds)
            borrowed = [what for what in toon_stand_in.missing(said) if not what.startswith("hair ")]
            assert not borrowed, (who, look, borrowed)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
    print("toon_people: all passed")
