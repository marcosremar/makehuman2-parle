"""People told in words (core/toon/describe.py): sentences as somebody in Brazil types them, what is not understood, and a person said and read again."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), *filter(None, os.environ.get("TOON_ALSO", "").split(os.pathsep))]
from core.toon import describe, kinds, shape

read, say = describe.read, describe.say

# What is typed; sex, years, line of the form; {path: what must be in it} (a dict: these of its words); what is given back.
TYPED = (
    ("mulher, uns 60 anos, baixinha, rosto redondo, nariz largo, cabelo grisalho cacheado, vestido azul", "female", 60, "short, round face, broad nose",
     {"hair": dict(style="curls", colour=(152, 147, 143)), "outfit.top": dict(kind="dress", colours=dict(cloth=(28, 84, 180))), "outfit.bottom": None, "wrinkles": 0.5}, []),
    ("Homem alto e magro, 25 anos, pele negra, cabelo crespo curto, camiseta amarela e calça jeans", "male", 25, "tall, thin",
     {"tone": "deep-warm", "hair": dict(style="coils"), "outfit.top": dict(kind="tee"), "outfit.bottom": dict(kind="trousers", pattern="denim")}, []),
    ("senhora gordinha de óculos, cabelo branco preso em coque, blusa florida", "female", 62, "full",
     {"hair": dict(style="bun", colour=(216, 212, 206)), "worn.glasses": dict(shape="round"), "outfit.top": dict(kind="tee", pattern="chintz")}, []),
    ("rapaz sarado com barba por fazer, cabelo degradê, regata branca, bermuda preta e chinelo", "male", 23, "athletic",
     {"beard": dict(kind="stubble"), "scalp.fade": (0.6, 5.0), "outfit.top": dict(kind="tank"), "outfit.bottom": dict(kind="shorts"), "outfit.shoes": dict(kind="flipflops")}, []),
    ("moça ruiva com sardas, olhos verdes, cabelo comprido ondulado, vestido verde florido e sandália", "female", 23, "",
     {"freckles": 40, "eyes": "green", "hair": dict(style="waves", long=31.0, colour=(172, 74, 36)), "outfit.top": dict(pattern="chintz"), "outfit.shoes": dict(kind="sandals")}, []),
    ("Um senhor de setenta anos, careca, bigode grisalho, nariz grande, barrigudo, camisa xadrez vermelha", "male", 70, "large nose, round belly",
     {"hair": dict(style="bald"), "beard": dict(kind="moustache", colour=(112, 109, 106)), "brows.colour": (112, 109, 106), "outfit.top": dict(kind="shirt", pattern="checks")}, []),
    ("menina negra com tranças, olhos grandes, sorridente, tênis rosa", "female", 17, "large eyes, smiling mouth",
     {"tone": "deep-warm", "hair": dict(style="box_braids"), "outfit.shoes": dict(kind="sneakers", colours=dict(shoe=(240, 110, 150)))}, []),
    ("executivo de 45 anos, terno cinza, cabelo preto penteado para trás, queixo quadrado", "male", 45, "broad chin",
     {"hair": dict(style="short", way="back"), "outfit.top": dict(kind="suit"), "outfit.bottom": dict(kind="suit_trousers", colours=dict(cloth=(120, 122, 128)))}, ["executivo"]),
    ("mulher meio gordinha, bem baixinha, nariz e boca pequenos, bochechas cheias", "female", None, "a little full, very short, small nose, small mouth, full cheeks", {}, []),
    ("homem não muito alto, sem barba, sem óculos", "male", None, "", {"beard": None, "worn.glasses": None}, ["não muito alto"]),
    ("avó simpática, rugas, cabelo branquinho curto, óculos redondos", "female", 73, "", {"wrinkles": 0.6, "hair": dict(colour=(216, 212, 206), long=11.0), "worn.glasses": dict(shape="round")}, []),
    ("homem forte de pescoço grosso, ombros largos, nariz torto, cabelo raspado", "male", None, "strong, thick neck, broad shoulders", {"hair": dict(style="bald")}, ["nariz torto"]),
    ("loira de olhos azuis, magra, rosto fino, calça jeans clara, blusa branca", "female", None, "thin, narrow face",
     {"eyes": "blue", "hair.colour": (212, 168, 102), "outfit.bottom": dict(kind="jeans", colours=describe.DENIM["light"]), "outfit.top": dict(kind="tee")}, []),
    ("MULHER MORENA CLARA, CABELO CASTANHO LISO ATE O OMBRO, OLHOS CASTANHOS, BLAZER VINHO", "female", None, "",
     {"tone": "light-brown", "eyes": "brown", "hair": dict(style="waves", wave=0.0, long=20.0), "outfit.top": dict(kind="blazer", colours=dict(cloth=(120, 28, 48)))}, []),
    ("homem de trinta e cinco anos, black power, óculos escuros, camiseta listrada azul e branca", "male", 35, "",
     {"hair": dict(style="afro"), "worn.glasses": dict(lens=(26, 22, 24)), "outfit.top": dict(pattern="stripes", colours=dict(cloth=(28, 84, 180), stripe=(244, 242, 236)))}, []),
    ("surfista queimado de sol, cabelo loiro comprido, bermuda florida, descalço", "male", None, "", {"tone": "tanned", "outfit.shoes": None, "outfit.bottom": dict(kind="shorts", pattern="chintz")}, ["surfista"]),
    ("mulher com cabelo de dois coques e argolas grandes, short jeans", "female", None, "", {"hair": dict(style="puffs"), "worn.hoops": dict(size=2.0), "outfit.bottom": dict(kind="denim_shorts")}, []),
    ("nariz largo, gorda, olhos puxados, cabelo preto com mechas azuis", "female", None, "broad nose, stout, slanted eyes", {"hair.streak_colours": (((46, 34, 29), (28, 84, 180)),), "hair.colour": (46, 34, 29)}, []),
    ("homem gordo demais, cabessa grande, sombrancelhas grossas, bone vermelho, tatuagem de dragão", "male", None, "very stout, large head", {"brows.thick": 1.35, "worn.cap": dict(colour=(206, 38, 48))},
     ["tatuagem de dragão"]),
    ("mulher de saia vermelha e bota preta, colar de pérolas", "female", None, "", {"tone": KeyError, "hair": KeyError}, ["saia vermelha e bota preta", "colar de pérolas"]),
)


def within(wanted, found):
    return all(within(value, found.get(name)) for name, value in wanted.items()) if isinstance(wanted, dict) and isinstance(found, dict) else wanted == found


def test_sentences_as_they_are_typed():
    for text, sex, years, line, words, missed in TYPED:
        told = read(text)
        assert (told.sex, told.years, told.line(), told.missed) == (sex, years, line, missed), (text, told)
        for path, wanted in words.items():
            assert (path not in told.words) if wanted is KeyError else path in told.words and within(wanted, told.words[path]), (text, path, told.words.get(path))


def test_nothing_is_guessed_in_silence():
    """Whatever is no word of ours comes back, wherever it stands, and changes nothing else."""
    plain = read("mulher de 30 anos, rosto redondo, cabelo preto, vestido azul")
    for strange in ("zumbi", "asa de morcego", "bota preta", "saia florida"):
        for text in (f"mulher de 30 anos, {strange}, rosto redondo, cabelo preto, vestido azul", f"mulher de 30 anos, rosto redondo, cabelo preto, vestido azul, {strange}"):
            told = read(text)
            assert told.missed == [strange] and told.words == plain.words and told.form == plain.form, (text, told)
    empty = read("")
    assert (empty.sex, empty.years, empty.kinds, empty.values, empty.words, empty.missed) == (None, None, {}, {}, {}, [])
    assert read("?!, ... ;;").missed == [] and read("nariz").missed == ["nariz"], "a noun of which nothing is said says nothing"


def test_how_much_and_how_tall():
    assert [read(f"homem {word}gordo").kinds["build"] for word in ("", "muito ", "um pouco ")] == [("stout", 1.0), ("stout", 1.3), ("stout", 0.5)]
    low, high = read("homem de 1,65 m").values["tall"], read("homem com 1.80 de altura").values["tall"]
    assert -1 <= low < 0 < high <= 1
    assert read("mulher de 1,65 m").values["tall"] > low, "of a woman that is not short"
    assert read("homem de 45 anos").years == read("homem de quarenta e cinco anos").years == 45


def test_every_word_does_something_that_is_there():
    """The kinds are kinds, the sliders sliders (those that are still to come are named here), and each way of saying a thing is read as that thing."""
    coming = {"lid_hood", "eye_bags", "jowls", "back_round"}
    for word, form in describe.FORMS.items():
        assert form.does() or set(form.values) <= coming, word
        assert set(form.values) <= set(shape.SLIDERS) | coming, (word, form.values)
        for way in form.ways if form.does() else ():
            told = read("pessoa, " + way)
            assert [found for found, _ in told.form] == [word] and not told.missed, (way, word, told.form, told.missed)


def test_the_garments_and_patterns_are_those_of_the_generators():
    try:
        from core.toon import places
        places.tools()
        import toon_clothes
        import toon_patterns
        import toon_people
    except ImportError as error:
        print("   (without the generators:", error, ")")
        return
    lacking = {"swim"} if not toon_clothes.toon_swim.TOPS else set()
    if lacking:
        # `tools/toon_swim.py` has never been in this repository: the clothes step tells so to who asks for swimwear.
        print("   (nobody sews them here:", *lacking, ")")
    for name, about in describe.GARMENTS.items():
        if name in lacking:
            continue
        for sex in filter(lambda sex: getattr(about, sex), ("female", "male")):
            kind = toon_clothes.GARMENTS[about.slot].get(getattr(about, sex))
            assert kind and (sex in kind.how or not {"female", "male"} & set(kind.how)), (name, sex, "is nothing that is sewn for them")
            for pattern in describe.PATTERNS if about.patterned else ("plain",):
                made = describe.sewn(about, getattr(about, sex), dict(pattern=pattern))
                assert set(kind.colours) <= set(made["colours"]), (name, sex, pattern, set(kind.colours) - set(made["colours"]))
                assert about.slot == "shoes" or made["pattern"] in kind.patterns or made["pattern"] in toon_patterns.PATTERNS, (name, sex, made["pattern"], sorted(kind.patterns))
    assert set(describe.SKINS) <= set(toon_people.TONES)
    print("   eyes that the skin has yet to learn:", sorted(set(describe.IRISES) - set(toon_people.EYES)) or "none")
    assert set(describe.PATTERNS) <= set(toon_patterns.PATTERNS) | {"plain"}, set(describe.PATTERNS) - set(toon_patterns.PATTERNS)


def test_said_and_read_again():
    """What `say` tells of a person is read as the same person."""
    for text, *_ in TYPED:
        told = read(text)
        line = say(told.document())
        again = read(line)
        assert not again.missed, (line, again.missed)
        assert (again.years, sorted(again.form)) == (told.years, sorted(told.form)), (text, line, again.form)
        assert again.sex == (told.sex or "female")
        for path in ("tone", "eyes"):
            assert again.words.get(path) == told.words.get(path), (line, path)
        for path in ("outfit.top", "outfit.bottom", "outfit.shoes"):
            one, other = told.words.get(path) or {}, again.words.get(path) or {}
            assert (one.get("kind"), one.get("pattern"), (one.get("colours") or {}).get("cloth")) == (other.get("kind"), other.get("pattern"), (other.get("colours") or {}).get("cloth")), (line, path, one, other)
        assert (told.words.get("hair") or {}).get("style") == (again.words.get("hair") or {}).get("style"), line


def test_every_word_and_how_much_of_it_said_and_read_again():
    for word, form in describe.FORMS.items():
        for much in ("a little ", "", "very ") if form.does() else ():
            for sex in ("male", "female"):
                line = say(dict(sex=sex, form=much + word))
                again = read(line)
                assert (again.sex, again.form, again.missed) == (sex, describe.phrases_of(much + word), []), (line, again)
    assert read("homem de barriga").line() == "round belly" and read("homem de barriga reta").line() == "flat belly"


def test_said_of_the_sliders_alone():
    """Who was made by hand has no line; what is said of them comes from where their sliders are, and it is what one would say."""
    for word in ("stout", "snub nose", "round face", "long neck", "double chin"):
        assert [found for found, _ in describe.forms_of(describe.FORMS[word].does())] == [word], word
    moved = dict(read("mulher gorda, rosto redondo").document(), form="stout, round face")
    moved["shape"] = {**moved["shape"], "neck_long": 0.6}
    assert "gorda" in say(moved) and "pescoço comprido" in say(moved), say(moved)


def test_years():
    """Nobody ages before forty-two; then a little every year, never backwards."""
    assert describe.aged(None) == describe.aged(30) == {} and describe.wrinkled(30) == 0
    jowly = [sum(abs(value) for value in describe.aged(years).values()) for years in range(43, 95)]
    assert all(a <= b + 1e-3 for a, b in zip(jowly, jowly[1:])) and jowly[0] < 0.1 * jowly[-1]
    assert read("homem de 70 anos").shape() == describe.aged(70)


def test_a_document_has_nothing_that_nobody_said():
    assert set(read("mulher").document()) == {"sex"}
    assert set(read("mulher de 30 anos, olhos verdes, óculos redondos").document()) == {"sex", "years", "eyes", "worn"}
    assert "outfit" in read("homem de camiseta azul").document()


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name)
